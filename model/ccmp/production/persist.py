"""Atomic, hash-checked complete cell snapshots. LIVE is the only commit point.
No pickle for persistent state; incomplete/orphaned versions are never loaded.
"""
import json,os,hashlib
from pathlib import Path
import numpy as np

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def fsync(p):
    fd=os.open(p,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)

def write_json(p,x):
    p.write_text(json.dumps(x,allow_nan=False,sort_keys=True,default=lambda a:a.item() if isinstance(a,np.generic) else a.tolist()))

def save_version(output,version,copies,meta,table=None):
    output=Path(output);vd=output/'versions';vd.mkdir(parents=True,exist_ok=True);dest=vd/f'{version:06d}';tmp=vd/f'.{version:06d}.partial'
    if dest.exists() or tmp.exists():raise RuntimeError('version already exists')
    tmp.mkdir();keys=[]
    for key,state in copies.items():
        chrom,c=key; folder=tmp/f'{chrom}_c{c}';folder.mkdir();keys.append([chrom,c]);arrays={};m={}
        for k,v in state.items():
            if k=='key':continue
            if k=='history':arrays[k]=np.stack(v)
            elif isinstance(v,np.ndarray):arrays[k]=v
            elif k=='bank':
                for a,b in v.items():arrays['bank_'+a]=np.asarray(b)
            elif k=='anchors':
                m[k]={}
                for metric,sides in v.items():
                    m[k][metric]={}
                    for side,a in sides.items():
                        arrays[f'anchor_{metric}_{side}']=a['curve'];m[k][metric][side]={'bounds':list(a['bounds'])}
            elif k=='supports':
                m[k]=[]
                for i,part in enumerate(v):
                    q={a:b for a,b in part.items() if a!='cap_curve'}
                    if 'cap_curve' in part:arrays[f'support_cap_{i}']=part['cap_curve']
                    m[k].append(q)
            else:m[k]=v
        np.savez_compressed(folder/'state.npz',**arrays);write_json(folder/'state.json',m)
    meta={**meta,'version':version,'keys':keys,'physical_table':table is not None}
    if table is not None:
        np.savez_compressed(tmp/'physical.npz',t8=table['tables'][8],t16=table['tables'][16]);meta['physical']={k:v for k,v in table.items() if k not in ('geometry','tables','index')}
    write_json(tmp/'meta.json',meta)
    write_json(tmp/'hashes.json',{str(f.relative_to(tmp)):digest(f) for f in tmp.rglob('*') if f.is_file()})
    for f in tmp.rglob('*'):
        if f.is_file():fsync(f)
    for f in tmp.iterdir():
        if f.is_dir():fsync(f)
    fsync(tmp);os.rename(tmp,dest);fsync(vd)
    ptr=output/'LIVE.tmp';ptr.write_text(f'{version}\n');fsync(ptr);os.replace(ptr,output/'LIVE');fsync(output)
    return dest

def read_pointer(output):
    p=Path(output)/'LIVE';return int(p.read_text().strip()) if p.exists() else None

def load_version(output):
    v=read_pointer(output)
    if v is None:raise RuntimeError('no committed version')
    dest=Path(output)/'versions'/f'{v:06d}';hs=json.loads((dest/'hashes.json').read_text());actual={str(f.relative_to(dest)) for f in dest.rglob('*') if f.is_file()}-{'hashes.json'}
    if set(hs)!=actual or any(digest(dest/f)!=h for f,h in hs.items()):raise RuntimeError('state hash failure')
    meta=json.loads((dest/'meta.json').read_text());cell={}
    if meta['version']!=v:raise RuntimeError('version mismatch')
    for chrom,c in meta['keys']:
        key=(chrom,c);folder=dest/f'{chrom}_c{c}';s=json.loads((folder/'state.json').read_text());s['key']=key
        with np.load(folder/'state.npz',allow_pickle=False) as a:
            for k in a.files:
                if k.startswith('bank_'):s.setdefault('bank',{})[k[5:]]=a[k] if a[k].ndim else float(a[k])
                elif k.startswith('anchor_'):
                    _,metric,side=k.split('_');s['anchors'][metric][side]['curve']=a[k]
                elif k.startswith('support_cap_'):s['supports'][int(k.split('_')[-1])]['cap_curve']=a[k]
                else:s[k]=list(a[k]) if k=='history' else a[k]
        if not np.array_equal(s['history'][-1],s['curve']):raise RuntimeError('history mismatch')
        cell[key]=s
    table=None
    if meta['physical_table']:
        with np.load(dest/'physical.npz',allow_pickle=False) as a:table={**meta['physical'],'tables':{8:a['t8'],16:a['t16']}}
    return v,cell,meta,table
