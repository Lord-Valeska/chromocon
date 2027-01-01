"""M1 SSH volumes. Only immutable, allowlisted paths. No Git operations here."""
from pathlib import Path
import hashlib,json,os,shutil,tempfile,zlib
import migrate as m, transfer as t, local_state as local
from migrate import need,sha,digest
CHUNK=40*1024**2
INDEX='M1_READY.json'
def names(i):return 'M1_%06d.z'%i
def write_once(root,k,b):
    p=root/k
    if p.exists() or p.is_symlink():
        need(m.regular(root,k) and p.read_bytes()==b,'PART_CONFLICT')
    else:
        with tempfile.NamedTemporaryFile(dir=root) as f:
            f.write(b);f.flush();os.fsync(f.fileno());os.link(f.name,p)
def pack(root,out,mf,extra):
    out.mkdir(mode=0o700,exist_ok=True)
    need(out.resolve()==out,'PART_DIRECTORY')
    parts={};buf=bytearray()
    def flush():
        if not buf:return
        data=zlib.compress(buf,level=3);k=names(len(parts))
        need(len(data)<48*1024**2,'PART_LIMIT')
        write_once(out,k,data);parts[k]=[digest(data),len(data),len(buf)]
        buf.clear()
    for k,(expected,n) in sorted(mf.items()):
        p=m.regular(root,k)
        need(p and p.stat().st_size==n,'SOURCE_SIZE')
        h=hashlib.sha256()
        with p.open('rb') as f:
            while b:=f.read(min(1024**2,CHUNK-len(buf))):
                h.update(b);buf.extend(b)
                if len(buf)==CHUNK:flush()
        need(h.hexdigest()==expected,'SOURCE_HASH')
    flush()
    idx=dict(version='M1-SSH-1',main=m.MAIN,r3=m.RET,pins=m.PINS,manifest=mf,parts=parts,quarantine=extra)
    data=local.encode(idx)
    need(len(data)<48*1024**2,'INDEX_LIMIT')
    write_once(out,INDEX,data)
    need({p.name for p in out.iterdir()}==set(parts)|{INDEX},'EXTRA_FILE')
    return digest(data)
def chunks(out,parts):
    for i in range(len(parts)):
        k=names(i);h,n,s=parts[k];f=m.regular(out,k)
        need(f and f.stat().st_size==n and n<48*1024**2 and 0<s<=CHUNK and sha(f)==h,'PART_HASH')
        decoder=zlib.decompressobj()
        b=decoder.decompress(f.read_bytes(),s+1)
        need(len(b)==s and decoder.eof and not decoder.unused_data and not decoder.unconsumed_tail,'PART_DECODE')
        yield memoryview(b)
def extract(out,idx,dest,side):
    parts=idx['parts'];mf=idx['manifest']
    need(sum(a[2] for a in parts.values())==sum(a[1] for a in mf.values()),'TOTAL_SIZE')
    it=iter(chunks(out,parts));rest=b''
    for k,(h,n) in sorted(mf.items()):
        target=dest/m.safe(k);existing=target.exists() or target.is_symlink()
        if existing:need(m.regular(dest,k) and sha(target)==h,'DEST_CONFLICT')
        else:t.parents(dest,k)
        with tempfile.NamedTemporaryFile(dir=target.parent if not existing else side) as temp:
            left=n
            while left:
                if not rest:rest=next(it)
                size=min(len(rest),left)
                temp.write(rest[:size]);rest=rest[size:];left-=size
            temp.flush();need(sha(Path(temp.name))==h,'RESTORE_HASH')
            if not existing:
                os.fsync(temp.fileno());os.link(temp.name,target)
    need(not rest and next(it,None) is None,'TRAILING')
    need(not m.test_files(dest,{k:v[0] for k,v in mf.items()})[1],'FINAL_BYTES')
    if idx['quarantine'] is not None:
        need(local.quarantine(idx['quarantine'],side)==digest(local.encode(idx['quarantine'])),'SIDE_COPY')
def restore(out,checksum,root,work,dest,side,extra):
    f=m.regular(out,INDEX)
    need(f and sha(f)==checksum,'INDEX_HASH')
    idx=json.loads(f.read_bytes())
    need(idx['version']=='M1-SSH-1' and idx['main']==m.MAIN and idx['r3']==m.RET and idx['pins']==m.PINS,'SOURCE_VERSION')
    need(idx['quarantine']==extra,'REVIEW_CHANGE')
    mf=idx['manifest']
    t.validate(mf,*t.schema(root,work))
    need({p.name for p in out.iterdir()}==set(idx['parts'])|{INDEX},'LAYOUT')
    required=0
    for k,(h,n) in mf.items():
        if (dest/k).exists() or (dest/k).is_symlink():need(m.regular(dest,k) and sha(dest/k)==h,'EXISTING_FILE')
        else:required+=n
    need(shutil.disk_usage(dest).free>required+2**30,'DEST_SPACE')
    extract(out,idx,dest,side)
    print("M1_EVIDENCE_TARGET",local.restore_diff(extra,dest),flush=True)
    pins,_,images,raw,live=m.catalog(lambda k:m.git(root,'show',m.MAIN+':'+m.safe(k)),m.tree(root),work)
    m.fill(dest,pins,images,live)
    need(not (set(mf)&raw),'RAW')
    return len(idx['parts']),len(mf),sum(x[1] for x in mf.values())
