"""Brev M1. Offline byte inventory for a pinned checkout. No research, network or writes in repo."""
import csv,hashlib,io,json,os,platform,subprocess,sys,zipfile,shutil,stat
from pathlib import Path
from collections import Counter
MAIN='95682e82ab669b35b3ce7dcbc0f92258bb8667b1'
PINS='9828795a1239c2de96676c398907eb78220663c216a45b2d58310def5a2adaa9'
EXE='234026d84de4511f85581d9c4cb59e8bc95c2ea5eb04ccf68cd3f29dab16e8a3'
RET='06c1e5390ab3b2d2229760143570a4d70de05d9dc52e732c9be41f20a3666283'
HOME=Path('/data/projects/VirtualGenome/chromocon')
ENV=Path('/data/envs/r6ga/bin/python')
SPLIT='reports/task1/r5i_new_homolog_filter_step0/data/'
HELD=SPLIT+'heldout_xyz.parquet'
DROOT='data/PGP1_Fibroblast/idr0101/'
PAIR=DROOT+'official_paired_manifest_28cells.csv'
MEGA='data/PGP1_Fibroblast/PGP1_Fibroblast_mega/PGP1_Fibroblast_mega_hg38.mcool'
def need(ok,label):
    if not ok:raise RuntimeError(label)
def digest(data):return hashlib.sha256(data).hexdigest()
def sha(f):
    with f.open('rb') as b:return hashlib.file_digest(b,'sha256').hexdigest()
def git(root,*args):
    return subprocess.check_output(['git','--no-optional-locks','-C',str(root),*args])
def tree(root):
    need(root.resolve()==root and git(root,'rev-parse','--show-toplevel').decode().strip()==str(root),'ROOT')
    need(git(root,'rev-parse','HEAD').decode().strip()==MAIN and git(root,'branch','--show-current').strip()==b'main','PIN_MAIN')
    return set(git(root,'ls-tree','--name-only','-r','-z',MAIN).decode().rstrip('\0').split('\0'))
def safe(k):
    p=Path(k)
    need(not p.is_absolute() and k==p.as_posix() and '..' not in p.parts and p.parts and p.parts[0] not in ('.git','.env') and '\n' not in k,'SCOPE')
    return k
def verify_zip(path,h):
    need(sha(path)==h,'ZIP_HASH')
    return zipfile.ZipFile(path)
def catalog(get,tracked,archives):
    def read(k):return json.loads(get(k))
    def rows(k):return list(csv.DictReader(io.StringIO(get(k).decode())))
    pins={};raw={MEGA};live={};preserve={};images={}
    def add(dest,k,h):
        safe(k)
        need(k not in dest or dest[k]==h,'CONFLICT '+k)
        dest[k]=h
    with verify_zip(archives/'H6E_Coding_Execution_R3.zip',EXE) as z:
        for d in (json.loads(z.read('pins.json')),json.loads(z.read('eval_pins.json'))['pins'],
                  read('model/dapi/upstream_pins.json'),read('model/dapi/test_pins.json')):
            for k,h in d.items():add(pins,k,h)
    with verify_zip(archives/'H6E_Coding_Return_R3.zip',RET) as z:
        r=json.loads(z.read('execution.json'))
        need(r['reuse']['pin_map']==PINS and r['reuse']['verified'] and r['status']=='H6E_R3_COMPLETE','R3')
    add(pins,MEGA,'33e7349a021e0a77a0ca2f35792d1c35534a54a5cac179d2376965bdf6b7aa44')
    reg=rows('states/step0/registry.csv')
    ids={r['cell_key']:r for r in rows('model/dapi/assets/image_identity.csv')}
    names={r['cell_key']:r['source_file'] for r in rows('model/dapi/assets/a_cell_integrity.csv')}
    need(len(reg)==len(ids)==len(names)==28,'CELLS')
    banks=0
    for r in reg:
        cell=r['cell_key'];v=ids[cell];src=r['source_output'];lock='configs/ccmp_cell002_asset_lock.json' if cell=='fov016/cell002' else 'configs/ccmp_assets/'+cell.replace('/','_')+'.json'
        need(r['status']=='ACCEPTED' and r['n_copies']=='46' and pins[r['curve_path']]==r['curve_sha256'] and pins[src+'/freeze.json']==r['source_freeze_sha256'],'REGISTRY')
        live[src+'/LIVE']=int(r['source_version']);add(pins,src+'/LIVE',None)
        key=DROOT+cell+'/'+names[cell];raw.update([key,v['seg_nucleus_path']])
        add(pins,key,None);add(pins,v['masked_dapi_path'],v['masked_dapi_sha256'])
        add(pins,v['seg_nucleus_path'],v['seg_nucleus_sha256'])
        images[cell]=(key,v['seg_nucleus_path'],v['masked_dapi_path'])
        for k,h in read(lock).items():
            add(preserve,k,h)
            if k.endswith('/bank.npz') or ('/banks' in k and k.endswith('.npz')):
                add(pins,k,h);banks+=1
    need(len(tracked)==513 and banks==1288 and len(live)==28 and len(pins)==4188 and len(pins.keys()&tracked)==68,'PIN_CENSUS')
    need(len(preserve)==9525 and len([k for k in preserve if k.startswith('research/polymer/fixed_space_certificate/evidence/states/')])==21,'ASSET_LOCKS')
    for r in rows('states/r6h/asset_hashes.csv'):need(preserve[r['path']]==r['sha256'],'R6H')
    t=read('configs/ccmp_toolchain_lock.json')
    add(preserve,t['mask_inventory_path'],t['mask_inventory_sha256'])
    add(preserve,HELD,'94422e66cbf6f3e3917198203be760f63965bde23742e8d9918a06c8c71b6312')
    for k in preserve.keys()&pins.keys():need(preserve[k]==pins[k],'LOCK_CONFLICT')
    return pins,preserve,images,raw,live
def regular(root,k):
    f=root/safe(k)
    return f if f.is_file() and f.resolve()==f else None
def fill(root,pins,images,live):
    f=regular(root,PAIR);need(f and sha(f)==pins[PAIR],'PAIR_MANIFEST')
    with f.open() as b:records=list(csv.DictReader(b))
    need(len(records)==28 and {r['fov']+'/'+r['cell'] for r in records}==set(images),'PAIR_CELLS')
    for r in records:
        src,mask,proc=images[r['fov']+'/'+r['cell']]
        for key,k in zip(('dapi_source','mask_source','masked_dapi_path'),(src,mask,proc)):
            need(r[key] in (k,str(HOME/k)),'ABSOLUTE_PATH_METADATA')
        need(r['output_sha256']==pins[proc],'IMAGE')
        pins[src]=r['input_sha256']
    for k,v in live.items():
        f=regular(root,k);need(f and int(f.read_text())==v,'LIVE_VERSION '+k);pins[k]=sha(f)
    need(digest(json.dumps(pins,sort_keys=True,allow_nan=False).encode())==PINS,'R3_PIN_MAP')
def write(out,name,obj):
    with (out/name).open('x') as f:json.dump(obj,f,sort_keys=True,indent=2);f.write('\n')
def filelist(out,name,keys):
    with (out/name).open('xb') as f:
        for k in sorted(keys):f.write(safe(k).encode()+b'\0')
def test_files(root,expected):
    problems={};sizes={}
    for k,h in sorted(expected.items()):
        try:
            f=regular(root,k)
            if not f:problems[k]='missing or symlink';continue
            s=f.stat()
            if k==HELD:
                # Opaque archival checksum only. No Parquet reader or scientific use.
                got=subprocess.check_output(['sha256sum','--',str(f)]).split()[0].decode()
            else:got=sha(f)
            after=f.stat()
            if (s.st_size,s.st_mtime_ns,s.st_ino,s.st_ctime_ns)!=(after.st_size,after.st_mtime_ns,after.st_ino,after.st_ctime_ns):problems[k]='changed during inventory'
            elif got!=h:problems[k]='digest mismatch'
            else:sizes[k]=s.st_size
        except (OSError,subprocess.CalledProcessError):problems[k]='unreadable'
    return sizes,problems
def runtime():
    code="""import platform,sys,importlib.metadata as m,json
d={p.metadata['Name'].lower():p.version for p in m.distributions() if p.metadata.get('Name')}
print(json.dumps(dict(python=platform.python_version(),packages=d,platform=platform.machine(),libc=platform.libc_ver())))"""
    return json.loads(subprocess.check_output([str(ENV),'-I','-B','-c',code]))
def main():
    os.umask(0o077)
    need(len(sys.argv)==4 and sys.argv[1] in ('source','target'),'usage: migrate.py source|target ARCHIVE_DIR NEW_RECEIPT_DIR')
    mode=sys.argv[1];archives=Path(sys.argv[2]).resolve();out=Path(sys.argv[3]).resolve();root=HOME
    need(out!=root and not out.is_relative_to(root) and not out.exists(),'NEW_PRIVATE_FOLDER')
    out.mkdir(mode=0o700)
    tracked=tree(root)
    gitread=lambda k:git(root,'show',MAIN+':'+safe(k))
    pins,extra,images,raw,live=catalog(gitread,tracked,archives)
    expected=extra|pins
    changes=git(root,'status','--porcelain=v1','--untracked-files=all','-z')
    (out/'worktree.private').write_bytes(changes)
    info=dict(mode=mode,main=MAIN,git_files=len(tracked),worktree_dirty=bool(changes),r3=RET,h6f_started=False)
    try:fill(root,pins,images,live);info['map_match']=True
    except (ValueError,OSError,RuntimeError,KeyError) as e:
        info['map_match']=False;write(out,'metadata_issue.private.json',str(e))
    expected.update(pins)
    sizes,bad=test_files(root,{k:v for k,v in expected.items() if mode=='target' or k not in raw})
    aux={}
    for k in [SPLIT+'role_manifest.parquet']:
        if regular(root,k):aux[k]='92845dcf850a1fc6af3f6d9b43fd543262d265d99623039be321f6abd4db8535'
    if aux:
        a,b=test_files(root,aux);sizes.update(a);bad.update(b);expected.update(aux)
    non_git=expected.keys()-tracked
    groups=dict(derived=non_git-raw-{HELD},raw=raw,protected={HELD})
    info.update(core=len(pins),core_non_git=len(pins.keys()-tracked),verified=len(sizes),bad=len(bad),
        core_bad=len(bad.keys()&pins.keys()),role_file_found=bool(aux),inventory=len(expected),non_git=len(non_git))
    write(out,'errors.private.json',bad)
    write(out,'manifest.private.json',{k:[expected[k],sizes.get(k)] for k in sorted(non_git-raw)})
    for name,keys in groups.items():
        good=keys&sizes.keys();filelist(out,name+'.nul',good)
        info[name]=dict(count=len(keys),ok=len(good),bytes=sum(sizes[k] for k in good))
    # Surface additional ignored files by metadata only. No bulk copying.
    others=git(root,'ls-files','-o','-i','--exclude-standard','-z').split(b'\0')
    leftover=Counter();unmapped=[]
    for b in others:
        if not b:continue
        k=os.fsdecode(b)
        if k not in expected:
            unmapped.append(k);leftover[k.split('/')[0]]+=1
    write(out,'unmapped.private.json',unmapped)
    info.update(extra_count=len(unmapped))
    try:
        env=runtime();write(out,'runtime.private.json',env)
        info['runtime_core']=env['python']=='3.11.15' and all(env['packages'].get(k)==v for k,v in zip(('numpy','scipy','h5py','tifffile'),('1.26.4','1.14.1','3.16.0','2026.3.3')))
    except (OSError,ValueError,subprocess.SubprocessError):info['runtime_core']=False
    info.update(manifest_sha256=sha(out/'manifest.private.json'))
    info['raw_check']='not_requested_on_source' if mode=='source' else 'target_only'
    ok=not bad and not changes and info['map_match'] and (mode=='source' or info['runtime_core'])
    info['status']='M1_'+mode.upper()+('_CHECKED' if ok else '_REVIEW_REQUIRED')
    write(out,'summary.json',info);print(json.dumps(info,sort_keys=True))
    return 0 if ok else 2
if __name__=='__main__':sys.exit(main())
