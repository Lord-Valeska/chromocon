"""Unpublished GitHub draft only. Byte transfer, never publishes, overwrites or deletes remote assets."""
import sys,os,subprocess,tarfile,json,hashlib,shutil,tempfile,http.client,secrets,re
from pathlib import Path
import migrate as m
import local_state as local
from migrate import need,sha,git,MAIN,HOME,HELD,MEGA,SPLIT
REPO='Lord-Valeska/chromocon'
API='repos/'+REPO
PREFIX='temporary-chromocon-m1-'
ROLE=SPLIT+'role_manifest.parquet'
ROLE_HASH='92845dcf850a1fc6af3f6d9b43fd543262d265d99623039be321f6abd4db8535'
MAX=512*1024**2
LIMIT=1900*1024**2
INDEX='M1_READY.json'
def api(path,body=None):
    cmd=['gh','api','--hostname','github.com',API+path]
    if body is not None:cmd+=['-X','POST','--input','-']
    return json.loads(subprocess.check_output(cmd,input=json.dumps(body).encode() if body is not None else None))
def check(r):
    need(type(r['id']) is int and r['draft'] is True and not r.get('published_at') and
         re.fullmatch(PREFIX+'[0-9a-f]{16}',r['tag_name']) and r['target_commitish']==MAIN,'WRONG_OR_PUBLISHED_RELEASE')
    return r
def get(rid):
    r=check(api('/releases/'+str(int(rid))))
    need(r['id']==rid,'RELEASE_ID')
    return r
def assets(rid):
    get(rid)
    found={}
    for page in range(1,12):
        a=api('/releases/%d/assets?per_page=100&page=%d'%(rid,page))
        for v in a:
            need(v['name'] not in found and v['state']=='uploaded','INCOMPLETE_ASSET')
            found[v['name']]=v
        if len(a)<100:return found
    raise RuntimeError('ASSET_COUNT')
def create(state):
    perms=api('')['permissions']
    need(perms.get('push'),'GITHUB_WRITE_ACCESS_REQUIRED')
    tag=PREFIX+secrets.token_hex(8)
    v=check(api('/releases',dict(tag_name=tag,target_commitish=MAIN,draft=True,prerelease=True,
              name='PRIVATE TEMPORARY M1 • DO NOT PUBLISH • '+tag,
              body='Temporary unencrypted derived research assets for migration. Keep as draft. Never publish. Retain until owner verifies destination.')))
    need(v['tag_name']==tag,'TAG')
    m.write(state,'draft.json',dict(id=v['id'],tag=tag))
    print('M1_DRAFT',v['id'],flush=True)
    return v['id']
def download(a,f):
    with f.open('xb') as b:
        subprocess.run(['gh','api','--hostname','github.com',API+'/releases/assets/'+str(int(a['id'])),'-H','Accept: application/octet-stream'],stdout=b,check=True)
    need(f.stat().st_size==a['size'],'DOWNLOAD_SIZE')
    return sha(f)
def upload(rid,file):
    # Standard GitHub CLI credential, used in memory only against the fixed GitHub upload host.
    get(rid)
    need(re.fullmatch(r'M1_[0-9]{4}\.tar|M1_READY\.json',file.name) and file.stat().st_size<LIMIT,'ASSET')
    token=subprocess.check_output(['gh','auth','token','--hostname','github.com'],stderr=subprocess.DEVNULL).decode().strip()
    con=http.client.HTTPSConnection('uploads.github.com',timeout=1800,blocksize=1024**2)
    try:
        with file.open('rb') as src:
            con.request('POST','/'+API+'/releases/%d/assets?name=%s'%(rid,file.name),body=src,
                headers={'Authorization':'Bearer '+token,'User-Agent':'Chromocon-M1','Content-Length':str(file.stat().st_size),'Content-Type':'application/octet-stream'})
            resp=con.getresponse();need(resp.status==201,'UPLOAD_STATUS_'+str(resp.status))
            asset=json.loads(resp.read())
    finally:con.close()
    need(asset['name']==file.name and asset['state']=='uploaded','UPLOAD')
    return asset
def verify_asset(a,digest,n,tmp):
    need(a['size']==n and a['state']=='uploaded','SIZE')
    if a.get('digest'):need(a['digest']=='sha256:'+digest,'GITHUB_DIGEST')
    else:
        with tempfile.TemporaryDirectory(dir=tmp) as p:
            need(download(a,Path(p)/'check')==digest,'REMOTE_BYTES')
def batches(manifest):
    group=[];total=0
    for k,(h,n) in sorted(manifest.items()):
        need(isinstance(n,int) and 0<=n<LIMIT-1048576,'UNEXPECTED_FILE_SIZE')
        size=n+4096
        if group and total+size>MAX:
            yield group;group=[];total=0
        group.append(k);total+=size
    if group:yield group
def writepart(root,keys,manifest,f):
    with f.open('xb') as b,tarfile.open(fileobj=b,mode='w',format=tarfile.PAX_FORMAT,dereference=True) as tar:
        for k in keys:
            p=m.regular(root,k);need(p is not None,'SOURCE_PATH')
            with p.open('rb') as fd:
                v=tarfile.TarInfo(k);v.size=manifest[k][1];v.mode=0o600
                need(os.fstat(fd.fileno()).st_size==v.size,'SOURCE_CHANGED')
                tar.addfile(v,fd)
    readpart(root,keys,manifest,f,False)
def parents(root,k):
    p=root
    for d in Path(k).parts[:-1]:
        p=p/d
        if not p.exists():p.mkdir(mode=0o700)
        need(p.resolve()==p and p.is_dir(),'UNSAFE_PARENT')
def readpart(root,keys,manifest,f,install):
    seen=[]
    with tarfile.open(f,'r:') as tar:
        for x in tar:
            k=m.safe(x.name)
            need(len(seen)<len(keys) and k==keys[len(seen)] and x.isreg() and not x.issparse() and x.size==manifest[k][1],'UNEXPECTED_TAR_MEMBER')
            with tar.extractfile(x) as stream:
                dest=root/k
                if not install or dest.exists() or dest.is_symlink():
                    need(hashlib.file_digest(stream,'sha256').hexdigest()==manifest[k][0],'TAR_HASH')
                    if install:need(m.regular(root,k) and sha(dest)==manifest[k][0],'DEST_CONFLICT')
                else:
                    parents(root,k)
                    with tempfile.NamedTemporaryFile(dir=dest.parent) as tmp:
                        shutil.copyfileobj(stream,tmp,1024**2);tmp.flush();os.fsync(tmp.fileno())
                        need(sha(Path(tmp.name))==manifest[k][0],'RESTORE_HASH')
                        os.link(tmp.name,dest)
            seen.append(k)
    need(seen==keys,'TAR_MISSING')
def schema(root,archives):
    tracked=m.tree(root)
    pins,extra,images,raw,live=m.catalog(lambda k:git(root,'show',MAIN+':'+m.safe(k)),tracked,archives)
    allowed={k:h for k,h in (extra|pins).items() if k not in tracked and k not in raw}
    need(len(allowed)==12274 and MEGA not in allowed and HELD in allowed and {k for k,v in allowed.items() if v is None}==set(live),'ALLOWLIST')
    return allowed,live
def validate(manifest,allowed,live):
    if ROLE in manifest:allowed=dict(allowed,**{ROLE:ROLE_HASH})
    need(set(manifest)==set(allowed),'MANIFEST_SCOPE')
    for k,(h,n) in manifest.items():
        m.safe(k)
        need(re.fullmatch('[a-f0-9]{64}',h) and (h==allowed[k] or k in live) and type(n) is int and n>=0,'UNPINNED')
def push(root,work,extras):
    source=work/'source';s=mread(source/'summary.json')
    need(s['mode']=='source' and s['map_match'] and not s['bad'] and s['r3']==m.RET,'INCOMPLETE_SOURCE')
    f=source/'manifest.private.json';need(sha(f)==s['manifest_sha256'],'MANIFEST_DRIFT')
    mf=mread(f);allowed,live=schema(root,work);validate(mf,allowed,live)
    chunks=list(batches(mf));need(len(chunks)<1000,'TOO_MANY_PARTS')
    need(shutil.disk_usage(work).free>2*max(sum(mf[k][1]+4096 for k in ks) for ks in chunks)+2**30,'FREE_SPACE')
    need(shutil.disk_usage(work).free>sum(n for _,n in mf.values())+max(sum(mf[k][1]+4096 for k in ks) for ks in chunks)+2**30,'REHEARSAL_SPACE')
    if (work/'draft.json').exists():
        old=mread(work/'draft.json');rid=int(old['id']);need(get(rid)['tag_name']==old['tag'],'RESUME')
    else:rid=create(work)
    present=assets(rid);parts={}
    for j,ks in enumerate(chunks):
        name='M1_%04d.tar'%j
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            f=Path(tmp)/name;writepart(root,ks,mf,f)
            h=sha(f);n=f.stat().st_size
            a=present[name] if name in present else upload(rid,f)
            verify_asset(a,h,n,tmp);parts[name]=[h,n]
            print('M1_PART',j+1,len(chunks),n,flush=True)
    index=dict(schema=2,quarantine=extras,main=MAIN,release=rid,manifest=mf,parts=parts,manifest_sha=s['manifest_sha256'])
    liveassets=assets(rid)
    need(set(liveassets)-{INDEX}==set(parts),'DRAFT_CONTENT')
    for name,(h,n) in parts.items():verify_asset(liveassets[name],h,n,work)
    with tempfile.TemporaryDirectory(dir=work) as d:
        f=Path(d)/INDEX;m.write(Path(d),INDEX,index);h=sha(f)
        if INDEX not in liveassets:upload(rid,f)
        final=assets(rid)
        need(set(final)==set(parts)|{INDEX} and download(final[INDEX],Path(d)/'readback')==h,'INDEX_CHECK')
    # Full clean-room, from remote bytes, never skip an existing source file.
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        proof=Path(tmp)
        need(pull(proof,work,rid,h,reference=root,expected_extra=extras)==s['manifest_sha256'],'REMOTE_REHEARSAL')
        sizes,bad=m.test_files(proof,{k:v[0] for k,v in mf.items()})
        need(not bad and sizes=={k:v[1] for k,v in mf.items()},'REMOTE_RESTORE')
        if len(mf)>100:
            pins,extra,images,raw,versions=m.catalog(lambda k:git(root,'show',MAIN+':'+m.safe(k)),m.tree(root),work)
            m.fill(proof,pins,images,versions)
            need(not set(sizes)&raw,'RAW_DATA')
    need(local.collect(root)[0]==extras,'WORKTREE_CHANGED')
    receipt=dict(release=rid,ready_sha256=h,parts=len(parts),files=len(mf),bytes=sum(n for _,n in parts.values()),main=MAIN,manifest=s['manifest_sha256'])
    if not (work/'verified.json').exists():m.write(work,'verified.json',receipt)
    need(mread(work/'verified.json')==receipt,'RECEIPT_CHANGED')
    print('M1_UPLOAD_VERIFIED' ,rid,h,len(parts),len(mf),sum(n for _,n in parts.values()),flush=True)
def mread(f):return json.loads(f.read_bytes())
def pull(root,work,rid,checksum,reference=None,expected_extra=None):
    allowed,live=schema(reference or root,work);present=assets(rid)
    need(re.fullmatch('[a-f0-9]{64}',checksum) and INDEX in present,'NEED_READY_SHA')
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        f=Path(tmp)/INDEX;need(download(present[INDEX],f)==checksum,'INDEX_SHA')
        index=mread(f)
    need(index['schema']==2 and index['main']==MAIN and index['release']==rid,'INDEX_ID')
    q=index['quarantine'];qh=m.digest(local.encode(q))
    if reference:
        with tempfile.TemporaryDirectory(dir=work) as v:
            need(local.quarantine(q,Path(v))==m.digest(local.encode(expected_extra)),'REHEARSAL_EXTRA')
    else:
        need(local.quarantine(q,work)==qh,'EXTRA_VERIFY')
        print('M1_QUARANTINE_RESTORED',qh,flush=True)
    mf=index['manifest'];validate(mf,allowed,live)
    groups=list(batches(mf));parts=index['parts']
    need(set(present)==set(parts)|{INDEX} and len(parts)==len(groups),'DRAFT_LAYOUT')
    required=0
    for k,(h,n) in mf.items():
        if (root/k).exists() or (root/k).is_symlink():need(m.regular(root,k) and sha(root/k)==h,'DEST_CONFLICT '+k)
        else:required+=n
    need(shutil.disk_usage(root).free>required+max(v[1] for v in parts.values())+2**30,'DEST_SPACE')
    for j,ks in enumerate(groups):
        name='M1_%04d.tar'%j;h,n=parts[name]
        if all(m.regular(root,k) and sha(root/k)==mf[k][0] for k in ks):continue
        get(rid)
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            f=Path(tmp)/name
            need(n==present[name]['size'] and download(present[name],f)==h,'PART_HASH')
            readpart(root,ks,mf,f,True)
        print('M1_RESTORED_PART',j+1,len(groups),flush=True)
    need(all(m.regular(root,k) and sha(root/k)==h for k,(h,n) in mf.items()),'DEST_HASH')
    print('M1_REMOTE_RESTORED' if reference else 'M1_DERIVED_RESTORED',len(mf),index['manifest_sha'],flush=True)
    return index['manifest_sha']
def audit(mode,work):
    import time
    name='source' if mode=='source' else 'target_'+str(time.time_ns())
    r=subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('migrate.py')),mode,str(work),str(work/name)])
    need(r.returncode in (0,2),'INVENTORY_FAILURE')
    return mread(work/name/'summary.json')
def main():
    os.umask(0o077);os.environ.pop('GH_DEBUG',None)
    work=Path.cwd().resolve();need(not work.is_relative_to(HOME),'OUTSIDE_MAIN')
    if sys.argv[1:]==['inspect']:
        import time
        source=work/'source'
        if source.exists():
            need(source.is_dir() and not source.is_symlink(),'SOURCE_DIR')
            source.rename(work/('prior_source_'+str(time.time_ns())))
        s=audit('source',work)
        extras,h=local.snapshot(HOME,work)
        need(s['map_match'] and not s['bad'] and s['r3']==m.RET,'INCOMPLETE_SOURCE')
        mf=mread(source/'manifest.private.json')
        allowed,live=schema(HOME,work);validate(mf,allowed,live)
        chunks=list(batches(mf))
        print('M1_INVENTORY_VERIFIED',len(mf),sum(n for _,n in mf.values()),len(chunks),s['extra_count'],h,flush=True)
    elif sys.argv[1:]==['push']:
        extras,h=local.snapshot(HOME,work,review=True)
        push(HOME,work,extras)
    elif len(sys.argv)==4 and sys.argv[1]=='pull':
        local.official(HOME,installed=True)
        h=pull(HOME,work,int(sys.argv[2]),sys.argv[3])
        info=audit('target',work)
        need(info['manifest_sha256']==h and info['status']=='M1_TARGET_CHECKED','TARGET_REVIEW_REQUIRED')
        print('M1_TARGET_VERIFIED',h)
    else:raise SystemExit('inspect | push | pull RELEASE_ID READY_SHA256')
if __name__=='__main__':main()
