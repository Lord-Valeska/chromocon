"""Git SSH handoff, branch only. This repository and every volume are PUBLIC."""
from pathlib import Path
import tempfile,os,sys,json,shutil,re,subprocess
import volumes as v,transfer as t,local_state as local,migrate as m
from migrate import need,sha,digest
SSH='git@github.com:Lord-Valeska/chromocon.git'
BR='migration/brev-m1'
REF='refs/heads/'+BR
DIR='transfer/M1/payload'
READY='transfer/M1/READY.json'
BATCH=12
HERE=Path(__file__).resolve().parent
def git(repo,*args):
    return subprocess.check_output(['git','-c','core.hooksPath=/dev/null','-c','core.autocrlf=false','-c','push.followTags=false','-c','pack.threads=2','-c','pack.window=0','-c','pack.compression=1','-C',str(repo),*args])
def head(repo):return git(repo,'rev-parse','HEAD').decode().strip()
def remote(repo):
    row=git(repo,'ls-remote','--exit-code',SSH,REF).decode().split()
    need(len(row)==2 and row[1]==REF and re.fullmatch('[a-f0-9]{40}',row[0]),'REMOTE_REF')
    return row[0]
def clone(parent,name):
    repo=parent/name
    git(parent,'clone','--no-local','--quiet','--no-tags','--single-branch','--branch',BR,SSH,name)
    need(git(repo,'remote','get-url','--push','origin').decode().strip()==SSH and head(repo)==remote(repo),'TRANSPORT_REF')
    return repo
def push_files(repo,bundle,paths,msg):
    need(remote(repo)==head(repo) and not git(repo,'status','--porcelain'),'BRANCH_MOVED')
    for path in paths:
        need(path==READY or re.fullmatch(DIR+r'/M1_(?:[0-9]{6}\.z|READY\.json)',path),'PUSH_SCOPE')
        t.parents(repo,path)
        src=bundle/Path(path).name
        with src.open('rb') as f,(repo/path).open('xb') as d:shutil.copyfileobj(f,d,1024*1024)
    git(repo,'add','-f','--',*paths)
    need(set(git(repo,'diff','--cached','--name-only','-z').decode().strip('\0').split('\0'))==set(paths),'STAGED')
    for path in paths:
        need(git(repo,'rev-parse',':'+path)==git(repo,'hash-object','--no-filters',str(bundle/Path(path).name)),'FILTERED')
    git(repo,'-c','gc.auto=0','commit','-q','-m',msg)
    git(repo,'push','--no-follow-tags','--no-recurse-submodules',SSH,'HEAD:'+REF)
    need(head(repo)==remote(repo),'PUSH_READBACK')
def allowed_delta(repo,base,parts):
    git(repo,'merge-base','--is-ancestor',base,'HEAD')
    payload=repo/DIR
    if payload.exists():need(payload.is_dir() and payload.resolve()==payload,'PAYLOAD_PATH')
    existing={p.name for p in payload.iterdir()} if payload.exists() else set()
    need(existing<=set(parts),'UNKNOWN_VOLUME')
    delta={DIR+'/'+k for k in existing}
    if (repo/READY).exists():delta.add(READY)
    changes=set(git(repo,'diff','--no-renames','--name-only','-z',base,'HEAD').decode().rstrip('\0').split('\0'))-{''}
    need(changes==delta,'UNEXPECTED_BRANCH_CHANGE')
    return existing
def publish(root,work,base,bundle,checksum,extra):
    index=t.mread(bundle/v.INDEX)
    parts=sorted(index['parts'])+[v.INDEX]
    with tempfile.TemporaryDirectory(dir=work) as d:
        parent=Path(d);repo=clone(parent,'writer')
        exists=allowed_delta(repo,base,parts)
        need(exists==set(parts[:len(exists)]),'REMOTE_ORDER')
        for k in exists:need(m.regular(repo/DIR,k) and sha(repo/DIR/k)==sha(bundle/k),'REMOTE_CONFLICT')
        need(not (repo/READY).exists() or len(exists)==len(parts),'EARLY_READY')
        for i in range(len(exists),len(parts),BATCH):
            ks=parts[i:i+BATCH]
            push_files(repo,bundle,[DIR+'/'+k for k in ks],'M1 temporary migration volumes, batch '+str(1+i//BATCH))
            print('M1_SSH_PUSH',i+len(ks),len(parts),flush=True)
        tip=head(repo)
    # Independent SSH clone, with no local hardlinks, local package cache or skip-on-exists.
    with tempfile.TemporaryDirectory(dir=work) as d:
        parent=Path(d);repo=clone(parent,'readback')
        need(head(repo)==tip and allowed_delta(repo,base,parts)==set(parts),'REMOTE_LAYOUT')
        proof=parent/'restore';proof.mkdir()
        counts=v.restore(repo/DIR,checksum,root,work,proof,parent,extra)
        need(local.collect(root)[0]==extra,'SOURCE_CHANGED')
        print('M1_UPLOAD_VERIFIED',tip,checksum,*counts,flush=True)
        already=(repo/READY).exists()
        receipt=dict(version='M1-SSH-1',base=base,assets=git(repo,'rev-parse','HEAD^').decode().strip() if already else tip,
            index_sha256=checksum,volumes=counts[0],files=counts[1],bytes=counts[2],main=m.MAIN,r3=m.RET,
            quarantine_sha256=digest(local.encode(extra)),mode_changes=len(extra['modes']),isolated_files=len(extra['files']))
        data=local.encode(receipt)
        if not already:
            v.write_once(parent,'READY.json',data)
            push_files(repo,parent,[READY],'Record M1 SSH clean restore verification')
        git(repo,'fetch','--quiet','--no-tags',SSH,REF)
        need(head(repo)==remote(repo)==git(repo,'rev-parse','FETCH_HEAD').decode().strip()
             and git(repo,'show','FETCH_HEAD:'+READY)==data and git(repo,'diff','--name-only','HEAD^','HEAD').decode().strip()==READY,'READY_READBACK')
        v.write_once(work,'ssh_verified.json',data)
        print('M1_REMOTE_VERIFIED',head(repo),digest(data),checksum,*counts,flush=True)
def start(root,work,top):
    need(not (work/'draft.json').exists() and not (top/READY).exists() and not (top/DIR).exists(),'EXISTING_HANDOFF')
    extra,review=local.snapshot(root,work,review=True)
    need(os.environ.get('M1_REVIEWED_SHA256')==review,'REVIEW_REQUIRED')
    source=work/'source';s=t.mread(source/'summary.json');f=source/'manifest.private.json'
    need(s['mode']=='source' and s['map_match'] and not s['bad'] and s['r3']==m.RET and sha(f)==s['manifest_sha256'],'SOURCE')
    mf=t.mread(f);t.validate(mf,*t.schema(root,work))
    total=sum(n for _,n in mf.values())
    print('M1_SSH_BYTES',total,flush=True)
    bundle=work/'ssh-volumes'
    need(shutil.disk_usage(work).free>total+2**30,'PACK_SPACE')
    checksum=v.pack(root,bundle,mf,extra)
    size=sum(f.stat().st_size for f in bundle.iterdir())
    print("M1_PACKED_BYTES",size,flush=True)
    need(shutil.disk_usage(work).free>total+size*2+2**30,'REHEARSAL_SPACE')
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        dest=Path(tmp)/'unpacked';dest.mkdir()
        counts=v.restore(bundle,checksum,root,work,dest,Path(tmp),extra)
        print('M1_LOCAL_VERIFIED',checksum,*counts,flush=True)
    need(local.collect(root)[0]==extra,'SOURCE_CHANGED')
    base=head(top)
    marker=work/'ssh_plan.json'
    if not marker.exists():need(base==remote(top),'REMOTE_OCCUPIED')
    v.write_once(work,marker.name,local.encode(dict(base=base,index=checksum)))
    publish(root,work,base,bundle,checksum,extra)
def pull(root,work,top):
    expected=sys.argv[2:];need(len(expected)==2 and head(top)==expected[0] and sha(top/READY)==expected[1],'HANDOFF_MISMATCH')
    r=t.mread(top/READY)
    need(r['version']=='M1-SSH-1' and r['main']==m.MAIN and r['r3']==m.RET and
         git(top,'rev-parse','HEAD^').decode().strip()==r['assets'],'BAD_RECEIPT')
    f=top/DIR/v.INDEX
    need(sha(f)==r['index_sha256'],'BAD_INDEX')
    extra=t.mread(f)['quarantine']
    need(digest(local.encode(extra))==r['quarantine_sha256'],'SIDECAR')
    local.layout(root)
    local.official(root,installed=True)
    counts=v.restore(top/DIR,r['index_sha256'],root,work,root,work,extra)
    need(counts==(r['volumes'],r['files'],r['bytes']),'COUNT')
    print('M1_DERIVED_RESTORED',*counts,flush=True)
    state=t.audit('target',work)
    need(state['status']=='M1_TARGET_CHECKED','TARGET_REVIEW_REQUIRED')
    print('M1_TARGET_VERIFIED',head(top),r['index_sha256'],flush=True)
if __name__=='__main__':
    os.umask(0o077)
    root=m.HOME;top=HERE.parent.parent;work=Path.cwd().resolve()
    need(work==Path(str(top)+'.m1-work') and not work.is_relative_to(root),'WORK')
    if sys.argv[1:]==['push']:start(root,work,top)
    elif len(sys.argv)==4 and sys.argv[1]=='pull':pull(root,work,top)
    else:raise SystemExit('use run.sh')
