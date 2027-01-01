"""Reviewable quarantine for exactly two known worktree differences. Never installed."""
import base64,hashlib,json,os,re
from pathlib import Path
import migrate as m
from migrate import need,git,sha
SO='model/ccmp/production/steric.so'
RULE='.cursor/rules/handoff.mdc'
EXPECTED='1f5eb2f63f57ea83c281e6f1e3d746835f0689d9d9134b7e83063ce4b5284eb7'
ALLOWED={SO:'steric.so.inactive',RULE:'handoff.mdc.txt'}
def official(root,installed=False):
    tool=json.loads(git(root,'show',m.MAIN+':configs/ccmp_toolchain_lock.json'))
    need(tool['steric_so']==m.digest(git(root,'show',m.MAIN+':'+SO))==EXPECTED,'OFFICIAL_BINARY')
    if installed:need(m.regular(root,SO) and sha(root/SO)==EXPECTED,'TARGET_BINARY')
def validate(k,data):
    need(k in ALLOWED and 0<len(data)<4*1024**2,'LOCAL_SIZE')
    if k==SO:need(data.startswith(b'\x7fELF\x02\x01') and data[16:20]==b'\x03\x00\x3e\x00','LOCAL_ELF')
    else:
        text=data.decode('utf8')
        need('\x00' not in text and not re.search(r'(?i)BEGIN [^\n]*PRIVATE KEY|gh[pousr]_[a-z0-9]{20,}|github_pat_|(?:token|password|api[_-]?key)\s*[:=]\s*\S{8,}',text),'PRIVATE_REVIEW')
def collect(root):
    tracked=m.tree(root);official(root)
    need(not git(root,'ls-files','--others','--exclude-standard','-z'),'UNTRACKED_REVIEW')
    files={};modes={};summary={}
    entries=git(root,'ls-tree','-r','-z',m.MAIN).rstrip(b'\0').split(b'\0')
    ix={}
    for row in git(root,'ls-files','--stage','-z').rstrip(b'\0').split(b'\0'):
        head,path=row.split(b'\t',1);mode,oid,stage=head.split()
        need(stage==b'0','UNMERGED_INDEX')
        ix[path.decode()]=(mode,oid)
    need(set(ix)==tracked,'INDEX_PATHS')
    for entry in entries:
        head,path=entry.split(b'\t',1);mode,kind,oid=head.split();k=path.decode()
        f=m.regular(root,k);need(f and kind==b'blob' and mode in (b'100644',b'100755'),'TRACKED_LAYOUT')
        actual=b'100755' if f.stat().st_mode & 0o100 else b'100644'
        staged,blob=ix[k];need(staged in (mode,actual),'INDEX_MODE')
        if actual!=mode:modes[k]=actual.decode()
        # Compare Git blob IDs on raw bytes, independent of core.filemode, filters and cached stat data.
        content=f.read_bytes()
        working=hashlib.sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest().encode()
        need(blob in (oid,working),'UNSAVED_INDEX_VERSION')
        if working==oid:continue
        need(k in ALLOWED,'UNEXPECTED_TRACKED_CONTENT')
        validate(k,content)
        files[k]=dict(bytes=len(content),sha256=m.digest(content),b64=base64.b64encode(content).decode())
        summary[ALLOWED[k]]=[len(content),m.digest(content)]
    return dict(files=files,modes=modes),summary
def save_check(directory,name,data):
    p=directory/name
    if not p.exists():
        with p.open('xb') as f:f.write(data)
    need(p.resolve()==p and p.is_file() and p.read_bytes()==data,'LOCAL_CONFLICT')
    p.chmod(0o600)
def encode(x):
    return (json.dumps(x,sort_keys=True,allow_nan=False)+'\n').encode()
def quarantine(x,parent):
    need(set(x)=={'files','modes'} and set(x['files'])<=set(ALLOWED),'QUARANTINE_SCOPE')
    dest=parent/'quarantine';dest.mkdir(mode=0o700,exist_ok=True)
    need(dest.is_dir() and dest.resolve()==dest,'QUARANTINE_PATH')
    for k,v in x['files'].items():
        data=base64.b64decode(v['b64'],validate=True);validate(k,data)
        need(len(data)==v['bytes'] and m.digest(data)==v['sha256'],'LOCAL_HASH')
        save_check(dest,ALLOWED[k],data)
    need(all(m.safe(k) and v in ('100644','100755') for k,v in x['modes'].items()),'MODE')
    save_check(dest,'modes.json',encode(x['modes']))
    return m.digest(encode(x))
def snapshot(root,work,review=False):
    obj,stats=collect(root)
    h=quarantine(obj,work)
    print('M1_WORKTREE_REVIEW',h,'modes',len(obj['modes']),'content',json.dumps(stats,sort_keys=True),flush=True)
    if review and obj['files']:
        need(os.getenv('M1_REVIEWED_SHA256')==h,'CHECK_QUARANTINE_BEFORE_PUSH')
    return obj,h
