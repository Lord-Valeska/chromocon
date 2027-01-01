"""Pinned checkout checks. Only the four official Git symlinks are allowed."""
import base64,hashlib,json,os,re,stat,tempfile
from pathlib import Path
import migrate as m
from migrate import need,git,sha
SO='model/ccmp/production/steric.so'
RULE='.cursor/rules/handoff.mdc'
EXPECTED='1f5eb2f63f57ea83c281e6f1e3d746835f0689d9d9134b7e83063ce4b5284eb7'
RULE_SHA='238e66751509bcc1777309c95a33f42c0ec47610fa7412dd78c8af8da430d07e'
DIFF='reports/round6/r6f_c_nuclear_lexicographic_contract/evidence/dataset_contract_amendment.diff'
ABS='evidence/dataset_contract_amendment.diff'
LINKS={'docs/Chromocon_Official_'+q+'_Contract_v1.0.md':'contracts/Chromocon_Official_'+q+'_Contract_v1.0.md'
       for q in ('Evaluation','Initialization','PreEM')}
LINKS[ABS]='/data/projects/VirtualGenome/chromocon/'+DIFF
STASH='stash0.git.patch'
HISTORICAL_STASH='7ef7eb3f1018e025799d66ea7713ee616711ad12'
NOTES=('states/step0/README.md','states/step0/batch1_verification.json')
ALLOWED={RULE:'handoff.mdc.txt',DIFF:'dataset_contract_amendment.diff',STASH:STASH,
         NOTES[0]:'step0_README.md',NOTES[1]:'step0_batch1_verification.json'}
def official(root,installed=True):
    tool=json.loads(git(root,'show',m.MAIN+':configs/ccmp_toolchain_lock.json'))
    need(tool['steric_so']==m.digest(git(root,'show',m.MAIN+':'+SO))==EXPECTED,'OFFICIAL_BINARY')
    if installed:need(m.regular(root,SO) and sha(root/SO)==EXPECTED,'TARGET_BINARY')
def validate(k,data):
    need(k in ALLOWED and 0<len(data)<4*1024**2,'LOCAL_SIZE')
    if k==RULE:need(len(data)==82931 and m.digest(data)==RULE_SHA,'HANDOFF_CHANGED')
    text=data.decode('utf8')
    need('\x00' not in text and not re.search(r'(?i)BEGIN [^\n]*PRIVATE KEY|gh[pousr]_[a-z0-9]{20,}|github_pat_|(?:token|password|api[_-]?key)\s*[:=]\s*\S{8,}',text),'PRIVATE_REVIEW')
def read_entry(root,k):
    m.safe(k);p=root
    for name in Path(k).parts[:-1]:
        p=p/name
        try:mode=p.lstat().st_mode
        except FileNotFoundError:return None
        need(stat.S_ISDIR(mode),'UNSAFE_PARENT '+k)
    f=root/k
    try:mode=f.lstat().st_mode
    except FileNotFoundError:return None
    need(stat.S_ISREG(mode),'NOT_REGULAR '+k)
    return f
def layout(root):
    tracked=m.tree(root)
    rows={}
    for entry in git(root,'ls-tree','-r','-z',m.MAIN).rstrip(b'\0').split(b'\0'):
        head,path=entry.split(b'\t',1);mode,kind,oid=head.split();k=m.safe(path.decode())
        need(kind==b'blob' and mode in (b'100644',b'100755',b'120000'),'TRACKED_LAYOUT '+k)
        rows[k]=(mode,oid)
    need(set(rows)==tracked and {k for k,(mode,_) in rows.items() if mode==b'120000'}==set(LINKS),'OFFICIAL_LINK_SET')
    ix={}
    for row in git(root,'ls-files','--stage','-z').rstrip(b'\0').split(b'\0'):
        head,path=row.split(b'\t',1);mode,oid,stage=head.split()
        need(stage==b'0','UNMERGED_INDEX')
        ix[path.decode()]=(mode,oid)
    need(set(ix)==tracked,'INDEX_PATHS')
    for k,target in LINKS.items():
        # Check link text, not the file it might resolve to. Never traverse the absolute link.
        f=root/k
        need(stat.S_ISDIR(f.parent.lstat().st_mode) and stat.S_ISLNK(f.lstat().st_mode),'LINK_TYPE '+k)
        need(ix[k]==rows[k] and git(root,'cat-file','blob',rows[k][1].decode())==target.encode()==os.readlink(os.fsencode(f)),'LINK_DRIFT '+k)
        if k!=ABS:
            dest='docs/'+target
            need(dest in rows and read_entry(root,dest) is not None,'CONTRACT_TARGET')
    return rows,ix
def historical_patch(root,tag,parents):
    """Read the four trees by object ID. Do not consult today's ignore rules or index."""
    need(tag==HISTORICAL_STASH,'STASH_ID')
    base,index,untracked=parents
    def only(ref,name):
        entries=git(root,'--no-replace-objects','ls-tree','-z',ref).split(b'\0')
        need(len(entries)==2 and not entries[-1],'STASH_SCOPE')
        header,path=entries[0].split(b'\t',1)
        mode,kind,oid=header.split()
        need(path==name and kind==b'blob' and mode in (b'100644',b'100755'),'STASH_ENTRY')
        return mode,oid
    old,original=only(base,b'README.md')
    _,staged=only(index,b'README.md')
    new,current=only(tag,b'README.md')
    need(original==staged==current and old==b'100644' and new==b'100755','STASH_README')
    mode,oid=only(untracked,b'.gitignore')
    data=git(root,'--no-replace-objects','cat-file','blob',oid.decode())
    need(data==b'data/\n','STASH_IGNORE')
    # Deterministic two-entry patch relative to the first commit. No commit metadata.
    return (b'diff --git a/.gitignore b/.gitignore\nnew file mode '+mode+
            b'\nindex '+b'0'*len(oid)+b'..'+oid+b'\n--- /dev/null\n+++ b/.gitignore\n@@ -0,0 +1 @@\n+'+data+
            b'diff --git a/README.md b/README.md\nold mode '+old+b'\nnew mode '+new+b'\n')

def stash_patch(root):
    ids=git(root,'stash','list','--format=%H').splitlines()
    if not ids:return None
    need(len(ids)==1,'STASH_COUNT')
    tag=ids[0].decode()
    headers=git(root,'--no-replace-objects','cat-file','commit',tag).split(b'\n\n',1)[0]
    parents=[line[7:].decode() for line in headers.splitlines() if line.startswith(b'parent ')]
    need(len(parents) in (2,3),'STASH_PARENT')
    if len(parents)==3:return historical_patch(root,tag,parents)
    base,index=parents[:2]
    # Only the reviewed two-file stash. No metadata, other files, ignored contents or commit message.
    opts=['diff','--no-ext-diff','--no-textconv','--no-renames']
    paths=set(git(root,*opts,'--name-only',base,tag).decode().splitlines())
    need(paths=={'.gitignore','README.md'},'STASH_SCOPE')
    for k in paths:
        def obj(ref):return git(root,'show',ref+':'+k)
        need(obj(index) in (obj(base),obj(tag)),'STASH_INDEX_CHANGE')
    need(git(root,*opts,'--numstat',base,tag,'--','.gitignore').split()[:2]==[b'1',b'0'] and
         git(root,'show',base+':README.md')==git(root,'show',tag+':README.md'),'STASH_REVIEW')
    return git(root,*opts,'--no-color','--full-index',base,tag,'--','.gitignore','README.md')
def collect(root):
    rows,ix=layout(root);official(root)
    need(not git(root,'ls-files','--others','--exclude-standard','-z'),'UNTRACKED_REVIEW')
    files={};modes={};summary={}
    def record(k,data):
        validate(k,data)
        files[k]=dict(bytes=len(data),sha256=m.digest(data),b64=base64.b64encode(data).decode())
        summary[ALLOWED[k]]=[len(data),m.digest(data)]
    for k,(mode,oid) in rows.items():
        if k in LINKS:continue
        f=read_entry(root,k);need(f is not None,'MISSING_TRACKED '+k)
        actual=b'100755' if f.stat().st_mode & 0o100 else b'100644'
        staged,blob=ix[k];need(staged in (mode,actual),'INDEX_MODE '+k)
        if actual!=mode:modes[k]=actual.decode()
        content=f.read_bytes()
        working=hashlib.sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest().encode()
        need(blob in (oid,working),'UNSAVED_INDEX_VERSION '+k)
        if working==oid:continue
        need(k==RULE,'UNEXPECTED_TRACKED_CONTENT '+k)
        record(k,content)
    changed={k for k in files}
    summary['tracked']=dict(regular=len(rows)-len(LINKS),links=len(LINKS),mode_only=len(set(modes)-changed),
                            content=len(changed),total=len(set(modes)|changed),steric_matches=True)
    for k in (DIFF,*NOTES):
        f=read_entry(root,k)
        if f is not None:
            need(f.stat().st_size<4*1024**2,'SUPPLEMENT_SIZE')
            record(k,f.read_bytes())
    patch=stash_patch(root)
    if patch is not None:record(STASH,patch)
    summary['absolute_target']='INCLUDED' if DIFF in files else 'MISSING_ON_SOURCE'
    summary['stash']='ISOLATED' if STASH in files else 'NONE'
    return dict(files=files,modes=modes),summary
def save_check(directory,name,data):
    p=directory/name
    if not p.exists():
        with p.open('xb') as f:f.write(data)
    need(p.resolve()==p and p.is_file() and p.read_bytes()==data,'LOCAL_CONFLICT')
    p.chmod(0o600)
def encode(x):
    return (json.dumps(x,sort_keys=True,allow_nan=False)+'\n').encode()
def decode(k,v):
    data=base64.b64decode(v['b64'],validate=True);validate(k,data)
    need(len(data)==v['bytes'] and m.digest(data)==v['sha256'],'LOCAL_HASH')
    return data
def quarantine(x,parent):
    need(set(x)=={'files','modes'} and set(x['files'])<=set(ALLOWED),'QUARANTINE_SCOPE')
    dest=parent/'quarantine';dest.mkdir(mode=0o700,exist_ok=True)
    need(dest.is_dir() and dest.resolve()==dest,'QUARANTINE_PATH')
    for k,v in x['files'].items():save_check(dest,ALLOWED[k],decode(k,v))
    need(all(m.safe(k) and k not in LINKS and v in ('100644','100755') for k,v in x['modes'].items()),'MODE')
    save_check(dest,'modes.json',encode(x['modes']))
    return m.digest(encode(x))
def restore_diff(extra,dest):
    # Write only the exact allowlisted relative path. Never open, read or write through a symlink.
    if DIFF not in extra['files']:return 'MISSING_ON_SOURCE'
    data=decode(DIFF,extra['files'][DIFF]);f=read_entry(dest,DIFF)
    if f is None:
        import transfer
        transfer.parents(dest,DIFF)
        with tempfile.NamedTemporaryFile(dir=(dest/DIFF).parent) as tmp:
            tmp.write(data);tmp.flush();os.fsync(tmp.fileno());os.link(tmp.name,dest/DIFF)
        f=read_entry(dest,DIFF)
    need(f and sha(f)==extra['files'][DIFF]['sha256'],'EVIDENCE_CONFLICT')
    return 'VERIFIED'
def snapshot(root,work,review=False):
    obj,stats=collect(root)
    h=quarantine(obj,work)
    print('M1_WORKTREE_REVIEW',h,json.dumps(stats,sort_keys=True),flush=True)
    if review:need(os.getenv('M1_REVIEWED_SHA256')==h,'CHECK_QUARANTINE_BEFORE_PUSH')
    return obj,h
