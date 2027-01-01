"""Optional, self-contained synthetic regression. Run with python3 -B test_layout.py."""
import os,sys,tempfile,json,subprocess,hashlib
from pathlib import Path
import local_state as L,migrate as M
def rejected(fn):
    try:fn()
    except (RuntimeError,OSError):return
    raise AssertionError('Expected rejection')
def test(tmp):
    root=tmp/'checkout';root.mkdir()
    work=tmp/'work';work.mkdir()
    def g(*a):return subprocess.check_output(['git','-C',root,'-c','core.hooksPath=/dev/null','-c','core.fileMode=true',*a])
    g('init','-q','-b','main')
    def put(k,b):
        f=root/k;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(b)
    put('README.md',b'unchanged\n')
    (root/'README.md').chmod(0o644)
    g('add','README.md');g('commit','-qm','first')
    (root/'README.md').chmod(0o755)
    put('.gitignore',b'data/\n')
    g('stash','push','-u','-qm','fixture')
    tag=g('rev-parse','stash').decode().strip()
    parents=g('rev-list','--parents','-n','1',tag).decode().split()[1:]
    assert len(parents)==3 and g('diff','--name-only',parents[0],tag)==b'README.md\n'
    assert g('show',parents[2]+':.gitignore')==b'data/\n'
    rejected(lambda:L.stash_patch(root))  # fixture is not the pinned production ID
    L.HISTORICAL_STASH=tag
    def wrong_tree(files):
        rows=[]
        for name,mode,data in files:
            oid=subprocess.check_output(['git','-C',root,'hash-object','-w','--stdin'],input=data).strip()
            rows.append(mode+b' blob '+oid+b'\t'+name+b'\n')
        return subprocess.check_output(['git','-C',root,'mktree'],input=b''.join(rows)).decode().strip()
    item=(b'.gitignore',b'100644',b'data/\n')
    for entries in [[item,(b'extra',b'100644',b'other')],[(b'.gitignore',b'100644',b'wrong\n')],
                    [(b'.gitignore',b'120000',b'data/\n')]]:
        wrong=wrong_tree(entries)
        rejected(lambda:L.historical_patch(root,tag,parents[:2]+[wrong]))
    wrong=wrong_tree([(b'README.md',b'100644',b'other')])
    rejected(lambda:L.historical_patch(root,tag,[parents[0],wrong,parents[2]]))
    L.EXPECTED=M.digest(b'synthetic so')
    put(L.SO,b'synthetic so')
    put('configs/ccmp_toolchain_lock.json',json.dumps(dict(steric_so=L.EXPECTED)).encode())
    official=b'/reports/\n/states/\n#'.ljust(1309,b'x')+b'\n'
    put(L.RULE,b'baseline');put('.gitignore',official)
    for k,target in L.LINKS.items():
        f=root/k;f.parent.mkdir(parents=True,exist_ok=True);f.symlink_to(target)
        if k!=L.ABS:put('docs/'+target,b'contract')
    for i in range(501):put('f'+str(i),b'unchanged')
    g('add','-f','.');g('commit','-qm','base')
    M.MAIN=g('rev-parse','HEAD').decode().strip()
    assert len(M.tree(root))==513
    assert L.collect(root)[1]['absolute_target']=='MISSING_ON_SOURCE'
    put(L.DIFF,b'diff --git a/file b/file\n')
    for k in L.NOTES:put(k,b'safe note\n')
    for k in [L.SO]+['f'+str(i) for i in range(226)]:(root/k).chmod(0o777)
    hand=root/L.RULE
    hand.write_bytes(b'A'*82931);hand.chmod(0o777)
    rejected(lambda:L.collect(root))
    L.RULE_SHA=M.sha(hand)
    before=g('status','--porcelain')
    assert len(before.splitlines())==228
    x,stats=L.collect(root)
    assert set(x['files'])==set(L.ALLOWED)
    assert stats['tracked']==dict(regular=509,links=4,mode_only=227,content=1,total=228,steric_matches=True)
    assert L.SO not in x['files'] and L.SO in x['modes']
    h=L.quarantine(x,work)
    target=tmp/'restore';target.mkdir()
    assert L.quarantine(x,target)==h
    assert stats['stash']=='ISOLATED' and L.collect(root)[0]==x
    patch=target/'quarantine'/L.STASH
    assert patch.read_bytes()==(work/'quarantine'/L.STASH).read_bytes()
    # Check patch semantics in a separate disposable checkout of the synthetic first commit.
    scratch=tmp/'synthetic-first'
    g('clone','--no-local','-q',str(root),str(scratch))
    def check(*a):return subprocess.check_output(['git','-C',scratch,'-c','core.fileMode=true',*a])
    check('checkout','-q','--detach',parents[0])
    check('apply','--check',str(patch));check('apply','--index',str(patch))
    assert check('diff','--cached','--name-only')==b'.gitignore\nREADME.md\n'
    for name,ref in [('.gitignore',parents[2]),('README.md',tag)]:
        mode,kind,oid=g('ls-tree',ref,name).split(b'\t',1)[0].split()
        assert kind==b'blob' and check('ls-files','-s',name).split()[:2]==[mode,oid]
    assert (scratch/'.gitignore').read_bytes()==b'data/\n'
    assert (root/'.gitignore').read_bytes()==official and g('stash','list','--format=%H').splitlines()==[tag.encode()]
    assert not (target/'.gitignore').exists()
    assert L.restore_diff(x,target)=='VERIFIED' and (target/L.DIFF).read_bytes()==(root/L.DIFF).read_bytes()
    (target/L.DIFF).write_text('conflict')
    rejected(lambda:L.restore_diff(x,target))
    (target/L.DIFF).unlink();(target/L.DIFF).symlink_to(root/L.DIFF);rejected(lambda:L.restore_diff(x,target))
    assert before==g('status','--porcelain')
    f=root/L.ABS;f.unlink();f.symlink_to('/wrong')
    rejected(lambda:L.collect(root))
    f.unlink();f.write_text(L.LINKS[L.ABS]);rejected(lambda:L.collect(root))
    f.unlink();f.symlink_to(L.LINKS[L.ABS])
    z=root/'README.md';z.unlink();z.symlink_to(root/L.DIFF);rejected(lambda:L.collect(root))
    print('M1_R4_LAYOUT_PASS 513 509 4 227 1')
    print('M1_R4_STASH_PASS 3 6 1310 ISOLATED')
if __name__=='__main__':
    if not __debug__:raise SystemExit('requires assertions')
    for k in list(os.environ):
        if k.startswith('GIT_'):del os.environ[k]
    os.environ.update(GIT_CONFIG_NOSYSTEM='1',GIT_CONFIG_GLOBAL='/dev/null')
    for key in ['AUTHOR','COMMITTER']:
        os.environ['GIT_'+key+'_NAME']='Fixture';os.environ['GIT_'+key+'_EMAIL']='test@example.invalid'
    with tempfile.TemporaryDirectory() as d:test(Path(d).resolve())
