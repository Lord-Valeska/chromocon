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
    L.EXPECTED=M.digest(b'synthetic so')
    put(L.SO,b'synthetic so')
    put('configs/ccmp_toolchain_lock.json',json.dumps(dict(steric_so=L.EXPECTED)).encode())
    put(L.RULE,b'baseline');put('.gitignore',b'/reports/\n/states/\n');put('README.md',b'unchanged\n')
    for k,target in L.LINKS.items():
        f=root/k;f.parent.mkdir(parents=True,exist_ok=True);f.symlink_to(target)
        if k!=L.ABS:put('docs/'+target,b'contract')
    for i in range(501):put('f'+str(i),b'unchanged')
    g('add','-f','.');g('commit','-qm','base')
    M.MAIN=g('rev-parse','HEAD').decode().strip()
    assert len(M.tree(root))==513
    assert L.collect(root)[1]['absolute_target']=='MISSING_ON_SOURCE'
    put('.gitignore',b'/reports/\n/states/\nscratch/\n')
    (root/'README.md').chmod(0o755)
    g('stash','push','-qm','scratch')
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
    print('M1_R3_LAYOUT_PASS 513 509 4 227 1')
if __name__=='__main__':
    if not __debug__:raise SystemExit('requires assertions')
    for k in list(os.environ):
        if k.startswith('GIT_'):del os.environ[k]
    os.environ.update(GIT_CONFIG_NOSYSTEM='1',GIT_CONFIG_GLOBAL='/dev/null')
    for key in ['AUTHOR','COMMITTER']:
        os.environ['GIT_'+key+'_NAME']='Fixture';os.environ['GIT_'+key+'_EMAIL']='test@example.invalid'
    with tempfile.TemporaryDirectory() as d:test(Path(d).resolve())
