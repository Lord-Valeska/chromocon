"""M1 inventory and SSH restore shared checks. No Release or API authentication."""
import json,os,subprocess,sys,re
from pathlib import Path
import migrate as m,local_state as local
from migrate import need,sha,git,MAIN,HOME,HELD,MEGA,SPLIT
ROLE=SPLIT+'role_manifest.parquet'
ROLE_HASH='92845dcf850a1fc6af3f6d9b43fd543262d265d99623039be321f6abd4db8535'
def parents(root,k):
    p=root
    for d in Path(k).parts[:-1]:
        p=p/d
        if not p.exists():p.mkdir(mode=0o700)
        need(p.resolve()==p and p.is_dir(),'UNSAFE_PARENT')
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
def mread(f):return json.loads(f.read_bytes())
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
        print('M1_INVENTORY_VERIFIED',len(mf),sum(n for _,n in mf.values()),s['extra_count'],h,flush=True)
    else:raise SystemExit('inspect')
if __name__=='__main__':main()
