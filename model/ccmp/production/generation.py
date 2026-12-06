"""Canonical CCMP generation orchestration. Reuses the approved probability kernels.
No held-out or relaxation access. Per-copy artifacts are immutable on PASS.
"""
from __future__ import annotations
import hashlib, json, os, time, math, resource
from pathlib import Path
import numpy as np
from .sparse_features import compute
from .spline import design, production_knots
from .cell_math import extract_coarse
from .field import XY_STEP, Z_STEP, PAD, field_hash
from .preflight import sha
from model.ccmp.polymer import ChromosomePolymer
from model.ccmp.conditioning import prepare_conditioning, loglik_eta, sample_coarse_conditional, sample_prior_curve, lift_full_curve
from model.ccmp.ess import diagnose, latent_passed, feature_passed
from model.ccmp.features import scalar_names
from model.ccmp.pc_helpers import ess
from model.ccmp.params import BASE_SEED, JITTER_KY, JITTER_PRIOR

SIZES=(512,1024,2048); MAX_DRAWS=8000; BURN=200; FIRST=600; STRIDE=200

def require(cond,msg):
    if not cond: raise RuntimeError(msg)

def seed(cell,chrom,copy,purpose,index):
    return int(hashlib.sha256(f'{cell}|{chrom}|{copy}|{purpose}|{index}|{BASE_SEED}'.encode()).hexdigest()[:8],16)

def jsonable(x):
    if isinstance(x,np.ndarray): return jsonable(x.tolist())
    if isinstance(x,np.generic): return jsonable(x.item())
    if isinstance(x,dict): return {str(k):jsonable(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [jsonable(v) for v in x]
    if isinstance(x,float) and not math.isfinite(x): return str(x)
    return x

def atomic_json(p,obj):
    p=Path(p); t=p.with_name(p.name+'.tmp')
    with t.open('w') as f: json.dump(jsonable(obj),f,indent=2,sort_keys=True,allow_nan=False); f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(t,p)

def atomic_npz(p,**arrays):
    p=Path(p);t=p.with_name(p.name+'.tmp')
    with t.open('wb') as f: np.savez_compressed(f,**arrays);f.flush();os.fsync(f.fileno())
    os.replace(t,p)

def moments(field):
    iz,ir,ic=np.nonzero(field.M_N)
    p=np.column_stack(((field.xy_origin+ir+PAD+1)*XY_STEP,(field.xy_origin+ic+PAD+1)*XY_STEP,(field.z_origin+iz+PAD+1)*Z_STEP))
    require(len(p)>0,'EMPTY_NUCLEAR_SUPPORT');mu=p.mean(0);q=p-mu;cov=q.T@q/len(p)
    require(np.isfinite(cov).all() and np.linalg.eigvalsh(cov).min()>0,'DEGENERATE_NUCLEAR_MOMENT')
    require(float(field.value(p).max())<=1e-8,'NUCLEAR_CENTER_COORDINATE_MISMATCH')
    return mu,cov

def read_local(path,chrom):
    with np.load(path,allow_pickle=False) as f: a={k:np.asarray(f[k],float) for k in ('knots','base_knots','P','U')}
    k,b,P,U=(a[x] for x in ('knots','base_knots','P','U')); n=len(k)-4;nc=len(b)-4
    require(np.array_equal(b,production_knots(chrom)) and P.shape==(n,nc) and U.shape==(n,n-nc) and n>nc,'CERTIFIED_MAPPING_SHAPE')
    require(all(np.isfinite(x).all() for x in (k,b,P,U)) and np.all(np.diff(k)>=0) and k[0]==b[0] and k[-1]==b[-1],'CERTIFIED_KNOTS')
    e=np.unique(k);g=np.unique(np.r_[e, (e[:-1,None]+np.diff(e)[:,None]*np.array([.2,.4,.6,.8])).ravel()]);
    require(np.max(np.abs(design(k,g)@P-design(b,g).toarray()))<=1e-8,'CERTIFIED_PROLONGATION')
    extract_coarse(P,U,np.zeros((n,3))) # square invertible, no new knot space
    return {k:a[k] for k in ('knots','P','U')}

def qtiles(x):
    require(x.ndim==2 and np.isfinite(x).all() and len(x)>1,'INVALID_FEATURE_BANK')
    return np.quantile(x,[.05,.5,.95],axis=0)

def deviations(x,q):
    lo,m,hi=q; sm=m-lo;sp=hi-m
    require(np.all(sm>=0) and np.all(sp>=0) and np.isfinite(x).all(),'INVALID_DEVIATION_INPUT')
    d=np.maximum(np.divide(m-x,sm,out=np.zeros_like(x),where=sm>0),np.divide(x-m,sp,out=np.zeros_like(x),where=sp>0))
    d=np.maximum(d,0);d[(sm==0)&(x<m)|(sp==0)&(x>m)]=np.inf
    return np.max(d,axis=1)

def indices(n,block,rng):
    return ((rng.integers(0,n,size=(n+block-1)//block)[:,None]+np.arange(block))%n).ravel()[:n]

def empirical_q95(x):
    # np.quantile on infinities can produce NaN. Finite threshold is required.
    require(np.isfinite(x).all(),'NONFINITE_CALIBRATION_DEVIATION')
    return float(np.quantile(x,.95))

def bank_gate(banks,prior,bootstrap_seed,replicates=1000,deadline=None):
    r,c,v=[np.asarray(banks[x],float) for x in ('reference','calibration','verification')]
    require(r.shape==c.shape==v.shape and len(r) in SIZES,'BANK_SIZE')
    q=qtiles(r);q1=qtiles(r[:len(r)//2]);q2=qtiles(r[len(r)//2:]);w=q[2]-q[0]
    delta=np.concatenate([np.abs(q1-q),np.abs(q2-q)],axis=0)
    z=np.divide(delta,w,out=np.zeros_like(delta),where=w>0);z[(w==0)&(delta!=0)]=np.inf
    p95=float(np.quantile(z.ravel(),.95)) if np.isfinite(z).all() else float('inf');mx=float(z.max())
    dc=deviations(c,q);dv=deviations(v,q)
    if not np.isfinite(dc).all():return dict(passed=False,reason='NONFINITE_CALIBRATION',q=q)
    b=empirical_q95(dc);half=len(dc)//2
    rel=abs(empirical_q95(dc[:half])-empirical_q95(dc[half:]))/b if b>0 else float('inf')
    cov=float(np.mean(dv<=b)) if b>0 else 0.
    base=dict(q=q,b_h=b,coverage=cov,half_relative=rel,quantile_p95=p95,quantile_max=mx,zero_lower=int(np.sum(q[1]==q[0])),zero_upper=int(np.sum(q[2]==q[1])))
    if not (b>0 and p95<=.20 and mx<=.50 and rel<=.10 and .90<=cov<=.99):return {**base,'passed':False,'reason':'BANK_BASE_GATE'}
    # Exact linear-interpolation quantiles of resampled rows: sort each reference
    # column once; each replicate uses integer multiplicities on that ordering.
    order=np.argsort(r,axis=0); sorted_r=np.take_along_axis(r,order,axis=0);n,d=r.shape
    target=(n-1)*np.array([.05,.5,.95]);loidx=np.floor(target).astype(int);hiidx=np.ceil(target).astype(int)
    cols=np.arange(d);blocks=(1,) if prior else (16,32,64);result={}
    for block in blocks:
        rng=np.random.default_rng(bootstrap_seed+block);covers=[]
        for _ in range(replicates):
            if deadline is not None and time.monotonic()>=deadline:raise TimeoutError('BANK_BOOTSTRAP_DEADLINE')
            i,j,k=(indices(n,block,rng) for _ in range(3));weights=np.bincount(i,minlength=n)[order];cs=np.cumsum(weights,axis=0)
            qq=[]
            for l,h,t in zip(loidx,hiidx,target):
                a=sorted_r[np.argmax(cs>l,axis=0),cols];bb=sorted_r[np.argmax(cs>h,axis=0),cols]
                qq.append(a+(t-l)*(bb-a))
            qb=np.stack(qq);cal=deviations(c[j],qb)
            if not np.isfinite(cal).all():return {**base,'passed':False,'reason':'BOOTSTRAP_NONFINITE_CALIBRATION','block':block,'valid_replicates':len(covers)}
            threshold=empirical_q95(cal);covers.append(float(np.mean(deviations(v[k],qb)<=threshold)))
        result[str(block)]=dict(se=float(np.std(covers,ddof=1)),n=replicates,mean=float(np.mean(covers)))
    se=max(x['se'] for x in result.values())
    return {**base,'bootstrap':result,'se':se,'passed':bool(se<=.02),'reason':'PASS' if se<=.02 else 'BOOTSTRAP_SE'}

def draw(poly,case,z,rng):
    eta=poly.whiten(z[:-1],float(z[-1]));require(np.isfinite(eta).all(),'INVALID_ETA')
    if case['kind']=='no_anchor':return sample_prior_curve(eta,poly,rng)['coefficients']
    out=sample_coarse_conditional(eta,case,poly,rng);require(out['compressed_residual_um']<=1e-6 and not out['raw_fit_projected'],'COMPRESSED_RESIDUAL')
    return out['coarse']

def feature(poly,coeff):
    t=np.asarray(poly.knots.detach().cpu().numpy(),float);return compute(t,coeff,order=8)['vector']

def read_checkpoint(path,dim):
    with np.load(path,allow_pickle=False) as a:
        require(set(a.files)=={'chains','states','rng_json'},'CHECKPOINT_FIELDS')
        chains=a['chains'];states=a['states'];raw=json.loads(str(a['rng_json'].item()))
    require(chains.ndim==3 and chains.shape[0]==4 and chains.shape[2]==dim and states.shape==(4,dim),'CHECKPOINT_SHAPE')
    n=chains.shape[1];require(0<n<MAX_DRAWS and n%STRIDE==0,'CHECKPOINT_DRAW_COUNT')
    require(np.isfinite(chains).all() and np.isfinite(states).all() and np.array_equal(states,chains[:,-1,:]),'CHECKPOINT_STATE_MISMATCH')
    require(isinstance(raw,list) and len(raw)==4,'CHECKPOINT_RNG_COUNT')
    rngs=[np.random.default_rng(0) for _ in range(4)]
    for r,x in zip(rngs,raw):r.bit_generator.state=x
    return [[z.copy() for z in ch] for ch in chains],[z.copy() for z in states],rngs,n

def generate_copy(cell,chrom,copy,anchors,field,local_path,out,deadline,identity,resume=None):
    """No retries with changed seed; checkpoint at every completed 200 sweeps.
    The caller enforces a hard process deadline and never promotes a partial copy.
    """
    out=Path(out);out.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    mu,cov=moments(field);poly=ChromosomePolymer(chrom,mu,cov);k=np.asarray(poly.knots.detach().cpu().numpy(),float)
    g=np.asarray([a['hg38_pos'] for a in anchors],float);y=np.asarray([[a['x_um'],a['y_um'],a['z_um']] for a in anchors],float).reshape(-1,3)
    local=read_local(local_path,chrom) if local_path else None;require(not(local and len(g)==0),'LOCAL_WITHOUT_ANCHOR')
    case=prepare_conditioning(poly,g,y,local);prior=case['kind']=='no_anchor';require(prior or case['kind']=='anchors','UNREPRESENTABLE_FIT')
    ident=dict(identity,cell=cell,chromosome=chrom,copy=copy,prior=prior,mu_N=mu,C_N=cov,field_hash=field_hash(field),local_state_path=str(local_path) if local_path else None,jitter_ky=JITTER_KY,jitter_prior=JITTER_PRIOR)
    if not prior:
        W=np.asarray(case['operator'],float); target=np.asarray(case['target'],float); ident['operator_hash']=hashlib.sha256(np.ascontiguousarray(W).tobytes()+np.ascontiguousarray(target).tobytes()).hexdigest(); ident['conditioning_diagnostics']=case['diagnostics']
        atomic_npz(out/'condition.npz',operator=W,target=target,g=case['g'],y=case['y'])
    if resume is not None:
        resume=Path(resume);old=json.loads((resume/'identity.json').read_text());res=json.loads((resume/'result.json').read_text())
        require(not prior and res['status']=='ESS_BLOCKED' and res['identity']==old,'RESUME_NOT_ESS_BLOCKED')
        compare={k:v for k,v in jsonable(ident).items() if k not in ('plan_sha256','dependency_lock_sha256')}
        require(all(old.get(k)==v for k,v in compare.items()),'RESUME_CONDITIONING_IDENTITY_MISMATCH')
        with np.load(resume/'condition.npz',allow_pickle=False) as a:
            require(all(np.array_equal(a[n],v) for n,v in [('operator',W),('target',target),('g',case['g']),('y',case['y'])]),'RESUME_CONDITION_MISMATCH')
        ident['resume_source']={'identity_sha256':sha(resume/'identity.json'),'checkpoint_sha256':sha(resume/'checkpoint.npz'),'result_sha256':sha(resume/'result.json'),'old_plan_sha256':old['plan_sha256'],'old_dependency_lock_sha256':old['dependency_lock_sha256']}
    atomic_json(out/'identity.json',ident)
    dim=poly.nu+1; block=32 if dim<=200 else 64
    sd=lambda purpose,i:seed(cell,chrom,copy,purpose,i)
    rngs=[np.random.default_rng(sd('ess_chain',i)) for i in range(4)];states=[r.normal(size=dim) for r in rngs];kept=[[] for _ in range(4)]; feats=[[] for _ in range(4)]
    bank_attempts=[];diagnostics=[];passed=None;offset=0
    if resume is not None:
        kept,states,rngs,offset=read_checkpoint(resume/'checkpoint.npz',dim)
        diagnostics=json.loads((resume/'diagnostics.json').read_text())
        require(diagnostics and diagnostics[-1]['retained']==offset and [x['retained'] for x in diagnostics]==list(range(FIRST,offset+1,STRIDE)),'RESUME_DIAGNOSTIC_HISTORY')
        if (resume/'bank_attempts.json').exists():bank_attempts=json.loads((resume/'bank_attempts.json').read_text())
        require(len(bank_attempts)<3 and not any(x['passed'] for x in bank_attempts) and [x['n'] for x in bank_attempts]==list(SIZES[:len(bank_attempts)]),'RESUME_BANK_HISTORY')
        atomic_json(out/'diagnostics.json',diagnostics)
        if bank_attempts:atomic_json(out/'bank_attempts.json',bank_attempts)
        atomic_npz(out/'checkpoint.npz',chains=np.asarray(kept),rng_json=np.array(json.dumps([r.bit_generator.state for r in rngs])),states=np.asarray(states))
    def tick():
        if time.monotonic()>=deadline:raise TimeoutError('GENERATION_DEADLINE')
    def loglik(z):
        tick();d=loglik_eta(poly.whiten(z[:-1],float(z[-1])),case,poly);require(d['finite'] and np.isfinite(d['loglik']),'INVALID_LIKELIHOOD');return d['loglik']
    def sweep(s,r):
        for ix in [np.array([dim-1]),*[np.arange(i,min(i+block,dim-1)) for i in range(0,dim-1,block)],np.arange(dim)]:
            def f(v):
                z=s.copy();z[ix]=v;return loglik(z)
            s[ix]=ess(f,np.zeros(len(ix)),np.eye(len(ix)),r,1,burn=0,f0=s[ix])[0]
    def extend_features(n):
        for i in range(4):
            for j in range(len(feats[i]),n):
                tick();r=np.random.default_rng(sd(f'feature_chain_{i}',j))
                z=(r.normal(size=dim) if prior else kept[i][j]);feats[i].append(feature(poly,draw(poly,case,z,r)))
    def attempt(n):
        extend_features(n);a={name:np.asarray(feats[i][:n]) for i,name in enumerate(('reference','calibration','verification','proposal'))}
        ans=bank_gate(a,prior,sd('bootstrap',n),deadline=deadline);bank_attempts.append({**{k:v for k,v in ans.items() if k!='q'},'n':n});atomic_json(out/'bank_attempts.json',bank_attempts)
        if ans['passed']:return a,ans
        return None
    if prior:
        for n in SIZES:
            passed=attempt(n)
            if passed:break
    else:
        for s in range(BURN+offset,BURN+MAX_DRAWS) if resume is not None else range(BURN+MAX_DRAWS):
            tick()
            for i in range(4):sweep(states[i],rngs[i])
            if s<BURN:continue
            for i in range(4):kept[i].append(states[i].copy())
            n=len(kept[0])
            if n%STRIDE!=0:continue
            chains=np.asarray(kept);atomic_npz(out/'checkpoint.npz',chains=chains,rng_json=np.array(json.dumps([r.bit_generator.state for r in rngs])),states=np.asarray(states));
            if n<FIRST:continue
            etas=np.stack([np.stack([poly.whiten(z[:-1],float(z[-1])) for z in ch]) for ch in chains]);d=diagnose(chains,{'eta':etas});diag=dict(retained=n,latent=d,seconds=time.monotonic()-started)
            if latent_passed(d):
                extend_features(n);ff=np.asarray(feats);d2=diagnose(chains,{name:ff[:,:,-7+i] for i,name in enumerate(scalar_names())});diag['physical']=d2
                if feature_passed(d2):
                    # At most one attempt per preregistered size. Extend the same
                    # feature streams and chains, never re-seed or select a new window.
                    for size in SIZES:
                        if size<=n and not any(x['n']==size for x in bank_attempts):
                            passed=attempt(size)
                            if passed:break
            diagnostics.append(diag);atomic_json(out/'diagnostics.json',diagnostics)
            print('GENERATION_CHECK',cell,chrom,copy,n,'latent',latent_passed(d),'bank',bool(passed),'seconds',round(time.monotonic()-started,1),flush=True)
            if time.monotonic()-started>=1800 and not (out/'soft_checkpoint.json').exists():atomic_json(out/'soft_checkpoint.json',dict(retained=n,seconds=time.monotonic()-started,status='CONTINUE_SAME_CHAINS'))
            if passed:break
            if len(bank_attempts)==3:break
    if passed is None:
        atomic_json(out/'result.json',dict(status='ENVELOPE_BLOCKED' if bank_attempts else 'ESS_BLOCKED',identity=ident,seconds=time.monotonic()-started));return False
    banks,gate=passed;q=gate['q'];b=gate['b_h'];n=len(banks['reference'])
    atomic_npz(out/'bank.npz',**banks,q05=q[0],q50=q[1],q95=q[2],b_h=np.array(b))
    if not prior:
        chains=np.asarray(kept);atomic_npz(out/'posterior.npz',chains=chains,rng_json=np.array(json.dumps([r.bit_generator.state for r in rngs])),states=np.asarray(states));
    coeff=[];coarse_coeff=[];draw_ids=[];residuals=[];candidate_latent=[]
    selected=np.random.default_rng(sd('candidate_states',0)).choice(len(kept[3]),4,replace=False) if not prior else np.arange(4)
    for i,j in enumerate(selected):
        tick();r=np.random.default_rng(sd('candidate',i));z=r.normal(size=dim) if prior else kept[3][int(j)];p=draw(poly,case,z,r);full=p if prior else lift_full_curve(p,case)['curve'];kk=local['knots'] if local else k
        residual=float(np.max(np.abs(design(kk,g)@full-y),initial=0)) if len(g) else 0.
        require(np.isfinite(full).all(),'CANDIDATE_NONFINITE');coeff.append(full);coarse_coeff.append(p);draw_ids.append(int(j));residuals.append(residual);candidate_latent.append(np.asarray(z))
    require(min(residuals)<=1e-6,'NO_LEGAL_CANDIDATE_FIT')
    atomic_npz(out/'candidates.npz',candidate_latent=np.asarray(candidate_latent),coefficients=np.asarray(coeff),coarse_coefficients=np.asarray(coarse_coeff),draw_indices=np.array(draw_ids),fit_residuals=np.array(residuals),knots=kk)
    # Use the exact production bank reader before promoting. Candidate ordering
    # is deferred to select_candidates, not duplicated here.
    from .load_cell import read_bank
    read_bank(out/'bank.npz');peak=float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)/(1024**2);require(peak<=2,'GENERATION_PEAK_RSS');tick();files={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name not in ('checkpoint.npz','result.json')}
    atomic_json(out/'result.json',dict(status='PASS',identity=ident,files=files,gate={k:v for k,v in gate.items() if k!='q'},n_bank=n,n_retained=0 if prior else len(kept[0]),seconds=time.monotonic()-started,fit_max=max(residuals),legal_candidate_count=int(np.sum(np.asarray(residuals)<=1e-6)),peak_rss_gib=peak))
    if (out/'checkpoint.npz').exists():(out/'checkpoint.npz').unlink()
    return True
