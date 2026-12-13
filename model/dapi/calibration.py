"""Read-only formal image assets. No dependency on research or evaluation XYZ."""
import csv, json
from pathlib import Path
import numpy as np
import tifffile
from . import config as C, geometry as G
from .quadrature import require
HERE=Path(__file__).resolve().parent

def checked(root,rel,expected):
    p=(root/rel).resolve(strict=True)
    require(p.is_relative_to(root) and p.is_file(),'ASSET_SCOPE '+str(p))
    require(not any(x in str(p) for x in ('heldout_xyz','heldout_rows','fit_xyz','igs_discrete','anchors_all','benchmark_splits')),'PROTECTED_ASSET')
    require(G.sha256(p)==expected,'ASSET_HASH '+str(p));return p

def load_cell(root,cell):
    root=Path(root).resolve(strict=True)
    rows={f"{r['fov']}/{r['cell']}":r for r in csv.DictReader(checked(root,C.MANIFEST,C.MANIFEST_SHA).open())}
    integ={r['cell_key']:r for r in csv.DictReader((HERE/'assets/a_cell_integrity.csv').open())}
    trans={r['cell_key']:r for r in csv.DictReader((HERE/'assets/b_transform_comparison.csv').open()) if r['model']=='M2_similarity' and r['status']=='OK' and r['failure_flag']=='False' and r['at_bound']=='False'}
    ids={r['cell_key']:r for r in csv.DictReader((HERE/'assets/image_identity.csv').open())}
    require(len(rows)==28 and set(rows)==set(integ)==set(trans)==set(ids),'IMAGE_JOIN')
    r=rows[cell];idrow=ids[cell];require(r['direction']=='forward' and idrow['masked_dapi_sha256']==r['output_sha256'],'IMAGE_ID')
    src=tifffile.imread(checked(root,r['dapi_source'],r['input_sha256']));mask=tifffile.imread(checked(root,r['mask_source'],idrow['seg_nucleus_sha256']));obs=tifffile.imread(checked(root,r['masked_dapi_path'],r['output_sha256']))
    s=int(r['selected_start_0based']);shape=(int(r['L']),int(r['H']),int(r['W']))
    require(src.dtype==obs.dtype==np.uint16 and np.isin(mask,[0,1]).all() and mask.shape==obs.shape==shape,'IMAGE_AXES');mask=mask.astype(bool)
    require(src.shape==(35,*shape[1:]) and 0<=s<=35-shape[0] and int(r['selected_end_0based'])==s+shape[0]-1,'SOURCE_SHAPE')
    require(np.array_equal(src[s:s+shape[0]]*mask,obs),'IMAGE_PAIR');require(int(mask.sum())==int(integ[cell]['inside_count']) and int(obs[mask].sum())==int(integ[cell]['inside_sum']),'IMAGE_INTEGRITY');del src
    t={n:float(trans[cell][n]) for n in ('sv1','rot_deg','ty','tx','az','cz')}
    reg=list(csv.DictReader(checked(root,C.REGISTRY,C.REGISTRY_SHA).open()));require(len(reg)==28 and len({r['cell_key'] for r in reg})==28,'REGISTRY_COUNT')
    rr=next(x for x in reg if x['cell_key']==cell);base='states/step0/'+cell
    require(rr['status']=='ACCEPTED' and int(rr['n_copies'])==46 and rr['curve_path']==base+'/curves.npz' and rr['manifest_path']==base+'/manifest.json','REGISTRY_ROW')
    cp=checked(root,rr['curve_path'],rr['curve_sha256']);mp=checked(root,rr['manifest_path'],rr['manifest_sha256']);m=json.loads(mp.read_text())
    require(m['cell_key']==cell and m['status']=='ACCEPTED' and m['n_copies']==46 and m['curves_sha256']==rr['curve_sha256'] and m['final_replay_pass_count']==46 and m['blocker_count']==0 and m['P0_UNTESTED'] is True,'MANIFEST_STATE')
    require(all(m[k]==rr[k] for k in ('source_freeze_sha256','source_output','init_contract_sha256','dependency_lock_sha256')) and m['source_version']==int(rr['source_version']),'MANIFEST_PROVENANCE')
    require(len(m['copies'])==46 and {f"{x['chromosome']}_c{int(x['copy'])}" for x in m['copies']}==set(C.COPY_NAMES),'COPY_SET')
    copies=G.load_curves(cp,rr['curve_sha256']);require(abs(sum(x['domain_bp'] for x in copies)/1e6-C.DOMAIN_MB)<1e-9,'GENOMIC_MASS')
    return copies,t,s,mask,obs.astype(float)
