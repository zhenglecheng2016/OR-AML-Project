"""Shared paths, validation and measurement definitions. No experiment is run on import."""
import hashlib,json
from pathlib import Path
import numpy as np

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def save_json(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,default=str),encoding='utf-8')

def fresh(path):
    path=Path(path).resolve();path.mkdir(parents=True,exist_ok=False);return path

def load_verified_manifest(cache):
    """Fail before analysis if any recorded cache is missing, changed or ambiguous."""
    cache=Path(cache).resolve()
    manifest=json.loads((cache/'cache_manifest.json').read_text(encoding='utf-8-sig'))
    records=manifest.get('records')
    if not isinstance(records,list) or not records:raise ValueError('Empty/missing cache records')
    markets=set();paths=set()
    for rec in records:
        market=rec['market'];path=(cache/rec['cache']).resolve()
        if market in markets or path in paths:raise ValueError('Duplicate market/cache in manifest')
        if not path.is_relative_to(cache):raise ValueError('Cache file is outside the cache directory')
        expected=rec.get('cache_sha256')
        if not isinstance(expected,str) or len(expected)!=64:raise ValueError(f'Missing/invalid cache hash: {market}; re-export cache')
        if not path.is_file() or sha(path).lower()!=expected.lower():raise ValueError(f'Cache integrity check failed: {market}')
        markets.add(market);paths.add(path)
    return manifest

def classify_edges(edges,accounts,memberships):
    """Background: at most one endpoint belongs to ANY annotated group.
    Both endpoints annotated in disjoint groups are excluded, not background.
    """
    group=np.full(len(edges),-1,dtype=np.int64);background=np.zeros(len(edges),bool)
    for i,(u,v) in enumerate(edges):
        a=memberships.get(str(accounts[int(u)]),set());b=memberships.get(str(accounts[int(v)]),set())
        common=a&b
        background[i]=not(a and b)
        if len(common)==1:group[i]=next(iter(common))
        elif len(common)>1:group[i]=-2
    return group,background

def model_quantities(scores,groups,background):
    scores=np.asarray(scores,float);groups=np.asarray(groups);background=np.asarray(background,bool)
    if scores.shape!=groups.shape or scores.shape!=background.shape or not np.isfinite(scores).all():raise ValueError('Invalid score alignment')
    if np.any(background & (groups>=0)):raise ValueError('Overlapping classes')
    inside=groups>=0
    sd=lambda v:float(np.std(v,ddof=1)) if len(v)>1 else float('nan')
    mean=lambda v:float(np.mean(v)) if len(v) else float('nan')
    m0=mean(scores[background]);mi=mean(scores[inside]);si=sd(scores[inside]);so=sd(scores[background])
    # Group only the in-group subset; avoid scanning every edge for every group.
    values=scores[inside];_,inv=np.unique(groups[inside],return_inverse=True)
    counts=np.bincount(inv);sums=np.bincount(inv,weights=values)
    means=np.divide(sums,counts,out=np.zeros(len(counts)),where=counts>0)
    eligible=counts[inv]>=2;dof=int((counts[counts>=2]-1).sum())
    sse=float(((values[eligible]-means[inv[eligible]])**2).sum())
    pooled_mean=mean(values[eligible])
    return dict(m0_hat=m0,mu_in_all=mi,beta_all=mi-m0,
        mu_in_panelA=pooled_mean,beta_panelA=pooled_mean-m0,
        rho_class_max=max(si,so) if np.isfinite([si,so]).all() else float('nan'),
        sd_in=si,sd_background=so,rho_group_pooled=np.sqrt(sse/dof) if dof else float('nan'),
        n_in=int(inside.sum()),n_in_panelA=int(eligible.sum()),n_background=int(background.sum()),
        n_excluded=int((~inside & ~background).sum()),group_dof=dof)

def assert_split(train,val,test,n):
    sets=[]
    for arr in [train,val,test]:
        arr=np.asarray(arr)
        if arr.ndim!=1 or not np.issubdtype(arr.dtype,np.integer) or len(np.unique(arr))!=len(arr):raise ValueError('Indices must be unique integer vectors')
        if len(arr) and (arr.min()<0 or arr.max()>=n):raise ValueError('Index outside data')
        sets.append(set(arr.tolist()))
    if sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2]:raise ValueError('Train/validation/test overlap')

def threshold_for_rate(scores,target):
    """score>=threshold; largest tie-respecting alert count <= floor(target*N)."""
    scores=np.asarray(scores,float)
    if not len(scores) or not np.isfinite(scores).all() or not 0<=target<=1:raise ValueError('Invalid calibration sample/target')
    values,counts=np.unique(scores,return_counts=True);values=values[::-1];counts=counts[::-1]
    allowed=np.flatnonzero(np.cumsum(counts)<=int(np.floor(target*len(scores)+1e-12)))
    return float(values[allowed[-1]]) if len(allowed) else float('inf')

def matched_thresholds(score_vectors,target):
    """Largest common attainable validation count <= target*N, with no split ties.
    All models must be calibrated on the same-size population (all validation
    edges for alert rate, or the same validation negatives for FPR).
    A zero common count is possible and must be reported as a degenerate match.
    """
    if not np.isfinite(target) or not 0<=target<=1:raise ValueError('Invalid target')
    sizes={len(v) for v in score_vectors.values()}
    if len(score_vectors)<2 or len(sizes)!=1 or not next(iter(sizes)):raise ValueError('Need >=2 models with equal nonempty calibration samples')
    n=next(iter(sizes));lookup={};common=None
    for model,vector in score_vectors.items():
        s=np.asarray(vector,float)
        if s.ndim!=1 or not np.isfinite(s).all():raise ValueError('Invalid calibration scores')
        values,counts=np.unique(s,return_counts=True)
        mapping={0:float('inf')}
        mapping.update(zip(np.cumsum(counts[::-1]).tolist(),values[::-1].tolist()))
        lookup[model]=mapping
        common=set(mapping) if common is None else common.intersection(mapping)
    budget=int(np.floor(target*n+1e-12));count=max(c for c in common if c<=budget)
    return {model:values[count] for model,values in lookup.items()},dict(
        calibration_n=n,requested_count=budget,common_count=count,
        achieved_validation_rate=count/n,target_shortfall=target-count/n,
        matching_status=('zero_target' if target==0 else 'no_positive_common_threshold_match' if count==0 else
                         'matched_at_requested_count' if count==budget else 'matched_below_requested_count_due_to_ties'))
