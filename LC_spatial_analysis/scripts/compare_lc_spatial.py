"""Descriptive spatial comparison of PNN intensity, WFA and Su pseudospace.
Run from LC_spatial_analysis/scripts. No interpolation or raw-image processing.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import trimesh
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
COORDS = ['AP_mm', 'DV_mm', 'ML_folded_mm']
KEY = ['ap_bin', 'dv_bin', 'ml_bin']
MICE = {'AL1A','CC1A','CC1B','CC2B','CC3A','CC4A','CC4B'}
METRICS = ['PNN', 'WFA', 'Pseudospace']


def inside_mesh(points, vertices, faces, axis=0):
    """Orientation-independent ray parity, tiled in the transverse plane.
    Tiny deterministic offsets avoid hitting shared triangle edges exactly.
    """
    axes = [axis] + [i for i in range(3) if i != axis]
    p = np.asarray(points)[:, axes].copy()
    p[:, 1:] += [1.2345e-10, -2.3456e-10]
    tri = vertices[faces][:, :, axes]
    lo, hi = tri.min(axis=1), tri.max(axis=1)
    valid = ((p >= lo.min(axis=0)) & (p <= hi.max(axis=0))).all(axis=1)
    ids = np.flatnonzero(valid)
    ans = np.zeros(len(p), dtype=bool)
    if not len(ids): return ans
    tile = .025
    bins = np.floor(p[ids,1:] / tile).astype(int)
    uniq, inv = np.unique(bins, axis=0, return_inverse=True)
    order = np.argsort(inv); cuts = np.r_[0, np.cumsum(np.bincount(inv))]
    for j, b in enumerate(uniq):
        idx = ids[order[cuts[j]:cuts[j+1]]]
        low = b*tile; high = low+tile
        cand = ((hi[:,1:] >= low) & (lo[:,1:] <= high)).all(axis=1)
        t = tri[cand]; a=t[:,0]; e=t[:,1]-a; f=t[:,2]-a
        det=e[:,1]*f[:,2]-e[:,2]*f[:,1]
        good=np.abs(det)>1e-16
        a,e,f,det=a[good],e[good],f[good],det[good]
        if not len(a): continue
        for chunk in np.array_split(idx, max(1, int(np.ceil(len(idx)/512)))):
            y=p[chunk,1,None]-a[None,:,1]; z=p[chunk,2,None]-a[None,:,2]
            u=(y*f[:,2]-z*f[:,1])/det; v=(e[:,1]*z-e[:,2]*y)/det
            hit=a[:,0]+u*e[:,0]+v*f[:,0]
            ans[chunk]=(((u>=0)&(v>=0)&(u+v<=1)&(hit>p[chunk,0,None])).sum(axis=1)%2==1)
    return ans


def bins(d, width):
    d=d.copy()
    d[KEY]=np.floor(d[COORDS].to_numpy()/width).astype(int)
    return d


def summarize(d, mouse, metric, width, weight=None):
    z=bins(d,width)
    if weight is None:
        z['_weight']=1; z['_sum']=z[metric]
    else:
        z['_weight']=z[weight]; z['_sum']=z[metric]*z[weight]
    a=z.groupby([mouse]+KEY,as_index=False)[['_weight','_sum']].sum()
    a['value']=a._sum/a._weight
    g=a.groupby(KEY).agg(mean=('value','mean'),n_mice=(mouse,'nunique'),n_samples=('_weight','sum'))
    return g


def correlations(g):
    result=[]
    for x,y in [('PNN','Pseudospace'),('WFA','Pseudospace'),('PNN','WFA')]:
        a=g[[x,y]].dropna()
        r=a[x].corr(a[y]) if len(a)>2 else np.nan
        rho=spearmanr(a[x],a[y]).statistic if len(a)>2 else np.nan
        result.append(dict(x=x,y=y,n_bins=len(a),pearson_r=r,spearman_rho=rho))
    return result


def run(pnn,su,wfa,vertices,faces,out):
    out.mkdir(parents=True,exist_ok=True)
    assert set(pnn.mouse)==set(wfa.mouse)==MICE
    assert len(pnn)==310 and len(su)==2308 and len(wfa)==776411
    assert wfa.wfa_pixel_count.sum()==19393751 and wfa.wfa_pixel_sum.sum()==442515569
    assert (wfa.wfa_pixel_count>0).all()
    for d in (pnn,su,wfa): assert np.isfinite(d[COORDS]).all().all()
    # Apply exactly the same unilateral core mask after folding. Original files stay unchanged.
    qc=[]
    datasets=[]
    for name,d in zip(METRICS,[pnn,wfa,su]):
        mask=inside_mesh(d[COORDS].to_numpy(),vertices,faces)
        if name!='WFA':
            assert np.array_equal(mask,inside_mesh(d[COORDS].to_numpy(),vertices,faces,axis=1)), name+' ray checks differ'
        qc.append(dict(metric=name,total=len(d),inside=int(mask.sum()),outside=int((~mask).sum())))
        datasets.append(d.loc[mask].copy())
    pd.DataFrame(qc).to_csv(out/'core_membership.csv',index=False)
    print(pd.DataFrame(qc).to_string(index=False))
    pnn,wfa,su=datasets
    summaries=[]
    for um in [50,100,150,200]:
        width=um/1000
        parts=[summarize(pnn,'mouse','pnn_intensity_normalized',width),summarize(wfa,'mouse','wfa_brain_relative',width,'wfa_pixel_count'),summarize(su,'mouse_name','pseudocluster_imputed',width)]
        tables=[]
        for name,g in zip(METRICS,parts):
            tables.append(g.rename(columns={'mean':name,'n_mice':name+'_n_mice','n_samples':name+'_n_samples'}))
        merged=pd.concat(tables,axis=1).reset_index()
        for k,c in zip(KEY,COORDS): merged[c]=(merged[k]+.5)*width
        merged.to_csv(out/f'common_grid_{um}um.csv',index=False)
        for threshold in [1,2,3]:
            # Pairwise overlap; all three in same bin not required for each pair.
            g=merged.copy()
            for name in METRICS: g.loc[g[name+'_n_mice'].fillna(0)<threshold,name]=np.nan
            for r in correlations(g): summaries.append(dict(width_um=um,min_mice_per_modality=threshold,**r))
            if um==150 and threshold==2:
                fig,axes=plt.subplots(1,3,figsize=(11,3.6),layout='constrained')
                for ax,r in zip(axes,correlations(g)):
                    x,y=r['x'],r['y']; a=g[[x,y]].dropna(); ax.scatter(a[x],a[y],s=23,alpha=.75)
                    ax.set(xlabel=x,ylabel=y,title=f"n={r['n_bins']} bins; r={r['pearson_r']:.2f}")
                fig.suptitle('Observed common 150 µm bins | ≥2 mice per modality | descriptive')
                fig.savefig(out/'comparison_150um.png',dpi=220); plt.close(fig)
    result=pd.DataFrame(summaries);result.to_csv(out/'spatial_correlations.csv',index=False)
    print(result[result.min_mice_per_modality.eq(2)].to_string(index=False))
    print('Output:',out)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=ROOT); args=p.parse_args(); root=args.root
    pnn=pd.read_csv(root/'results/PNN_intensity/PNN_intensity_CCF.csv')
    su=pd.read_csv(root/'results/Su_pseudospace/Su_MERFISH_pseudospace_CCF.csv',dtype={'neuron_id':str})
    wfa=pd.read_csv(root/'results/WFA_intensity/WFA_spatial_samples.csv.gz')
    mesh=trimesh.load(root/'data/Su/core_mesh.obj',force='mesh',process=False)
    if not mesh.is_watertight: raise ValueError('Core mesh must be watertight')
    run(pnn,su,wfa,np.asarray(mesh.vertices)[:,[1,2,0]]/1000,np.asarray(mesh.faces),root/'results/spatial_comparison')

if __name__=='__main__': main()
