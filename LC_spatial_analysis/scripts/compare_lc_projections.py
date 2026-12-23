"""Minimal LC projection comparison: two figures, observed data only.
Run after compare_lc_spatial.py. Original data are not modified.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import trimesh
from compare_lc_spatial import inside_mesh

ROOT = Path(__file__).resolve().parents[1]
COORDS = ['AP_mm', 'DV_mm', 'ML_folded_mm']
MIDLINE = 227.5106275 * .025
TARGETS = [('CTX','Frontal Cortex','Cortex','#7515a1'),
           ('CB','Cerebellum','Cerebellum','#e47762'),
           ('SP','Spinal Cord','Spinal cord','#ca9e11')]


def sampled_wfa_bins(wfa, width=.05):
    """3D sampled centroids and intensities, equal mouse weighting.

    Input samples are already restricted to the LC core. No averaging
    across the viewing axis; coordinates are not geometric bin centers.
    """
    z = wfa[['mouse'] + COORDS + ['wfa_pixel_count',
                                  'wfa_brain_relative']].copy()
    keys = ['ap_bin', 'dv_bin', 'ml_bin']
    z[keys] = np.floor(z[COORDS].to_numpy() / width).astype(int)
    z['weighted_intensity'] = z.wfa_brain_relative * z.wfa_pixel_count
    for c in COORDS:
        z[c + '_sum'] = z[c] * z.wfa_pixel_count
    cols = ['wfa_pixel_count', 'weighted_intensity'] + [c + '_sum' for c in COORDS]
    per = z.groupby(['mouse'] + keys, as_index=False)[cols].sum()
    per['WFA'] = per.weighted_intensity / per.wfa_pixel_count
    for c in COORDS:
        per[c] = per[c + '_sum'] / per.wfa_pixel_count
    group = per.groupby(keys, as_index=False).agg(
        **{c: (c, 'mean') for c in COORDS}, WFA=('WFA', 'mean'),
        n_mice=('mouse', 'nunique'), native_pixels=('wfa_pixel_count', 'sum'))
    assert group.native_pixels.sum() == wfa.wfa_pixel_count.sum()
    return group


def run(seq, retro, grid, wfa, pnn, vertices, faces, out):
    out.mkdir(parents=True, exist_ok=True)
    # Same 150 um grid and >=2 mice per modality as previous comparison.
    measures = ['PNN','WFA','Pseudospace']
    common = grid.loc[(grid[[m+'_n_mice' for m in measures]] >= 2).all(axis=1)].dropna(subset=measures).copy()
    if common.empty: raise ValueError('No jointly supported spatial bins')
    assigned = seq.loc[seq.imputed_projection.isin([t[1] for t in TARGETS])].copy()
    assert assigned.pseudocluster.between(0,1).all()
    print('Assigned transcriptomic cells:')
    print(assigned.groupby('imputed_projection').pseudocluster.agg(['count','mean','median']).to_string())
    print('Jointly supported spatial bins:',len(common))
    print('Local pseudospace range:',common.Pseudospace.min(),common.Pseudospace.max())
    common.to_csv(out/'joint_pseudospace_intensity_bins.csv',index=False)
    # Same y axis; intensity and probability density deliberately different x axes.
    fig, axes = plt.subplots(1,5,figsize=(12,5.1),sharey=True,layout='constrained')
    for ax,metric in zip(axes[:2],['PNN','WFA']):
        ax.scatter(common[metric],common.Pseudospace,s=25,alpha=.8,color='#267b91')
        ax.set(title=metric,xlabel='Relative intensity',xlim=(0, max(2.1, common[metric].max()*1.1)))
        ax.grid(axis='y',alpha=.15)
    axes[0].set(ylabel='Pseudospace',ylim=(0,1))
    edges=np.linspace(0,1,51)
    density_max=max(np.histogram(assigned.loc[assigned.imputed_projection.eq(label),'pseudocluster'],bins=edges,density=True)[0].max() for _,label,_,_ in TARGETS)
    for ax,(_,label,title,color) in zip(axes[2:],TARGETS):
        vals=assigned.loc[assigned.imputed_projection.eq(label),'pseudocluster']
        ax.hist(vals,bins=edges,density=True,orientation='horizontal',color=color,alpha=.9)
        ax.set(title=f'{title}\n(n={len(vals)})',xlabel='Probability density',xlim=(0,density_max*1.05))
        ax.grid(axis='y',alpha=.15)
    fig.suptitle(f'Intensity vs. transcriptional pseudospace and imputed projection targets\n{len(common)} common 150 µm bins, ≥2 mice per modality; no extrapolation')
    fig.savefig(out/'pseudospace_projection_comparison.png',dpi=240); plt.close(fig)
    # Independent retrograde tracing cohort. CSV x=ML, y=DV, z=RC/AP in 25 um voxels.
    r=retro.loc[retro.injection_region.isin([t[0] for t in TARGETS])].copy()
    r['AP_mm']=r.z*.025; r['DV_mm']=r.y*.025; r['ML_mm']=r.x*.025
    r['ML_folded_mm']=np.minimum(r.ML_mm,2*MIDLINE-r.ML_mm)
    assert np.isfinite(r[COORDS]).all().all()
    r['inside_core']=inside_mesh(r[COORDS].to_numpy(),vertices,faces)
    assert np.array_equal(r.inside_core.to_numpy(),inside_mesh(r[COORDS].to_numpy(),vertices,faces,axis=1))
    r.to_csv(out/'retrograde_projection_coordinates.csv',index=False)
    q=r.groupby('injection_region').agg(total=('brain','size'),brains=('brain','nunique'),inside=('inside_core','sum'))
    ri=r.loc[r.inside_core].copy()
    q['brains_inside']=ri.groupby('injection_region').brain.nunique()
    q['retained_fraction']=q.inside/q.total
    q.to_csv(out/'retrograde_core_summary.csv'); print('\nRetrograde core membership:'); print(q.to_string())
    # Pooled point display, not density or equally weighted brain means.
    p=pnn.loc[inside_mesh(pnn[COORDS].to_numpy(),vertices,faces)].copy()
    # Restore sampled-position scatter; retain the common LC core mask.
    valid = (np.isfinite(wfa[COORDS]).all(axis=1)
             & np.isfinite(wfa.wfa_brain_relative)
             & np.isfinite(wfa.wfa_pixel_count) & (wfa.wfa_pixel_count > 0))
    if not valid.all():
        raise ValueError('Invalid registered WFA samples')
    wfa = wfa.loc[inside_mesh(wfa[COORDS].to_numpy(),vertices,faces)].copy()
    w = sampled_wfa_bins(wfa)
    w.to_csv(out/'WFA_sampled_core_bins_50um.csv', index=False)
    print(f'WFA: {len(w)} observed 3D bins; {w.native_pixels.sum():,} native pixels')
    fig, axes=plt.subplots(2,5,figsize=(13.5,8),layout='constrained')
    fig.get_layout_engine().set(h_pad=.12)
    pmax=p.pnn_intensity_normalized.max()
    wmax=np.percentile(w.WFA,99)
    for row,h in enumerate([0,2]):
        xmin,xmax=vertices[:,h].min(),vertices[:,h].max()
        ymin,ymax=vertices[:,1].min(),vertices[:,1].max()
        for ax in axes[row]:
            ax.scatter(vertices[:,h],vertices[:,1],s=.5,color='gray',alpha=.10,rasterized=True)
            ax.set(xlim=(xmin-.04,xmax+.04),ylim=(ymax+.04,ymin-.04),xlabel=('AP (mm)' if h==0 else 'ML (mm)'))
            ax.set_aspect('equal')
        axes[row,0].set_ylabel(('Sagittal' if row==0 else 'Coronal')+'\nDV (mm)')
        a=axes[row,0].scatter(p[COORDS[h]],p.DV_mm,c=p.pnn_intensity_normalized,s=9,cmap='viridis',vmin=0,vmax=pmax,alpha=.85)
        b=axes[row,1].scatter(w[COORDS[h]],w.DV_mm,c=w.WFA,s=9,
                             cmap='viridis',vmin=0,vmax=wmax,alpha=.85,linewidths=0)
        if row==1:
            fig.colorbar(a,ax=axes[:,0],location='bottom',shrink=.85,label='Relative PNN')
            fig.colorbar(b,ax=axes[:,1],location='bottom',shrink=.85,extend='max',label='Relative WFA (99th pct. cap)')
        for ax,(code,_,title,color) in zip(axes[row,2:],TARGETS):
            d=ri.loc[ri.injection_region.eq(code)]
            ax.scatter(d[COORDS[h]],d.DV_mm,s=4,color=color,alpha=.25,linewidths=0,rasterized=True)
            if row==0: ax.set_title(f'{title}\n{len(d):,} somata; {d.brain.nunique()} brains')
        if row==0:
            axes[row,0].set_title(f'PNN\n{len(p)} detections')
            axes[row,1].set_title(f'WFA\n{len(w)} sampled 50 µm bins')
    fig.suptitle('LC intensity and retrogradely labelled somata in common anatomical space\nWFA: sampled 3D bin positions; PNN and somata: pooled points', fontsize=12)
    fig.savefig(out/'anatomical_projection_comparison.png',dpi=220); plt.close(fig)
    print('\nOutput:',out)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--root',type=Path,default=ROOT); args=parser.parse_args(); root=args.root
    source=root/'data/Su/projections'; results=root/'results'
    seq=pd.read_csv(source/'fig_S11c_source_data.csv'); retro=pd.read_csv(source/'FINAL_manual_proofread_ccf_37brains.csv')
    grid=pd.read_csv(results/'spatial_comparison/common_grid_150um.csv')
    wfa=pd.read_csv(results/'WFA_intensity/WFA_spatial_samples.csv.gz',
                    usecols=['mouse']+COORDS+['wfa_pixel_count','wfa_brain_relative'])
    pnn=pd.read_csv(results/'PNN_intensity/PNN_intensity_CCF.csv')
    mesh=trimesh.load(root/'data/Su/core_mesh.obj',force='mesh',process=False)
    if not mesh.is_watertight: raise ValueError('Core mesh must be watertight')
    run(seq,retro,grid,wfa,pnn,np.asarray(mesh.vertices)[:,[1,2,0]]/1000,np.asarray(mesh.faces),results/'projection_comparison')

if __name__=='__main__': main()
