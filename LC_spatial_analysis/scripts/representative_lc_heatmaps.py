"""Representative coronal LC slab, observed-only intensity maps.
Place next to compare_lc_spatial.py in LC_spatial_analysis/scripts.
No original image processing, interpolation, or changes to existing results.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import trimesh
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch
from matplotlib.colors import BoundaryNorm
from compare_lc_spatial import inside_mesh, COORDS, MICE

ROOT = Path(__file__).resolve().parents[1]

def run(pnn, wfa, vertices, faces, out, ap=10.425, slab_um=150, widths=(100,50), min_pnn_mice=2):
    out.mkdir(parents=True, exist_ok=True)
    assert set(pnn.mouse)==set(wfa.mouse)==MICE
    assert len(pnn)==310 and len(wfa)==776411
    assert wfa.wfa_pixel_count.sum()==19393751 and wfa.wfa_pixel_sum.sum()==442515569
    lo,hi=ap-slab_um/2000,ap+slab_um/2000
    mesh=trimesh.Trimesh(vertices=vertices,faces=faces,process=False)
    if not mesh.is_watertight: raise ValueError('Expected watertight mesh')
    section=mesh.section(plane_origin=[ap,0,0],plane_normal=[1,0,0])
    if section is None: raise ValueError('AP plane does not intersect core')
    loops=[line[:,[2,1]] for line in section.discrete if len(line)>3 and np.allclose(line[0],line[-1])]
    if not loops: raise ValueError('No closed section contours')
    # Orient nested contours alternately for nonzero-winding clipping.
    paths=[]
    for i,line in enumerate(loops):
        depth=sum(MplPath(other).contains_point(line[0]) for j,other in enumerate(loops) if i!=j)
        area=np.sum(line[:-1,0]*line[1:,1]-line[1:,0]*line[:-1,1])
        if (area>0)!=(depth%2==0): line=line[::-1]
        paths.append(MplPath(line,closed=True))
    clip_path=MplPath.make_compound_path(*paths)
    data=[]; qc=[]
    for label,d in [('PNN',pnn),('WFA',wfa)]:
        d=d[(d.AP_mm>=lo-1e-12)&(d.AP_mm<hi-1e-12)].copy()
        d['inside_core']=inside_mesh(d[COORDS].to_numpy(),vertices,faces)
        for mouse,g in d.groupby('mouse'):
            z=g[g.inside_core]
            qc.append(dict(metric=label,mouse=mouse,n_before_core=len(g),n_inside_core=len(z),n_slices=z['slice'].nunique(),native_pixels=z.wfa_pixel_count.sum() if label=='WFA' else np.nan))
        data.append(d[d.inside_core].copy())
    p,w=data
    qc=pd.DataFrame(qc);qc.to_csv(out/'slab_coverage_by_mouse.csv',index=False)
    print(f'AP {ap:.3f} mm; slab [{lo:.3f}, {hi:.3f}) mm');print(qc.to_string(index=False))
    if set(p.mouse)!=MICE or set(w.mouse)!=MICE: print('WARNING: not all seven mice contribute to this slab.')
    summary=[]
    for um in widths:
        h=um/1000
        dv=np.arange(np.floor(vertices[:,1].min()/h),np.ceil(vertices[:,1].max()/h)+1,dtype=int)
        ml=np.arange(np.floor(vertices[:,2].min()/h),np.ceil(vertices[:,2].max()/h)+1,dtype=int)
        di,mi=np.meshgrid(dv[:-1],ml[:-1],indexing='ij')
        grid=pd.DataFrame({'dv_bin':di.ravel(),'ml_bin':mi.ravel()})
        grid['DV_mm']=(grid.dv_bin+.5)*h;grid['ML_mm']=(grid.ml_bin+.5)*h
        grid['inside_plane']=inside_mesh(np.column_stack([np.full(len(grid),ap),grid.DV_mm,grid.ML_mm]),vertices,faces)
        key=['dv_bin','ml_bin']; tables=[]
        for label,d in [('PNN',p),('WFA',w)]:
            d=d.copy();d[key]=np.floor(d[COORDS[1:]].to_numpy()/h).astype(int)
            if label=='PNN':
                d['_sum']=d.pnn_intensity_normalized;d['_n']=1
            else:
                d['_sum']=d.wfa_pixel_sum/d.brain_wfa;d['_n']=d.wfa_pixel_count
            a=d.groupby(['mouse']+key,as_index=False)[['_sum','_n']].sum()
            a['value']=a._sum/a._n
            a['DV_mm']=(a.dv_bin+.5)*h;a['ML_mm']=(a.ml_bin+.5)*h
            a['inside_plane']=inside_mesh(np.column_stack([np.full(len(a),ap),a.DV_mm,a.ML_mm]),vertices,faces)
            a.to_csv(out/f'{label}_by_mouse_{um}um.csv',index=False)
            g=a.groupby(key).agg(mean=('value','mean'),sd=('value','std'),n_mice=('mouse','nunique'),n_obs=('_n','sum')).add_prefix(label+'_').reset_index()
            grid=grid.merge(g,on=key,how='left',validate='one_to_one')
            grid[label+'_n_mice']=grid[label+'_n_mice'].fillna(0).astype(int)
        grid.to_csv(out/f'heatmap_grid_{um}um.csv',index=False)
        for label in ['PNN','WFA']:
            z=grid[grid.inside_plane]; n=z[label+'_n_mice']; summary.append(dict(width_um=um,metric=label,inside_plane_bins=len(z),observed_bins=int((n>0).sum()),bins_ge2=int((n>=2).sum()),bins_all7=int((n==7).sum())))
        # Four panels: same reference section, color scales and visible coverage.
        fig,axes=plt.subplots(1,4,figsize=(12,5.8),sharex=True,sharey=True,layout='constrained')
        for i,label in enumerate(['PNN','WFA']):
            threshold=min_pnn_mice if label=='PNN' else 7
            n=grid[label+'_n_mice'].to_numpy(); valid=grid.inside_plane.to_numpy()
            values=grid[label+'_mean'].where(valid&(n>=threshold)).to_numpy().reshape(di.shape)
            ax=axes[i]; cmap=plt.get_cmap('viridis').copy(); cmap.set_bad('#e5e5e5')
            im=ax.pcolormesh(ml*h,dv*h,np.ma.masked_invalid(values),cmap=cmap,vmin=0,vmax=3.2,shading='flat')
            im.set_clip_path(PathPatch(clip_path,transform=ax.transData)); ax.set_title(f'{label} intensity\n≥{threshold} mice')
            cb=fig.colorbar(im,ax=ax,shrink=.65,extend='max');cb.set_label('Whole-brain-relative intensity')
            ax=axes[i+2]; cov=np.where(valid,n,np.nan).reshape(di.shape)
            cm=plt.get_cmap('Blues',8).copy();cm.set_bad('#e5e5e5')
            im=ax.pcolormesh(ml*h,dv*h,np.ma.masked_invalid(cov),cmap=cm,norm=BoundaryNorm(np.arange(-.5,8.5),8),shading='flat')
            im.set_clip_path(PathPatch(clip_path,transform=ax.transData));ax.set_title(f'{label} coverage')
            cb=fig.colorbar(im,ax=ax,shrink=.65,ticks=range(8));cb.set_label('Contributing mice')
        allpts=np.vstack(loops)
        for ax in axes:
            for line in loops: ax.plot(line[:,0],line[:,1],color='0.25',lw=.9)
            ax.set(xlim=(allpts[:,0].min()-.035,allpts[:,0].max()+.035),ylim=(allpts[:,1].max()+.035,allpts[:,1].min()-.035),xlabel='ML (mm)');ax.set_aspect('equal')
        axes[0].set_ylabel('DV (mm)');fig.suptitle(f'Representative LC at AP {ap:.3f} mm | {slab_um} µm slab | {um} µm ML–DV bins',fontsize=14)
        fig.supxlabel('Gray: insufficient observations / grid centers outside reference section. No interpolation. Color saturated above 3.2.',fontsize=9)
        fig.savefig(out/f'representative_LC_{um}um.png',dpi=230);plt.close(fig)
    summary=pd.DataFrame(summary);summary.to_csv(out/'heatmap_coverage_summary.csv',index=False);print(summary.to_string(index=False));print('Output:',out)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=ROOT);parser.add_argument('--ap',type=float,default=10.425);parser.add_argument('--slab-um',type=int,default=150);parser.add_argument('--widths',type=int,nargs='+',default=[100,50]);parser.add_argument('--min-pnn-mice',type=int,default=2);a=parser.parse_args()
    if a.slab_um<=0 or min(a.widths)<=0 or not 1<=a.min_pnn_mice<=7: parser.error('Positive widths and 1–7 PNN mice required')
    root=a.root;p=pd.read_csv(root/'results/PNN_intensity/PNN_intensity_CCF.csv');w=pd.read_csv(root/'results/WFA_intensity/WFA_spatial_samples.csv.gz')
    mesh=trimesh.load(root/'data/Su/core_mesh.obj',force='mesh',process=False)
    run(p,w,np.asarray(mesh.vertices)[:,[1,2,0]]/1000,np.asarray(mesh.faces),root/'results/representative_heatmaps',a.ap,a.slab_um,a.widths,a.min_pnn_mice)

if __name__=='__main__':main()
