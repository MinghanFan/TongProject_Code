"""Exploratory smoothing of representative LC slab maps, per mouse first.
Run after representative_lc_heatmaps.py; no changes to observed-only maps.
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
from matplotlib.colors import BoundaryNorm

ROOT = Path(__file__).resolve().parents[1]
MICE = ['AL1A','CC1A','CC1B','CC2B','CC3A','CC4A','CC4B']


def run(source, out, vertices, faces, ap=10.425, slab_um=150, bandwidths=(50,75,100)):
    out.mkdir(parents=True, exist_ok=True)
    # Verify that the input tables are the expected representative-slab run.
    # The original export does not store AP or slab width; the caller must
    # use the same values as in representative_lc_heatmaps.py.
    tables = {k: pd.read_csv(source/f'{k}_by_mouse_50um.csv') for k in ['PNN','WFA']}
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    section = mesh.section(plane_origin=[ap,0,0], plane_normal=[1,0,0])
    if section is None: raise ValueError('No mesh section at selected AP')
    loops = [line[:,[2,1]] for line in section.discrete if len(line)>3 and np.allclose(line[0],line[-1])]
    if not loops: raise ValueError('No closed section contours')
    def in_plane(points):
        return np.logical_xor.reduce([MplPath(l).contains_points(points) for l in loops])
    for k,d in tables.items():
        assert set(d.mouse)==set(MICE)
        assert (d._n>0).all() and np.isfinite(d[['_sum','_n','ML_mm','DV_mm']]).all().all()
        assert np.array_equal(in_plane(d[['ML_mm','DV_mm']].to_numpy()),d.inside_plane.to_numpy()), 'AP plane differs from observed tables'
        tables[k]=d[d.inside_plane].copy()
    pts=np.vstack(loops)
    step=.01  # display grid only, not measurement resolution
    lo=np.floor(pts.min(0)/step)*step; hi=np.ceil(pts.max(0)/step)*step
    x=np.arange(lo[0],hi[0]+step/2,step); y=np.arange(lo[1],hi[1]+step/2,step)
    X,Y=np.meshgrid(x,y); xy=np.column_stack([X.ravel(),Y.ravel()]); inside=in_plane(xy)
    # Clip displayed pixels to the exact reference-plane outline, no extrapolation
    # outside the mesh. Only observed 50-um bins centered inside the plane enter.
    target=xy[inside]; summaries=[]
    for um in bandwidths:
        h=um/1000; radius=2*h
        grid=pd.DataFrame({'ML_mm':xy[:,0],'DV_mm':xy[:,1],'inside_plane':inside})
        fig,axes=plt.subplots(1,4,figsize=(12,5.3),sharex=True,sharey=True,layout='constrained')
        for i,(k,d) in enumerate(tables.items()):
            rows=[]
            for m in MICE:
                a=d[d.mouse.eq(m)]; pos=a[['ML_mm','DV_mm']].to_numpy()
                dist2=((target[:,None,:]-pos[None,:,:])**2).sum(2)
                K=np.exp(-dist2/(2*h*h))*(dist2<=radius*radius)
                den=K@a._n.to_numpy(); num=K@a._sum.to_numpy()
                rows.append(np.divide(num,den,out=np.full(len(target),np.nan),where=den>0))
            values=np.array(rows); n=np.isfinite(values).sum(0)
            mean=np.divide(np.nansum(values,axis=0),n,out=np.full(len(target),np.nan),where=n>0)
            minimum=2 if k=='PNN' else 7
            show=mean.copy(); show[n<minimum]=np.nan
            for field,v in [('mean',mean),('display_mean',show),('n_mice',n)]:
                a=np.full(len(xy),np.nan); a[inside]=v; grid[k+'_'+field]=a
            for m,v in zip(MICE,values):
                a=np.full(len(xy),np.nan);a[inside]=v;grid[k+'_'+m]=a
            summaries.append(dict(bandwidth_um=um,metric=k,inside_grid_points=len(target),displayed_points=int(np.isfinite(show).sum()),min_mice=minimum,displayed_fraction=float(np.isfinite(show).mean()),all7_fraction=float((n==7).mean())))
            cmap=plt.get_cmap('viridis').copy();cmap.set_bad('#e5e5e5')
            cov=plt.get_cmap('Blues',8).copy();cov.set_bad('#e5e5e5')
            for j,field,cm,kw in [(i,'display_mean',cmap,dict(vmin=0,vmax=3.2)),(i+2,'n_mice',cov,dict(norm=BoundaryNorm(np.arange(-.5,8.5),8)))]:
                ax=axes[j]; a=grid[k+'_'+field].to_numpy().reshape(X.shape)
                im=ax.pcolormesh(x,y,np.ma.masked_invalid(a),shading='nearest',cmap=cm,**kw)
                for l in loops:ax.plot(l[:,0],l[:,1],color='0.25',lw=.8)
                ax.set_aspect('equal');ax.set(xlabel='ML (mm)',xlim=(pts[:,0].min()-.025,pts[:,0].max()+.025),ylim=(pts[:,1].max()+.025,pts[:,1].min()-.025))
                if j==i:
                    ax.set_title(f'{k} intensity\n≥{minimum} mice');fig.colorbar(im,ax=ax,shrink=.64,extend='max',label='Whole-brain-relative intensity')
                else:
                    ax.set_title(f'{k} local support');fig.colorbar(im,ax=ax,shrink=.64,ticks=range(8),label='Contributing mice')
        axes[0].set_ylabel('DV (mm)')
        fig.suptitle(f'LC at AP {ap:.3f} mm | {slab_um} µm slab | Gaussian σ={um} µm, radius={2*um} µm')
        fig.supxlabel('Smoothed estimates from observed 50 µm bins; 10 µm display grid. Gray: outside mask or insufficient support. Colors saturated above 3.2.',fontsize=8)
        fig.savefig(out/f'LC_smoothed_sigma_{um}um.png',dpi=230);plt.close(fig)
        grid.to_csv(out/f'LC_smoothed_sigma_{um}um.csv',index=False)
    summary=pd.DataFrame(summaries);summary.to_csv(out/'smoothing_coverage.csv',index=False);print(summary.to_string(index=False))


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--ap',type=float,default=10.425);p.add_argument('--slab-um',type=int,default=150);p.add_argument('--bandwidths',type=int,nargs='+',default=[50,75,100]);a=p.parse_args()
    if min(a.bandwidths)<=0 or a.slab_um<=0:p.error('Positive widths required')
    m=trimesh.load(a.root/'data/Su/core_mesh.obj',force='mesh',process=False)
    run(a.root/'results/representative_heatmaps',a.root/'results/representative_heatmaps_smoothed',np.asarray(m.vertices)[:,[1,2,0]]/1000,np.asarray(m.faces),a.ap,a.slab_um,a.bandwidths)

if __name__=='__main__':main()
