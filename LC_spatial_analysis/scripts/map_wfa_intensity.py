"""Extract local WFA fluorescence from the previously validated LC sections.

Run from LC_spatial_analysis/scripts. Does not write into LC_analysis_full.
Native WFA pixels are aggregated to registered thumbnail pixels, exactly as
in lc_dv_analysis.sampling_sample_slice. A 50 um grid is for visualization,
not interpolation or a claim of isotropic sampling resolution.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image
import trimesh
import plotly.graph_objects as go
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
OLD = PROJECT / 'LC_analysis_full'
TABLES = PROJECT / 'LC_analysis' / 'results' / 'tables'
OUTPUT = ROOT / 'results' / 'WFA_intensity'
CORE = ROOT / 'data' / 'Su' / 'core_mesh.obj'
MIDLINE = 227.5106275 * .025  # same display convention as the Su/PNN maps
BIN_MM = .05
MICE = ['AL1A', 'CC1A', 'CC1B', 'CC2B', 'CC3A', 'CC4A', 'CC4B']
EXCLUDED = 'CC1B_139_B1_2'


def mesh_mm(base, xyz):
    scale = base.VOXEL_SIZE_UM / 1000
    # AP and DV follow the previous quantification code. ML is the candidate
    # inverse QuickNII transform, checked against every old PNN below.
    return np.column_stack(((base.ORIGINAL_ATLAS_SHAPE[0]-1-xyz[:,1])*scale,
                            base.dv_mm(xyz), (xyz[:,0]-1)*scale))


def extract_section(base, q, faces, mouse, name, prior, pnn, brain_wfa, rec):
    folder = PROJECT / 'rawData' / mouse
    a = np.asarray(rec['anchoring'], float).reshape(9)
    markers = np.asarray(rec['markers'], float).reshape(-1,4)
    with Image.open(base.find_thumbnail(folder,name)) as im:
        w,h = im.size
    plane = base.rasterize_section(base.intersect_mesh_with_plane(q,faces,a,w,h),h,w)
    lc = base.warp_mask_with_original_markers(plane,markers)
    with Image.open(folder/'masks'/f'{name}-mask.png') as im:
        tissue = np.asarray(im.convert('L')) > 0
    if tissue.shape != (h,w):
        raise ValueError('Tissue shape mismatch')
    yy,xx = np.nonzero(lc & tissue)
    if not len(xx):
        raise ValueError('No valid LC tissue')
    xyz = base.atlas_coords(xx,yy,markers,a,w,h)
    coords = mesh_mm(base, xyz)
    if not np.isfinite(coords).all():
        raise ValueError('Nonfinite registered coordinates')
    side = (xyz[:,0] >= 1+base.MIDLINE_X_UM/base.VOXEL_SIZE_UM).astype(int)+1
    lookup = np.full((h,w),-1,np.int32)
    lookup[yy,xx] = np.arange(len(xx))

    # Preserve the validated native-to-thumbnail pixel assignment.
    with Image.open(folder/'hiRes'/f'{name}-C1.tif') as im:
        if im.mode != 'L':
            raise ValueError(f'Expected 8-bit TIFF, got {im.mode}')
        W,H = im.size
        ix = np.minimum(((np.arange(W)+.5)*w/W).astype(int),w-1)
        iy = np.minimum(((np.arange(H)+.5)*h/H).astype(int),h-1)
        xs = np.flatnonzero((ix>=xx.min()) & (ix<=xx.max()))
        ys = np.flatnonzero((iy>=yy.min()) & (iy<=yy.max()))
        x0,x1 = int(xs[0]),int(xs[-1])+1
        y0,y1 = int(ys[0]),int(ys[-1])+1
        n = np.zeros(len(xx),np.int64)
        f = np.zeros(len(xx),float)
        for top in range(y0,y1,256):
            bottom = min(top+256,y1)
            ids = lookup[np.ix_(iy[top:bottom],ix[x0:x1])].ravel()
            val = np.asarray(im.crop((x0,top,x1,bottom))).ravel()
            ok = ids>=0
            n += np.bincount(ids[ok],minlength=len(xx))
            f += np.bincount(ids[ok],weights=val[ok],minlength=len(xx))

    # Verify original anatomical membership and all three coordinate axes.
    def native_indices(frame):
        xy = frame[['x','y']].to_numpy(float)
        if not np.isfinite(xy).all():
            raise ValueError('Nonfinite cell coordinates')
        X,Y = (np.floor(xy+.5).astype(int)-1).T
        if ((X<0)|(X>=W)|(Y<0)|(Y>=H)).any():
            raise ValueError('Cell outside native image')
        return X,Y,lookup[iy[Y],ix[X]]
    X,Y,ci = native_indices(pnn)
    raw = pd.read_csv(folder/'counts'/f'{name}-cells_C1.csv')
    rx,ry,ri = native_indices(raw)
    if (ci<0).any() or sorted(zip(rx[ri>=0],ry[ri>=0])) != sorted(zip(X,Y)):
        raise ValueError('LC PNN membership differs from previous analysis')
    old = pnn[['ap_mm_mesh','dv_mm','ml_mesh_mm']].to_numpy(float)
    error = float(np.max(np.abs(coords[ci]-old))) if len(ci) else 0.
    if not np.allclose(coords[ci],old,rtol=0,atol=1e-8):
        raise ValueError(f'AP/DV/ML conversion differs from saved PNNs (max {error:.9g} mm); inspect lc_3d_gradient.py / lc_mapping.py')
    if not np.array_equal(side[ci],pnn.hemisphere_label.to_numpy()):
        raise ValueError('Hemisphere labels changed')

    # Reproduce the old 3-bin section table BEFORE folding hemispheres.
    edges = np.linspace(base.dv_mm(q).min(),base.dv_mm(q).max(),4)
    bins = np.clip(np.searchsorted(edges,coords[:,1],side='right')-1,0,2)+1
    label = (side-1)*3+bins-1
    got_n = np.bincount(label,weights=n,minlength=6)
    got_f = np.bincount(label,weights=f,minlength=6)
    old_bins = prior.set_index(['hemisphere_label','dv_bin']).reindex(
        pd.MultiIndex.from_product([[1,2],[1,2,3]],names=['hemisphere_label','dv_bin']))
    if not np.array_equal(got_n,old_bins.wfa_pixel_count.to_numpy()):
        raise ValueError('Native WFA pixel counts differ from previous analysis')
    if not np.allclose(got_f,old_bins.wfa_pixel_sum.to_numpy(),rtol=0,atol=1e-6):
        raise ValueError('Native WFA fluorescence sums differ from previous analysis')

    ap,dv,ml = coords.T
    keep = n>0
    folded = np.where(ml>MIDLINE,2*MIDLINE-ml,ml)
    data = pd.DataFrame(dict(mouse=mouse,slice=name,hemisphere_label=side[keep],
        thumbnail_x=xx[keep],thumbnail_y=yy[keep],AP_mm=ap[keep],DV_mm=dv[keep],
        ML_mm=ml[keep],ML_folded_mm=folded[keep],wfa_pixel_count=n[keep],
        wfa_pixel_sum=f[keep],brain_wfa=brain_wfa))
    data['wfa_mean_raw'] = data.wfa_pixel_sum/data.wfa_pixel_count
    data['wfa_brain_relative'] = data.wfa_mean_raw/brain_wfa
    return data,error


def grid_mouse(data):
    """Native-pixel-weighted mean within a mouse and a 3D bin."""
    d = data.copy()
    coords = ['AP_mm','DV_mm','ML_folded_mm']
    bins = ['ap_bin','dv_bin','ml_bin']
    d[bins] = np.floor(d[coords].to_numpy()/BIN_MM).astype(int)
    for c in coords:
        d[c+'_sum'] = d[c]*d.wfa_pixel_count
    cols = ['wfa_pixel_count','wfa_pixel_sum']+[c+'_sum' for c in coords]
    return d.groupby(['mouse']+bins,as_index=False)[cols].sum()


def render(group):
    mesh = trimesh.load(CORE,force='mesh',process=False)
    vertices = np.asarray(mesh.vertices)[:,[1,2,0]]/1000
    faces = np.asarray(mesh.faces)
    coords = ['AP_mm','DV_mm','ML_folded_mm']
    pts = group[coords].to_numpy()
    values = group.wfa_brain_relative.to_numpy()
    vmax = np.percentile(values, 99) #float(values.max()) or 1.
    fig = go.Figure()
    fig.add_trace(go.Mesh3d(x=vertices[:,0],y=vertices[:,2],z=vertices[:,1],
        i=faces[:,0],j=faces[:,1],k=faces[:,2],color='lightgray',opacity=.15,
        name='Su LC core mesh',showlegend=True,hoverinfo='skip'))
    fig.add_trace(go.Scatter3d(x=pts[:,0],y=pts[:,2],z=pts[:,1],mode='markers',
        name='Sampled WFA bins',marker=dict(size=4,color=values,colorscale='Viridis',
        cmin=0,cmax=vmax,opacity=.9,colorbar=dict(title='Relative WFA')),
        customdata=group[['wfa_brain_relative','n_mice','wfa_pixel_count']].to_numpy(),
        hovertemplate='AP: %{x:.3f} mm<br>ML: %{y:.3f} mm<br>DV: %{z:.3f} mm<br>Relative WFA: %{customdata[0]:.3f}<br>Mice: %{customdata[1]:.0f}<br>Native pixels: %{customdata[2]:.0f}<extra></extra>'))
    fig.update_layout(title='Su LC — Regional WFA intensity (sampled 50 µm bins)',template='plotly_white',
        scene=dict(xaxis_title='AP (mm)',yaxis_title='ML (mm)',zaxis=dict(title='DV (mm)',autorange='reversed'),aspectmode='data'),
        margin=dict(l=0,r=0,b=0,t=50))
    fig.write_html(OUTPUT/'LC_WFA_intensity_3D.html')
    fig2,axes = plt.subplots(1,2,figsize=(10,6),sharey=True,layout='constrained')
    for ax,horizontal,name in [(axes[0],0,'Sagittal projection'),(axes[1],2,'Coronal projection')]:
        ax.scatter(vertices[:,horizontal],vertices[:,1],s=1,c='gray',alpha=.08,rasterized=True)
        sc = ax.scatter(pts[:,horizontal],pts[:,1],c=values,cmap='viridis',vmin=0,vmax=vmax,s=12,linewidths=0,alpha=.85)
        ax.set_title(name); ax.set_aspect('equal')
    axes[0].set_xlabel('AP (mm)'); axes[1].set_xlabel('ML (mm)')
    axes[0].set_ylabel('DV (mm)'); axes[0].invert_yaxis()
    fig2.colorbar(sc,ax=axes,label='Whole-brain-relative WFA intensity',shrink=.7)
    fig2.suptitle('Su LC — Regional WFA intensity (sampled bins)')
    for ext in ['png','pdf']:
        fig2.savefig(OUTPUT/f'LC_WFA_intensity_projections.{ext}',dpi=300)
    plt.close(fig2)


def main():
    sys.path.insert(0,str(OLD/'scripts'))
    sys.path.insert(0,str(OLD))
    import lc_mapping as base
    import config
    if Path(config.PROJECT_FOLDER).resolve()!=PROJECT.resolve():
        raise ValueError('Unexpected previous project path')
    if set(config.MICE)!=set(MICE) or EXCLUDED not in config.EXCLUDED_SLICES:
        raise ValueError('Previous cohort or exclusion differs')
    OUTPUT.mkdir(parents=True,exist_ok=True)
    prior = pd.read_csv(TABLES/'LC_sections.csv')
    pnn = pd.read_csv(TABLES/'LC_PNN_cells.csv')
    norm = pd.read_csv(TABLES/'LC_normalization.csv').set_index('mouse')
    if set(prior.mouse)!=set(MICE) or set(pnn.mouse)!=set(MICE) or set(norm.index)!=set(MICE):
        raise ValueError('Expected seven-mouse cohort')
    if prior['slice'].eq(EXCLUDED).any() or pnn['slice'].eq(EXCLUDED).any():
        raise ValueError('Excluded slice present')
    if not norm.index.is_unique or not np.isfinite(norm.brain_wfa).all() or not (norm.brain_wfa>0).all():
        raise ValueError('Invalid WFA reference')
    q,faces = base.load_bilateral_quicknii_mesh(PROJECT/base.MESH_RELATIVE_PATH)
    old_mesh = PROJECT/base.MESH_RELATIVE_PATH
    print('Original analysis mesh:',old_mesh)
    print('Display mesh:',CORE)
    # Both OBJ files should correspond to the same core definition. Check raw
    # bounds without relying on filenames; registration QC below uses old mesh.
    ref_mesh = trimesh.load(old_mesh,force='mesh',process=False)
    view_mesh = trimesh.load(CORE,force='mesh',process=False)
    if not np.allclose(ref_mesh.bounds,view_mesh.bounds,rtol=0,atol=1e-4):
        raise ValueError('Old and downloaded core OBJ bounds differ; inspect mesh versions')
    import hashlib
    print('Core OBJ SHA256 identical:',hashlib.sha256(old_mesh.read_bytes()).digest()==hashlib.sha256(CORE.read_bytes()).digest())
    records = {m:base.load_alignment_records(PROJECT/'rawData'/m/f'{m}-visualign.json') for m in MICE}
    qc=[]; grids=[]
    tmp=OUTPUT/'WFA_spatial_samples.partial.csv.gz'
    final=OUTPUT/'WFA_spatial_samples.csv.gz'
    if tmp.exists(): tmp.unlink()
    for (m,name),g in prior.groupby(['mouse','slice']):
        print(m,name,flush=True)
        try:
            d,err = extract_section(base,q,faces,m,name,g,pnn[(pnn.mouse==m)&(pnn['slice']==name)],float(norm.loc[m,'brain_wfa']),records[m][name])
            d.to_csv(tmp,index=False,compression='gzip',mode='a',header=not tmp.exists())
            grids.append(grid_mouse(d))
            qc.append(dict(mouse=m,slice=name,status='OK',n_samples=len(d),wfa_pixel_count=int(d.wfa_pixel_count.sum()),wfa_pixel_sum=d.wfa_pixel_sum.sum(),max_pnn_coordinate_error_mm=err))
        except Exception as exc:
            qc.append(dict(mouse=m,slice=name,status=f'ERROR: {exc}'))
            print('ERROR:',exc,flush=True)
        pd.DataFrame(qc).to_csv(OUTPUT/'slice_QC.csv',index=False)
    if any(r['status']!='OK' for r in qc):
        raise RuntimeError('Some sections failed; see slice_QC.csv. Partial data not promoted.')
    qc=pd.DataFrame(qc)
    assert qc.wfa_pixel_count.sum()==prior.wfa_pixel_count.sum()
    assert np.isclose(qc.wfa_pixel_sum.sum(),prior.wfa_pixel_sum.sum(),rtol=0,atol=1e-6)
    tmp.replace(final)
    bins=['ap_bin','dv_bin','ml_bin']; coords=['AP_mm','DV_mm','ML_folded_mm']
    per=pd.concat(grids,ignore_index=True).groupby(['mouse']+bins,as_index=False).sum()
    for c in coords: per[c]=per.pop(c+'_sum')/per.wfa_pixel_count
    per['wfa_mean_raw']=per.wfa_pixel_sum/per.wfa_pixel_count
    per['brain_wfa']=per.mouse.map(norm.brain_wfa)
    per['wfa_brain_relative']=per.wfa_mean_raw/per.brain_wfa
    per.to_csv(OUTPUT/'WFA_50um_by_mouse.csv',index=False)
    # Each contributing mouse has equal weight, not each native pixel across mice.
    group=per.groupby(bins,as_index=False).agg(**{c:(c,'mean') for c in coords},
        wfa_brain_relative=('wfa_brain_relative','mean'),n_mice=('mouse','nunique'),
        wfa_pixel_count=('wfa_pixel_count','sum'))
    group.to_csv(OUTPUT/'WFA_50um_group.csv',index=False)
    render(group)
    print('\n=== WFA mapping complete ===')
    print('Validated sections:',len(qc))
    print('Registered thumbnail samples:',int(qc.n_samples.sum()))
    print('Native WFA pixel count:',int(qc.wfa_pixel_count.sum()))
    print('Native WFA sum:',qc.wfa_pixel_sum.sum())
    print('Max PNN coordinate error (mm):',qc.max_pnn_coordinate_error_mm.max())
    print('Native pixel totals and fluorescence sums match previous LC_sections.csv')
    print('\nSamples per mouse:')
    print(qc.groupby('mouse')[['n_samples','wfa_pixel_count','wfa_pixel_sum']].sum())
    print('\nObserved 50 um bins by number of contributing mice:')
    print(group.n_mice.value_counts().sort_index())
    print('\nRelative WFA across observed bins:')
    print(group.wfa_brain_relative.describe())
    print('\nSaved results:',OUTPUT)


if __name__=='__main__':
    main()
