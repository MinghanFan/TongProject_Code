
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import trimesh
import plotly.graph_objects as go
import matplotlib.pyplot as plt

# ==================================================
# Configuration
# ==================================================

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "Su"
OUTPUT = ROOT / "results" / "Su_pseudospace"
OUTPUT.mkdir(parents=True, exist_ok=True)

MIDLINE = 227.5106275
VOXEL_UM = 25
SCALE = VOXEL_UM / 1000  # Convert to mm

# ==================================================
# 1. Load MERFISH data and published scores
# ==================================================

adata = ad.read_h5ad(
    DATA / "adata_mer_subset_2_2k.h5ad"
)

source = pd.read_csv(
    DATA / "fig_3c_source_data.csv",
    index_col=0,
    dtype=str
)

source.index = source.index.astype(str)

# Apply the same filtering as Su
spatial = np.asarray(adata.obsm["spatial"])
adata = adata[spatial[:, 1] <= 220].copy()

spatial = np.asarray(adata.obsm["spatial"])

# ==================================================
# 2. Match scores using cell IDs
# ==================================================

cell_ids = adata.obs_names.astype(str)

assert cell_ids.is_unique
assert source.index.is_unique
assert set(cell_ids) == set(source.index)

source = source.loc[cell_ids]

scores = pd.to_numeric(
    source["pseudocluster_imputed"]
).to_numpy()

assert np.all(np.isfinite(scores))
assert np.all((scores >= 0) & (scores <= 1))

# ==================================================
# 3. Reflect into reference hemisphere
# ==================================================

folded = spatial.copy()

reflected = spatial[:, 2] > MIDLINE

folded[reflected, 2] = (
    2 * MIDLINE - spatial[reflected, 2]
)

# Preserve original and reflected coordinates in mm
cells = pd.DataFrame({
    "neuron_id": cell_ids,
    "mouse_name": adata.obs["mouse_name"].to_numpy(),
    "mouse_sex": adata.obs["mouse_sex"].to_numpy(),
    "slicename": adata.obs["slicename"].to_numpy(),
    "AP_mm": spatial[:, 0] * SCALE,
    "DV_mm": spatial[:, 1] * SCALE,
    "ML_mm": spatial[:, 2] * SCALE,
    "ML_folded_mm": folded[:, 2] * SCALE,
    "reflected": reflected,
    "pseudocluster_imputed": scores
})

cells.to_csv(
    OUTPUT / "Su_MERFISH_pseudospace_CCF.csv",
    index=False
)

# ==================================================
# 4. Load and transform Su's LC mesh
# ==================================================

mesh = trimesh.load(
    DATA / "core_mesh.obj",
    force="mesh",
    process=False
)

# Original OBJ order -> AP, DV, ML
# Raw mesh coordinates are in micrometers
vertices = np.asarray(mesh.vertices)[:, [1, 2, 0]]
vertices = vertices / 1000

faces = np.asarray(mesh.faces)

# MERFISH coordinates in mm
points = folded * SCALE

# ==================================================
# 5. Generate interactive 3D visualization
# ==================================================

fig = go.Figure()

# LC anatomical mesh
fig.add_trace(go.Mesh3d(
    x=vertices[:, 0],
    y=vertices[:, 2],
    z=vertices[:, 1],
    i=faces[:, 0],
    j=faces[:, 1],
    k=faces[:, 2],
    color="lightgray",
    opacity=0.15,
    name="Su LC core mesh",
    showlegend=True,
    hoverinfo="skip"
))

# MERFISH neurons
fig.add_trace(go.Scatter3d(
    x=points[:, 0],
    y=points[:, 2],
    z=points[:, 1],
    mode="markers",
    name="MERFISH neurons",
    marker=dict(
        size=3,
        color=scores,
        colorscale="Viridis",
        cmin=0,
        cmax=1,
        opacity=0.9,
        colorbar=dict(
            title="Pseudospace"
        )
    ),
    customdata=scores,
    hovertemplate=(
        "AP: %{x:.3f} mm<br>"
        "ML: %{y:.3f} mm<br>"
        "DV: %{z:.3f} mm<br>"
        "Pseudospace: %{customdata:.3f}"
        "<extra></extra>"
    )
))

fig.update_layout(
    title="Su LC — Transcriptional Pseudospace",
    template="plotly_white",
    scene=dict(
        xaxis_title="AP (mm)",
        yaxis_title="ML (mm)",
        zaxis=dict(
            title="DV (mm)",
            autorange="reversed"
        ),
        aspectmode="data"
    ),
    margin=dict(l=0, r=0, b=0, t=50)
)

fig.write_html(
    OUTPUT / "Su_LC_pseudospace_3D.html"
)

# ==================================================
# 6. Generate sagittal and coronal projections
# ==================================================

fig2, axes = plt.subplots(
    1, 2,
    figsize=(10, 6),
    sharey=True,
    layout="constrained"
)

for ax, horizontal, name in [
    (axes[0], 0, "Sagittal projection"),
    (axes[1], 2, "Coronal projection")
]:

    ax.scatter(
        vertices[:, horizontal],
        vertices[:, 1],
        s=1,
        c="gray",
        alpha=0.08,
        rasterized=True
    )

    sc = ax.scatter(
        points[:, horizontal],
        points[:, 1],
        c=scores,
        cmap="viridis",
        vmin=0,
        vmax=1,
        s=9,
        linewidths=0,
        alpha=0.85
    )

    ax.set_title(name)
    ax.set_aspect("equal")

axes[0].set_xlabel("AP (mm)")
axes[1].set_xlabel("ML (mm)")
axes[0].set_ylabel("DV (mm)")
axes[0].invert_yaxis()

fig2.colorbar(
    sc,
    ax=axes,
    label="Transcriptional pseudospace",
    shrink=0.7
)

fig2.suptitle(
    "Su LC — Pseudospace without spatial jitter"
)

fig2.savefig(
    OUTPUT / "Su_LC_pseudospace_projections.png",
    dpi=300
)

fig2.savefig(
    OUTPUT / "Su_LC_pseudospace_projections.pdf"
)

plt.close(fig2)

# ==================================================
# 7. Report
# ==================================================

print("\n=== Mapping complete ===")
print("Total MERFISH cells:", len(cells))
print("Reflected cells:", reflected.sum())
print("Non-reflected cells:", (~reflected).sum())

print("\nMERFISH cells per mouse:")
print(cells.groupby("mouse_name").size())

print("\nFolded coordinate ranges (mm):")
print(pd.DataFrame(
    points,
    columns=["AP", "DV", "ML"]
).describe())

print("\nMesh coordinate ranges (mm):")
print(pd.DataFrame(
    vertices,
    columns=["AP", "DV", "ML"]
).describe())

print("\nSaved results to:")
print(OUTPUT)
