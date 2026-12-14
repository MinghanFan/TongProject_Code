
from pathlib import Path

import numpy as np
import pandas as pd
import trimesh
import plotly.graph_objects as go
import matplotlib.pyplot as plt

# ==================================================
# Configuration
# ==================================================

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent

DATA = ROOT / "data" / "Su"
TABLES = PROJECT / "LC_analysis" / "results" / "tables"

OUTPUT = ROOT / "results" / "PNN_intensity"
OUTPUT.mkdir(parents=True, exist_ok=True)

MIDLINE = 227.5106275 * 0.025

MICE = [
    "AL1A", "CC1A", "CC1B", "CC2B",
    "CC3A", "CC4A", "CC4B"
]

EXCLUDED_SLICE = "CC1B_139_B1_2"

# ==================================================
# 1. Load existing PNN data
# ==================================================

cells = pd.read_csv(TABLES / "LC_PNN_cells.csv")
norm = pd.read_csv(TABLES / "LC_normalization.csv")

print("\n=== Original PNN data ===")
print("Total records:", len(cells))
print("\nMatching status:")
print(cells["match_status"].value_counts(dropna=False))

# Retain the validated cohort and slice exclusion
cells = cells[
    cells["mouse"].isin(MICE)
    & (cells["slice"] != EXCLUDED_SLICE)
].copy()

# Retain successfully matched PNNs
cells = cells[
    cells["match_status"].astype(str)
    .str.strip().str.lower().eq("matched")
].copy()

required = [
    "ap_mm_mesh",
    "dv_mm",
    "ml_mesh_mm",
    "pnn_intensity_original"
]

cells[required] = cells[required].apply(
    pd.to_numeric, errors="coerce"
)

cells = cells[
    np.isfinite(cells[required]).all(axis=1)
].copy()

# ==================================================
# 2. Normalize individual PNN intensity
# ==================================================

cells = cells.merge(
    norm[["mouse", "brain_pnn_intensity"]],
    on="mouse",
    how="left",
    validate="many_to_one"
)

assert np.isfinite(cells["brain_pnn_intensity"]).all()
assert (cells["brain_pnn_intensity"] > 0).all()

cells["pnn_intensity_normalized"] = (
    cells["pnn_intensity_original"]
    / cells["brain_pnn_intensity"]
)

# ==================================================
# 3. Use the same coordinate system as Su
# ==================================================

cells["AP_mm"] = cells["ap_mm_mesh"]
cells["DV_mm"] = cells["dv_mm"]
cells["ML_mm"] = cells["ml_mesh_mm"]

cells["reflected"] = cells["ML_mm"] > MIDLINE

cells["ML_folded_mm"] = np.where(
    cells["reflected"],
    2 * MIDLINE - cells["ML_mm"],
    cells["ML_mm"]
)

# Check the previous reflection convention
old_distance = np.abs(cells["ML_mm"] - 5.7)

print("\n=== Previous reflection check ===")
print(
    "Maximum difference from |ML - 5.7| (mm):",
    np.max(
        np.abs(
            cells["ml_reflected_mm"] - old_distance
        )
    )
)

# Preserve original and newly calculated coordinates
cells.to_csv(
    OUTPUT / "PNN_intensity_CCF.csv",
    index=False
)

# ==================================================
# 4. Load Su's LC core mesh
# ==================================================

mesh = trimesh.load(
    DATA / "core_mesh.obj",
    force="mesh",
    process=False
)

# OBJ order -> AP, DV, ML, in mm
vertices = np.asarray(mesh.vertices)[:, [1, 2, 0]]
vertices = vertices / 1000

faces = np.asarray(mesh.faces)

points = cells[
    ["AP_mm", "DV_mm", "ML_folded_mm"]
].to_numpy()

intensity = cells[
    "pnn_intensity_normalized"
].to_numpy()

if len(points) == 0:
    raise ValueError("No valid PNNs remaining.")

vmin = 0
vmax = float(intensity.max())

# ==================================================
# 5. Interactive 3D visualization
# ==================================================

fig = go.Figure()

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

fig.add_trace(go.Scatter3d(
    x=points[:, 0],
    y=points[:, 2],
    z=points[:, 1],
    mode="markers",
    name="Detected PNNs",
    marker=dict(
        size=4,
        color=intensity,
        colorscale="Viridis",
        cmin=vmin,
        cmax=vmax,
        opacity=0.9,
        colorbar=dict(
            title="Relative PNN intensity"
        )
    ),
    text=cells["mouse"] + " | " + cells["slice"],
    customdata=intensity,
    hovertemplate=(
        "%{text}<br>"
        "AP: %{x:.3f} mm<br>"
        "ML: %{y:.3f} mm<br>"
        "DV: %{z:.3f} mm<br>"
        "Relative intensity: %{customdata:.3f}"
        "<extra></extra>"
    )
))

fig.update_layout(
    title="Su LC — PNN Intensity Across Seven Mice",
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
    OUTPUT / "LC_PNN_intensity_3D.html"
)

# ==================================================
# 6. Sagittal and coronal projections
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
        c=intensity,
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
        s=18,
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
    label="Whole-brain-relative PNN intensity",
    shrink=0.7
)

fig2.suptitle(
    "Su LC — PNN Intensity Across Seven Mice"
)

fig2.savefig(
    OUTPUT / "LC_PNN_intensity_projections.png",
    dpi=300
)

fig2.savefig(
    OUTPUT / "LC_PNN_intensity_projections.pdf"
)

plt.close(fig2)

# ==================================================
# 7. Report
# ==================================================

print("\n=== Mapping complete ===")
print("Valid PNNs:", len(cells))
print("Reflected PNNs:", cells["reflected"].sum())

print("\nPNNs per mouse:")
print(cells.groupby("mouse").size())

print("\nOriginal intensity:")
print(cells["pnn_intensity_original"].describe())

print("\nNormalized intensity:")
print(cells["pnn_intensity_normalized"].describe())

print("\nMean normalized intensity per mouse:")
print(
    cells.groupby("mouse")[
        "pnn_intensity_normalized"
    ].mean()
)

print("\nFolded coordinate ranges (mm):")
print(pd.DataFrame(
    points,
    columns=["AP", "DV", "ML"]
).describe())

print("\nSaved results to:")
print(OUTPUT)
