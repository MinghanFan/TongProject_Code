from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

# Paths
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "Su"

csv_file = DATA / "fig_3c_source_data.csv"
h5ad_file = DATA / "adata_mer_subset_2_2k.h5ad"
mesh_file = DATA / "core_mesh.obj"

# --------------------------------------------------
# 1. Check input files
# --------------------------------------------------

print("\n=== Input files ===")

for file in [csv_file, h5ad_file, mesh_file]:
    if not file.exists():
        raise FileNotFoundError(file)

    print(f"{file.name}: {file.stat().st_size / 1e6:.2f} MB")

# --------------------------------------------------
# 2. Inspect MERFISH dataset
# --------------------------------------------------

adata = ad.read_h5ad(h5ad_file)

print("\n=== MERFISH dataset ===")
print(adata)

print("\nObservation columns:")
print(adata.obs.columns.tolist())

print("\nSpatial metadata keys:")
print(list(adata.obsm.keys()))

print("\nFirst five cell IDs:")
print(adata.obs_names[:5].tolist())

spatial = np.asarray(adata.obsm["spatial"])

print("\nSpatial coordinate shape:", spatial.shape)

if spatial.ndim != 2 or spatial.shape[1] != 3:
    raise ValueError("Unexpected spatial coordinate shape")

original_coords = pd.DataFrame(
    spatial,
    index=adata.obs_names.astype(str),
    columns=["AP", "DV", "ML"]
)

print("\nOriginal coordinates:")
print(original_coords.head())

print("\nCoordinate statistics:")
print(original_coords.describe())

# --------------------------------------------------
# 3. Apply Su's original filtering
# --------------------------------------------------

filtered_coords = original_coords[
    original_coords["DV"] <= 220
].copy()

print("\n=== Authors' filtering ===")
print("Original cell count:", len(original_coords))
print("Removed cells:", len(original_coords) - len(filtered_coords))
print("Remaining cells:", len(filtered_coords))

# --------------------------------------------------
# 4. Inspect Figure 3c source data
# --------------------------------------------------

fig3c = pd.read_csv(csv_file, index_col=0, dtype=str)
fig3c.index = fig3c.index.astype(str)

print("\n=== Figure 3c source data ===")
print("Shape:", fig3c.shape)
print("Columns:", fig3c.columns.tolist())
print(fig3c.head())

scores = pd.to_numeric(
    fig3c["pseudocluster_imputed"],
    errors="raise"
)

print("\nPseudospace statistics:")
print(scores.describe())

print("Missing scores:", scores.isna().sum())

# --------------------------------------------------
# 5. Verify cell ID correspondence
# --------------------------------------------------

print("\n=== Cell ID verification ===")

print("Unique MERFISH IDs:",
      filtered_coords.index.is_unique)

print("Unique CSV IDs:",
      fig3c.index.is_unique)

common_ids = filtered_coords.index.intersection(fig3c.index)

print("Matched cell IDs:", len(common_ids))
print("Filtered MERFISH cells:", len(filtered_coords))
print("Figure 3c cells:", len(fig3c))

missing_csv = filtered_coords.index.difference(fig3c.index)
missing_h5ad = fig3c.index.difference(filtered_coords.index)

print("MERFISH IDs missing from CSV:", len(missing_csv))
print("CSV IDs missing from MERFISH:", len(missing_h5ad))

# --------------------------------------------------
# 6. Inspect original mesh coordinates
# --------------------------------------------------

vertices = []

with mesh_file.open() as f:
    for line in f:
        if line.startswith("v "):
            vertices.append(
                [float(x) for x in line.split()[1:4]]
            )

vertices = np.asarray(vertices)

print("\n=== Su LC mesh ===")
print("Vertex count:", len(vertices))

print("\nRaw OBJ coordinate ranges:")
print(pd.DataFrame(
    vertices, columns=["X", "Y", "Z"]
).describe())

# Apply the authors' transformation
mesh_coords = vertices[:, [1, 2, 0]] / 25

print("\nTransformed mesh coordinate ranges:")
print(pd.DataFrame(
    mesh_coords, columns=["AP", "DV", "ML"]
).describe())

print("\n=== Inspection complete ===")
