"""
Quick inspector for adata_xe_meso_final_head_cut.h5ad

Opens the file in backed ('r') mode so the ~980 MB expression matrix is
NOT loaded into RAM, then prints a compact sample of everything useful:
shape, obs/var columns + heads, obsm/layers/uns/obsp keys, and a peek at X.

Run:  python inspect_h5ad.py
"""

import anndata as ad
import pandas as pd
import numpy as np
from scipy.sparse import issparse

# Show all columns when printing heads
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

FILE = "Simulated_dataset/adata_xe_meso_final_head_cut.h5ad"

# 1. Open backed (read-only). Heavy .X stays on disk.
adata = ad.read_h5ad(FILE, backed="r")

print("=" * 70)
print("OBJECT OVERVIEW")
print("=" * 70)
print(adata)                      # full structure summary
print(f"\nShape: {adata.n_obs} cells x {adata.n_vars} genes")

# 2. Cell metadata (obs)
print("\n" + "=" * 70)
print("CELL METADATA COLUMNS (obs)")
print("=" * 70)
print(list(adata.obs.columns))

print("\n--- SAMPLE OF CELL METADATA (first 5 rows) ---")
print(adata.obs.head())

# 3. Gene metadata (var)
print("\n" + "=" * 70)
print("GENE METADATA COLUMNS (var)")
print("=" * 70)
print(list(adata.var.columns))

print("\n--- SAMPLE OF GENE METADATA (first 5 rows) ---")
print(adata.var.head())

# 4. Embeddings / layers / unstructured / pairwise
print("\n" + "=" * 70)
print("OTHER SLOTS")
print("=" * 70)
print("obsm  (embeddings/coords):", list(adata.obsm.keys()))
print("varm                      :", list(adata.varm.keys()))
print("layers                    :", list(adata.layers.keys()))
print("obsp  (pairwise, e.g. graphs):", list(adata.obsp.keys()))
print("uns   (unstructured)      :", list(adata.uns.keys()))

# 5. Peek at the expression matrix X (small slice only -> loads just this block)
print("\n" + "=" * 70)
print("EXPRESSION MATRIX X (5 cells x 5 genes slice)")
print("=" * 70)
x_slice = adata[:5, :5].to_memory().X
try:
    x_slice = x_slice.toarray()   # sparse -> dense for display
except AttributeError:
    pass                          # already dense
print("dtype:", x_slice.dtype)
print(x_slice)

# 6. Cell-type composition
print("\n" + "=" * 70)
print("CELL-TYPE COMPOSITION (celltype_trans)")
print("=" * 70)
vc = adata.obs["celltype_trans"].value_counts()
comp = pd.DataFrame({"n_cells": vc, "percent": (100 * vc / adata.n_obs).round(2)})
print(comp)
print(f"\n# distinct cell types: {vc.size}")
print(
    "median label confidence (celltype_trans_prob): "
    f"{adata.obs['celltype_trans_prob'].median():.3f}"
)

# 7. Spatial coordinate ranges
print("\n" + "=" * 70)
print("SPATIAL COORDINATE RANGES")
print("=" * 70)
coords = adata.obs[["x_centroid", "y_centroid"]].describe().loc[["min", "max", "mean"]]
print(coords.round(2))
sp = np.asarray(adata.obsm["spatial"])
print(
    f"\nobsm['spatial'] shape {sp.shape}: "
    f"x [{sp[:, 0].min():.1f}, {sp[:, 0].max():.1f}], "
    f"y [{sp[:, 1].min():.1f}, {sp[:, 1].max():.1f}]"
)

# 8. Per-cell total counts & genes detected (loads only .X, sparse counts)
print("\n" + "=" * 70)
print("PER-CELL TOTAL COUNTS & GENES DETECTED")
print("=" * 70)
X = adata.X[:]                                   # read full count matrix (X only)
if issparse(X):
    total_counts = np.asarray(X.sum(axis=1)).ravel()
    n_genes = X.getnnz(axis=1)
else:
    total_counts = np.asarray(X).sum(axis=1).ravel()
    n_genes = (np.asarray(X) > 0).sum(axis=1)

summary = pd.DataFrame({"total_counts": total_counts, "n_genes_by_counts": n_genes})
print(summary.describe(percentiles=[0.25, 0.5, 0.75]).round(2))
print(f"\nTotal transcripts in dataset: {int(total_counts.sum()):,}")