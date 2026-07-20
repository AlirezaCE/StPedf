"""
Plot spatial coordinates (x_centroid, y_centroid) colored by celltype_trans
and save to PNG. This is the physical tissue layout, not the UMAP.

Reads the file backed so the count matrix stays on disk; only obs is needed.

Run:  python plot_spatial.py
Output: spatial_celltype.png
"""

import anndata as ad
import numpy as np
import matplotlib

matplotlib.use("Agg")          # headless: render straight to file, no window
import matplotlib.pyplot as plt

FILE = "Simulated_dataset/adata_xe_meso_final_head_cut.h5ad"
OUT = "spatial_celltype.png"
COLOR_KEY = "celltype_trans"

adata = ad.read_h5ad(FILE, backed="r")

x = np.asarray(adata.obs["x_centroid"])
y = np.asarray(adata.obs["y_centroid"])
labels = adata.obs[COLOR_KEY].astype("category")

# Order categories by abundance so the legend reads big -> small
order = labels.value_counts().index.tolist()
cats = [c for c in order if c in labels.cat.categories]

# Distinct color per category (tab20 gives up to 20 well-separated colors)
cmap = plt.get_cmap("tab20")
colors = {c: cmap(i % 20) for i, c in enumerate(cats)}

fig, ax = plt.subplots(figsize=(11, 10))
codes = labels.values
for c in cats:
    m = codes == c
    ax.scatter(
        x[m], y[m],
        s=6, linewidths=0, alpha=0.9, rasterized=True,
        color=colors[c], label=f"{c} ({int(m.sum()):,})",
    )

ax.set_xlabel("x_centroid (px)")
ax.set_ylabel("y_centroid (px)")
ax.set_title(f"Spatial layout colored by {COLOR_KEY}  (n={adata.n_obs:,} cells)")
ax.set_aspect("equal")         # physical coordinates -> keep true proportions
ax.invert_yaxis()              # image convention: y increases downward

leg = ax.legend(
    markerscale=5, frameon=False, fontsize=9,
    loc="center left", bbox_to_anchor=(1.0, 0.5), title=COLOR_KEY,
)

fig.tight_layout()
fig.savefig(OUT, dpi=300, bbox_inches="tight")
print(f"Saved {OUT}  ({len(x):,} cells, {len(cats)} cell types)")