"""
Plot the stored UMAP (obsm['X_umap']) colored by celltype_trans and save to PNG.

Reads the file backed so the count matrix stays on disk; only obs + the UMAP
coordinates are needed for plotting.

Run:  python plot_umap.py
Output: umap_celltype.png
"""

import anndata as ad
import numpy as np
import matplotlib

matplotlib.use("Agg")          # headless: render straight to file, no window
import matplotlib.pyplot as plt

FILE = "Simulated_dataset/adata_xe_meso_final_head_cut.h5ad"
OUT = "umap_celltype.png"
COLOR_KEY = "celltype_trans"

adata = ad.read_h5ad(FILE, backed="r")

umap = np.asarray(adata.obsm["X_umap"])
labels = adata.obs[COLOR_KEY].astype("category")
cats = list(labels.cat.categories)

# Order categories by abundance so the legend reads big -> small
order = labels.value_counts().index.tolist()
cats = [c for c in order if c in cats]

# Distinct color per category (tab20 gives up to 20 well-separated colors)
cmap = plt.get_cmap("tab20")
colors = {c: cmap(i % 20) for i, c in enumerate(cats)}

fig, ax = plt.subplots(figsize=(10, 9))
codes = labels.values
for c in cats:
    m = codes == c
    ax.scatter(
        umap[m, 0], umap[m, 1],
        s=2, linewidths=0, alpha=0.7,
        color=colors[c], label=f"{c} ({int(m.sum()):,})",
    )

ax.set_xlabel("UMAP1")
ax.set_ylabel("UMAP2")
ax.set_title(f"UMAP colored by {COLOR_KEY}  (n={adata.n_obs:,} cells)")
ax.set_xticks([])
ax.set_yticks([])
for spine in ax.spines.values():
    spine.set_visible(False)

leg = ax.legend(
    markerscale=5, frameon=False, fontsize=9,
    loc="center left", bbox_to_anchor=(1.0, 0.5), title=COLOR_KEY,
)

fig.tight_layout()
fig.savefig(OUT, dpi=200, bbox_inches="tight")
print(f"Saved {OUT}  ({umap.shape[0]:,} cells, {len(cats)} cell types)")
