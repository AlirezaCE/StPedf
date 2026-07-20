# StPedf

**Cell Trajectory Inference of Spatial Transcriptomics via Spatial Proximity Embedding and Spatial Density-adaptive Fusion**

StPedf is a Python framework for reconstructing **cellular trajectories, pseudotime, and velocity vector fields** from spatial transcriptomics (ST) data — data in which every cell or spot carries both a gene-expression profile *and* a physical `(x, y)` location in the tissue. StPedf couples a graph-based deep embedding of that spatial neighborhood structure with a density-adaptive optimal-transport transition model, and turns the result into a continuous dynamical picture of how cells move and differentiate across tissue architecture.

The name encodes the two core ideas:

- **SP**atial **E**mbedding — *Spatial Proximity Embedding*: a graph autoencoder that fuses expression with spatial adjacency into a single latent representation.
- **D**ensity-adaptive **F**usion: an optimal-transport transition matrix whose per-cell balance between *expression distance* and *spatial distance* adapts to the local cell density and to how reliable each region is.

---

## Table of contents

1. [What StPedf does](#-what-stpedf-does)
2. [Method overview](#-method-overview)
3. [Repository layout](#-repository-layout)
4. [Installation](#-installation)
5. [Data preparation](#-data-preparation)
6. [End-to-end usage example](#-end-to-end-usage-example)
7. [Module & API reference](#-module--api-reference)
8. [Tutorials](#-tutorials)
9. [Tips & troubleshooting](#-tips--troubleshooting)
10. [Citation & acknowledgements](#-citation--acknowledgements)

---

## 🔬 What StPedf does

Given an ST dataset (e.g. Visium, Stereo-seq, MERFISH, or simulated spots), StPedf answers questions such as:

- **Where does a biological process start and where does it flow?** — pseudotime ordering rooted at a chosen origin cell type or cluster.
- **In which spatial direction are cells moving/differentiating?** — a smooth velocity vector field overlaid on the tissue, visualized as streamlines.
- **What is the most probable route between two cell states?** — least-action paths (LAP) through the reconstructed vector field.
- **Which genes drive the trajectory?** — pseudotime-ordered gene dynamics fit with GAMs, plus gene-regulation modeling.

It is built on the standard single-cell/spatial Python stack (`scanpy`, `anndata`, `squidpy`) and adds `PyTorch` for the embedding model, `POT` for optimal transport, and `gudhi` for topological graph construction.

---

## 🧠 Method overview

The pipeline has four conceptual stages. The first two are what make StPedf distinct; the last two turn the learned structure into trajectories.

### 1. Spatial graph construction
A neighbor graph over spots is built from the spatial coordinates using one of three modes:

| Mode | How | When to use |
|------|-----|-------------|
| `AlphaComplex` (default) | Topological α-complex (via **gudhi**), pruned by a KNN-estimated distance cutoff | Irregular / non-grid geometries; adapts to local shape |
| `KNN` | Symmetric *k*-nearest-neighbor graph over spatial coordinates | Simple, uniform sampling |
| `Distance` | Connect all spots within a fixed radius `dmax` | When a physical interaction radius is known |

The graph is symmetric-normalized (`D^{-1/2} (A+I) D^{-1/2}`) for the GCN, and a raw adjacency label matrix is kept for the reconstruction objective.

### 2. Spatial Proximity Embedding (the StPedf model)
A **graph autoencoder** learns a latent embedding `z` per spot that respects both expression similarity and spatial adjacency. Architecturally it fuses three branches:

- **Feature autoencoder** — an MLP encoder over the (PCA-reduced) expression matrix.
- **Variational GCN branch** — two-layer graph convolution producing `μ` and `logvar`, reparameterized into a graph-aware latent `gnn_z` (a VGAE-style branch with an inner-product edge decoder).
- **Masked self-supervision** — 80% of node features are masked with a learnable token and reconstructed under a scaled-cosine error (`sce_loss`, in the spirit of GraphMAE), which sharpens the representation.

The final latent is the concatenation `z = [feat_x ‖ gnn_z]`. A **Deep Embedded Clustering (DEC)** head can be trained jointly (`train_with_dec`) so the embedding is simultaneously cluster-friendly. The composite loss is a weighted sum of reconstruction, GCN/edge, self-supervised, and (optionally) DEC-KL terms.

### 3. Density-adaptive fusion → transition matrix
This is the "**Pedf**" contribution. StPedf builds a cell→cell transition matrix by **optimal transport (Sinkhorn)** over a *fused* cost that blends two distances per cell `i`:

```
M[i, j] = α_i · spatial_dist[i, j]  +  (1 − α_i) · embedding_dist[i, j]
```

The key is that **`α_i` is not constant** — it adapts to *local cell density* (via a Gaussian KDE over coordinates):

- **Dense regions** → smaller `α` → trust *expression* more (many neighbors already pin down the geometry).
- **Sparse regions** → larger `α` → trust *space* more (expression alone is noisier there).

Two variants are provided:
- `construct_adaptive_transition_matrix` — the plain density-adaptive fusion.
- `construct_protected_adaptive_transition_matrix` — additionally identifies **low-confidence regions** (tissue **edges**, **holes**, and spots with poor KNN **reliability**) and clamps them to a fixed *protected* `α`, so degenerate boundary geometry can't dominate the transport.

### 4. Trajectory inference from the transition matrix
With the transition matrix in `adata.obsp`:

- **Pseudotime** is computed by diffusing from user-selected start cells (`set_start_cells` → `get_ptime`). An alternative diffusion-pseudotime map (PAGA + DPT) is also available directly on the embedding (`StPedf.pseudo_Spatiotemporal_Map`).
- **Velocity** per spot is estimated from neighbor transitions and projected to a grid (`get_velocity`, `get_velocity_grid`).
- **A continuous vector field** is reconstructed from the sparse velocities via vector-valued kernel regression (`VectorField` / `SparseVFC`), yielding a differentiable field with an analytic Jacobian.
- **Least-action paths** trace the most probable route between states through that field (`least_action`, `plot_least_action_path`).
- **Gene dynamics** along pseudotime are fit with GAMs and visualized (`ptime_gene_GAM`, `plot_trajectory_gene_heatmap`), with further gene-regulation analysis in `gene_regulation.py` / `analysis.py`.

---

## 📂 Repository layout

```
StPedf/
├── README.md
├── environment.yml / environment.txt    # conda environment specs
├── example.ipynb                         # ⭐ full pipeline on the simulated data
│
├── StPedf/                               # ① Spatial Proximity Embedding (deep model)
│   ├── __init__.py
│   ├── StPedf_model.py                   #   StPedf training wrapper + pSM map + plotting
│   ├── StPedf_module.py                  #   nn.Module: GCN autoencoder, VGAE, DEC, sce_loss
│   ├── graph_func.py                     #   spatial graph construction & normalization
│   ├── clustering_func.py                #   mclust / leiden / louvain helpers
│   └── utils_func.py                     #   preprocessing (HVG, PCA), fix_seed
│
├── TI/                                   # ② Trajectory Inference toolkit
│   └── single_time/
│       ├── __init__.py
│       ├── transition.py                 #   ⭐ density-adaptive OT transition matrices
│       ├── velocity.py                   #   start cells, OT, pseudotime, velocity, grid
│       ├── vectorfield.py                #   continuous vector field (SparseVFC), Jacobian
│       ├── lap.py                        #   least-action paths
│       ├── Pgene.py                      #   pseudotime gene dynamics (GAM) + heatmaps
│       ├── gene_regulation.py            #   gene-regulation Trainer
│       ├── analysis.py                   #   windowed GLM / single-gene analysis
│       └── utils.py                      #   nearest_neighbors, kmeans_centers
│
├── Simulated_dataset/                    # 4 synthetic datasets with ground truth
│   ├── Simulated_dataset_1..4/
│   │   ├── simulated_expression.csv      #   genes × cells expression
│   │   ├── simulated_input.csv           #   metadata (coords, cell type, ground-truth time)
│   │   ├── full_simulation_data_with_noise.csv
│   │   └── metrics.csv
│
└── Tutorial/
    ├── 1.axolotl_brain_injury_D15_trajectory_analysis.ipynb   # Axolotl brain regeneration
    └── 2.DLPFC151673.ipynb                                    # Human cortical layers (DLPFC)
```

---

## 📦 Installation

### 1. Create and activate a conda environment
Python 3.9 is recommended:

```bash
conda create -n StPedf python=3.9
conda activate StPedf
```

### 2. Install PyTorch
StPedf targets **PyTorch 2.0.1**. Pick the build that matches your system from the
[official PyTorch site](https://pytorch.org/get-started/previous-versions/).

**CUDA 11.8:**
```bash
conda install pytorch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 pytorch-cuda=11.8 -c pytorch -c nvidia
```

**CPU-only:**
```bash
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2
```

### 3. Install the remaining dependencies

```bash
pip install -r requirements.txt
```

<details>
<summary><b>requirements.txt contents</b></summary>

```
anndata==0.9.1
scanpy==1.9.3
pandas==2.2.3
numpy==1.26.4
scipy==1.11.4
scikit-learn==1.2.2
matplotlib==3.7.1
seaborn==0.12.2
igraph==0.11.8
harmonypy==0.0.10
umap-learn==0.5.7
squidpy==1.6.1
spatialdata==0.2.5
gseapy==1.1.9
plotly==6.1.0
tqdm==4.65.0
pillow==11.2.1
scikit-image==0.25.2
h5py==3.13.0
nbsphinx==0.9.3
sphinx==7.2.6
sphinx-hoverxref==1.3.0
sphinx-rtd-theme==3.1.0
sphinx-gallery
pygam==0.10.1
statsmodels==0.14.6
ipywidgets==8.1.8
POT==0.9.6
gudhi==3.11.0
```
</details>

You can also recreate the full environment from the provided spec:

```bash
conda env create -f environment.yml
conda activate StPedf
```

> **Note on `mclust`:** `clustering_func.mclust_R` calls the R **mclust** package through `rpy2`. It is only needed if you use `mclust` clustering; the default Leiden/Louvain paths and the trajectory pipeline do not require R.

---

## 📥 Data preparation

The repository ships the **simulated datasets** under `Simulated_dataset/`, which are enough to run `example.ipynb` end-to-end. The real datasets are distributed separately due to size:

**1. Axolotl brain regeneration & DLPFC** — Baidu Netdisk
- Folder: `StPedf_data`
- Link: `https://pan.baidu.com/s/1oOV0vwgRD8gvk9BohfER1A?pwd=z556`

**2. ICC (intrahepatic cholangiocarcinoma) primary-tumor ST** — CNGBdb
- Accession: `CNP0002199`

Each spot-level dataset must ultimately become an `AnnData` object with:
- `adata.X` — expression matrix (cells × genes),
- `adata.obsm['spatial']` — an `(n_cells, 2)` array of coordinates,
- optional `adata.obs['cluster']` / cell-type labels used to pick trajectory roots.

---

## 🚀 End-to-end usage example

The canonical walkthrough is [`example.ipynb`](example.ipynb). Below is the same pipeline condensed into a single script (mirroring the notebook on `Simulated_dataset_2`).

```python
import warnings; warnings.filterwarnings("ignore")
import collections, collections.abc
collections.Iterable = collections.abc.Iterable      # compat shim for Py 3.10+

import numpy as np, pandas as pd, scanpy as sc
import torch, matplotlib.pyplot as plt, seaborn as sns
from anndata import AnnData

import StPedf                                          # ① embedding package
import TI as spt                                       # ② trajectory package
from TI.single_time import construct_adaptive_transition_matrix

StPedf.fix_seed(2025)                                  # full reproducibility

# ── 1. Load data into AnnData ────────────────────────────────────────────
exp  = pd.read_csv("Simulated_dataset/Simulated_dataset_2/simulated_expression.csv", index_col=0)
meta = pd.read_csv("Simulated_dataset/Simulated_dataset_2/simulated_input.csv",      index_col=0)

adata = AnnData(exp.T)                                 # cells as rows → transpose
adata.obs = adata.obs.join(meta)
adata.obsm['spatial'] = adata.obs[['x', 'y']].values
adata.obs['cluster']  = adata.obs['Cell_Type'].astype('category')

# ── 2. Preprocess ────────────────────────────────────────────────────────
sc.pp.filter_genes(adata, min_cells=10)
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
adata.layers['count'] = adata.X.copy()
sc.pp.highly_variable_genes(adata, flavor="seurat_v3", layer='count', n_top_genes=90)
adata = adata[:, adata.var['highly_variable']]
sc.pp.scale(adata)
sc.pp.pca(adata, n_comps=50)

# ── 3. Spatial graph (AlphaComplex) ──────────────────────────────────────
graph_dict = StPedf.graph_construction(adata, 12, mode='AlphaComplex', alpha_n_neighbors=30)

# ── 4. Train the Spatial Proximity Embedding ─────────────────────────────
device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
net = StPedf.StPedf(adata.obsm['X_pca'], graph_dict, mode='clustering', device=device)
net.train_with_dec(N=500)                              # or net.train_without_dec(N=500)
adata.obsm['StPedf'], *_ = net.process()               # latent embedding → obsm

# ── 5. Density-adaptive transition matrix ────────────────────────────────
trans = construct_adaptive_transition_matrix(
    adata, StPedf_key='StPedf', spatial_key='spatial',
    reg=0.45, base_alpha=0.5, alpha_range=(0.71, 1.0), spot_size=50,
)
adata.obsp['trans'] = trans

# ── 6. Pseudotime rooted at cell type 'A' ────────────────────────────────
start_cells = spt.set_start_cells(adata, select_way='cell_type',
                                  cell_type='A', n_neigh=30, basis='spatial')
adata.obs['ptime'] = spt.get_ptime(adata, start_cells=start_cells)

# ── 7. Velocity field + streamlines ──────────────────────────────────────
adata.obsm['X_spatial'] = adata.obsm['spatial']
adata.uns['E_grid'], adata.uns['V_grid'] = spt.get_velocity(adata, basis='spatial', n_neigh_pos=50)
VecFld = spt.VectorField(adata, basis='spatial', velocity_key='velocity_spatial',
                         n_neighbors=80, smooth=1.2)

fig, ax = plt.subplots(figsize=(6, 6))
sc.pl.embedding(adata, basis='spatial', color='cluster', ax=ax, show=False,
                frameon=False, size=150, alpha=0.8, palette='tab20b')
ax.streamplot(adata.uns['E_grid'][0], adata.uns['E_grid'][1],
              adata.uns['V_grid'][0], adata.uns['V_grid'][1],
              density=1.8, color='black', linewidth=2.5, arrowsize=1.5)
plt.show()
```

The notebook additionally **evaluates** the inferred pseudotime against the simulated ground-truth time (e.g. Spearman/Kendall correlation) to validate the run.

---

## 📚 Module & API reference

### `StPedf` package (spatial embedding)

| Symbol | Signature (key args) | Purpose |
|--------|----------------------|---------|
| `graph_construction` | `(adata, n=6, dmax=50, mode='AlphaComplex', alpha_n_neighbors=10)` | Build the spatial graph; returns `{adj_norm, adj_label, norm_value}`. |
| `combine_graph_dict` | `(dict_1, dict_2)` | Block-diagonally merge two graph dicts (multi-sample). |
| `StPedf` | `(X, graph_dict, rec_w=10, gcn_w=0.1, self_w=1, dec_kl_w=1, mode='clustering', device='cpu')` | Model wrapper. `mode ∈ {'clustering','imputation'}`. |
| `StPedf.train_without_dec` | `(epochs=200, lr=0.01, decay=0.01, N=1)` | Train the autoencoder + GCN + self-supervised losses. |
| `StPedf.train_with_dec` | `(epochs=200, dec_interval=20, dec_tol=0.0, N=1)` | Pretrain, then jointly optimize the DEC clustering head. |
| `StPedf.process` | `()` | Returns `(latent_z, q, feat_x, gnn_z, reconstructed_adj)`; the latent is the embedding you store in `obsm`. |
| `StPedf.recon` | `()` | Standardized reconstruction of the feature matrix (imputation). |
| `StPedf.save_model` / `load_model` | `(path)` | Checkpoint I/O. |
| `StPedf.pseudo_Spatiotemporal_Map` | `(pSM_values_save_filepath, n_neighbors=20, resolution=1.0)` | Standalone PAGA+DPT pseudotime on the embedding. |
| `StPedf.plot_pSM` | `(...)` | Plot the pseudo-spatiotemporal map in spatial coordinates. |
| `adata_preprocess` | `(adata, min_cells=50, min_counts=10, pca_n_comps=200)` | Filter → normalize → HVG → scale → PCA. |
| `fix_seed` | `(seed)` | Seed Python/NumPy/PyTorch + deterministic cuDNN. |
| `mclust_R` / `leiden` / `louvain` | — | Cluster the learned embedding. |

**Model internals (`StPedf_module.py`):** `StPedf_module` / `StPedf_impute_module` (the `nn.Module`s), `GraphConvolution`, `InnerProductDecoder`, `sce_loss` (scaled-cosine self-supervised loss), `full_block` (Linear→BN→ELU→Dropout). Latent dim = `gcn_hidden2 + feat_hidden2` (default 16 + 16 = 32).

### `TI.single_time` package (trajectory inference)

**Transition matrices — `transition.py`**

| Symbol | Signature (key args) | Purpose |
|--------|----------------------|---------|
| `construct_adaptive_transition_matrix` | `(adata, StPedf_key='StPedf', spatial_key='spatial', reg=0.1, base_alpha=0.5, alpha_range=(0.3,0.7), spot_size=100)` | Density-adaptive OT transition matrix. |
| `construct_protected_adaptive_transition_matrix` | `(adata, ..., protected_alpha=0.4, reliability_k=20, reliability_threshold=0.35, edge_quantile=0.03, hole_neighbor_quantile=0.90, obsp_key='trans', return_cost=False)` | Same, but protects low-confidence edge/hole regions. |
| `compute_density_and_confidence` | `(adata, density_bandwidth=50, reliability_k=20, ...)` | KDE density + KNN reliability + edge/hole/low-confidence masks (written to `adata.obs`). |
| `plot_transition_diagnostics` | `(adata, ...)` | 2×3 panel: density, reliability, adaptive weights, low-confidence & hole masks. |

**Velocity & pseudotime — `velocity.py`**

| Symbol | Signature (key args) | Purpose |
|--------|----------------------|---------|
| `set_start_cells` | `(adata, select_way='cell_type', cell_type=..., n_neigh=30, basis='spatial')` | Choose trajectory root cells. |
| `auto_get_start_cluster` | `(adata, clusters=None)` | Heuristic automatic root selection. |
| `get_ptime` | `(adata, start_cells)` | Diffusion pseudotime from the transition matrix. |
| `get_ot_matrix` | `(adata, data_type, alpha1=1, alpha2=1, random_state=0)` | OT transition probabilities from expression (+ spatial). |
| `get_velocity` | `(adata, basis='spatial', n_neigh_pos=50, ...)` | Per-spot velocity + grid `(E_grid, V_grid)`. |
| `get_velocity_grid` | `(...)` | Project velocities to a regular grid for streamlines. |
| `Lasso` | class | Interactive plotly lasso selection of cells. |

**Vector field — `vectorfield.py`**

| Symbol | Signature (key args) | Purpose |
|--------|----------------------|---------|
| `VectorField` | `(adata, basis='spatial', velocity_key='velocity_spatial', n_neighbors=80, smooth=1.2, ...)` | Fit a continuous, differentiable field via sparse vector-field consensus. |
| `SparseVFC` | `(...)` | The underlying vector-valued RKHS regression solver. |
| `SvcVectorField` / `BaseVectorField` | classes | Field objects with `.train()` and analytic `get_Jacobian()`. |

**Least-action paths — `lap.py`**

| Symbol | Signature (key args) | Purpose |
|--------|----------------------|---------|
| `least_action` | `(...)` | Compute the least-action path(s) between states through the field. |
| `map_cell_to_LAP` | `(adata, basis='spatial', cell_neighbors=150)` | Assign cells to the nearest point on a computed path. |
| `plot_least_action_path` | `(adata, basis='spatial', ax=None, ...)` | Overlay the LAP on the tissue. |

**Gene dynamics — `Pgene.py` / `analysis.py` / `gene_regulation.py`**

| Symbol | Signature (key args) | Purpose |
|--------|----------------------|---------|
| `filter_gene` | `(adata, min_exp_prop, hvg_gene=2000)` | Keep well-expressed / variable genes for trajectory fitting. |
| `ptime_gene_GAM` | `(adata, core_number=3)` | Fit each gene vs. pseudotime with a GAM; return significant genes. |
| `order_trajectory_genes` | `(adata, df_sig_res, cell_number)` | Order genes by where they peak along pseudotime. |
| `plot_trajectory_gene_heatmap` | `(...)` | Heatmap of smoothed gene trends along pseudotime. |
| `plot_trajectory_gene` | `(adata, gene_name, line_width=5, show_cell_type=False, point_size=20)` | Single-gene trend plot. |
| `glm_window` / `one_gene` | `(adata, ...)` | Windowed GLM co-expression analysis around the trajectory. |
| `Trainer` | class | Gene-regulation model training. |

---

## 🧭 Tutorials

Beyond `example.ipynb`, two real-data notebooks are provided under `Tutorial/`:

1. **`1.axolotl_brain_injury_D15_trajectory_analysis.ipynb`** — trajectory of neural regeneration in the axolotl telencephalon 15 days post-injury.
2. **`2.DLPFC151673.ipynb`** — laminar organization of the human dorsolateral prefrontal cortex (DLPFC sample 151673).

Download the corresponding datasets (see [Data preparation](#-data-preparation)) before running them.

---

## 🛠 Tips & troubleshooting

- **`collections.Iterable` AttributeError (Python ≥ 3.10):** add the shim at the top of your script:
  ```python
  import collections, collections.abc
  collections.Iterable = collections.abc.Iterable
  ```
- **Choosing `alpha_range` / `reg`:** larger `α` biases transitions toward spatial locality; larger Sinkhorn `reg` gives smoother (more diffuse) transport. The simulated example uses `alpha_range=(0.71, 1.0)`, `reg=0.45`.
- **Edge/hole artifacts:** if streamlines misbehave at tissue boundaries, switch to `construct_protected_adaptive_transition_matrix` and inspect `plot_transition_diagnostics` to see which spots are flagged low-confidence.
- **`n_top_genes`:** the notebook selects a small HVG set (90) for the compact simulated data; for real datasets 2000 (the `adata_preprocess` default) is typical.
- **Reproducibility:** always call `StPedf.fix_seed(...)` *before* graph construction and training; it also sets `CUBLAS_WORKSPACE_CONFIG` for deterministic CUDA matmuls.
- **CPU vs GPU:** the model runs on CPU (`device='cpu'`) but training is markedly faster on a CUDA 11.8 GPU.

---

## 📖 Citation & acknowledgements

If you use StPedf in your research, please cite the corresponding publication (see the project page / paper).

StPedf builds on ideas and components from the broader spatial-transcriptomics ecosystem — graph autoencoders for ST embedding (SEDR/GraphMAE lineage), optimal transport (`POT`), continuous vector-field reconstruction (sparse VFC / least-action-path formulations), and the `scanpy`/`anndata`/`squidpy` toolchain. We thank the authors of those tools.
