"""Prepare a balanced, spatially representative Xenium subset for StPedf.

The source H5AD is opened in backed mode, so only the selected cells are loaded
into memory. The output contains five skeletal/mesenchymal cell states, raw
count layers, normalized/log expression, highly variable genes, PCA features,
and the aliases required by the StPedf trajectory code.

Run from the repository root:
    python scripts/prepare_meso_lineage_5000.py
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


TARGET_LABELS = (
    "Lateral plate and intermediate mesoderm",
    "Early chondrocytes",
    "Chondrocytes (Atp1a2+)",
    "Chondrocytes (Otor+)",
    "Pre-osteoblasts (Sp7+)",
)
ROOT_CANDIDATE = "Lateral plate and intermediate mesoderm"
LABEL_KEY = "celltype_trans"
SPATIAL_KEY = "spatial"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare a balanced Xenium mesoderm-lineage H5AD for StPedf."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("Simulated_dataset/adata_xe_meso_final_head_cut.h5ad"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("Simulated_dataset/adata_xe_meso_lineage_5000.h5ad"),
    )
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--grid-size", type=int, default=10)
    parser.add_argument("--target-per-type", type=int, default=1000)
    parser.add_argument("--n-hvg", type=int, default=2000)
    parser.add_argument("--n-pcs", type=int, default=50)
    parser.add_argument("--target-sum", type=float, default=1e4)
    parser.add_argument("--compression-level", type=int, default=4)
    parser.add_argument(
        "--force", action="store_true", help="Replace an existing output file."
    )
    return parser.parse_args()


def require_preprocessing_dependencies():
    missing = []
    for module, package in (("scanpy", "scanpy"), ("skmisc", "scikit-misc")):
        try:
            importlib.import_module(module)
        except ImportError:
            missing.append(package)
    if missing:
        packages = " ".join(missing)
        raise RuntimeError(
            "Missing preprocessing dependencies: "
            f"{', '.join(missing)}. Install them with: python -m pip install {packages}"
        )
    import scanpy as sc

    return sc


def validate_source_schema(
    source: ad.AnnData,
    target_labels: Sequence[str] = TARGET_LABELS,
    target_per_type: int = 1000,
    n_hvg: int = 2000,
    n_pcs: int = 50,
) -> dict[str, int]:
    if LABEL_KEY not in source.obs:
        raise ValueError(f"Source obs is missing required column {LABEL_KEY!r}.")
    if SPATIAL_KEY not in source.obsm:
        raise ValueError(f"Source obsm is missing required key {SPATIAL_KEY!r}.")
    for layer in ("spliced", "unspliced"):
        if layer not in source.layers:
            raise ValueError(f"Source layers is missing required layer {layer!r}.")
    if not source.obs_names.is_unique:
        raise ValueError("Source observation names must be unique.")
    if not source.var_names.is_unique:
        raise ValueError("Source variable names must be unique.")

    spatial = np.asarray(source.obsm[SPATIAL_KEY])
    if spatial.ndim != 2 or spatial.shape != (source.n_obs, 2):
        raise ValueError(
            f"obsm[{SPATIAL_KEY!r}] must have shape ({source.n_obs}, 2), "
            f"got {spatial.shape}."
        )
    if not np.isfinite(spatial).all():
        raise ValueError("Spatial coordinates contain non-finite values.")

    available = source.obs[LABEL_KEY].value_counts()
    counts = {label: int(available.get(label, 0)) for label in target_labels}
    undersized = {k: v for k, v in counts.items() if v < target_per_type}
    if undersized:
        maximum = min(counts.values()) if counts else 0
        details = ", ".join(
            f"{label}: requested {target_per_type}, available {count}"
            for label, count in undersized.items()
        )
        raise ValueError(
            f"Target cell types are undersized ({details}). Maximum equal target is "
            f"{maximum} per type ({maximum * len(target_labels)} total cells)."
        )
    if n_hvg <= 0 or n_hvg > source.n_vars:
        raise ValueError(f"n_hvg must be in [1, {source.n_vars}], got {n_hvg}.")
    expected_cells = target_per_type * len(target_labels)
    if n_pcs <= 0 or n_pcs >= min(expected_cells, n_hvg):
        raise ValueError(
            f"n_pcs must be in [1, {min(expected_cells, n_hvg) - 1}], got {n_pcs}."
        )
    return counts


def assign_global_grid(
    spatial: np.ndarray, grid_size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    spatial = np.asarray(spatial, dtype=np.float64)
    if grid_size <= 0:
        raise ValueError("grid_size must be positive.")
    if spatial.ndim != 2 or spatial.shape[1] != 2:
        raise ValueError(f"spatial must have shape (n_cells, 2), got {spatial.shape}.")
    if not np.isfinite(spatial).all():
        raise ValueError("Spatial coordinates contain non-finite values.")

    spatial_min = spatial.min(axis=0)
    spatial_max = spatial.max(axis=0)
    span = spatial_max - spatial_min
    if np.any(span <= 0):
        raise ValueError("Each spatial axis must have a non-zero range.")

    scaled = (spatial - spatial_min) / span
    bins = np.floor(scaled * grid_size).astype(np.int32)
    bins = np.clip(bins, 0, grid_size - 1)
    grid_x = bins[:, 0]
    grid_y = bins[:, 1]
    grid_id = grid_y * grid_size + grid_x
    return grid_x, grid_y, grid_id, spatial_min, spatial_max


def allocate_grid_quotas(
    bin_counts: Mapping[int, int] | pd.Series, target: int
) -> dict[int, int]:
    counts = {int(k): int(v) for k, v in dict(bin_counts).items() if int(v) > 0}
    if target < 0:
        raise ValueError("target must be nonnegative.")
    if target > sum(counts.values()):
        raise ValueError("target exceeds the total bin capacity.")
    if target == 0:
        return {key: 0 for key in sorted(counts)}

    keys = sorted(counts)
    quotas = {key: 0 for key in keys}

    # Protect spatial coverage when the requested sample can represent every bin.
    if len(keys) <= target:
        for key in keys:
            quotas[key] = 1

    remaining = target - sum(quotas.values())
    while remaining > 0:
        capacities = {key: counts[key] - quotas[key] for key in keys}
        active = [key for key in keys if capacities[key] > 0]
        if not active:
            raise RuntimeError("Unable to allocate the requested grid quota.")

        total_capacity = sum(capacities[key] for key in active)
        ideal = {
            key: remaining * capacities[key] / total_capacity for key in active
        }
        floors = {
            key: min(capacities[key], int(np.floor(ideal[key]))) for key in active
        }
        floor_total = sum(floors.values())
        if floor_total:
            for key, value in floors.items():
                quotas[key] += value
            remaining -= floor_total
            continue

        # If every floor is zero, assign one seat by largest remainder.
        key = min(active, key=lambda k: (-ideal[k], k))
        quotas[key] += 1
        remaining -= 1

    if sum(quotas.values()) != target:
        raise RuntimeError("Grid quotas do not sum to the requested target.")
    if any(quotas[key] > counts[key] for key in keys):
        raise RuntimeError("A grid quota exceeds its bin capacity.")
    return quotas


def spatially_stratified_sample(
    labels: Iterable[object],
    grid_ids: np.ndarray,
    target_labels: Sequence[str] = TARGET_LABELS,
    target_per_type: int = 1000,
    seed: int = 2025,
) -> np.ndarray:
    label_values = np.asarray(list(labels), dtype=object)
    grid_ids = np.asarray(grid_ids, dtype=np.int64)
    if label_values.shape[0] != grid_ids.shape[0]:
        raise ValueError("labels and grid_ids must have the same length.")

    selected: list[np.ndarray] = []
    child_seeds = np.random.SeedSequence(seed).spawn(len(target_labels))
    for label, child_seed in zip(target_labels, child_seeds):
        candidates = np.flatnonzero(label_values == label)
        if candidates.size < target_per_type:
            raise ValueError(
                f"{label!r} has {candidates.size} cells; {target_per_type} requested."
            )
        candidate_bins = grid_ids[candidates]
        unique_bins, bin_counts = np.unique(candidate_bins, return_counts=True)
        quotas = allocate_grid_quotas(
            dict(zip(unique_bins.tolist(), bin_counts.tolist())), target_per_type
        )
        rng = np.random.default_rng(child_seed)
        label_selected = []
        for grid_id in sorted(quotas):
            quota = quotas[grid_id]
            if quota == 0:
                continue
            bin_candidates = candidates[candidate_bins == grid_id]
            label_selected.append(rng.choice(bin_candidates, size=quota, replace=False))
        label_selected_array = np.concatenate(label_selected)
        if label_selected_array.size != target_per_type:
            raise RuntimeError(f"Incorrect selected count for {label!r}.")
        selected.append(label_selected_array)

    result = np.concatenate(selected)
    expected = target_per_type * len(target_labels)
    if result.size != expected or np.unique(result).size != expected:
        raise RuntimeError("Selected cells are not unique or have the wrong total.")
    return np.sort(result)


def _as_csr(matrix, name: str) -> sparse.csr_matrix:
    if sparse.issparse(matrix):
        result = matrix.tocsr(copy=True)
    else:
        result = sparse.csr_matrix(np.asarray(matrix))
    if result.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional matrix.")
    return result


def _validate_integer_sparse(matrix: sparse.spmatrix, name: str) -> None:
    if not sparse.issparse(matrix):
        raise ValueError(f"{name} must remain sparse.")
    data = matrix.data
    if not np.isfinite(data).all() or np.any(data < 0):
        raise ValueError(f"{name} contains invalid values.")
    if not np.all(data == np.floor(data)):
        raise ValueError(f"{name} must contain integer-valued counts.")


def build_prepared_anndata(
    selected_source: ad.AnnData,
    source_rows: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    grid_ids: np.ndarray,
    target_labels: Sequence[str] = TARGET_LABELS,
) -> ad.AnnData:
    counts = _as_csr(selected_source.X, "X")
    spliced = _as_csr(selected_source.layers["spliced"], "spliced")
    unspliced = _as_csr(selected_source.layers["unspliced"], "unspliced")
    for name, matrix in (
        ("counts", counts),
        ("spliced", spliced),
        ("unspliced", unspliced),
    ):
        _validate_integer_sparse(matrix, name)
    if counts.shape != spliced.shape or counts.shape != unspliced.shape:
        raise ValueError("X, spliced, and unspliced must have identical shapes.")
    if (counts != spliced + unspliced).nnz:
        raise ValueError("Source X does not equal spliced + unspliced.")
    if np.any(np.asarray(counts.sum(axis=1)).ravel() == 0):
        raise ValueError("Selected data contains zero-count cells.")

    obs = selected_source.obs.copy()
    obs["source_row"] = source_rows
    obs["sampling_grid_x"] = grid_x[source_rows]
    obs["sampling_grid_y"] = grid_y[source_rows]
    obs["sampling_grid_id"] = grid_ids[source_rows]
    obs[LABEL_KEY] = pd.Categorical(
        obs[LABEL_KEY].astype(str), categories=list(target_labels), ordered=True
    )
    obs["cluster"] = obs[LABEL_KEY].copy()

    prepared = ad.AnnData(
        X=counts.astype(np.float32),
        obs=obs,
        var=selected_source.var.copy(),
    )
    prepared.layers["counts"] = counts
    prepared.layers["spliced"] = spliced
    prepared.layers["unspliced"] = unspliced

    spatial = np.asarray(selected_source.obsm[SPATIAL_KEY], dtype=np.float64)
    prepared.obsm[SPATIAL_KEY] = spatial
    prepared.obsm["X_spatial"] = spatial.copy()
    if "X_umap" in selected_source.obsm:
        prepared.obsm["X_umap_source"] = np.asarray(
            selected_source.obsm["X_umap"], dtype=np.float32
        )
    return prepared


def preprocess_expression(
    prepared: ad.AnnData,
    n_hvg: int,
    n_pcs: int,
    target_sum: float,
    seed: int,
    sc=None,
) -> ad.AnnData:
    if sc is None:
        sc = require_preprocessing_dependencies()

    sc.pp.highly_variable_genes(
        prepared,
        flavor="seurat_v3",
        layer="counts",
        n_top_genes=n_hvg,
        subset=False,
        inplace=True,
    )
    selected_hvg = int(prepared.var["highly_variable"].sum())
    if selected_hvg != n_hvg:
        raise RuntimeError(f"Expected {n_hvg} HVGs, Scanpy selected {selected_hvg}.")

    sc.pp.normalize_total(prepared, target_sum=target_sum)
    sc.pp.log1p(prepared)
    prepared = prepared[:, prepared.var["highly_variable"].to_numpy()].copy()

    pca_data = ad.AnnData(X=prepared.X.copy(), obs=prepared.obs.copy())
    sc.pp.scale(pca_data, max_value=10)
    sc.tl.pca(pca_data, n_comps=n_pcs, random_state=seed)
    prepared.obsm["X_pca"] = np.asarray(pca_data.obsm["X_pca"], dtype=np.float32)
    if "PCs" in pca_data.varm:
        prepared.varm["PCs"] = np.asarray(pca_data.varm["PCs"], dtype=np.float32)
    if "pca" in pca_data.uns:
        prepared.uns["pca"] = pca_data.uns["pca"]
    return prepared


def add_provenance(
    prepared: ad.AnnData,
    input_path: Path,
    source_shape: tuple[int, int],
    available_counts: Mapping[str, int],
    spatial_min: np.ndarray,
    spatial_max: np.ndarray,
    args: argparse.Namespace,
) -> None:
    selected_counts = prepared.obs[LABEL_KEY].value_counts(sort=False)
    prepared.uns["root_candidate"] = ROOT_CANDIDATE
    prepared.uns["meso_lineage_preparation"] = {
        "schema_version": "1",
        "source_file": str(input_path.resolve()),
        "source_n_obs": int(source_shape[0]),
        "source_n_vars": int(source_shape[1]),
        "target_labels": np.asarray(TARGET_LABELS, dtype=str),
        "available_counts": {
            label: int(available_counts[label]) for label in TARGET_LABELS
        },
        "selected_counts": {
            label: int(selected_counts.get(label, 0)) for label in TARGET_LABELS
        },
        "root_candidate": ROOT_CANDIDATE,
        "seed": int(args.seed),
        "grid_size": int(args.grid_size),
        "spatial_min": np.asarray(spatial_min, dtype=np.float64),
        "spatial_max": np.asarray(spatial_max, dtype=np.float64),
        "quota_strategy": "global-grid proportional allocation with occupied-bin coverage",
        "target_sum": float(args.target_sum),
        "hvg_flavor": "seurat_v3",
        "hvg_layer": "counts",
        "n_hvg": int(args.n_hvg),
        "n_pcs": int(args.n_pcs),
        "source_umap_key": "X_umap",
        "output_umap_key": "X_umap_source",
    }


def validate_prepared_anndata(
    prepared: ad.AnnData,
    target_per_type: int,
    n_hvg: int,
    n_pcs: int,
    target_labels: Sequence[str] = TARGET_LABELS,
) -> None:
    expected_cells = target_per_type * len(target_labels)
    if prepared.shape != (expected_cells, n_hvg):
        raise ValueError(
            f"Prepared shape must be {(expected_cells, n_hvg)}, got {prepared.shape}."
        )
    if not prepared.obs_names.is_unique or not prepared.var_names.is_unique:
        raise ValueError("Prepared observation and variable names must be unique.")
    counts_by_type = prepared.obs[LABEL_KEY].value_counts(sort=False)
    for label in target_labels:
        if int(counts_by_type.get(label, 0)) != target_per_type:
            raise ValueError(f"Prepared label {label!r} is not exactly balanced.")
    if not prepared.obs["cluster"].equals(prepared.obs[LABEL_KEY]):
        raise ValueError("cluster does not exactly match celltype_trans.")
    if prepared.obs["source_row"].duplicated().any():
        raise ValueError("Prepared source rows are not unique.")

    if not sparse.issparse(prepared.X):
        raise ValueError("Prepared X must remain sparse.")
    if not np.isfinite(prepared.X.data).all() or np.any(prepared.X.data < 0):
        raise ValueError("Prepared X contains invalid values.")
    for layer in ("counts", "spliced", "unspliced"):
        if layer not in prepared.layers:
            raise ValueError(f"Prepared data is missing layer {layer!r}.")
        _validate_integer_sparse(prepared.layers[layer], layer)
    if (prepared.layers["counts"] != prepared.layers["spliced"] + prepared.layers["unspliced"]).nnz:
        raise ValueError("Prepared counts do not equal spliced + unspliced.")

    spatial = np.asarray(prepared.obsm[SPATIAL_KEY])
    x_spatial = np.asarray(prepared.obsm["X_spatial"])
    if spatial.shape != (expected_cells, 2) or not np.array_equal(spatial, x_spatial):
        raise ValueError("spatial and X_spatial must be identical two-column arrays.")
    pca = np.asarray(prepared.obsm["X_pca"])
    if pca.shape != (expected_cells, n_pcs) or not np.isfinite(pca).all():
        raise ValueError("X_pca has the wrong shape or non-finite values.")
    if "X_umap" in prepared.obsm:
        raise ValueError("Source UMAP must not remain under the canonical X_umap key.")
    if "X_umap_source" in prepared.obsm:
        if np.asarray(prepared.obsm["X_umap_source"]).shape != (expected_cells, 2):
            raise ValueError("X_umap_source has the wrong shape.")
    if int(prepared.var["highly_variable"].sum()) != n_hvg:
        raise ValueError("The output does not contain the expected HVG annotation.")
    if "root_candidate" not in prepared.uns or "meso_lineage_preparation" not in prepared.uns:
        raise ValueError("Prepared provenance metadata is incomplete.")


def write_atomically(
    prepared: ad.AnnData,
    output_path: Path,
    compression_level: int,
    force: bool,
) -> None:
    output_path = output_path.resolve()
    if output_path.exists() and not force:
        raise FileExistsError(
            f"Output already exists: {output_path}. Pass --force to replace it."
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.stem}.tmp{output_path.suffix}")
    if temporary.exists():
        temporary.unlink()
    try:
        prepared.write_h5ad(
            temporary,
            compression="gzip",
            compression_opts=compression_level,
        )
        if output_path.exists():
            output_path.unlink()
        os.replace(temporary, output_path)
    finally:
        if temporary.exists():
            temporary.unlink()


def prepare_dataset(args: argparse.Namespace) -> Path:
    if args.target_per_type <= 0:
        raise ValueError("target-per-type must be positive.")
    if not 0 <= args.compression_level <= 9:
        raise ValueError("compression-level must be between 0 and 9.")
    if not args.input.exists():
        raise FileNotFoundError(f"Input file not found: {args.input}")

    sc = require_preprocessing_dependencies()
    print(f"Opening source in backed mode: {args.input}")
    source = ad.read_h5ad(args.input, backed="r")
    try:
        source_shape = source.shape
        available_counts = validate_source_schema(
            source,
            target_per_type=args.target_per_type,
            n_hvg=args.n_hvg,
            n_pcs=args.n_pcs,
        )
        spatial = np.asarray(source.obsm[SPATIAL_KEY])
        grid_x, grid_y, grid_ids, spatial_min, spatial_max = assign_global_grid(
            spatial, args.grid_size
        )
        selected_rows = spatially_stratified_sample(
            source.obs[LABEL_KEY].astype(str).to_numpy(),
            grid_ids,
            target_per_type=args.target_per_type,
            seed=args.seed,
        )
        print(f"Selected {selected_rows.size:,} spatially stratified cells.")
        selected_source = source[selected_rows, :].to_memory()
    finally:
        if getattr(source, "file", None) is not None:
            source.file.close()

    prepared = build_prepared_anndata(
        selected_source, selected_rows, grid_x, grid_y, grid_ids
    )
    prepared = preprocess_expression(
        prepared,
        n_hvg=args.n_hvg,
        n_pcs=args.n_pcs,
        target_sum=args.target_sum,
        seed=args.seed,
        sc=sc,
    )
    add_provenance(
        prepared,
        args.input,
        source_shape,
        available_counts,
        spatial_min,
        spatial_max,
        args,
    )
    validate_prepared_anndata(
        prepared, args.target_per_type, args.n_hvg, args.n_pcs
    )
    write_atomically(prepared, args.output, args.compression_level, args.force)

    # Verify the actual serialized output rather than only the in-memory object.
    round_trip = ad.read_h5ad(args.output)
    validate_prepared_anndata(
        round_trip, args.target_per_type, args.n_hvg, args.n_pcs
    )
    print("\nPrepared dataset summary")
    print("-" * 70)
    print(f"Output: {args.output.resolve()}")
    print(f"Shape: {round_trip.n_obs:,} cells x {round_trip.n_vars:,} genes")
    print(round_trip.obs[LABEL_KEY].value_counts(sort=False).to_string())
    print(f"X: {type(round_trip.X).__name__}, dtype={round_trip.X.dtype}")
    for layer in ("counts", "spliced", "unspliced"):
        matrix = round_trip.layers[layer]
        print(f"{layer}: {type(matrix).__name__}, dtype={matrix.dtype}")
    print(f"X_pca: {round_trip.obsm['X_pca'].shape}")
    print(f"Root candidate: {round_trip.uns['root_candidate']}")
    print(f"File size: {args.output.stat().st_size / 1024**2:.1f} MB")
    return args.output


def main() -> int:
    try:
        prepare_dataset(parse_args())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())