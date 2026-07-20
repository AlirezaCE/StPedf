from __future__ import annotations

import sys
from argparse import Namespace
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from prepare_meso_lineage_5000 import (  # noqa: E402
    LABEL_KEY,
    TARGET_LABELS,
    allocate_grid_quotas,
    assign_global_grid,
    build_prepared_anndata,
    preprocess_expression,
    spatially_stratified_sample,
    validate_prepared_anndata,
    validate_source_schema,
)


def make_source(cells_per_type: int = 12, n_genes: int = 24) -> ad.AnnData:
    rng = np.random.default_rng(17)
    labels = np.repeat(np.asarray(TARGET_LABELS, dtype=object), cells_per_type)
    n_cells = labels.size

    spliced = rng.poisson(1.2, size=(n_cells, n_genes)).astype(np.int32)
    unspliced = rng.poisson(0.5, size=(n_cells, n_genes)).astype(np.int32)
    counts = spliced + unspliced
    # Guarantee nonzero cells and enough gene variation for HVG selection.
    counts[:, 0] += 1
    spliced[:, 0] += 1

    obs = pd.DataFrame(
        {
            LABEL_KEY: pd.Categorical(labels),
            "celltype_trans_prob": np.ones(n_cells),
            "x_centroid": np.tile(np.linspace(0, 99, cells_per_type), len(TARGET_LABELS)),
            "y_centroid": np.repeat(np.linspace(0, 99, len(TARGET_LABELS)), cells_per_type),
        },
        index=[f"cell_{i}" for i in range(n_cells)],
    )
    var = pd.DataFrame(index=[f"gene_{i}" for i in range(n_genes)])
    result = ad.AnnData(X=sparse.csr_matrix(counts), obs=obs, var=var)
    result.layers["spliced"] = sparse.csr_matrix(spliced)
    result.layers["unspliced"] = sparse.csr_matrix(unspliced)
    result.obsm["spatial"] = obs[["x_centroid", "y_centroid"]].to_numpy()
    result.obsm["X_umap"] = rng.normal(size=(n_cells, 2)).astype(np.float32)
    return result


def test_assign_global_grid_clips_max_boundaries():
    spatial = np.array([[0.0, 0.0], [5.0, 5.0], [10.0, 10.0]])
    grid_x, grid_y, grid_id, spatial_min, spatial_max = assign_global_grid(spatial, 2)
    np.testing.assert_array_equal(grid_x, [0, 1, 1])
    np.testing.assert_array_equal(grid_y, [0, 1, 1])
    np.testing.assert_array_equal(grid_id, [0, 3, 3])
    np.testing.assert_array_equal(spatial_min, [0.0, 0.0])
    np.testing.assert_array_equal(spatial_max, [10.0, 10.0])


@pytest.mark.parametrize(
    "spatial",
    [np.array([[0.0, 0.0], [0.0, 1.0]]), np.array([[0.0, np.nan], [1.0, 2.0]])],
)
def test_assign_global_grid_rejects_invalid_coordinates(spatial):
    with pytest.raises(ValueError):
        assign_global_grid(spatial, 3)


def test_allocate_grid_quotas_is_exact_and_capacity_safe():
    quotas = allocate_grid_quotas({0: 10, 2: 4, 5: 1}, target=9)
    assert sum(quotas.values()) == 9
    assert all(quotas[key] <= capacity for key, capacity in {0: 10, 2: 4, 5: 1}.items())
    assert all(value >= 1 for value in quotas.values())
    assert quotas == allocate_grid_quotas({5: 1, 2: 4, 0: 10}, target=9)


def test_allocate_grid_quotas_rejects_excess_target():
    with pytest.raises(ValueError, match="exceeds"):
        allocate_grid_quotas({0: 2, 1: 3}, target=6)


def test_sampling_is_balanced_unique_and_deterministic():
    source = make_source()
    _, _, grid_ids, _, _ = assign_global_grid(source.obsm["spatial"], 4)
    first = spatially_stratified_sample(
        source.obs[LABEL_KEY].astype(str), grid_ids, target_per_type=6, seed=2025
    )
    second = spatially_stratified_sample(
        source.obs[LABEL_KEY].astype(str), grid_ids, target_per_type=6, seed=2025
    )
    different = spatially_stratified_sample(
        source.obs[LABEL_KEY].astype(str), grid_ids, target_per_type=6, seed=2026
    )
    np.testing.assert_array_equal(first, second)
    assert first.size == 30
    assert np.unique(first).size == 30
    assert not np.array_equal(first, different)
    selected_labels = source.obs[LABEL_KEY].astype(str).to_numpy()[first]
    assert pd.Series(selected_labels).value_counts().to_dict() == {
        label: 6 for label in TARGET_LABELS
    }


def test_validate_source_reports_undersized_type():
    source = make_source(cells_per_type=5)
    mask = np.ones(source.n_obs, dtype=bool)
    first_label_rows = np.flatnonzero(source.obs[LABEL_KEY].astype(str) == TARGET_LABELS[0])
    mask[first_label_rows[-2:]] = False
    short = source[mask].copy()
    with pytest.raises(ValueError, match="Maximum equal target"):
        validate_source_schema(short, target_per_type=5, n_hvg=10, n_pcs=3)


def test_validate_source_rejects_missing_layer():
    source = make_source()
    del source.layers["unspliced"]
    with pytest.raises(ValueError, match="unspliced"):
        validate_source_schema(source, target_per_type=5, n_hvg=10, n_pcs=3)


def test_build_prepared_anndata_preserves_counts_and_aliases():
    source = make_source()
    grid_x, grid_y, grid_ids, _, _ = assign_global_grid(source.obsm["spatial"], 4)
    selected = spatially_stratified_sample(
        source.obs[LABEL_KEY].astype(str), grid_ids, target_per_type=6, seed=2025
    )
    prepared = build_prepared_anndata(
        source[selected].copy(), selected, grid_x, grid_y, grid_ids
    )
    assert sparse.isspmatrix_csr(prepared.X)
    assert sparse.isspmatrix_csr(prepared.layers["counts"])
    assert prepared.layers["counts"].dtype == np.int32
    assert (prepared.layers["counts"] != prepared.layers["spliced"] + prepared.layers["unspliced"]).nnz == 0
    np.testing.assert_array_equal(prepared.obsm["spatial"], prepared.obsm["X_spatial"])
    assert "X_umap" not in prepared.obsm
    assert prepared.obsm["X_umap_source"].shape == (30, 2)
    assert prepared.obs["cluster"].equals(prepared.obs[LABEL_KEY])


def test_preprocessing_and_h5ad_round_trip(tmp_path):
    pytest.importorskip("scanpy")
    pytest.importorskip("skmisc")
    import scanpy as sc

    source = make_source(cells_per_type=20, n_genes=40)
    grid_x, grid_y, grid_ids, _, _ = assign_global_grid(source.obsm["spatial"], 4)
    selected = spatially_stratified_sample(
        source.obs[LABEL_KEY].astype(str), grid_ids, target_per_type=10, seed=2025
    )
    prepared = build_prepared_anndata(
        source[selected].copy(), selected, grid_x, grid_y, grid_ids
    )
    prepared = preprocess_expression(
        prepared, n_hvg=12, n_pcs=5, target_sum=1e4, seed=2025, sc=sc
    )
    prepared.uns["root_candidate"] = TARGET_LABELS[0]
    prepared.uns["meso_lineage_preparation"] = {"schema_version": "test"}
    validate_prepared_anndata(prepared, 10, 12, 5)

    output = tmp_path / "prepared.h5ad"
    prepared.write_h5ad(output, compression="gzip", compression_opts=4)
    reopened = ad.read_h5ad(output)
    validate_prepared_anndata(reopened, 10, 12, 5)
    assert sparse.issparse(reopened.X)
    assert reopened.obsm["X_pca"].shape == (50, 5)
