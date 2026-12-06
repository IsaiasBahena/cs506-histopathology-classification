from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(__file__).resolve().parents[1] / "clusteringResults"

METHODS = {
    "kmeans": ["KMeans ARI", "KMeans NMI", "KMeans silhouette"],
    "hierarchical": ["Hierarchical ARI", "Hierarchical NMI", "Hierarchical silhouette"],
}
FEATURE_FOLDERS = ["RGB", "GLCM", "LBP", "Gabor", "RGB_GLCM", "Texture", "All_Features"] #each of the sub groups from the features

def load_scores(method):
    return pd.read_csv(RESULTS / method / "clustering_scores.csv")

@pytest.mark.parametrize("method", METHODS)
def test_scores_file_has_all_feature_sets(method): 
    df = load_scores(method)
    assert len(df) == 7
    assert set(df["feature_set"]) == {
        "RGB", "GLCM", "LBP", "Gabor", "RGB + GLCM", "Texture", "All Features",
    }

@pytest.mark.parametrize("method", METHODS)
def test_metrics_are_in_valid_ranges(method): #making sure that the ranges for these values are accurate.
    ari, nmi, sil = METHODS[method]
    df = load_scores(method)
    assert df[ari].between(-1, 1).all()
    assert df[nmi].between(0, 1).all()
    assert df[sil].between(-1, 1).all()


@pytest.mark.parametrize("method", METHODS)
def test_scores_sorted_by_ari_descending(method):
    ari = METHODS[method][0]
    assert load_scores(method)[ari].is_monotonic_decreasing


def test_feature_counts_are_consistent():
    n = load_scores("kmeans").set_index("feature_set")["num_features"]
    assert n["RGB + GLCM"] == n["RGB"] + n["GLCM"]
    assert n["Texture"] == n["GLCM"] + n["LBP"] + n["Gabor"]
    assert n["All Features"] == n["RGB"] + n["Texture"]

@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("folder", FEATURE_FOLDERS)
def test_composition_percent_rows_sum_to_100(method, folder):  
    pct = pd.read_csv(RESULTS / method / folder / f"{method}_composition_percent.csv", index_col=0)
    assert (pct.sum(axis=1) - 100).abs().max() < 0.5  # values are rounded to 0.1


def test_hierarchical_counts_match_sample_size(): #must have correct count
    sample_size = load_scores("hierarchical")["Hierarchical sample size"].iloc[0]
    for folder in FEATURE_FOLDERS:
        counts = pd.read_csv(
            RESULTS / "hierarchical" / folder / "hierarchical_composition_counts.csv", index_col=0
        )
        assert counts.to_numpy().sum() == sample_size


def test_kmeans_counts_same_total_for_every_feature_set():
    totals = {
        folder: pd.read_csv(
            RESULTS / "kmeans" / folder / "kmeans_composition_counts.csv", index_col=0
        ).to_numpy().sum()
        for folder in FEATURE_FOLDERS
    }
    assert len(set(totals.values())) == 1