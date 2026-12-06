from pathlib import Path
import re
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent

df = pd.read_csv(PROJECT_ROOT / "handcrafted_features" / "outputs" / "combined_features.csv")
df = df.loc[
    df["dataset"] == "NCT-CRC-HE-100K"
].reset_index(drop=True)
label_column = "label"
metadata_columns = ["id", "path", "label", "dataset"]
y = df[label_column]

#defining various sets of feature columns
rgb_columns = [
    column for column in df.columns
    if column.startswith(("r_hist_", "g_hist_", "b_hist_"))
]
glcm_columns = [
    column for column in df.columns
    if column.startswith("glcm_")
]
lbp_columns = [
    column for column in df.columns
    if column.startswith("lbp_")
]
gabor_columns = [
    column for column in df.columns
    if column.startswith("gabor_")
]
#putting feature sets together based off previous cols
feature_sets = {
    "RGB": rgb_columns,
    "GLCM": glcm_columns,
    "LBP": lbp_columns,
    "Gabor": gabor_columns,
    "RGB + GLCM": rgb_columns + glcm_columns,
    "Texture": glcm_columns + lbp_columns + gabor_columns, 
}
all_feature_columns = [
    column for column in df.columns
    if column not in metadata_columns
]
feature_sets["All Features"] = all_feature_columns

#because so memory intensive, choosing smaller sample size for hierarchical clustering
hierarchical_sample_size = 15000
rng = np.random.default_rng(5)
hierarchical_positions = rng.choice(
    len(df),
    size=min(hierarchical_sample_size, len(df)),
    replace=False,
)
#defining the paths for the results
#will be /clusteringResults, and within that children folders kmeans, and hierarchical each having their own results for various feature sets
output_dir = PROJECT_ROOT / "unsupervised_clustering" / "clusteringResults"
kmeans_output_dir = output_dir / "kmeans"
hierarchical_output_dir = output_dir / "hierarchical"

kmeans_output_dir.mkdir(parents=True, exist_ok=True)
hierarchical_output_dir.mkdir(parents=True, exist_ok=True)
results = []

#going through each feature set
#gabor, glcm, lbp, rgb, rgb_gclm, texture, and all
for name, columns in feature_sets.items():
    print(f"processing {name}, number of individual features: {len(columns)}")
    X = df[columns].apply(pd.to_numeric, errors="coerce")
    X_scaled = StandardScaler().fit_transform(X) #remove mean and unit variance

    #kmeans
    kmeans = KMeans(
        init="k-means++", #using k-means++
        n_clusters=9,
        random_state=5,
        n_init=20, #running 20 times
    )
    cluster_ids = kmeans.fit_predict(X_scaled)
    #numeric ari and nmi scores
    kmeans_ari = adjusted_rand_score(y, cluster_ids)
    kmeans_nmi = normalized_mutual_info_score(y, cluster_ids)
    #silhouette score
    n_cluster_labels = len(np.unique(cluster_ids))
    sample_size = min(5000, len(X_scaled)) #using random sample of 5,000 rows
    if 2 <= n_cluster_labels < len(X_scaled):
        try:
            kmeans_silhouette = silhouette_score(
                X_scaled,
                cluster_ids,
                sample_size=sample_size,
                random_state=5,
            )
        except ValueError:
            #if sample rows don't include every cluster could happen
            kmeans_silhouette = np.nan
    else:
        kmeans_silhouette = np.nan


    #hierarchical clustering
    X_hierarchical = X_scaled[hierarchical_positions]
    y_hierarchical = y.iloc[hierarchical_positions]

    agglomerative = AgglomerativeClustering(
        n_clusters=9,
        linkage="ward", #using ward's distance, so using all points in each cluster
    )
    hierarchical_cluster_ids = agglomerative.fit_predict(X_hierarchical)

    hierarchical_ari = adjusted_rand_score(
        y_hierarchical,
        hierarchical_cluster_ids,
    )
    hierarchical_nmi = normalized_mutual_info_score(
        y_hierarchical,
        hierarchical_cluster_ids,
    )

    n_hierarchical_clusters = len(np.unique(hierarchical_cluster_ids))
    hierarchical_silhouette_sample_size = min(2000, len(X_hierarchical)) #using smaller sample size

    if 2 <= n_hierarchical_clusters < len(X_hierarchical):
        try:
            hierarchical_silhouette = silhouette_score(
                X_hierarchical,
                hierarchical_cluster_ids,
                sample_size=hierarchical_silhouette_sample_size,
                random_state=5,
            )
        except ValueError:
            #if sample rows don't include every cluster could get error
            hierarchical_silhouette = np.nan
    else:
        hierarchical_silhouette = np.nan

    #appending results. These will be split in the respective folders for kmeans and hierarchical
    results.append({
        "feature_set": name,
        "num_features": len(columns),
        "KMeans ARI": kmeans_ari, 
        "KMeans NMI": kmeans_nmi,
        "KMeans silhouette": kmeans_silhouette,
        "Hierarchical ARI": hierarchical_ari,
        "Hierarchical NMI": hierarchical_nmi,
        "Hierarchical silhouette": hierarchical_silhouette,
        "Hierarchical sample size": len(X_hierarchical),
    })
    labels = y.astype(str)
    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", name)
    # each feature set has its own folder
    kmeans_feature_output_dir = kmeans_output_dir / safe_name
    hierarchical_feature_output_dir = hierarchical_output_dir / safe_name

    kmeans_feature_output_dir.mkdir(parents=True, exist_ok=True)
    hierarchical_feature_output_dir.mkdir(parents=True, exist_ok=True)
    #for both k means and hierarchical will have clustering composition table of total counts and percentages
    #kmeans composition tables below
    kmeans_composition_counts = pd.crosstab(
        pd.Series(cluster_ids, name="cluster"),
        pd.Series(labels.to_numpy(), name="true_label"),
    )
    kmeans_composition_percent = (
        kmeans_composition_counts
        .div(kmeans_composition_counts.sum(axis=1), axis=0)
        .mul(100)
        .round(1)
    )
    kmeans_composition_counts.to_csv(
        kmeans_feature_output_dir / "kmeans_composition_counts.csv"
    )
    kmeans_composition_percent.to_csv(
        kmeans_feature_output_dir / "kmeans_composition_percent.csv"
    )
    #hierarchical composition tables below
    hierarchical_composition_counts = pd.crosstab(
        pd.Series(hierarchical_cluster_ids, name="cluster"),
        pd.Series(
            y_hierarchical.astype(str).to_numpy(),
            name="true_label",
        ),
    )
    hierarchical_composition_percent = (
        hierarchical_composition_counts
        .div(hierarchical_composition_counts.sum(axis=1), axis=0)
        .mul(100)
        .round(1)
    )
    hierarchical_composition_counts.to_csv(
        hierarchical_feature_output_dir / "hierarchical_composition_counts.csv"
    )
    hierarchical_composition_percent.to_csv(
        hierarchical_feature_output_dir / "hierarchical_composition_percent.csv"
    )
    print(
        f"K-means (all {len(df)} images): "
        f"ARI={kmeans_ari:.4f} | "
        f"NMI={kmeans_nmi:.4f} | "
        f"Silhouette={kmeans_silhouette:.4f}"
    )
    print(
        f"Agglomerative (subset of {len(X_hierarchical)} images): "
        f"ARI={hierarchical_ari:.4f} | "
        f"NMI={hierarchical_nmi:.4f} | "
        f"Silhouette={hierarchical_silhouette:.4f}"
    )
    print("\nK-means cluster composition (% of each cluster):")
    print(kmeans_composition_percent.to_string())

    print("\nAgglomerative cluster composition (% of each cluster):")
    print(hierarchical_composition_percent.to_string())

    pca = PCA(n_components=2) #doing 2 component pca visualization
    X_2d = pca.fit_transform(X_scaled)
    explained = pca.explained_variance_ratio_.sum() * 100

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    def plot_categories(fig, ax, coordinates, categories, title):
        categories = pd.Series(categories).astype(str).to_numpy()
        category_values = pd.unique(categories)

        category_to_code = {
            value: index
            for index, value in enumerate(category_values)
        }
        codes = np.array([category_to_code[value] for value in categories])

        cmap = plt.get_cmap("tab10", len(category_values))
        scatter = ax.scatter(
            coordinates[:, 0],
            coordinates[:, 1],
            c=codes,
            cmap=cmap,
            vmin=-0.5,
            vmax=len(category_values) - 0.5,
            s=12,
            alpha=0.7,
            rasterized=True,
        )

        colorbar = fig.colorbar(
            scatter,
            ax=ax,
            ticks=np.arange(len(category_values)),
        )
        colorbar.ax.set_yticklabels(category_values)

        ax.set_title(title)
        ax.set_xlabel("Principal component 1")
        ax.set_ylabel("Principal component 2")

    #pca for hierarchical clustering
    hierarchical_pca = PCA(n_components=2)
    X_hierarchical_2d = hierarchical_pca.fit_transform(X_hierarchical)
    hierarchical_explained = (
        hierarchical_pca.explained_variance_ratio_.sum() * 100
    )

    fig_hierarchical, axes_hierarchical = plt.subplots(
        1, 2, figsize=(14, 6)
    )
    plot_categories(
        fig_hierarchical,
        axes_hierarchical[0],
        X_hierarchical_2d,
        y_hierarchical.astype(str),
        "Known tissue labels",
    )
    plot_categories(
        fig_hierarchical,
        axes_hierarchical[1],
        X_hierarchical_2d,
        hierarchical_cluster_ids,
        "Hierarchical clusters",
    )
    fig_hierarchical.suptitle(
        f"{name} | Hierarchical ARI={hierarchical_ari:.3f}, "
        f"NMI={hierarchical_nmi:.3f} | "
        f"PCA variance explained={hierarchical_explained:.1f}%"
    )
    fig_hierarchical.tight_layout()
    fig_hierarchical.savefig(
        hierarchical_feature_output_dir / "pca.png",
        dpi=200,
        bbox_inches="tight",
    )
    
    plt.close(fig_hierarchical)

    #pca plotting for kmeans
    plot_categories(
        fig,
        axes[0],
        X_2d,
        labels,
        "Known tissue labels",
    )
    plot_categories(
        fig,
        axes[1],
        X_2d,
        cluster_ids,
        "K-means clusters",
    )

    fig.suptitle(
        f"{name} | K-means ARI={kmeans_ari:.3f}, "
        f"NMI={kmeans_nmi:.3f} | "
        f"PCA variance explained={explained:.1f}%"
    )
    fig.tight_layout()
    fig.savefig(
        kmeans_feature_output_dir / "pca.png",
        dpi=200,
        bbox_inches="tight",
    )
    
    plt.close(fig)

results_df = pd.DataFrame(results).sort_values( #sorting by kmeans ARI
    "KMeans ARI",
    ascending=False,
)

#subset of the total results for kmeans
kmeans_scores = results_df[
    [
        "feature_set",
        "num_features",
        "KMeans ARI",
        "KMeans NMI",
        "KMeans silhouette",
    ]
].sort_values("KMeans ARI", ascending=False)

#subset of the total results for hierarchical 
hierarchical_scores = results_df[
    [
        "feature_set",
        "num_features",
        "Hierarchical ARI",
        "Hierarchical NMI",
        "Hierarchical silhouette",
        "Hierarchical sample size",
    ]
].sort_values("Hierarchical ARI", ascending=False)

print("\nK-means summary:")
print(kmeans_scores.to_string(index=False))

print("\nHierarchical clustering summary:")
print(hierarchical_scores.to_string(index=False))

kmeans_scores.to_csv(
    kmeans_output_dir / "clustering_scores.csv",
    index=False,
)
hierarchical_scores.to_csv(
    hierarchical_output_dir / "clustering_scores.csv",
    index=False,
)

def plot_scores(scores_df, prefix, title, save_path):
    #in addition to csv numeric scores, having a graph plot with y axis values, x axis groups, and lines being the different metrics
    fig, ax = plt.subplots(figsize=(10, 6))

    for metric, label in [
        (f"{prefix} ARI", "ARI"),
        (f"{prefix} NMI", "NMI"),
        (f"{prefix} silhouette", "Silhouette"),
    ]:
        ax.plot(
            scores_df["feature_set"],
            scores_df[metric],
            marker="o",
            label=label,
        )

    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")  # sil / ARI can go below 0
    ax.set_xlabel("Feature set")
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


plot_scores(
    kmeans_scores,
    "KMeans",
    "K-means clustering scores by feature set",
    kmeans_output_dir / "scores.png",
)
plot_scores(
    hierarchical_scores,
    "Hierarchical",
    "Hierarchical clustering scores by feature set",
    hierarchical_output_dir / "scores.png",
)

print(f"\nTables and plots saved in: {output_dir.resolve()}")