# Clustering Results

This analysis explores the clustering of various feature sets to see how they align with given tissue labels.  Clusters are created using both K-Means++, as well as hierarchical clustering. K-means++ is chosen over K-means to improve the initialization of centroids. The bottom-up method agglomerative clustering is used for hierarchical, and Ward's distance speficially is used to define distance between clusters. 

Different clusterings are generated based on various subsets of the hand-crafted features.. Afterward, composition tables, metrics, and PCA plots are used to evaluate and describe the clusters created.

## Before running

Before running, must create the combined feature csv file by following the instructions in the README in handcrafted_features/. This script expects the resulting file at:

```text 
handcrafted_features/outputs/combined_features.csv
```

## Installation
All commands in this README should be executed from the repository root. Install the project dependencies:

```text
python -m pip install -r requirements.txt
```

To install only the dependencies for unsupervised clustering run the following command from the root:

```text 
python -m pip install -r unsupervised_learning/requirements.txt 
```

To execute the tests for the unsupervised clustering results also install pytest:

```text
python -m pip install pytest
```

## Forming Feature Subsets for Clustering

Below shows how the features generated are then split into various subgroups to be used for both K-Means++ and Hierarchical clustering. Each subgroup is processed one after another, with it first running K-Means++ and then Hierarchical clustering on that subset and adding the results to the folder location which can be found in the results section. 

For any modifications to existing features, update the following to include the updated features to be processed.

```python
df = pd.read_csv("handcrafted_features/combined_features.csv")
label_column = "label"
metadata_columns = ["id", "path", "label", "dataset"]
y = df[label_column]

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

feature_sets = {
    "RGB": rgb_columns,
    "GLCM": glcm_columns,
    "LBP": lbp_columns,
    "Gabor": gabor_columns,
    "RGB + GLCM": rgb_columns + glcm_columns,
    "Texture": glcm_columns + lbp_columns + gabor_columns, 
}
```

## Clustering Setup

For both K-Means++ and Hierarchical Clustering, the number of clusters is set to 9, which is the same as the number of tissue classes aimed to predict. Additionally, in order to provide the same clustering on each run, seeds are being used in various steps. K-Means++ is run using a fixed random state, the subsamples of hierarchical clustering are generated with a set number generator, and silhouette score is using a fixed state.

```python
kmeans = KMeans(
        init="k-means++", #using k-means++
        n_clusters=9,
        random_state=5,
        n_init=20, #running 20 times
    )
...

rng = np.random.default_rng(5)
hierarchical_positions = rng.choice(
    len(df),
    size=min(hierarchical_sample_size, len(df)),
    replace=False,
)
...
sample_size = min(5000, len(X_scaled)) #using random sample of 5,000 rows
kmeans_silhouette = silhouette_score(
        X_scaled,
        cluster_ids,
        sample_size=sample_size,
        random_state=5,
    )
...

hierarchical_silhouette_sample_size = min(2000, len(X_hierarchical))
hierarchical_silhouette = silhouette_score(
        X_hierarchical,
        hierarchical_cluster_ids,
        sample_size=hierarchical_silhouette_sample_size,
        random_state=5,
    )

```

##  Results

Results are saved under `unsupervisedLearning/clusteringResults/`. Within this folder, are both `kmeans/` and `hierarchical/` which contain the results of each respective clustering method. Within those folders, each feature-set subfolder contains:

- `composition_counts.csv` — counts of images from each known label in each cluster.
- `composition_percent.csv` — percentage of each cluster belonging to each known label.
- `pca.png` — side-by-side PCA plots colored by known labels and the clustering of running K-Means / agglomerative Clustering.

Within `clusteringResults/kmeans` and `clusteringResults/hierarchical`folders are the following files:

 - `clustering_scores.csv` -  feature counts, ARI, NMI, and silhouette score for each feature set, sorted by ARI.
 - `scores.png` - line graph representation of the three different statistical scores for each feature set

```
clusteringResults/
├── kmeans/
│   ├── clustering_scores.csv
│   ├── scores.png
│   ├── All_Features/
│   │   ├── kmeans_composition_counts.csv
│   │   ├── kmeans_composition_percent.csv
│   │   └── pca.png
│   ├── Texture/
│   ├── Gabor/
│   ├── LBP/
│   ├── GLCM/
│   ├── RGB_GLCM/
│   └── RGB/
└── hierarchical/
    ├── clustering_scores.csv
    ├── scores.png
    ├── All_Features/
    │   ├── hierarchical_composition_counts.csv
    │   ├── hierarchical_composition_percent.csv
    │   └── pca.png
    ├── Texture/
    ├── Gabor/
    ├── LBP/
    ├── GLCM/
    ├── RGB_GLCM/
    └── RGB/
```

## Evaluation

ARI (Adjusted Rand Index) and NMI (Normalized Mutual Information) compare the clusters with the known labels; higher scores indicate greater alignment. The silhouette score measures cluster separation in feature space. The silhouette score is estimated using a random sample of up to 5,000 rows for K-Means++ and 2,000 for Hierarchical Clustering to reduce computation time.

PCA plots project the standardized features into two dimensions for visualization. On the left is the clustering of known tissue labels, and on the right is the clustering using K-Means++ / agglomerative clustering on the feature set.

## K-Means++ Results

| Feature Set | # Features | K-means ARI | K-means NMI | K-means Silhouette |
|---|---:|---:|---:|---:|
| All Features | 162 | 0.2736 | 0.4422 | 0.1719 |
| Texture | 114 | 0.2693 | 0.4440 | 0.2307 |
| Gabor | 24 | 0.2332 | 0.3745 | 0.2374 |
| LBP | 54 | 0.2018 | 0.3747 | 0.3175 |
| GLCM | 36 | 0.1949 | 0.3437 | 0.2548 |
| RGB + GLCM | 84 | 0.1725 | 0.3593 | 0.1719 |
| RGB | 48 | 0.1281 | 0.3026 | 0.2260 |

K-Means++ (9 clusters) was run on all images from `NCT-CRC-HE-100K` dataset (seed 5)

- **Best ARI:** All Features (0.2736), with Texture at a close second
- **Best NMI:** Texture (0.4440)
- **Best silhouette:** LBP (0.3175). Although it scores high on silhouette, it is only mid-range on ARI and NMI, so tight clusters don't necessarily match the tissue labels.
- **Weakest:** RGB has the lowest ARI and NMI, so color histograms alone don't separate the tissue classes well.

 While all handcrafted features appear to perform best for alignment of known tissue labels, these results are exploratory and intended to provide context and evaluation of feature clustering before using supervised validation.

## Hierarchical Clustering Results

| Feature Set | # Features | Hierarchical ARI | Hierarchical NMI | Hierarchical Silhouette |
|---|---:|---:|---:|---:|
| All Features | 162 | 0.2544 | 0.4711 | 0.1766 |
| Texture | 114 | 0.2440 | 0.4299 | 0.1710 |
| Gabor | 24 | 0.2410 | 0.4000 | 0.1975 |
| LBP | 54 | 0.2148 | 0.3919 | 0.2837 |
| GLCM | 36 | 0.1776 | 0.3440 | 0.2157 |
| RGB + GLCM | 84 | 0.1680 | 0.3614 | 0.1451 |
| RGB | 48 | 0.1263 | 0.3092 | 0.1778 |

Agglomerative clustering (Ward linkage, 9 clusters) was run on a random subset of 15,000 images (seed 5)

- **Best ARI and NMI:** All Features (0.2544 and 0.4711)
- **Best silhouette:** LBP (0.2837). As with K-means, it has high silhouette but only mid-range ARI and NMI.
- **Weakest:** RGB has the lowest ARI and NMI again as seen with K-Means++

These results were generated from a sample of 15,000 images from the `NCT-CRC-HE-100K` dataset due to Hierarchical Clustering and its high memory usage. Especially, considering using Ward's distance looking at all distances of points between clusters. This subset minimizes memory usage, while still provides an accurate representation of the data and PCA plots that are able to be visually understood. However, there are limitations with using a smaller subset, as hierarchical clustering may suffer from not being able to identify rare classes. Additionally, the silhouette score of K-Means++ and Hierarchical Clustering should not be compared to to the differences in sample size. Each should be studied within it's own individual clustering technique. Again, these results are exploratory and intended to be supplement the findings of supervised clustering in an effort to generate better clusterings and identify which feature groups perform best.

For score comparison, see `clustering_scores.csv` within the `hierarchical` and `kmeans` subfolders. For individual feature-sets, each set is listed there associated composition tables and PCA plots.

## Testing

The automated test suite can be found at:

```
image_validation/tests/test_validation.py
``` 

These tests use pytest, and use the committed results present in the repository. These do not need the full repo installed, and it is checking the accuraccy of the files, including the CSV's that were generated from the clustering. The tests ensure the following, for both `kmeans/` and `hierarchical/`:

- **All feature sets are present:** `clustering_scores.csv` has exactly 7 rows: RGB, GLCM, LBP, Gabor, RGB + GLCM, Texture, and All Features.
- **Metrics are in valid ranges:** ARI and silhouette are between -1 and 1, and NMI is between 0 and 1.
- **Scores are sorted:** rows in `clustering_scores.csv` are in descending order of ARI.
- **Feature counts are consistent:** `RGB + GLCM` = RGB + GLCM, `Texture` = GLCM + LBP + Gabor, and `All Features` = RGB + Texture.
- **Percentages are valid:** each row of the composition percent tables sums to about 100% (within rounding).
- **Sample sizes match:** the hierarchical composition counts add up to the recorded subset size (15,000 images).
- **K-means uses the same data for every feature set:** the K-means composition counts have the same total for all feature sets.

## Running Tests

From the repository root run the following command:

    python unsupervised_clustering/run_tests.py

## Limitations

| Limitation | Details |
|---|---|
| Hierarchical uses a subset | Ward linkage is memory-intensive, so it runs on a random 15,000-image sample (seed 5). K-means uses the full dataset, so ARI and NMI are only roughly comparable. |
| Silhouette not comparable | Computed on different random samples (5,000 for K-means, 2,000 for hierarchical). It also measures compactness, not agreement with tissue labels (LBP has the top silhouette but mid-range ARI and NMI). |
| Rare classes | A random subset can underrepresent smaller classes, so hierarchical cluster compositions are noisier.  |
| Fixed k = 9 | Matches the nine tissue classes. Labels are used only for evaluation and plot coloring. |
| PCA plots | Two components capture only part of the variance, so plot overlap doesn't necessarily mean the clusters are inseparable. |