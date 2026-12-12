# Clustering Results

This analysis explores the clustering of various feature sets to see how they align with known tissue labels. Clusters are created using K-Means with K-Means++ centroid initialization and agglomerative hierarchical clustering with Ward linkage.

Different clusterings are generated based on various subsets of the handcrafted features. Afterward, composition tables, metrics, and PCA plots are used to evaluate and describe the clusters created.

## Before running

Before running, must create the combined feature csv file by following the instructions in the README in handcrafted_features/. This script expects the resulting file at:

```text 
handcrafted_features/outputs/combined_features.csv
```

## Installation

All commands in this README should be executed from the repository root. Install the project dependencies, including pytest:

```bash
make install
```

Activate the virtual environment using the command appropriate for your operating system and shell.

**Linux/macOS:**

```bash
source env/bin/activate
```

**Windows (Command Prompt or Anaconda Prompt):**

```bat
env\Scripts\activate.bat
```

**Windows (PowerShell):**

```powershell
.\env\Scripts\Activate.ps1
```

**Windows (Git Bash):**

```bash
source env/Scripts/activate
```

## Running Clustering

After generating the combined handcrafted feature matrix, run:

```bash
python unsupervised_clustering/run_clustering.py
```

The clustering experiments are also included in the integrated `make classify` pipeline.

## Forming Feature Subsets for Clustering

The handcrafted features are divided into seven feature sets for K-Means and hierarchical clustering. Both methods use only images from NCT-CRC-HE-100K. CRC-VAL-HE-7K is excluded to preserve it for independent final evaluation.

Each feature set is standardized before clustering.

For any modifications to existing features, update the following to include the updated features to be processed.

```python
df = pd.read_csv("handcrafted_features/outputs/combined_features.csv")
df = df[df["dataset"] == "NCT-CRC-HE-100K"].reset_index(drop=True)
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
    "All Features": rgb_columns + glcm_columns + lbp_columns + gabor_columns,
}
```

## Clustering Setup

Both K-Means and hierarchical clustering use nine clusters, corresponding to the number of known tissue classes. K-Means uses K-Means++ initialization with 20 initializations and a fixed random seed of 5.

Hierarchical clustering uses Ward linkage on a random subset of 15,000 development images, selected using seed 5. Fixed random seeds are also used when sampling images for silhouette score estimation.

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

Results are saved under `unsupervised_clustering/clusteringResults/`. Within this folder, are both `kmeans/` and `hierarchical/` which contain the results of each respective clustering method. Within those folders, each feature-set subfolder contains:

- `kmeans_composition_counts.csv` or `hierarchical_composition_counts.csv` — counts of images from each known label in each cluster.
- `kmeans_composition_percent.csv` or `hierarchical_composition_percent.csv` — percentage of each cluster belonging to each known label.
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

ARI (Adjusted Rand Index) and NMI (Normalized Mutual Information) compare the clusters with the known labels; higher scores indicate greater alignment. The silhouette score measures within-cluster cohesion and between-cluster separation without using ground-truth labels. The silhouette score is estimated using a random sample of up to 5,000 rows for K-Means and 2,000 for hierarchical clustering to reduce computation time.

PCA plots project the standardized features into two dimensions for visualization only. The left plot is colored by known tissue labels, and the right plot is colored by the assigned cluster labels.

## K-Means Results

| Feature Set | # Features | K-means ARI | K-means NMI | K-means Silhouette |
|---|---:|---:|---:|---:|
| All Features | 162 | 0.2736 | 0.4422 | 0.1719 |
| Texture | 114 | 0.2693 | 0.4440 | 0.2307 |
| Gabor | 24 | 0.2332 | 0.3745 | 0.2374 |
| LBP | 54 | 0.2018 | 0.3747 | 0.3175 |
| GLCM | 36 | 0.1949 | 0.3437 | 0.2548 |
| RGB + GLCM | 84 | 0.1725 | 0.3593 | 0.1719 |
| RGB | 48 | 0.1281 | 0.3026 | 0.2260 |

K-Means with K-Means++ initialization (9 clusters) was run on all 100,000 images from the `NCT-CRC-HE-100K` dataset (seed 5).

- **Best ARI:** All Features (0.2736), with Texture at a close second
- **Best NMI:** Texture (0.4440)
- **Best silhouette:** LBP (0.3175). Although it scores high on silhouette, it is only mid-range on ARI and NMI, so tight clusters don't necessarily match the tissue labels.
- **Weakest:** RGB has the lowest ARI and NMI, so color histograms alone don't separate the tissue classes well.

All handcrafted features achieve the highest ARI, while the combined texture features achieve the highest NMI. These exploratory results provide context for the supervised classification experiments but do not directly establish predictive performance.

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

These results were generated from a random subset of 15,000 images from the `NCT-CRC-HE-100K` dataset because agglomerative hierarchical clustering with Ward linkage is memory-intensive. Using a subset reduces computational and memory requirements. However, the sampled class proportions may differ from those of the full development dataset.

Direct comparisons between K-Means and hierarchical clustering should be interpreted cautiously because the methods use different numbers of images. Silhouette scores are also estimated using different sample sizes. These exploratory results complement the supervised classification findings by providing insight into the structure of different feature representations.

For score comparison, see `clustering_scores.csv` within the `hierarchical` and `kmeans` subfolders. For individual feature-sets, each set is listed there associated composition tables and PCA plots.

## Testing

The automated test suite can be found at:

```
unsupervised_clustering/tests/test_clustering.py
``` 

The automated test suite contains 23 tests using pytest and the committed clustering results. These tests do not require downloading the image datasets or rerunning the clustering algorithms. They verify the structural and numerical consistency of the generated result files for both `kmeans/` and `hierarchical/`:

- **All feature sets are present:** `clustering_scores.csv` has exactly 7 rows: RGB, GLCM, LBP, Gabor, RGB + GLCM, Texture, and All Features.
- **Metrics are in valid ranges:** ARI and silhouette are between -1 and 1, and NMI is between 0 and 1.
- **Scores are sorted:** rows in `clustering_scores.csv` are in descending order of ARI.
- **Feature counts are consistent:** `RGB + GLCM` = RGB + GLCM, `Texture` = GLCM + LBP + Gabor, and `All Features` = RGB + Texture.
- **Percentages are valid:** each row of the composition percent tables sums to about 100% (within rounding).
- **Sample sizes match:** the hierarchical composition counts add up to the recorded subset size (15,000 images).
- **K-means uses the same data for every feature set:** the K-means composition counts have the same total for all feature sets.

## Running Tests

From the repository root, with the virtual environment activated, run:

```bash
python -m pytest unsupervised_clustering/tests -v
```

The clustering tests are also included in the project-wide test suite:

```bash
make test
```

## Limitations

| Limitation | Details |
|---|---|
| Hierarchical uses a subset | Ward linkage is memory-intensive, so it runs on a random 15,000-image sample (seed 5). K-means uses the full dataset, so ARI and NMI are only roughly comparable. |
| Silhouette not comparable | Computed on different random samples (5,000 for K-means, 2,000 for hierarchical). It also measures compactness, not agreement with tissue labels (LBP has the top silhouette but mid-range ARI and NMI). |
| Rare classes | A random subset can underrepresent smaller classes, so hierarchical cluster compositions are noisier.  |
| Fixed k = 9 | The number of clusters is informed by the nine known tissue classes. Individual tissue labels are used only for evaluation and plot coloring, not for fitting cluster assignments. |
| PCA plots | Two components capture only part of the variance, so plot overlap doesn't necessarily mean the clusters are inseparable. |