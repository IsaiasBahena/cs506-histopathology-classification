# Clustering Results

This analysis explores the clustering of various feature sets to see how they align with given tissue labels.  Clusters are created using both K-Means++, as well as hierarchical clustering. K-means++ is chosen over K-means to improve the initialization of centroids. The bottom-up method agglomerative clustering is used for hierarchical, and Ward's distance speficially is used to define distance between clusters.

Different clusterings are generated based on various subsets of the hand-crafted features.. Afterward, composition tables, metrics, and PCA plots are used to evaluate and describe the clusters created.

## Before running

Before running, must create the combined feature csv file by following the instructions in the README in `handcrafted_features/`. This script expects the resulting file at:

```text
handcrafted_features/combined_features.csv
```

## Setup

Within the `unsupervised_clustering/` directory, download the requirements using the following command.

```text
pip install -r requirements.txt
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

##  Results

Results are saved under `unsupervisedLearning/clusteringResults/`. Within this folder, are both `kmeans/` and `hierarchical/` which contain the results of each respective clustering method. Within those folders, each feature-set subfolder contains:

- `composition_counts.csv` — counts of images from each known label in each cluster.
- `composition_percent.csv` — percentage of each cluster belonging to each known label.
- `pca.png` — side-by-side PCA plots colored by known labels and the clustering of running K-Means / agglomerative Clustering.

Within `clusteringResults/kmeans` and `clusteringResults/hierarchical`folders are the following files:

 - `clustering_scores.csv` -  feature counts, ARI, NMI, and silhouette score for each feature set, sorted by ARI.
 - `scores.png` - line graph representation of the three different statistical scores for each feature set


## Evaluation

ARI (Adjusted Rand Index) and NMI (Normalized Mutual Information) compare the clusters with the known labels; higher scores indicate greater alignment. The silhouette score measures cluster separation in feature space. The silhouette score is estimated using a random sample of up to 5,000 rows to reduce computation time.

PCA plots project the standardized features into two dimensions for visualization. On the left is the clustering of known tissue labels, and on the right is the clustering using K-Means++ / agglomerative clustering on the feature set.

## K-Means++ Results

| Feature set | Number of features | ARI | NMI | Silhouette |
|---|---:|---:|---:|---:|
| Texture (GLCM + LBP + Gabor; excludes RGB) | 114 | 0.270 | 0.442 | 0.228 |
| Gabor | 24 | 0.239 | 0.376 | 0.242 |
| All handcrafted | 162 | 0.232 | 0.412 | 0.173 |
| GLCM | 36 | 0.199 | 0.344 | 0.257 |
| LBP | 54 | 0.198 | 0.369 | 0.311 |
| RGB | 48 | 0.179 | 0.351 | 0.237 |
| RGB + GLCM | 84 | 0.175 | 0.366 | 0.167 |

Texture features had the highest ARI and NMI, while LBP had the highest silhouette score. However, while the high silhouette score and the PCA image shows clear distinction of clustering for LBP, it is not necessarily accurate clustering. While texture features appear to perform best for alignment of known tissue labels, these results are exploratory and intended to provide context and evaluation of feature clustering before using supervised validation.

## Hierarchical Clustering Results

| Feature set | Number of features | ARI | NMI | Silhouette | Sample Size |
|---|---:|---:|---:|---:|---:|
| Gabor | 24 | 0.281 | 0.418 | 0.193 | 15000 |
| GLCM | 36 | 0.251 | 0.388 | 0.173 | 15000 |
| All handcrafted | 162 | 0.235 | 0.446 | 0.151 | 15000 |
| RGB + GLCM | 84 | 0.233 | 0.417 | 0.127 | 15000 |
| Texture (GLCM + LBP + Gabor; excludes RGB) | 114 | 0.231 | 0.407 | 0.165 | 15000 |
| LBP | 54 | 0.219 | 0.365 | 0.213 | 15000 |
| RGB | 48 | 0.153 | 0.367 | 0.201 | 15000 |

These results were generated from a sample of 15,000 images from the `NCT-CRC-HE-100K` dataset due to Hierarchical Clustering and its high memory usage. Especially, considering using Ward's distance looking at all distances of points between clusters. This subset minimizes memory usage, while still provides an accurate representation of the data and PCA plots that are able to be visually understood.

For Hierarchical Clustering results, Gabor provided the highest ARI, All features with the highest NMI, and LBP having the best silhouette score. Again, similar to K-Means++ LBP is showing the highest silhouette score, but the clustering itself judging by the ARI, NMI, and the PCA visualization is unable to classify groups similar to known tissue labels.  Again, these results are exploratory and intended to be supplement the findings of supervised clustering in an effort to generate better clusterings and identify which feature groups perform best.

For score comparison, see `clustering_scores.csv`. For individual feature-sets, each set is listed under clusteringResults with there associated composition tables and PCA plots.
