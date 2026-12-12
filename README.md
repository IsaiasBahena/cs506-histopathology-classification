# Classical Machine Learning for Colorectal Histopathology Image Classification

Boston University — CS 506: Data Science Tools and Applications Fall 2026

## Presentation Video

<!-- TODO: Insert the final YouTube presentation link. -->
[![Video Title](https://img.youtube.com/vi/lzSi4AGuNKk/0.jpg)](https://youtu.be/lzSi4AGuNKk)

## Build and Execution Instructions

### Supported Environment

The Makefile was written on Ubuntu. It was tested on Ubuntu and Windows, but should also work on macOS.

### Full Execution

To run every `make` command from "Installation" to "Reproducing Results", run

```bash
make all
```

The following instructions assume you want to do each step separately. They detail where outputs can be found. Run the commands in order.

### Installation

To make the Python virtual environment and install all requirements, run

```bash
make install
```

### Dataset Acquisition

To acquire the 1% sample and full dataset, count the images, build the metadata, and create the train/validation split, run

```bash
make collect
```

Outputs can be found in
- data/full
- data/sample_1pct

To do image validation, preprocessing, EDA, and visual exploration, run

```bash
make analyze
```

Outputs can be found in
- image_validation/reports
- preprocessing/figures
- preprocessing/output
- eda/figures
- visual_exploration/figures

### Reproducing Results

To extract and validate all features, run

```bash
make extract
```

Outputs can be found in
- handcrafted_features/figures
- handcrafted_features/outputs

To do SVD, supervised classification, and unsupervised clustering, run

```bash
make classify
```

Outputs can be found in
- svd/outputs
- svd/results
- supervised_classification/results
- supervised_classification/independent_test_results
- unsupervised_clustering/clusteringResults

### Running Automated Tests

To run automated tests for image validation, handcrafted features, SVD, and unsupervised clustering, run

```bash
make test
```

### Cleaning Up

To remove the virtual environment, run

```bash
make clean
```

## Table of Contents

- [Project Description](#project-description)
- [Research Questions and Objectives](#research-questions-and-objectives)
- [Data Collection](#data-collection)
- [Data Validation and Cleaning](#data-validation-and-cleaning)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Handcrafted Feature Extraction](#handcrafted-feature-extraction)
- [SVD-Based Feature Representation](#svd-based-feature-representation)
- [Supervised Classification](#supervised-classification)
- [Unsupervised Clustering](#unsupervised-clustering)
- [Discussion and Key Findings](#discussion-and-key-findings)
- [Limitations and Future Work](#limitations-and-future-work)
- [Conclusion](#conclusion)
- [Testing and Reproducibility](#testing-and-reproducibility)
- [Component Documentation](#component-documentation)
- [Team Contributions](#team-contributions)
- [References](#references)

## Project Description

Histopathology images are used to examine tissue structure and identify abnormalities associated with diseases such as cancer. These images contain measurable visual characteristics, including color, texture, and tissue structure, that can be analyzed using classical machine learning methods.

This project investigates whether quantitative image representations can distinguish nine colorectal tissue categories using classical machine learning methods.

We compare handcrafted color and texture features with lower-dimensional pixel-based representations obtained using Singular Value Decomposition (SVD).

We also investigate whether unsupervised clustering methods can identify meaningful groups of histopathology images based on their extracted features and examine how these groups correspond to known tissue categories.

The project follows the complete data science lifecycle, including data collection, validation, cleaning, exploratory analysis, feature extraction, dimensionality reduction, model training, evaluation, and interpretation.

## Research Questions and Objectives

### Research Question 1: Classification Performance

How accurately can classical machine learning models classify colorectal histopathology images into their corresponding tissue categories?

We establish two baselines:

- Majority-class classification.
- Logistic regression using RGB histogram features.

Our primary quantitative objective is to improve macro F1 score by at least 5 percentage points over the RGB histogram logistic regression baseline on the internal validation dataset.

### Research Question 2: Image Representation

How does the choice of image representation affect classification performance?

We compare:

- RGB color histograms.
- Gray-Level Co-occurrence Matrix (GLCM) features.
- Local Binary Patterns (LBP).
- Gabor texture features.
- Combinations of handcrafted features.
- SVD-based pixel representations.

These comparisons investigate the relative effectiveness of color, texture, and lower-dimensional pixel information for tissue classification.

### Research Question 3: Unsupervised Clustering

To what extent do clusters produced from extracted image features correspond to known colorectal tissue categories?

Clustering performance is evaluated using Adjusted Rand Index (ARI), Normalized Mutual Information (NMI), and visualizations of cluster composition.

## Data Collection

### Dataset Sources and Justification

We used "100,000 histological images of human colorectal cancer and healthy tissue", a Zenodo dataset published by Kather, J. N., Halama, N., and Marx, A.

The image set NCT-CRC-HE-100K contains 100,000 images of nine roughly balanced tissue classes. The image set CRC-VAL-HE-7K contains 7,180 other images reserved for testing.

The dataset is publicly accessible. When creating the train/validation split, the dataset was large enough to create a sizable validation set.

### Tissue Categories

The nine tissue classes are
- adipose (ADI)
- background (BACK)
- debris (DEB)
- lymphocytes (LYM)
- mucus (MUC)
- smooth muscle (MUS)
- normal colon mucosa (NORM)
- cancer-associated stroma (STR)
- colorectal adenocarcinoma epithelium (TUM).

### Dataset Acquisition Pipeline

"remotezip" was used to directly extract the first 1% of images of each class in NCT-CRC-HE-100K and CRC-VAL-HE-7K. After running `make collect`, these are found at
- `data/sample_1pct/NCT-CRC-HE-100K/`
- `data/sample_1pct/CRC-VAL-HE-7K/`

"zenodo_get" was used to download the NCT-CRC-HE-100K and CRC-VAL-HE-7K zip files, and "zipfile" was used to unzip them. After running `make collect`, these are found at
- `data/full/NCT-CRC-HE-100K/`
- `data/full/CRC-VAL-HE-7K/`

### Dataset Organization

Each `NCT-CRC-HE-100K/` and `CRC-VAL-HE-7K/` directory contains a subdirectory for each class: `ADI/`, `BACK/`, `DEB/`, `LYM/`, `MUC/`, `MUS/`, `NORM/`, `STR/`, and `TUM/`.

Each subdirectory contains TIFs. Each TIF is a 224 × 224 RGB image belonging to the subdirectory's class.

## Data Validation and Cleaning

### Metadata Generation

We generated a 1% sample metadata CSV and a full dataset metadata CSV. For each dataset, we used "Pillow" to open each image and listed
- id
- path
- class
- dataset source
- pixel width
- pixel height
- color mode

After running `make collect`, these are found at
- `data/sample_1pct/image_metadata_1pct.csv`
- `data/full/image_metadata.csv`

### Training, Validation, and Test Splits

"pandas" was used to read the full metadata. We filtered for just the NCT-CRC-HE-100K images, then used "sklearn" to create a seeded, stratified, 80% train / 20% validation split on these images. After running `make collect`, these are found at `data/full/train.csv` and `data/full/val.csv`.

### Image Validation

We verified dataset integrity, identified technical image-quality problems, detected duplicate images, and validated metadata consistency.

### Missing, Invalid, and Inconsistent Data

We verified that
- tissue labels matched the nine expected classes
- dataset names matched the two expected datasets
- image paths followed the expected directory structure
- file names agreed with their metadata IDs
- file name prefixes agreed with their tissue labels

The metadata was checked for any missing `id`, `path`, `label`, `dataset`, `width`, `height`, and `color_mode` columns or values.

The images were opened and fully decoded to verify image readability.

We checked if accessing the image files for hashing produced any errors.

We verified that each image
- had 224 × 224 pixels
- matched the dimensions listed in the metadata
- used RGB color mode
- matched the color mode listed in the metadata

### Duplicate Detection

We checked for
- duplicate image path values
- duplicate image IDs within the same dataset

SHA-256 hashes of the original image-file bytes were calculated and compared to detect exact file duplicates.

SHA-256 hashes were calculated using image color mode, image dimensions, and decoded pixel values. They were compared to detect pixel-identical duplicates.

### Generating Reports

We generated a summary report and an issue report. The summary report contains:
- UTC validation timestamp
- Total number of metadata records processed
- Number of images per dataset
- Number of detected issues in each validation category

It is found at `image_validation/reports/image_quality_summary.json`.

For every detected issue, the issue report lists
- validation category
- image path
- additional information

It is found at `image_validation/reports/image_quality_issues.csv`.

### Validation Results

All 100,000 NCT-CRC-HE-100K images and all 7,180 CRC-VAL-HE-7K images were validated.

| Validation Check | Issues Detected |
|---|---:|
| Metadata consistency | 0 |
| Missing metadata values | 0 |
| Duplicate metadata records | 0 |
| Unreadable images | 0 |
| File access errors | 0 |
| Invalid dimensions | 0 |
| Invalid color modes | 0 |
| Exact file duplicates | 0 |
| Pixel-identical duplicates | 0 |
| **Total** | **0** |

### Cleaning Decisions

Since no issues were detected, we did not remove or modify any images.

## Exploratory Data Analysis

### Representative Tissue Images

We read the 1% sample metadata and used "Matplotlib" to show three images from each of the nine tissue categories. This is found at `visual_exploration/figures/tissue_montage.png`.

![Tissue montage](visual_exploration/figures/tissue_montage.png)

### Class Distributions

We read the full metadata and filtered for the NCT-CRC-HE-100K dataset, then listed and graphed the class distributions. These are found at
- `eda/figures/class_distribution.csv`
- `eda/figures/class_distribution.png`

| Label | Count | Percentage |
|---|---|---:|
| ADI | 10,407 | 10.41 |
| BACK | 10,566 | 10.57 |
| DEB | 11,512 | 11.51 |
| LYM | 11,557 | 11.56 |
| MUC | 8,896 | 8.9 |
| MUS | 13,536 | 13.54 |
| NORM | 8,763 | 8.76 |
| STR | 10,446 | 10.45 |
| TUM | 14,317 | 14.32 |

### Image Characteristics

We generated an image statistics CSV using all 100,000 NCT-CRC-HE-100K images. For each image, we listed
- mean red channel value
- mean green channel value
- mean blue channel value
- mean brightness
- brightness standard deviation
- image ID
- class

After running `make analyze`, this is found at `eda/figures/image_statistics.csv`.

We graphed the weighted brightness distribution and within-image brightness variability using the full NCT-CRC-HE-100K dataset. We also visualized mean RGB intensity and RGB intensity distributions using up to 50 images per tissue class sampled from the 1% NCT-CRC-HE-100K subset with random seed 1. These are found at
- `eda/figures/brightness_distribution.png`
- `eda/figures/brightness_variability.png`
- `visual_exploration/figures/mean_brightness_by_tissue_class.png`
- `visual_exploration/figures/rgb_distributions_by_class.png`

![Mean RGB intensities](visual_exploration/figures/mean_brightness_by_tissue_class.png)

![RGB distributions](visual_exploration/figures/rgb_distributions_by_class.png)

### Key Observations

ADI tends to have higher red, green, and blue channel values. BACK tends to have lower red and blue channel values, and much lower green channel values. The other classes have similar brightness/RGB distributions.

## Handcrafted Feature Extraction

We implemented four handcrafted feature extraction methods to represent colorectal histopathology images using quantitative color and texture descriptors.

All features were extracted from the original 224 × 224 RGB images without spatial downsampling. Feature extraction was performed independently for each image without using its ground-truth tissue label.

### Feature Extraction Methods

| Feature Family | Configuration | Features per Image |
|---|---|---:|
| RGB Histograms | 16 normalized bins per color channel | 48 |
| GLCM | 32 gray levels, 3 distances, 4 angles, 6 texture properties | 36 |
| LBP | Uniform LBP at three neighborhood scales | 54 |
| Gabor | 3 spatial frequencies and 4 orientations | 24 |
| **Combined** | **All four feature families** | **162** |

#### RGB Color Histograms

RGB histograms characterize the global distribution of pixel intensities within each color channel.

Color is particularly relevant to histopathology because hematoxylin and eosin staining produces differences in color appearance across tissue structures.

For each image, we computed a 16-bin histogram independently for the red, green, and blue channels. Each histogram was normalized to sum to 1, producing 48 features per image.

RGB histograms provide a computationally efficient representation of tissue coloration. However, they do not capture spatial relationships between pixels, motivating the inclusion of texture descriptors.

#### Gray-Level Co-occurrence Matrix (GLCM)

GLCM features characterize texture by measuring the frequency with which pairs of grayscale pixel intensities occur at specified spatial offsets.

We selected GLCM because tissue categories may differ in their local intensity relationships, contrast, uniformity, and spatial organization.

The implementation uses:

- 32 quantized grayscale levels.
- Pixel distances of 1, 2, and 4.
- Orientations of 0°, 45°, 90°, and 135°.
- Symmetric, normalized co-occurrence matrices.

Six texture properties were calculated:

| Property | Interpretation |
|---|---|
| Contrast | Magnitude of local intensity differences |
| Dissimilarity | Absolute differences between neighboring intensities |
| Homogeneity | Similarity of neighboring pixel intensities |
| Energy | Square root of the angular second moment |
| Correlation | Linear dependence between neighboring intensities |
| Angular Second Moment (ASM) | Sum of squared co-occurrence probabilities, measuring their concentration |

For each distance and property, we retained the mean and standard deviation across the four orientations.

The resulting representation contains:

3 distances × 6 properties × 2 statistics = 36 features.

Using multiple distances captures texture relationships at different spatial scales, while aggregation across orientations reduces dependence on a single direction.

#### Local Binary Patterns (LBP)

LBP describes local texture by comparing neighboring pixel intensities with the intensity of a center pixel.

Neighbors with intensities greater than or equal to the center receive a binary value of 1, while neighbors with lower intensities receive 0.

The resulting binary pattern describes the local arrangement of relative pixel intensities.

We selected rotation-invariant uniform LBP because histopathology structures can appear at different orientations and spatial scales.

Three neighborhood configurations were used:

| Neighbors (P) | Radius (R) | Histogram Bins |
|---:|---:|---:|
| 8 | 1 | 10 |
| 16 | 2 | 18 |
| 24 | 3 | 26 |
| **Total** | | **54** |

Each histogram was independently normalized before concatenation.

Using multiple neighborhood sizes allows the representation to capture local texture patterns at different spatial scales.

Unlike GLCM, which measures statistical relationships between pairs of intensities, LBP describes local arrangements of relative pixel intensities.

#### Gabor Texture Features

Gabor filters characterize oriented texture patterns at different spatial frequencies.

A Gabor filter combines a sinusoidal wave with a Gaussian envelope, allowing it to respond to localized intensity variations at particular frequencies and orientations.

We included Gabor features because tissue structures may differ in their directional organization and characteristic spatial frequencies.

The implementation uses:

- Frequencies of 0.05, 0.10, and 0.20 cycles per pixel.
- Orientations of 0°, 45°, 90°, and 135°.
- Complex-valued Gabor kernels.
- Grayscale intensities normalized to the range [0, 1].
- FFT-based convolution with zero-padding.

The filter bank contains 12 Gabor filters.

For each filter, the magnitude of the complex response was calculated, and its mean and standard deviation were retained.

The resulting representation contains:

3 frequencies × 4 orientations × 2 statistics = 24 features.

FFT-based convolution was adopted to reduce the computational cost of feature extraction.

The original spatial-convolution implementation had an estimated runtime of approximately 19 hours, whereas the completed FFT-based extraction required approximately 3.49 hours.

The two implementations use different boundary handling and are therefore not necessarily numerically equivalent. All reported Gabor features were extracted consistently using the FFT-based implementation.

### Combined Feature Representation

The four feature families capture complementary aspects of image appearance:

- RGB: Global color distributions.
- GLCM: Spatial relationships between pixel intensities.
- LBP: Local binary texture patterns.
- Gabor: Frequency- and orientation-dependent texture.

The individual feature matrices were combined into a single 162-dimensional representation.

Feature matrices were aligned using image paths rather than row positions, with additional checks for consistent image identifiers, tissue labels, and dataset membership.

The combined feature matrix contains:

| Component | Count |
|---|---:|
| Images | 107,180 |
| Metadata columns | 4 |
| RGB features | 48 |
| GLCM features | 36 |
| LBP features | 54 |
| Gabor features | 24 |
| Total numerical features per image | 162 |
| Total columns | 166 |

The metadata columns are `id`, `path`, `label`, and `dataset`.

The combination preserves the original feature values and allows downstream experiments to select individual feature families or combinations without repeating feature extraction.

No learned standardization or dimensionality reduction was applied during feature extraction or combination.

Any learned preprocessing transformations used for predictive modeling must be fitted using training data only.

### Extraction Results

All four feature families were successfully extracted from the complete collection of 107,180 images.

| Feature Family | Images Processed | Features | Extraction Time |
|---|---:|---:|---:|
| RGB | 107,180 | 48 | 25.89 min |
| GLCM | 107,180 | 36 | 25.93 min |
| LBP | 107,180 | 54 | 121.48 min |
| Gabor | 107,180 | 24 | 209.56 min |
| **Total** | **107,180** | **162** | **382.86 min** |

The total feature extraction time was approximately 6 hours and 23 minutes in the local Windows environment.

RGB and GLCM were the least computationally expensive representations to extract, while Gabor required the most processing time.

These measurements illustrate the computational trade-offs associated with extracting different types of image information.

Extraction was performed in batches of 1,000 images, with progress saved after each batch to support checkpoint-based recovery.

### Feature Validation

All four individual feature matrices and the combined feature matrix passed their validation checks.

| Validation Metric | Result |
|---|---:|
| Images processed | 107,180 |
| Features per image | 162 |
| Total numerical feature values | 17,363,160 |
| Missing values | 0 |
| Non-finite feature values | 0 |
| Duplicate image paths | 0 |
| Individual feature matrices validated | 4/4 |
| Combined feature matrix validated | Passed |
| Automated unit tests passed | 25/25 |

Additional validation confirmed that:

- RGB histograms were nonnegative and independently normalized for each color channel.
- GLCM statistics satisfied their expected numerical constraints.
- All three LBP histograms were independently normalized.
- Gabor magnitude statistics were finite and nonnegative.
- No constant GLCM, LBP, or Gabor feature columns were identified.
- All 162 combined features matched their corresponding original feature values within the configured numerical tolerances.

Following the project's metadata path update, all 107,180 image records in each of the five feature matrices were checked against the regenerated metadata.

The image identifiers, tissue labels, dataset membership, and resolved image paths were consistent.

The path update preserved all original numerical feature values, and all five feature matrices passed validation again.

The automated unit tests use synthetic images and verify feature dimensions, numerical validity, deterministic behavior, histogram normalization, known mathematical responses, feature naming, and the combined representation.

All 25 tests passed in 6.40 seconds on Windows using Python 3.11.3 and pytest 9.0.3.

### Exploratory Feature Analysis

Exploratory analysis was performed to investigate:

1. Differences in feature distributions across tissue classes.
2. Correlations and redundancy between extracted features.
3. The ability of individual features to distinguish tissue categories.

All exploratory analyses used only the 100,000 images from NCT-CRC-HE-100K.

The independent CRC-VAL-HE-7K dataset was excluded from exploratory analysis.

#### Class-Wise Feature Distributions

Representative features from each family were visualized using boxplots across the nine tissue classes.

The boxplots display the median, interquartile range, and whiskers for each feature within each class. Outliers are hidden to improve readability.

**RGB Histograms**

![RGB feature distributions](handcrafted_features/figures/class_distributions/rgb_class_distributions.png)

The RGB distributions reveal differences in color appearance across tissue categories.

Cancer-associated stroma (STR) exhibits relatively high values in selected green and blue intensity bins, while mucus (MUC) exhibits a relatively high median in the selected blue histogram bin.

However, considerable overlap exists between several tissue categories.

These findings suggest that color distributions contain class-dependent information, but individual histogram bins are insufficient to distinguish all nine classes.

**GLCM Features**

![GLCM feature distributions](handcrafted_features/figures/class_distributions/glcm_class_distributions.png)

Background (BACK) exhibits relatively low contrast and substantially higher homogeneity than most tissue categories.

This is consistent with the comparatively uniform grayscale appearance of background images.

Lymphocytes (LYM) and colorectal adenocarcinoma epithelium (TUM) exhibit relatively high contrast in the selected feature.

These differences indicate that GLCM captures class-dependent variation in local texture.

**LBP Features**

![LBP feature distributions](handcrafted_features/figures/class_distributions/lbp_class_distributions.png)

The LBP distributions reveal differences in the frequencies of local binary texture patterns.

Lymphocytes exhibit relatively distinct distributions in selected histogram bins, while background generally exhibits low values in the selected features.

Several other tissue categories have overlapping distributions, indicating that individual LBP bins do not completely separate the classes.

**Gabor Features**

![Gabor feature distributions](handcrafted_features/figures/class_distributions/gabor_class_distributions.png)

Lymphocytes exhibit relatively high Gabor response magnitudes, while background exhibits consistently low responses in the selected features.

Normal colon mucosa (NORM) also exhibits relatively high responses for some lower-frequency filters.

These findings suggest that oriented texture responses capture meaningful differences in tissue appearance.

**Interpretation**

The four feature families capture different aspects of histopathology image appearance.

Although individual features distinguish certain tissue categories, substantial overlap remains between several classes.

These observations motivate evaluating multiple color and texture descriptors together rather than relying on individual features.

#### Feature Correlation Analysis

Pearson correlation coefficients were calculated between all 162 handcrafted features using the development dataset.

The analysis investigates whether different features contain redundant information.

Separate heatmaps were generated for each feature family, while highly correlated pairs were identified across the complete combined representation.

**RGB Correlations**

![RGB correlations](handcrafted_features/figures/correlations/rgb_correlation.png)

RGB features exhibit structured correlations between neighboring intensity bins and across color channels.

Some relationships are influenced by the normalization constraint requiring each channel histogram to sum to 1.

**GLCM Correlations**

![GLCM correlations](handcrafted_features/figures/correlations/glcm_correlation.png)

GLCM features exhibit strong correlations between several texture properties, particularly when the same property is measured at different pixel distances.

This indicates substantial redundancy within the multi-distance GLCM representation.

**LBP Correlations**

![LBP correlations](handcrafted_features/figures/correlations/lbp_correlation.png)

The LBP correlation heatmap exhibits block structures associated with the three neighborhood configurations.

Several histogram bins are strongly correlated across neighborhood scales, suggesting that related local texture patterns are captured at different spatial resolutions.

**Gabor Correlations**

![Gabor correlations](handcrafted_features/figures/correlations/gabor_correlation.png)

Gabor features exhibit predominantly positive correlations, with varying strengths across frequencies, orientations, and response statistics.

No Gabor feature pairs reached the selected absolute correlation threshold of 0.95.

This does not imply that Gabor features are uncorrelated, since several pairs exhibit correlations below the selected threshold.

**Highly Correlated Feature Pairs**

Using an absolute Pearson correlation threshold of 0.95, we identified 59 highly correlated pairs.

| Feature Family | Number of Features | Highly Correlated Pairs |
|---|---:|---:|
| RGB | 48 | 2 |
| GLCM | 36 | 26 |
| LBP | 54 | 31 |
| Gabor | 24 | 0 |
| **Total** | **162** | **59** |

Examples of the strongest correlations include:

| Feature 1 | Feature 2 | Absolute Correlation |
|---|---|---:|
| `glcm_d1_energy_mean` | `glcm_d2_energy_mean` | 0.999767 |
| `glcm_d1_asm_mean` | `glcm_d2_asm_mean` | 0.999622 |
| `glcm_d2_energy_mean` | `glcm_d4_energy_mean` | 0.998752 |

All 59 highly correlated pairs occurred within individual feature families.

No cross-family feature pairs reached the selected absolute correlation threshold.

This suggests that substantial redundancy exists within GLCM and LBP representations. However, the absence of extremely high cross-family correlations does not establish statistical independence or complementary predictive value.

Highly correlated features were retained because removing redundant features does not necessarily improve downstream model performance.

The complete correlation results are available in [highly_correlated_features.csv](handcrafted_features/figures/correlations/highly_correlated_features.csv).

#### Feature Discriminativeness Analysis

One-way Analysis of Variance (ANOVA) was used to investigate differences in individual feature values across the nine tissue categories.

For each feature, the ANOVA F-statistic compares between-class variation against within-class variation:

F = Between-class mean square / Within-class mean square

Higher F-statistics indicate stronger differences between class means relative to within-class variability.

![Top 20 ANOVA features](handcrafted_features/figures/feature_analysis/top_features_anova.png)

The highest-ranked individual feature from each family was:

| Family | Highest-Ranked Feature | F-statistic |
|---|---|---:|
| RGB | `g_hist_012` | 11,280.81 |
| GLCM | `glcm_d4_homogeneity_mean` | 53,565.36 |
| LBP | `lbp_p8_r1_hist_002` | 58,266.41 |
| Gabor | `gabor_f0.10_theta45_mean` | 24,926.87 |

The distribution of feature families among the 20 highest-ranked individual features was:

| Feature Family | Features in Top 20 |
|---|---:|
| GLCM | 11 |
| LBP | 6 |
| Gabor | 3 |
| RGB | 0 |
| **Total** | **20** |

GLCM and LBP account for 17 of the 20 highest-ranked features, demonstrating strong class-dependent mean differences for several grayscale texture descriptors.

However, ANOVA evaluates each feature independently. It does not measure interactions between features or their incremental contribution to a classifier.

Consequently, the absence of RGB features among the top 20 does not imply that color information is unimportant for tissue classification.

Several highly ranked features are also strongly correlated, meaning that high individual F-statistics do not necessarily correspond to unique information.

The ANOVA results are intended for descriptive analysis rather than confirmatory biological inference.

Any ANOVA-based feature selection used in predictive modeling would need to be fitted exclusively on training data.

The complete rankings are available in [feature_anova_scores.csv](handcrafted_features/figures/feature_analysis/feature_anova_scores.csv).

### Handcrafted Feature Analysis Summary

The handcrafted feature extraction and exploratory analysis produced three main findings:

1. **Handcrafted features capture class-dependent differences.** Color and texture distributions vary across tissue categories, although individual features exhibit substantial overlap.

2. **Some feature families contain substantial redundancy.** The correlation analysis identified 59 highly correlated feature pairs, primarily within GLCM and LBP.

3. **Texture descriptors dominate individual ANOVA rankings.** GLCM and LBP account for 17 of the 20 highest-ranked features. However, individual feature rankings cannot establish the effectiveness of complete feature representations.

These findings motivate evaluating individual and combined feature representations through supervised classification and unsupervised clustering.

All nine exploratory figures and both analysis CSV files were successfully regenerated following the metadata update, with no changes detected in the tracked analysis artifacts.

Detailed implementation instructions, extraction commands, validation results, and additional analysis are available in the [Handcrafted Feature Extraction README](handcrafted_features/README.md).

## SVD-Based Feature Representation

### Motivation
The goal is a pixel-based representation to compare against the handcrafted features by person 2.
The raw 224x224 RGB images are too much computation for classical models on 100k images.
We test whether raw compressed pixel structure is enough to classify tissue.

### Image Downsampling and Pixel Representation
Each image is converted to RGB and downsampled 224 -> 32x32.
Each image is flattened in (row, column, channel) order: 32x32x3 = 3,072 features (64x64x3 = 12,288).

### SVD Methodology
Scale pixels to [0, 1], subtract the mean training image, then run randomized SVD.

### Training-Only Transformation Fitting
The SVD is fitted only on the 80,000 train images.
The 20,000 val images and the 7,180 CRC-VAL-HE-7K test images are only transformed with the already-fitted model.

### Explained Variance
Component 1 alone explains 48.0% of the variance, which may largely reflect overall brightness and stain intensity.
80% is reached at k = 158.

### Reconstruction Analysis
Validation images rebuilt from k = 8 components keep only the average color.
k = 32 adds coarse layout.
k = 128-256 recovers recognizable structure, such as glands in NORM and fat cell outlines in ADI.

### Computational Performance
Measured on 80K train images with 16 cores, 13 GB RAM, WSL2.
Fit time is the median of 3 fits.

| Res | k | Fit time | Peak mem | Var. explained |
|---|---:|---:|---:|---:|
| 32x32 | 16 | 2.8 s | 1.01 GB | 61.8% |
| 32x32 | 64 | 3.2 s | 1.06 GB | 71.8% |
| 32x32 | 256 | 6.7 s | 1.24 GB | 84.8% |
| 64x64 | 16 | 8.9 s | 3.96 GB | 52.1% |
| 64x64 | 64 | 10.1 s | 4.01 GB | 60.8% |
| 64x64 | 256 | 19.6 s | 4.20 GB | 72.9% |

### SVD Representation Summary
Best SVD result: Random Forest, k = 32, macro F1 0.698.
Logistic Regression is about 0.50 for every k.
That is below the RGB histogram baseline (LR 0.781, RF 0.933) and all handcrafted features (RF 0.963).
High explained variance doesn't mean good class separation.
SVD applied to flattened pixels is sensitive to the spatial position of image structures, whereas tissue classification often depends more on the presence of characteristic structures and textures than on their exact positions within a patch. This may partly explain the weaker classification performance.

## Supervised Classification

### Experimental Design

The supervised classification experiments aim to evaluate how different image representations and classical machine learning models perform on nine-class colorectal histopathology tissue classification.

The NCT-CRC-HE-100K development dataset was divided into a stratified 80/20 split:

- Training set: 80,000 images
- Internal validation set: 20,000 images

The separate CRC-VAL-HE-7K dataset containing 7,180 images was reserved for independent test evaluation.

The same internal training and validation split was used for handcrafted and SVD-based classification to ensure a fair comparison. The independent test set was reserved for final evaluation.

### Feature Configurations

Different feature configurations were evaluated to compare the predictive contributions of color information, texture information, and SVD-based representations.

| Feature Configuration | Number of Features |
| --- | ---: |
| RGB Histogram | 48 |
| GLCM | 36 |
| LBP | 54 |
| Gabor | 24 |
| RGB + GLCM | 84 |
| RGB + LBP | 102 |
| Texture (GLCM + LBP + Gabor) | 114 |
| All Handcrafted Features | 162 |
| SVD | 32, 64, 128, 256 |

RGB histograms capture color distributions, while GLCM, LBP, and Gabor features capture complementary texture characteristics. Combining these features provides a more comprehensive representation of tissue patches.

### Baseline Models

Two baseline models were used to establish reference performance:

- Dummy Classifier: provides a simple majority-class benchmark.
- Logistic Regression with RGB histograms: provides a color-based classification benchmark.

| Baseline Model | Accuracy | Macro F1 |
| --- | ---: | ---: |
| Dummy Classifier | 14.32% | 2.78% |
| Logistic Regression + RGB | 78.56% | 78.15% |

The original project objective was to improve macro F1 by at least five percentage points over the RGB Logistic Regression baseline.

### Classification Models and Justification

Three classical machine learning models were evaluated:

- **Logistic Regression:** provides a simple and interpretable linear classification model.
- **Decision Tree:** captures nonlinear relationships and feature interactions through decision rules.
- **Random Forest:** combines multiple decision trees to improve predictive performance and reduce the risk of overfitting compared with a single decision tree.

Random Forest is particularly suitable for evaluating combinations of color and texture features because it can capture nonlinear interactions between different feature types.

### Preprocessing and Training Procedure

All handcrafted feature configurations were evaluated using the same stratified training and validation split with random seed 4266457447.

StandardScaler was fitted only on the training data for Logistic Regression. Decision Tree and Random Forest were trained using unscaled features.

The model configurations were:

- Logistic Regression: C = 1, lbfgs solver, maximum 2,000 iterations.
- Decision Tree: default hyperparameters.
- Random Forest: 100 trees.

No hyperparameter search was performed. Model and feature configuration selection was based exclusively on internal validation performance.

The handcrafted and SVD feature tables were verified to have matching image IDs, labels, and split memberships.

### Evaluation Metrics

The models were evaluated using the following metrics:

- **Accuracy:** the proportion of correctly classified images.
- **Precision:** the proportion of predicted samples of a class that are correctly classified.
- **Recall:** the proportion of actual samples of a class that are correctly identified.
- **F1-score:** the harmonic mean of precision and recall.
- **Macro F1:** the unweighted average F1-score across all nine classes.
- **Weighted F1:** the average F1-score weighted by class support.
- **Confusion Matrix:** identifies classification errors between tissue categories.

Macro F1 was used as the primary model selection metric because it assigns equal importance to each tissue class regardless of class frequency.

Reported performance differences are calculated using unrounded metric values and may therefore differ slightly from differences calculated using the rounded percentages displayed in the tables.

### Handcrafted Feature Classification Results

The following results were obtained on the internal validation set.

| Model | Features | Accuracy | Macro F1 |
| --- | --- | ---: | ---: |
| Random Forest | All Handcrafted | 96.39% | 96.32% |
| Logistic Regression | All Handcrafted | 94.78% | 94.70% |
| Random Forest | RGB | 93.52% | 93.32% |
| Logistic Regression | RGB + LBP | 92.29% | 92.08% |
| Logistic Regression | Texture | 90.40% | 90.31% |
| Logistic Regression | RGB + GLCM | 90.03% | 89.92% |
| Decision Tree | All Handcrafted | 89.95% | 89.77% |
| Random Forest | LBP | 88.60% | 88.57% |
| Random Forest | GLCM | 83.08% | 82.85% |
| Random Forest | Gabor | 83.09% | 82.75% |
| Logistic Regression | LBP | 82.51% | 82.24% |
| Logistic Regression | RGB | 78.56% | 78.15% |
| Logistic Regression | GLCM | 74.45% | 73.75% |
| Logistic Regression | Gabor | 65.21% | 64.24% |
| Dummy Classifier | RGB | 14.32% | 2.78% |

Random Forest with all 162 handcrafted features achieved the highest validation performance, with 96.39% accuracy and 96.32% macro F1.

Compared with the RGB Logistic Regression baseline, macro F1 improved by 18.17 percentage points, exceeding the original five-percentage-point improvement target.

The combined handcrafted representation performed better than individual feature groups, suggesting that color and texture information provide complementary predictive information.

### SVD Classification Results

Logistic Regression and Random Forest were also evaluated using SVD-based image representations.

| Model | SVD Components | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| Random Forest | 32 | 70.78% | 69.75% |
| Random Forest | 64 | 69.43% | 68.28% |
| Random Forest | 128 | 67.51% | 66.03% |
| Random Forest | 256 | 66.85% | 65.04% |
| Logistic Regression | 32 | 54.16% | 50.17% |
| Logistic Regression | 64 | 53.93% | 49.79% |
| Logistic Regression | 128 | 53.69% | 49.82% |
| Logistic Regression | 256 | 53.21% | 49.69% |

The best SVD-based model was Random Forest with 32 components, achieving 70.78% accuracy and 69.75% macro F1.

Increasing the number of SVD components did not improve classification performance in these experiments. Preserving more image variance does not necessarily preserve more information relevant to tissue classification.

### Comparison of Image Representations

| Representation | Best Evaluated Model | Macro F1 |
| --- | --- | ---: |
| RGB | Random Forest | 93.32% |
| Texture | Logistic Regression | 90.31% |
| All Handcrafted | Random Forest | 96.32% |
| SVD | Random Forest | 69.75% |

![SVD vs Handcrafted Classification](supervised_classification/svd_vs_handcrafted.png)

For both Logistic Regression and Random Forest, all evaluated handcrafted feature configurations outperformed the SVD representations when compared using the same classifier on the shared internal validation split.

The best handcrafted model exceeded the best SVD model by approximately 26.56 percentage points in macro F1.

One possible explanation is that handcrafted features explicitly summarize color and texture characteristics relevant to tissue morphology, whereas SVD captures pixel-level variation without directly considering class labels.

These results demonstrate the effectiveness of handcrafted features for this dataset, but do not establish that handcrafted representations are universally superior to dimensionality reduction methods.

### Class-Specific Performance and Error Analysis

The best Random Forest model achieved strong performance across all nine tissue classes on the internal validation set.

| Class | Precision | Recall | F1-score |
| --- | ---: | ---: | ---: |
| ADI | 0.9957 | 0.9947 | 0.9952 |
| BACK | 0.9958 | 1.0000 | 0.9979 |
| DEB | 0.9698 | 0.9631 | 0.9664 |
| LYM | 0.9974 | 0.9952 | 0.9963 |
| MUC | 0.9423 | 0.9539 | 0.9480 |
| MUS | 0.9596 | 0.9560 | 0.9578 |
| NORM | 0.9319 | 0.9293 | 0.9306 |
| STR | 0.9236 | 0.9196 | 0.9216 |
| TUM | 0.9521 | 0.9574 | 0.9547 |

![Internal Validation Confusion Matrix](supervised_classification/best_confusion_matrix.png)

The most frequent internal validation errors included:

- MUS classified as STR: 92 images.
- STR classified as MUS: 68 images.
- TUM classified as NORM: 59 images.
- NORM classified as TUM: 56 images.

These errors suggest that distinguishing tissue classes with potentially similar morphological and texture characteristics remains challenging.

### Independent Test Evaluation

After selecting Random Forest with all 162 handcrafted features based on internal validation performance, the model was refitted using all 100,000 images in the NCT-CRC-HE-100K development dataset.

The finalized model was then evaluated on the independent CRC-VAL-HE-7K dataset containing 7,180 images. The independent test data was not used for model selection, training, or hyperparameter tuning.

| Metric | Internal Validation | Independent Test |
| --- | ---: | ---: |
| Accuracy | 96.39% | 84.30% |
| Macro F1 | 96.32% | 81.87% |
| Weighted F1 | 96.39% | 84.71% |

The independent test results showed a decrease of 12.09 percentage points in accuracy and 14.44 percentage points in macro F1.

#### Independent Test Per-Class Results

| Class | Precision | Recall | F1-score | Support |
| --- | ---: | ---: | ---: | ---: |
| ADI | 0.9927 | 0.8161 | 0.8958 | 1338 |
| BACK | 0.9713 | 1.0000 | 0.9855 | 847 |
| DEB | 0.8165 | 0.9322 | 0.8705 | 339 |
| LYM | 0.9072 | 0.9558 | 0.9309 | 634 |
| MUC | 0.8765 | 0.8367 | 0.8562 | 1035 |
| MUS | 0.6123 | 0.7044 | 0.6551 | 592 |
| NORM | 0.8482 | 0.7314 | 0.7855 | 741 |
| STR | 0.4394 | 0.5772 | 0.4990 | 421 |
| TUM | 0.8700 | 0.9116 | 0.8903 | 1233 |

![Independent Test Confusion Matrix](supervised_classification/independent_test_results/confusion_matrix.png)

BACK and LYM achieved the highest independent test F1-scores, while STR and MUS achieved the lowest.

The most frequent independent test classification errors included:

- MUS classified as STR: 153 images.
- ADI classified as MUS: 148 images.
- MUC classified as STR: 133 images.
- NORM classified as TUM: 94 images.
- STR classified as MUS: 86 images.

The performance decrease indicates that strong internal validation results do not necessarily translate into equally strong performance on an independent dataset.

Potential differences in staining, image characteristics, and class distributions may contribute to this generalization gap, although further investigation is needed.

Detailed results are available in [RESULTS.md](supervised_classification/RESULTS.md).

### Supervised Classification Summary

The supervised classification experiments demonstrated that combining handcrafted color and texture features substantially improved tissue classification performance.

Random Forest with all 162 handcrafted features was the best-performing model, achieving 96.39% accuracy and 96.32% macro F1 on the internal validation set. The macro F1 improvement of 18.17 percentage points over the RGB Logistic Regression baseline exceeded the original project objective.

Handcrafted features outperformed the evaluated SVD-based representations, highlighting the usefulness of explicit color and texture descriptors for this classification task.

On the independent test dataset, the finalized Random Forest model achieved 84.30% accuracy, 81.87% macro F1, and 84.71% weighted F1.

Although the independent test results demonstrate the model's ability to generalize to unseen images, the performance decrease and class-specific errors highlight remaining limitations, particularly for muscle and cancer-associated stroma classification.

These findings support the effectiveness of classical machine learning with handcrafted features for histopathology tissue-patch classification, while emphasizing the importance of independent evaluation.

## Unsupervised Clustering

###  Experimental Design

This analysis tests how well unsupervised clustering of handcrafted image features recovers the known tissue labels in the `NCT-CRC-HE-100K` dataset.  
  
Two clustering techniques are compared: K-Means with K-Means++ initialization and agglomerative (hierarchical) clustering using Ward linkage. Each is run on seven feature subsets with k = 9, matching the nine tissue classes. Tissue labels are not used for clustering, only afterward to evaluate label agreement (ARI and NMI), build composition tables, and color PCA plots. Silhouette scores evaluate cluster structure without using the ground-truth tissue labels.

Because the clustering is unsupervised, the results are exploratory. They show which feature groups create the most meaningful clusters. Every random step uses a fixed seed of 5, so runs are reproducible.

### Feature Configurations and Preprocessing

The handcrafted features are grouped into four families and combined into seven feature sets:

| Feature Set | # Features | Contents |
|---|---:|---|
| RGB | 48 | R,G,B color histograms |
| GLCM | 36 | Gray-level co-occurrence matrix texture features |
| LBP | 54 | Local binary pattern features |
| Gabor | 24 | Gabor filter responses |
| RGB + GLCM | 84 | RGB + GLCM |
| Texture | 114 | GLCM + LBP + Gabor |
| All Features | 162 | All handcrafted features |

Only rows from `NCT-CRC-HE-100K` are used. Metadata columns (`id`, `path`, `label`, `dataset`) are excluded from the features. Each feature set is standardized with `StandardScaler` (zero mean, unit variance) before clustering, so features with larger numeric ranges do not dominate the distance calculations.

### K-Means Clustering

K-Means uses K-Means++ initialization for better initial centroid selection.

- 9 clusters
- `init="k-means++"`
- `n_init=20` (20 restarts, keeping the best run)
- `random_state=5`
- Run on all 100,000 images in the NCT-CRC-HE-100K development dataset

### Hierarchical Clustering

Hierarchical clustering uses bottom-up agglomerative clustering with Ward linkage, which merges the pair of clusters that least increases within-cluster variance. 

- 9 clusters
- `linkage="ward"`
- Run on a random subset of 15,000 images, drawn with `np.random.default_rng(5)` and the same subset for every feature set

Because hierarchical clustering is memory intensive, a smaller subset of images is used. Ward clustering is deterministic for a fixed input, so the randomness comes from selecting the subsample.

### Evaluation Metrics

- **ARI (Adjusted Rand Index):** agreement between clusters and known labels, adjusted for chance. 1 is a perfect match, 0 is chance level, and values can go negative.
- **NMI (Normalized Mutual Information):** how much information the clusters share with the labels, from 0 to 1.
- **Silhouette score:** how compact and well separated the clusters are in feature space, from -1 to 1. It does not use the labels. It is estimated on a random sample of 5,000 rows for K-Means++ and 2,000 for hierarchical clustering to reduce computation.

Higher is better for all three. ARI and NMI measure alignment with tissue labels, while silhouette measures cluster structure.

### Clustering Results

**K-Means++ (all images, seed 5)** 

| Feature Set | # Features | ARI | NMI | Silhouette |
|---|---:|---:|---:|---:|
| All Features | 162 | 0.2736 | 0.4422 | 0.1719 |
| Texture | 114 | 0.2693 | 0.4440 | 0.2307 |
| Gabor | 24 | 0.2332 | 0.3745 | 0.2374 |
| LBP | 54 | 0.2018 | 0.3747 | 0.3175 |
| GLCM | 36 | 0.1949 | 0.3437 | 0.2548 |
| RGB + GLCM | 84 | 0.1725 | 0.3593 | 0.1719 |
| RGB | 48 | 0.1281 | 0.3026 | 0.2260 |

![K-Means scores by feature set](unsupervised_clustering/clusteringResults/kmeans/scores.png)


**Hierarchical (15,000-image subset, seed 5)**

| Feature Set | # Features | ARI | NMI | Silhouette |
|---|---:|---:|---:|---:|
| All Features | 162 | 0.2544 | 0.4711 | 0.1766 |
| Texture | 114 | 0.2440 | 0.4299 | 0.1710 |
| Gabor | 24 | 0.2410 | 0.4000 | 0.1975 |
| LBP | 54 | 0.2148 | 0.3919 | 0.2837 |
| GLCM | 36 | 0.1776 | 0.3440 | 0.2157 |
| RGB + GLCM | 84 | 0.1680 | 0.3614 | 0.1451 |
| RGB | 48 | 0.1263 | 0.3092 | 0.1778 |

![Hierarchical clustering scores by feature set](unsupervised_clustering/clusteringResults/hierarchical/scores.png)

Key observations:

- **Best alignment:** All Features has the highest ARI for both methods (0.2736 K-Means++, 0.2544 hierarchical). Texture is a close second. For NMI, Texture is highest for K-Means++ (0.4440) and All Features for hierarchical (0.4711).
- **Weakest:** RGB has the lowest ARI and NMI under both methods, so color histograms by themselves do not separate the tissue classes well.
- **Silhouette vs. label agreement:** LBP has the highest silhouette for both methods (0.3175 and 0.2837) but only mid-range ARI and NMI, so tight clusters do not necessarily match the tissue labels. This can be seen by the PCA plots as well.
- **Method comparison:** The feature-set rankings by ARI are almost identical across methods. K-Means++ has the higher ARI for most feature sets, while hierarchical is slightly higher for Gabor and LBP, and has a higher NMI for All Features. The methods are scored on different amounts of data, so these differences are only approximate.

These observations are consistent with the supervised learning results: the combined handcrafted feature representation achieved the highest ARI for both clustering methods and the highest supervised classification macro F1. However, clustering performance does not directly establish supervised classification performance.

Scores for each method are in `clustering_scores.csv` within `clusteringResults/kmeans/` and `clusteringResults/hierarchical/`. Each folder also has a `scores.png` line graph of ARI, NMI, and silhouette per feature set.

### Cluster Composition Analysis

For each method and feature set, two tables describe what is inside each cluster:

- `*_composition_counts.csv`: number of images from each known tissue label in each cluster.
- `*_composition_percent.csv`: percentage of each cluster belonging to each known label, so each row sums to about 100%.

A pure cluster is dominated by one tissue label. A mixed cluster contains several labels, and a tissue class split across many clusters means the features do not isolate it well. Because ARI and NMI are moderate for every feature set, many clusters are expected to be mixed.

Below are the cluster composition counts for K-Means with the `All Features` group.
| Cluster | ADI | BACK | DEB | LYM | MUC | MUS | NORM | STR | TUM |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 2 | 231 | 10636 | 28 | 6 | 232 | 101 | 33 |
| 1 | 365 | 20 | 1420 | 268 | 3062 | 2685 | 3880 | 1412 | 8326 |
| 2 | 2153 | 2565 | 62 | 4 | 35 | 53 | 3 | 0 | 10 |
| 3 | 0 | 3362 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 4 | 96 | 555 | 4072 | 649 | 2940 | 1024 | 4574 | 2096 | 4134 |
| 5 | 0 | 3399 | 20 | 0 | 0 | 0 | 0 | 0 | 0 |
| 6 | 7644 | 470 | 9 | 0 | 14 | 241 | 5 | 1 | 28 |
| 7 | 147 | 0 | 1598 | 0 | 662 | 6231 | 46 | 3745 | 697 |
| 8 | 2 | 193 | 4100 | 0 | 2155 | 3296 | 23 | 3091 | 1089 |

Note that the hierarchical tables describe only the 15,000-image subset. The K-Means++ tables cover the full dataset, so the counts are not directly comparable.


### Low-Dimensional Visualizations

Each feature-set folder contains a `pca.png` with two side-by-side scatter plots of the standardized features projected onto their first two principal components:

- **Left:** points colored by the known tissue label.
- **Right:** points colored by the cluster assignment (K-Means++ or agglomerative).

![K-Means PCA, All Features](unsupervised_clustering/clusteringResults/kmeans/All_Features/pca.png)
This plot shows the PCA visualization of K-Means clustering using the `All Features` group. The cluster composition results indicate that some tissue types, such as BACK and LYM, are relatively well isolated, whereas other tissue types exhibit substantial mixing across clusters.

The plot title shows the method, ARI, NMI, and the percentage of variance explained by the two components. Hierarchical plots use the 15,000-image subset, while K-Means++ plots use the full dataset. Two components capture only part of the variance, so overlapping points in the plot do not necessarily mean the clusters are inseparable in the full feature space.

### Unsupervised Clustering Summary

- Handcrafted features capture some tissue structure, but alignment with the labels is modest. The best ARI score was roughly 0.27, and the best NMI was about 0.47.
- Using all features gives the highest ARI for both clustering methods, with the Texture features (GLCM, LBP, Gabor) close behind. Color histograms alone have the lowest ARI and NMI. These findings are consistent with the supervised learning results, where the `All Features` group achieved the highest classification performance.
- Silhouette and label agreement do not always agree, as seen with the Local Binary Pattern (LBP) features. Direct silhouette comparisons across the two methods are limited because the scores are computed on different samples.
- These results are exploratory. Hierarchical clustering uses a 15,000-image subset whose class proportions may differ from those of the full development dataset. Both methods were evaluated using fixed seeds and k = 9, so there are no estimates of variability across different seeds. The findings help inform which feature groups to prioritize in supervised classification.

## Discussion and Key Findings

### Research Question 1: Classification Performance

The supervised classification experiments demonstrate that classical machine learning models can effectively distinguish colorectal histopathology tissue categories using handcrafted image features.

Random Forest with all 162 handcrafted features achieved the highest internal validation performance, with an accuracy of 96.39% and a macro F1-score of 96.32%. This substantially exceeded both the majority-class baseline, which achieved a macro F1-score of 2.78%, and the RGB Logistic Regression baseline, which achieved a macro F1-score of 78.15%.

When evaluated using the same combined handcrafted representation, Random Forest outperformed Logistic Regression and Decision Tree, which achieved macro F1-scores of 94.70% and 89.77%, respectively. These results suggest that combining multiple decision trees and modeling nonlinear relationships between features can be beneficial for tissue classification.

However, strong internal validation performance did not translate into equally strong performance on the independent dataset. After refitting the selected Random Forest model on all 100,000 development images, the model achieved an accuracy of 84.30% and a macro F1-score of 81.87% on the 7,180 independent test images.

The decrease in macro F1 of approximately 14.44 percentage points highlights the importance of independent evaluation. Potential differences in staining, image characteristics, and tissue distributions may contribute to this generalization gap, although their individual effects were not investigated.

Classification performance also varied across tissue categories. Background (BACK) and lymphocytes (LYM) remained highly distinguishable on the independent dataset, while smooth muscle (MUS) and cancer-associated stroma (STR) achieved substantially lower F1-scores of 65.51% and 49.90%, respectively. Frequent misclassification between MUS and STR in both evaluation datasets suggests that the current feature representation has limitations in distinguishing these tissue types.

Overall, the results demonstrate that classical machine learning provides an effective approach to colorectal histopathology tissue-patch classification. Nevertheless, the independent evaluation reveals limitations in generalization and class-specific performance that are not fully reflected by internal validation metrics alone. These findings support the feasibility of classical machine learning for tissue-patch classification but do not establish its suitability for patient-level clinical diagnosis.

### Research Question 2: Image Representation

The experimental results demonstrate that the choice of image representation substantially affects colorectal histopathology classification performance.

Among the evaluated representations, combining all four handcrafted feature families produced the strongest classification results. Random Forest achieved a macro F1-score of 96.32% using all 162 handcrafted features, compared with 93.32% using RGB histograms alone. Similarly, Logistic Regression improved from 78.15% macro F1 using RGB histograms to 94.70% using the combined representation.

These improvements of 3.00 and 16.56 percentage points, respectively, demonstrate that incorporating texture information alongside color information can improve classification performance while holding the classification algorithm fixed.

The supervised classification results also provide additional context for the exploratory feature analysis. Although GLCM and LBP accounted for 17 of the 20 highest-ranked individual features according to ANOVA, RGB histograms achieved the strongest classification performance among the individual feature families when evaluated using Random Forest.

This distinction highlights that individual feature discriminativeness does not necessarily determine the predictive effectiveness of an entire feature representation. Classification performance also depends on relationships between features, feature redundancy, and the ability of a model to utilize multiple features jointly.

The correlation analysis identified 59 highly correlated feature pairs, primarily within GLCM and LBP. Nevertheless, the combined representation achieved the strongest classification performance without removing these features. Further experiments would be necessary to determine whether feature selection could reduce dimensionality and computational cost without sacrificing predictive performance.

The handcrafted representations also outperformed the evaluated SVD-based pixel representations when compared using the same classifier on the shared internal validation split. The best SVD configuration, Random Forest with 32 components, achieved a macro F1-score of 69.75%, approximately 26.56 percentage points below Random Forest with all handcrafted features.

Increasing the number of retained SVD components did not improve classification performance. Although 256 components preserved approximately 84.8% of the variance in the downsampled training images, Random Forest achieved a macro F1-score of only 65.04% using this representation.

These findings demonstrate that preserving a greater proportion of image variance does not necessarily preserve more information relevant to tissue classification. SVD identifies directions of maximum pixel-level variance without explicitly considering tissue labels or morphological characteristics.

Potential explanations for the weaker SVD classification performance include the loss of fine-scale texture during downsampling and the dependence of pixel-based representations on the spatial positions of tissue structures. However, the individual contributions of these factors were not experimentally isolated.

The results also highlight computational considerations associated with different image representations. SVD fitting was computationally efficient after image downsampling, whereas extracting all four handcrafted feature families required approximately 6 hours and 23 minutes. However, these measurements represent different stages of their respective pipelines and were obtained in different execution environments. A controlled end-to-end runtime comparison would be necessary to establish the relative computational efficiency of the two approaches.

Overall, the combined handcrafted representation was the most effective representation evaluated in this study. The results support the use of complementary color and texture descriptors for colorectal histopathology tissue classification. However, because only the selected handcrafted model was evaluated on the independent test dataset, the relative generalization performance of handcrafted and SVD-based representations remains undetermined.

### Research Question 3: Unsupervised Clustering

The unsupervised clustering experiments demonstrate that handcrafted image features capture meaningful differences in colorectal tissue appearance, although the resulting clusters only partially correspond to the known tissue categories.

The combined representation containing all 162 handcrafted features achieved the highest Adjusted Rand Index (ARI) for both K-Means and hierarchical clustering, with scores of 0.2736 and 0.2544, respectively. The combined texture representation achieved the highest Normalized Mutual Information (NMI) for K-Means at 0.4440, while the complete handcrafted representation achieved the highest NMI for hierarchical clustering at 0.4711.

In contrast, RGB histograms alone achieved the lowest ARI and NMI under both clustering methods. These findings suggest that incorporating texture information alongside color information improves the correspondence between unsupervised clusters and known tissue categories.

However, the relatively modest ARI and NMI scores indicate that neither clustering method fully recovered the nine tissue categories. Although the handcrafted features contain class-dependent information, the natural grouping of images under the evaluated clustering methods does not necessarily correspond to their assigned tissue labels.

The silhouette scores provide additional insight into this distinction. LBP achieved the highest silhouette scores for both K-Means and hierarchical clustering, with values of 0.3175 and 0.2837, respectively. However, LBP did not achieve the highest ARI or NMI under either method.

These results demonstrate that greater cluster compactness and separation in feature space do not necessarily correspond to stronger agreement with known tissue categories. Different evaluation metrics therefore capture distinct aspects of clustering quality.

The cluster composition analysis further demonstrates that certain tissue categories are more readily identified through unsupervised clustering than others. For example, K-Means using all handcrafted features produced a cluster containing exclusively background (BACK) images and another cluster dominated by lymphocytes (LYM). However, several other clusters contained substantial mixtures of tissue categories.

These observations are consistent with the exploratory handcrafted feature analysis, in which background and lymphocytes exhibited relatively distinctive feature distributions, while several other tissue categories exhibited substantial overlap.

The clustering results also provide an important contrast with the supervised classification experiments. The combined handcrafted representation achieved the highest ARI under both clustering methods, although its agreement with known tissue labels remained modest. In contrast, supervised Random Forest classification using the same representation achieved a macro F1-score of 96.32% on the internal validation dataset.

These metrics are not directly comparable, but the results illustrate the distinction between learning class boundaries from labeled examples and identifying groups based solely on similarities in feature space. Supervised models can learn decision boundaries that distinguish tissue categories even when those categories do not form clearly separated clusters.

The comparison between clustering methods should also be interpreted cautiously because K-Means was evaluated on all 100,000 development images, whereas hierarchical clustering was evaluated on a subset of 15,000 images. Additionally, both methods used a fixed number of nine clusters, informed by the known number of tissue categories.

Overall, the unsupervised clustering experiments demonstrate that handcrafted color and texture features capture meaningful aspects of tissue appearance but are insufficient to fully recover the known tissue categories using the evaluated clustering methods. The combined handcrafted representation achieves the highest ARI under both clustering methods, while the supervised classification results highlight the additional value of labeled training data for distinguishing complex tissue categories.

### Achievement of Project Objectives

The primary quantitative objective of this project was to improve macro F1-score by at least five percentage points over the RGB Logistic Regression baseline on the internal validation dataset.

| Evaluation Criterion | Result |
|---|---:|
| RGB Logistic Regression baseline macro F1 | 78.15% |
| Required improvement | 5.00 percentage points |
| Target macro F1 | 83.15% |
| Best achieved macro F1 | 96.32% |
| Actual improvement over baseline | 18.17 percentage points |
| Improvement beyond target | 13.17 percentage points |

Random Forest with all 162 handcrafted features exceeded the original quantitative objective by a substantial margin.

Although this improvement reflects changes in both the image representation and the classification algorithm, comparisons using the same classification algorithm also demonstrated the benefits of combining color and texture features. In particular, Logistic Regression with all handcrafted features achieved a macro F1-score of 94.70%, independently exceeding the original improvement target.

In addition to the primary quantitative objective, the project addressed its broader research and methodological objectives:

| Objective | Outcome |
|---|---|
| Collect and organize colorectal histopathology datasets | Acquired 107,180 images across two datasets and nine tissue categories. |
| Validate image integrity and metadata consistency | Validated all 107,180 images and generated structured validation reports. |
| Conduct exploratory data analysis | Investigated image characteristics, class distributions, feature distributions, feature correlations, and individual feature discriminativeness. |
| Develop handcrafted image representations | Extracted and validated 162 color and texture features per image. |
| Investigate dimensionality reduction | Implemented training-only randomized SVD and evaluated explained variance, reconstruction quality, computational performance, and classification effectiveness. |
| Evaluate classical machine learning models | Compared baseline classifiers, Logistic Regression, Decision Tree, and Random Forest using multiple image representations. |
| Investigate unsupervised tissue grouping | Evaluated K-Means and hierarchical clustering using seven handcrafted feature configurations. |
| Assess independent generalization | Evaluated the selected classifier on 7,180 independent test images. |
| Support reproducibility | Implemented automated execution through a Makefile, documented component-level procedures, and developed automated test suites. |

All three research questions were addressed through quantitative experiments and qualitative interpretation of the results.

The project also identified important limitations beyond its original quantitative objective. In particular, the decrease in independent test performance demonstrates that exceeding an internal validation benchmark does not guarantee equivalent performance on independently collected data.

Similarly, the modest correspondence between unsupervised clusters and known tissue categories demonstrates that strong supervised classification performance does not necessarily imply that tissue categories form clearly separated groups in feature space.

Overall, the project achieved its primary quantitative objective and addressed its broader research objectives while identifying opportunities for improving feature representations, model generalization, and unsupervised tissue analysis.

## Limitations and Future Work

### Dataset and Evaluation Limitations

**Lack of patient labels.**

The images do not come with patient labels. Thus, the train/validation split is image-level, not patient-level. A patient may have certain patterns in their images. If they have images in both the train set and the validation set, these patterns may cause data leakage.

Exploratory feature analysis was performed using the full NCT-CRC-HE-100K development dataset, including the internal validation images. Consequently, the internal validation results should be interpreted as development-stage performance rather than a fully untouched estimate of generalization. The independent CRC-VAL-HE-7K dataset was excluded from this exploratory analysis.

### Handcrafted Feature Limitations

Although handcrafted features provide interpretable and computationally manageable image representations, they have several limitations.

**Loss of spatial information.** RGB histograms describe global color distributions without preserving the spatial arrangement of pixels. Similarly, aggregating texture statistics into fixed-length feature vectors removes information about the locations of individual tissue structures.

**Limited morphological representation.** The extracted features characterize statistical properties of image appearance rather than explicitly identifying biological structures such as nuclei, glands, or tissue boundaries.

**Feature redundancy.** The correlation analysis identified 59 highly correlated feature pairs, particularly within GLCM and LBP. Redundant features may increase computational cost and affect the behavior of some machine learning models.

**Sensitivity to staining variation.** Color and grayscale texture descriptors may be affected by differences in staining, illumination, and image acquisition. The feature extraction pipeline does not perform additional stain normalization beyond any preprocessing already applied to the source datasets.

**Fixed extraction parameters.** Histogram resolution, GLCM distances, LBP neighborhood sizes, and Gabor frequencies were selected based on their methodological properties rather than an exhaustive parameter search. Alternative configurations may produce different results.

**Computational cost.** Extracting all four feature families required approximately 6 hours and 23 minutes in the local execution environment. Gabor and LBP accounted for most of the extraction time.

**Limitations of exploratory analysis.** Pearson correlation measures linear relationships, while ANOVA evaluates individual feature differences across class means. Neither analysis directly measures interactions between features or their contribution to predictive performance.

### SVD Representation Limitations

The SVD representation is fast to compute after downsampling and requires no handcrafted feature design, but it has several limitations that may contribute to its weaker classification performance.

**Dependence on pixel position.** Each SVD feature is a weighted sum of pixels at fixed locations.
The same tissue structure shifted, rotated, or flipped within a patch produces different features, even though the tissue class is unchanged.
Because tissue structures can appear anywhere in a patch, most leading components are smooth wave patterns rather than tissue-specific shapes.
This may partly explain why SVD reaches only about 0.50 macro F1 with Logistic Regression, compared with 0.78 for the RGB histogram baseline.

**Variance is not class separation.** SVD is unsupervised and keeps the directions of largest pixel variance, regardless of whether they distinguish tissue classes.
Component 1 alone explains 48.0% of the variance and may largely reflect overall brightness and stain intensity.
Adding components beyond k = 32 increases explained variance without improving Logistic Regression macro F1, and Random Forest performance decreases from 0.698 at k = 32 to 0.650 at k = 256.

**Information loss from downsampling.** At 32x32, each pixel averages a 7x7 block of the original image.
Downsampling may substantially reduce fine-scale texture and cell-level detail that could help distinguish classes such as STR and NORM before the SVD is applied.
SVD performs worst on STR (0.15 F1) and NORM (0.18 F1) in the preliminary Logistic Regression comparison.

**Linear representation.** SVD only captures linear structure in the pixel matrix.
The gap between Logistic Regression (about 0.50) and Random Forest (0.698) suggests that nonlinear decision boundaries may better exploit the class information retained in the SVD features.

**Sensitivity to staining variation.** Several leading components (1, 2, and 10) are uniform brightness and color shifts.
The representation therefore depends directly on stain intensity and color, and no additional stain normalization is applied beyond any preprocessing already performed on the source datasets.
The SVD is fitted on NCT-CRC-HE-100K, so stain differences in the independently collected CRC-VAL-HE-7K test set may shift the features.

**Limited retained variance.** Only the first 256 components were computed, capturing 84.8% of the variance at 32x32.
An exact eigendecomposition shows that 90% of the variance requires 421 components and 95% requires 683.

**Memory constraints at higher resolution.** Memory requirements limit the practical image resolution.
At 64x64 the reported benchmark peak memory reached 4.20 GB for k = 256, and a float32 matrix of the 100,000 NCT-CRC-HE-100K images at the original 224x224 resolution would need about 60 GB.
64x64 features were benchmarked but not evaluated in classification.

**Single configuration.** Results are based on one fitted SVD (seed 506) and one train/validation split.
No data augmentation, whitening, or alternative downsampling method was evaluated.

### Classification Limitations

Although Random Forest with all handcrafted features achieved strong internal validation performance, several limitations remain:

- **Generalization gap:** Accuracy decreased from 96.39% on internal validation to 84.30% on the independent test set. Differences in staining, image characteristics, and tissue distributions may contribute to this gap.
- **Class-specific errors:** Muscle (MUS) and cancer-associated stroma (STR) achieved relatively low independent test F1-scores of 65.51% and 49.90%, respectively. This suggests limitations in distinguishing these tissue types using handcrafted features.
- **Feature limitations:** Handcrafted features summarize color and texture information but may not fully capture complex tissue morphology and spatial relationships.
- **Model selection:** Only a limited number of classical machine learning models and configurations were evaluated. More extensive hyperparameter tuning may improve performance.
- **Clinical applicability:** The experiments were conducted at the tissue-patch level rather than the patient level. The results should not be interpreted as evidence of clinical diagnostic performance.
- The internal validation split was performed at the image level, and patient-level or slide-level independence was not established.
- **Independent representation comparison:** Only the selected Random Forest model using all handcrafted features was evaluated on the independent test dataset. The relative generalization performance of alternative classifiers and SVD-based representations therefore remains undetermined.

### Clustering Limitations

Although unsupervised clustering helped determine which feature sets produced meaningful clusters, there were several limitations in this analysis.

**No testing against different K values.** In this analysis, nine clusters were created because the dataset contains nine known tissue categories. Although tissue labels were not used to fit the clustering models, the choice of k was informed by the known number of classes. Alternative values of k were not evaluated.

**Hierarchical clustering using a subset.** Because hierarchical clustering is memory intensive, a subset of 15,000 images was used. Raw cluster composition counts are therefore not directly comparable between K-Means and hierarchical clustering. Additionally, class proportions in the subset may differ from those of the full development dataset.

**Only Ward linkage for hierarchical clustering.** Because alternative linkage methods such as single or complete linkage were not evaluated, the results may be specific to the selected method.

**PCA visualizations are two-dimensional.** Because the PCA plots show only two dimensions, they capture only part of the feature variance. Points that overlap in two dimensions may be better separated in the full feature space. The explained variance is included in the PCA plots to help contextualize this limitation.

**Different silhouette evaluation samples.** Silhouette scores were evaluated using 5,000 rows for K-Means and 2,000 rows for hierarchical clustering. These different evaluation samples limit direct comparisons between the two methods.

### Future Work

#### Handcrafted Feature Extensions

Potential extensions to the handcrafted feature representation include:

- Investigating alternative color spaces, including HSV and CIELAB, to separate chromatic and intensity information.
- Extracting stain-specific features using hematoxylin and eosin color deconvolution.
- Evaluating alternative histogram resolutions, texture neighborhood sizes, and Gabor filter configurations.
- Incorporating spatially localized descriptors to preserve information about tissue organization.
- Evaluating correlation-based feature removal, regularization, and training-only feature selection.
- Investigating the trade-off between feature extraction runtime and downstream predictive performance.
- Evaluating robustness across independently collected histopathology datasets and staining conditions.

These extensions could help determine whether more specialized representations improve classification performance, computational efficiency, or generalization.

## Conclusion

This project investigated the effectiveness of classical machine learning methods for colorectal histopathology tissue classification using handcrafted color and texture features and SVD-based pixel representations. The project followed the complete data science lifecycle, including dataset acquisition, image validation, exploratory data analysis, feature extraction, dimensionality reduction, supervised classification, unsupervised clustering, and evaluation.

A total of 107,180 histopathology images across nine tissue categories were processed. Four handcrafted feature extraction methods were implemented, producing a combined representation of 162 numerical features per image. Exploratory feature analysis identified class-dependent differences in color and texture distributions, substantial redundancy within certain feature families, and differences between individual feature discriminativeness and downstream classification performance.

The supervised classification experiments demonstrated that combining handcrafted color and texture features produced the strongest classification performance among the evaluated representations. Random Forest with all 162 handcrafted features achieved an internal validation accuracy of 96.39% and a macro F1-score of 96.32%. This represented an improvement of 18.17 percentage points over the RGB Logistic Regression baseline, exceeding the original five-percentage-point improvement objective.

The comparison with SVD-based representations demonstrated that preserving image variance does not necessarily preserve information relevant to tissue classification. The best SVD-based model achieved a macro F1-score of 69.75%, substantially below the best handcrafted model on the same internal validation split.

The unsupervised clustering experiments demonstrated that handcrafted features capture meaningful aspects of tissue appearance but only partially recover the known tissue categories. The combined handcrafted representation achieved the highest ARI under both K-Means and hierarchical clustering. However, the modest agreement between clusters and tissue labels highlighted the distinction between identifying groups through feature-space similarity and learning class boundaries from labeled examples.

Independent evaluation of the selected Random Forest model produced an accuracy of 84.30% and a macro F1-score of 81.87%. Although these results demonstrate the ability of classical machine learning to classify independently collected histopathology images, the decrease relative to internal validation performance highlights important limitations in generalization.

The project also established a documented computational pipeline supported by automated testing, structured validation procedures, and reproducible execution commands.

Overall, the results demonstrate that classical machine learning combined with handcrafted image representations provides an effective approach to colorectal histopathology tissue-patch classification. The findings emphasize the importance of selecting representations that capture task-relevant information, evaluating models on independent datasets, and distinguishing predictive performance from unsupervised cluster structure.

Future work should investigate more robust color and texture representations, feature selection, alternative dimensionality reduction methods, model optimization, and generalization across independently collected histopathology datasets. Further evaluation at the slide and patient levels would also be necessary before considering clinical applications.

## Testing and Reproducibility

### Automated Unit Tests

#### Image Validation Tests

Automated unit and integration tests were implemented using pytest to verify the correctness and robustness of the image validation pipeline.

The tests use synthetic images, synthetic metadata records, and temporary directories. They do not require downloading either histopathology dataset and do not modify the actual project datasets or validation reports.

The test suite is located at [`image_validation/tests/test_validation.py`](image_validation/tests/test_validation.py).

| Test Category | Number of Tests |
|---|---:|
| Issue tracking | 2 |
| Path resolution | 3 |
| Metadata completeness | 9 |
| Duplicate metadata | 4 |
| Metadata consistency | 7 |
| Image dimensions | 5 |
| Image color mode | 5 |
| File and pixel hashing | 8 |
| Duplicate detection | 2 |
| Image readability and integration | 8 |
| Report generation | 4 |
| **Total** | **57** |

The tests verify:

- Correct issue tracking and validation summary counts.
- Resolution of absolute and legacy relative image paths.
- Detection of missing metadata columns and values.
- Detection of duplicate metadata paths and dataset-specific image IDs.
- Detection of invalid tissue labels, dataset names, image paths, and filenames.
- Validation of image dimensions and color modes, including when corresponding metadata values are missing.
- Deterministic file-level and pixel-level SHA-256 hashing.
- Detection of exact file duplicates and pixel-identical images with different file metadata.
- Handling of missing files, corrupted images, and file-access errors.
- Complete validation of synthetic images and their associated metadata.
- Correct generation of JSON summary reports and CSV issue reports.

To execute the image validation test suite, run the following command from the repository root:

```bash
python -m pytest image_validation/tests -v
```

All 57 tests passed in 1.62 seconds in the following local environment:

| Component | Version |
|---|---|
| Operating system | Windows |
| Python | 3.11.3 |
| pytest | 9.0.3 |
| Tests passed | 57/57 |

These tests verify the expected behavior of the image validation implementation under controlled synthetic scenarios. Full-dataset validation provides additional verification using the actual project datasets.

Additional testing and implementation details are available in the [Image Validation README](image_validation/README.md).

#### Handcrafted Feature Extraction Tests

Automated unit tests were implemented using pytest to verify the correctness of the handcrafted feature extraction methods.

The tests use synthetic RGB images and do not require downloading either histopathology dataset.

The test suite is located at [`handcrafted_features/tests/test_features.py`](handcrafted_features/tests/test_features.py).

| Test Category | Number of Tests |
|---|---:|
| General feature extraction properties | 12 |
| RGB histogram-specific properties | 4 |
| GLCM-specific properties | 2 |
| LBP-specific properties | 1 |
| Gabor-specific properties | 2 |
| Feature naming consistency | 3 |
| Combined feature representation | 1 |
| **Total** | **25** |

The tests verify:

- Expected feature vector dimensions.
- Finite numerical outputs.
- Deterministic feature extraction.
- RGB and LBP histogram normalization.
- Known mathematical responses to synthetic images.
- Valid handling of extraction parameters.
- Consistency between feature names and vector dimensions.
- Construction of the combined 162-dimensional representation.

To execute the handcrafted feature test suite, run the following command from the repository root:

```bash
python -m pytest handcrafted_features/tests -v
```

All 25 tests passed in 6.40 seconds in the following local environment:

| Component | Version |
|---|---|
| Operating system | Windows |
| Python | 3.11.3 |
| pytest | 9.0.3 |
| Tests passed | 25/25 |

These tests verify individual feature extraction functions independently of the full dataset pipeline.

#### SVD Representation Tests

Automated unit tests were implemented using pytest to verify the downsampling, split assignment, and SVD fitting steps of the pixel-based representation.

The tests use synthetic images and pixel matrices and do not require downloading either histopathology dataset.

The test suite is located at [`svd/tests/test_svd.py`](svd/tests/test_svd.py).

| Test Category | Number of Tests |
|---|---:|
| Downsampling and flattening | 4 |
| Path normalization and split assignment | 6 |
| Training-only SVD fitting | 2 |
| SVD model correctness | 8 |
| **Total** | **20** |

The tests verify:

- Expected downsampled shapes and flattened vector lengths (3,072 at 32x32 and 12,288 at 64x64).
- Box averaging, so each output pixel is the mean of its block of original pixels.
- Conversion of non-RGB images to three channels.
- Normalization of Windows and relative paths, so feature matrices written on different operating systems can be joined.
- Assignment of every image to exactly one of `train`, `val`, or `test`, with CRC-VAL-HE-7K images only in `test`.
- Stratification of the train/validation split by tissue class.
- Rejection of overlapping splits, missing development images, and test images placed in `train`.
- That the SVD is fitted on `train` rows only: replacing every `val` and `test` pixel leaves the fitted model unchanged.
- Agreement of the projected features and explained variance with an exact scikit-learn PCA.
- Identical results when transforming in batches.
- Exact reconstruction when all components are kept.
- Sorted and bounded explained variance ratios.
- Rejection of invalid component counts.
- Saving and loading the fitted model without changing its output.

To execute the SVD test suite, run the following command from the repository root:

```bash
python -m pytest svd/tests -v
```

All 20 tests passed in 2.14 seconds in the following local environment:

| Component | Version |
|---|---|
| Operating system | Linux (WSL2) |
| Python | 3.12.9 |
| pytest | 9.2.0 |
| Tests passed | 20/20 |

These tests verify the SVD pipeline independently of the full dataset, including the guarantee that no validation or test image influences the fitted transformation.

#### Unsupervised Clustering Tests

The automated test suite can be found at ```unsupervised_clustering/tests/test_clustering.py``` 

These tests use pytest to verify the consistency and validity of the committed clustering results, including the generated CSV files. They do not require downloading the full datasets or rerunning the clustering algorithms. The tests ensure the following for both `kmeans/` and `hierarchical/`:

- All feature sets are present
- Metrics are in valid ranges: ARI and silhouette are between -1 and 1, and NMI is between 0 and 1.
- Scores are sorted: in descending order of ARI.
- Feature counts are consistent
- Percentages are valid
- Sample sizes match
- K-means uses the same data for every feature set

 To execute the tests, from the repository root run the following command:

    python -m pytest unsupervised_clustering/tests -v

All tests passed in 9.64 seconds in the following environment

| Component | Version |
|---|---|
| Operating system | MacOS |
| Python | 3.11.5 |
| pytest | 9.2.0 |
| Tests passed | 23/23 |

#### Integrated Test Suite

All four component test suites can be executed together from the repository root using:

```bash
make install
make test
```

| Component | Number of Tests |
|---|---:|
| Image validation | 57 |
| Handcrafted feature extraction | 25 |
| SVD representation | 20 |
| Unsupervised clustering | 23 |
| **Total** | **125** |

The integrated test suite does not require downloading the histopathology datasets. It uses synthetic inputs and committed result artifacts to verify the covered components.

#### Integrated Test Results

The integrated test suite was executed successfully on December 11, 2026, following a fresh environment installation using `make install`.

**Test Environment:**

| Component | Version |
|---|---|
| Operating system | Windows |
| Python | 3.11.3 |
| GNU Make | 4.4.1 |
| pytest | 9.2.0 |

**Test Execution:**

```bash
make test
```

**Test Results:**

```text
125 passed in 7.94s
```

All 125 automated tests passed, with no reported failures, errors, or warnings. The dependency installation was also verified using `pip check`, which reported no broken requirements.

These results verify the functionality covered by the automated test suites without requiring the full datasets or regenerating the experimental results. They do not constitute an end-to-end execution of the complete experimental pipeline.

### Feature Validation

#### Handcrafted Feature Matrix Validation

In addition to automated unit testing, the complete handcrafted feature matrices were validated using the actual histopathology datasets.

The validation scripts can be executed from the repository root after feature extraction and combination:

```bash
python handcrafted_features/validate_features.py --method rgb_histogram --bins 16
python handcrafted_features/validate_features.py --method glcm
python handcrafted_features/validate_features.py --method lbp
python handcrafted_features/validate_features.py --method gabor
python handcrafted_features/validate_combined.py
```

| Feature Matrix | Dimensions | Validation |
|---|---|---|
| RGB | 107,180 × 52 | Passed |
| GLCM | 107,180 × 40 | Passed |
| LBP | 107,180 × 58 | Passed |
| Gabor | 107,180 × 28 | Passed |
| Combined | 107,180 × 166 | Passed |

The reported dimensions include four metadata columns.

Validation confirmed that the combined representation contains 17,363,160 numerical feature values without missing or non-finite values.

Additional checks verified feature-specific numerical constraints, histogram normalization, image uniqueness, and consistency between the individual and combined feature matrices.

Unlike the synthetic unit tests, these validation procedures verify the generated feature artifacts across the complete collection of 107,180 images.

### Continuous Integration

The repository has a GitHub workflow. It runs `make install` and `make test`, and indicates whether it was successful or not. It can be checked to see if requirements were actually installed and if tests were actually run. The workflow is triggered after every push.

### Repository Organization

The repository contains a directory for each step performed:
- Data collection ([`data/`](data/README.md))
- Image validation ([`image_validation/`](image_validation/README.md))
- Preprocessing ([`preprocessing/`](preprocessing/README.md))
- Exploratory data analysis ([`eda/`](eda/README.md))
- Visual exploration ([`visual_exploration/`](visual_exploration/))
- Handcrafted features ([`handcrafted_features/`](handcrafted_features/README.md))
- SVD representation ([`svd/`](svd/README.md))
- Supervised classification ([`supervised_classification/`](supervised_classification/))
- Unsupervised clustering ([`unsupervised_clustering/`](unsupervised_clustering/))

### Reproducibility Considerations

#### Handcrafted Feature Reproducibility

The handcrafted feature extraction pipeline supports reproducibility through:

- Explicitly documented extraction parameters.
- Deterministic feature extraction functions.
- Consistent feature names and ordering.
- Checkpoint-based extraction recovery.
- Automated unit testing.
- Full feature matrix validation.
- Stable image identifiers and dataset membership.
- Script-based generation of exploratory visualizations.

The feature extraction pipeline uses locally generated metadata containing absolute image paths. Consequently, metadata must be generated for each local installation.

Raw datasets and large generated feature matrices are excluded from version control and can be regenerated using the documented pipeline.

All nine handcrafted feature visualizations and both analysis CSV files were successfully regenerated after the metadata update, with no changes detected in the tracked analysis artifacts.

Detailed reproduction instructions are available in the [Handcrafted Feature Extraction README](handcrafted_features/README.md).

#### Project-Wide Reproducibility

The project supports reproducibility through:

- A root-level Makefile for dependency installation, pipeline execution, and automated testing.
- Documented Python dependencies in `requirements.txt`.
- A shared stratified training and validation split with a fixed random seed.
- Training-only fitting of supervised feature transformations.
- Fixed random seeds for dimensionality reduction, classification, and clustering.
- Script-based generation of experimental results and visualizations.
- Automated testing through GitHub Actions.

Metadata and generated feature matrices must be created locally because image paths depend on the installation environment.

Python dependency versions are not strictly pinned, so execution times and numerical results may vary across software versions and hardware configurations.

## Component Documentation

Additional implementation details and reproduction instructions are available in the component documentation:

- [Data Collection](data/README.md)
- [Image Validation](image_validation/README.md)
- [Image Preprocessing](preprocessing/README.md)
- [Exploratory Data Analysis](eda/README.md)
- [Handcrafted Feature Extraction](handcrafted_features/README.md)
- [SVD-Based Feature Representation](svd/README.md)
- [Supervised Classification Results](supervised_classification/RESULTS.md)
- [SVD Classification Results](supervised_classification/SVD_RESULTS.md)
- [Unsupervised Clustering](unsupervised_clustering/README.md)

## Team Contributions

### Bill Vu - Data Collection

**October check-in: data collection** ([`data/`](data/README.md))
- Created data collection pipeline to collect the 1% sample and full dataset, count images, build metadata, and create a seeded, stratified train/validation split.
- Documented data collection setup, programs, outputs, and citations.

**Full project**
- Updated all programs to use absolute paths instead of relative paths.
- Created and tested a Makefile to simplify code execution.
- Updated `eda/exploratory_data_analysis.py` to run on the full NCT-CRC-HE-100K.
- Updated `visual_exploration/build_initial_figures.py` to exclude CRC-VAL-HE-7K.
- Updated figures in `eda/figures/` and `visual_exploration/figures/`.
- Created and tested GitHub workflow.
- Documented EDA setup, program, and outputs.
- Wrote "Build and Execution Instructions", "Data Collection", "Data Validation and Cleaning", "Exploratory Data Analysis", "Dataset and Evaluation Limitations", "Continuous Integration", and "Repository Organization" sections of root README.

### Isaias Bahena - Image Validation and Handcrafted Feature Extraction

**October check-in: image validation** ([`image_validation/`](image_validation/README.md))

- Designed and implemented the image validation pipeline to assess the technical integrity and metadata consistency of both histopathology datasets.
- Implemented checks for missing and inconsistent metadata, duplicate metadata records, unreadable images, file-access errors, invalid image dimensions, and invalid color modes.
- Implemented SHA-256 file-level and pixel-level hashing to detect exact file duplicates and pixel-identical images within and across datasets.
- Executed full-dataset validation on all 107,180 images and generated structured JSON summary and CSV issue reports.
- Documented the validation methodology, results, data cleaning decisions, and implementation limitations.

**Full project: handcrafted feature extraction** ([`handcrafted_features/`](handcrafted_features/README.md))

- Designed and implemented four handcrafted feature extraction methods: RGB color histograms, Gray-Level Co-occurrence Matrix (GLCM), Local Binary Patterns (LBP), and Gabor texture features.
- Selected and documented extraction parameters to capture complementary color, spatial texture, local texture, and frequency-dependent image characteristics.
- Optimized Gabor feature extraction using FFT-based convolution to reduce computational cost.
- Implemented batch-based feature extraction with checkpointing and recovery support.
- Extracted all four feature families from the complete collection of 107,180 images, producing 162 numerical features per image.
- Implemented feature matrix combination and validation procedures to verify numerical validity, histogram normalization, metadata consistency, and feature alignment.
- Generated the combined feature matrix used in downstream supervised classification and unsupervised clustering experiments.
- Conducted exploratory feature analysis using class-wise feature distributions, Pearson correlation analysis, and one-way ANOVA.
- Generated nine exploratory feature visualizations and two analysis CSV files to investigate class-dependent differences, feature redundancy, and individual feature discriminativeness.
- Updated the feature matrices following changes to the metadata path format and verified that all original numerical feature values were preserved.
- Implemented 25 automated handcrafted feature tests and 57 automated image validation tests using synthetic images and metadata.
- Updated the image validation implementation to support absolute and legacy relative metadata paths and repeated full-dataset validation.
- Wrote the handcrafted feature extraction and image validation component READMEs, including implementation instructions, validation results, testing procedures, limitations, and reproducibility considerations.

### Nomi Anwar - Image Preprocessing and SVD Representation

**October check-in: image preprocessing** ([`preprocessing/`](preprocessing/README.md))

- Implemented the downsampling pipeline that converts 224x224 images to 64x64 and 32x32 RGB with box averaging and flattens them into pixel vectors.
- Verified the expected vector lengths (3,072 and 12,288 features).
- Produced the side-by-side comparison of original and downsampled images across all nine tissue classes.
- Measured array shapes, feature dimensions, and memory needs for each resolution, motivating 32x32 as the default SVD input.

**Full project: SVD-based feature representation** ([`svd/`](svd/README.md))

- Implemented the randomized SVD pipeline: downsampling, flattening, scaling, mean-centering, and projection onto the top 256 components.
- Fitted the SVD on the 80,000 training images only and transformed the validation and CRC-VAL-HE-7K test images with the fitted model.
- Saved per-image feature matrices keyed by `(dataset, id)`, the fitted model, and a parameter record with split sizes, timings, and software versions.
- Analyzed explained variance, visualized the mean image and leading components, and reconstructed validation images from 8 to 256 components.
- Benchmarked fit time and peak memory at 32x32 and 64x64 for 16 to 256 components.
- Ran a preliminary comparison of SVD and handcrafted features and identified position dependence as a potential explanation for the weaker classification performance of pixel-based SVD.
- Wrote the 20 automated unit tests for downsampling, split assignment, training-only fitting, and SVD correctness, and fixed a flaky batch transform test.
- Wrote the SVD sections of this README, the SVD component README, and the preprocessing README.


### Jiaheng Zhao - Supervised Classification

**October check-in: exploratory data analysis**

- Analyzed image brightness variability and RGB color distributions.
- Generated exploratory visualizations for tissue image characteristics.

**Full project: supervised classification** ([`supervised_classification/`](supervised_classification/))

- Implemented baseline and supervised classification models.
- Evaluated handcrafted and SVD-based feature representations.
- Compared Logistic Regression, Decision Tree, and Random Forest performance.
- Selected the best-performing model using internal validation results.
- Refitted Random Forest with all 162 handcrafted features on the full development dataset.
- Conducted independent test evaluation on 7,180 images.
- Generated classification metrics and confusion matrices.
- Documented supervised classification results, error analysis, and limitations.

### Alexander McBrier - Unsupervised Clustering

**October check-in: Visual Exploration** ([`visual_exploration/`](visual_exploration/))

- Created a tissue montage visualization to examine image characteristics
- Similar to Jiaheng Zhao, analyzed image brightness and RGB color distributions across tissue classes.

**Full project: Unsupervised Clustering** ([`unsupervised_clustering/`](unsupervised_clustering/))

- Compared K-Means with K-Means++ initialization and agglomerative (hierarchical) clustering with Ward linkage on seven feature subsets.
- Tested feature configurations: RGB, GLCM, LBP, Gabor, RGB+GLCM, Texture, and All Features.
- Evaluated clustering quality using ARI, NMI, and Silhouette scores on 9 clusters matching tissue classes.
- Created cluster composition tables (counts and percentages) for each method and feature set.
- Produced PCA visualizations comparing known tissue labels against cluster assignments.
- Generated line graphs showing ARI, NMI, and Silhouette scores across all feature sets for both methods.
- Identified that All Features achieved the highest ARI under both clustering methods.
- Wrote tests to validate generated clustering results and CSVs.
- Documented clustering results, limitations, and alignment with supervised learning findings.

## References

### Data Collection

1. David Völgyes. (2020, February 20). *Zenodo_get: a downloader for Zenodo records* (Version 3.1.0). Zenodo. https://doi.org/10.5281/zenodo.1261812
2. Kather, J. N., Halama, N., & Marx, A. (2018). *100,000 histological images of human colorectal cancer and healthy tissue* (Version v0.1) [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.1214456
3. remotezip. *remotezip documentation*. https://pypi.org/project/remotezip/

### Image Validation

1. Casper da Costa-Luis, Stephen Karl Larroque, Kyle Altendorf, Hadrien Mary, richardsheridan, Mikhail Korobov, Noam Raphael, Ivan Ivanov, Sherman Siu, Marcel Bargull, Nishant Rodrigues, Shawn, Mikhail Dektiarev, Michał Górny, mjstevens777, Matthew D. Pagel, Martin Zugnoni, CrazyPython, Charles Newey, … Max Nordlund. (2026). *tqdm: A fast, Extensible Progress Bar for Python and CLI* (Version v4.70.1) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.22705034
2. Clark, A., et al. *Pillow (PIL Fork)* [Computer software]. https://python-pillow.org
3. National Institute of Standards and Technology. (2015). *Secure Hash Standard (SHS)*. FIPS PUB 180-4. https://doi.org/10.6028/NIST.FIPS.180-4
4. Python Software Foundation. *hashlib — Secure hashes and message digests*. https://docs.python.org/3/library/hashlib.html
5. pytest. *pytest documentation*. https://docs.pytest.org/en/stable/
6. The pandas development team. (2026). *pandas-dev/pandas: Pandas* (Version v3.1.2) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24692789

### Preprocessing

1. Harris, C. R., Millman, K. J., van der Walt, S. J., et al. (2020). Array programming with NumPy. *Nature, 585*, 357-362. https://doi.org/10.1038/s41586-020-2649-2
2. The Matplotlib Development Team. (2026). *Matplotlib: Visualization with Python* (Version v3.11.2) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.22700776

### Exploratory Data Analysis

1. Gohlke, Christoph. *tifffile documentation*. https://www.cgohlke.com/docs/tifffile/

### Handcrafted Feature Extraction

1. Swain, M. J., & Ballard, D. H. (1991). Color indexing. *International Journal of Computer Vision, 7*, 11-32. https://doi.org/10.1007/BF00130487
2. Haralick, R. M., Shanmugam, K., & Dinstein, I. (1973). Textural features for image classification. *IEEE Transactions on Systems, Man, and Cybernetics, SMC-3*(6), 610-621. https://doi.org/10.1109/TSMC.1973.4309314
3. Ojala, T., Pietikäinen, M., & Mäenpää, T. (2002). Multiresolution gray-scale and rotation invariant texture classification with local binary patterns. *IEEE Transactions on Pattern Analysis and Machine Intelligence, 24*(7), 971-987. https://doi.org/10.1109/TPAMI.2002.1017623
4. Manjunath, B. S., & Ma, W. Y. (1996). Texture features for browsing and retrieval of image data. *IEEE Transactions on Pattern Analysis and Machine Intelligence, 18*(8), 837-842. https://doi.org/10.1109/34.531803
5. van der Walt, S., et al. (2014). scikit-image: Image processing in Python. *PeerJ, 2*, e453. https://doi.org/10.7717/peerj.453
6. Virtanen, P., et al. (2020). SciPy 1.0: Fundamental algorithms for scientific computing in Python. *Nature Methods, 17*, 261-272. https://doi.org/10.1038/s41592-019-0686-2
7. scikit-image. *Feature extraction documentation*. https://scikit-image.org/docs/stable/api/skimage.feature.html
8. scikit-image. *Filters documentation*. https://scikit-image.org/docs/stable/api/skimage.filters.html
9. SciPy. *FFT-based convolution (`scipy.signal.fftconvolve`)*. https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.fftconvolve.html

### SVD Representation

1. Kather, J. N., Krisam, J., Charoentong, P., Luedde, T., Herpel, E., Weis, C.-A., Gaiser, T., Marx, A., Valous, N. A., Ferber, D., Jansen, L., Reyes-Aldasoro, C. C., Zörnig, I., Jäger, D., Brenner, H., Chang-Claude, J., Hoffmeister, M., Trautwein, C., & Halama, N. (2019). Predicting survival from colorectal cancer histology slides using deep learning: A retrospective multicenter study. *PLOS Medicine, 16*(1), e1002730. https://doi.org/10.1371/journal.pmed.1002730
2. Halko, N., Martinsson, P.-G., & Tropp, J. A. (2011). Finding structure with randomness: Probabilistic algorithms for constructing approximate matrix decompositions. *SIAM Review, 53*(2), 217-288. https://doi.org/10.1137/090771806
3. Martinsson, P.-G., Rokhlin, V., & Tygert, M. (2011). A randomized algorithm for the decomposition of matrices. *Applied and Computational Harmonic Analysis, 30*(1), 47-68. https://doi.org/10.1016/j.acha.2010.02.003
4. Eckart, C., & Young, G. (1936). The approximation of one matrix by another of lower rank. *Psychometrika, 1*(3), 211-218. https://doi.org/10.1007/BF02288367
5. Hancock, P. J. B., Baddeley, R. J., & Smith, L. S. (1992). The principal components of natural images. *Network: Computation in Neural Systems, 3*(1), 61-70. https://doi.org/10.1088/0954-898X_3_1_008
6. Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, E. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825-2830.

### Supervised Classification

1. Breiman, L. (2001). Random forests. *Machine Learning, 45*, 5-32. https://doi.org/10.1023/A:1010933404324
2. scikit-learn. *RandomForestClassifier documentation*. https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html
3. scikit-learn. *LogisticRegression documentation*. https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
4. scikit-learn. *DecisionTreeClassifier documentation*. https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html
5. scikit-learn. *Classification metrics*. https://scikit-learn.org/stable/modules/model_evaluation.html

### Unsupervised Clustering

1. scikit-learn. *KMeans documentation.* https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html
2. scikit-learn. *AgglomerativeClustering documentation.* https://scikit-learn.org/stable/modules/generated/sklearn.cluster.AgglomerativeClustering.html
3. scikit-learn. *PCA documentation.* https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html
4. scikit-learn. *silhouette_score documentation.* https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html
