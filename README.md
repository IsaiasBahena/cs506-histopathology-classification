# Classical Machine Learning for Colorectal Histopathology Image Classification

Boston University — CS 506: Data Science Tools and Applications Fall 2026

## Presentation Video

<!-- TODO: Insert the final YouTube presentation link. -->

## Build and Execution Instructions

<!-- Person 1: Complete after Makefile and pipeline integration. -->

### Supported Environment

### Installation

### Dataset Acquisition

### Reproducing Results

### Running Automated Tests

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

<!-- Person 1 -->

### Dataset Sources and Justification

### Dataset Acquisition Pipeline

### Dataset Organization

### Tissue Categories

## Data Validation and Cleaning

<!-- Person 1 -->

### Image Validation

### Missing, Invalid, and Inconsistent Data

### Duplicate Detection

### Cleaning Decisions

### Metadata Generation

### Training, Validation, and Test Splits

## Exploratory Data Analysis

<!-- Person 1 -->

### Representative Tissue Images

### Class Distributions

### Image Characteristics

### Key Observations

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

<!-- Person 3 -->

### Motivation

### Image Downsampling and Pixel Representation

### SVD Methodology

### Training-Only Transformation Fitting

### Explained Variance

### Reconstruction Analysis

### Computational Performance

### SVD Representation Summary

## Supervised Classification

<!-- Person 4 -->

### Experimental Design

### Feature Configurations

### Baseline Models

### Classification Models and Justification

### Preprocessing and Training Procedure

### Evaluation Metrics

### Handcrafted Feature Classification Results

### SVD Classification Results

### Comparison of Image Representations

### Class-Specific Performance and Error Analysis

### Independent Test Evaluation

### Supervised Classification Summary

## Unsupervised Clustering

<!-- Person 5 -->

### Experimental Design

### Feature Configurations and Preprocessing

### K-Means Clustering

### Hierarchical Clustering

### Evaluation Metrics

### Clustering Results

### Cluster Composition Analysis

### Low-Dimensional Visualizations

### Unsupervised Clustering Summary

## Discussion and Key Findings

<!-- Person 2 coordinates after all results are finalized. -->

### Research Question 1: Classification Performance

### Research Question 2: Image Representation

### Research Question 3: Unsupervised Clustering

### Achievement of Project Objectives

## Limitations and Future Work

<!-- All members contribute relevant limitations. -->

### Dataset and Evaluation Limitations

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

### Classification Limitations

### Clustering Limitations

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

<!-- Complete after finalizing all experimental results. -->

## Testing and Reproducibility

### Automated Unit Tests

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

<!-- Person 3: Add SVD automated testing methodology and results. --> <!-- Other members: Add additional automated tests as applicable. -->

### Dataset and Feature Validation

<!-- Person 1: Add dataset-level validation methodology and results. -->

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

### Repository Organization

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

<!-- Other members: Add component-specific reproducibility considerations. -->

## Component Documentation

Additional implementation details and reproduction instructions are available in the component documentation:

- [Data Collection](data/README.md)
- [Image Validation](image_validation/README.md)
- [Image Preprocessing](preprocessing/README.md)
- [Handcrafted Feature Extraction](handcrafted_features/README.md)
- [SVD-Based Feature Representation](svd/README.md)
- [Supervised Classification Results](supervised_classification/RESULTS.md)
- [SVD Classification Results](supervised_classification/SVD_RESULTS.md)
- [Unsupervised Clustering](unsupervised_clustering/README.md)

## Team Contributions

<!-- Document each team member's actual contributions. -->

## References

<!-- Include dataset citations and relevant methodological references. -->
