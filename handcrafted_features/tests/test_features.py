
import numpy as np
import pytest

from handcrafted_features.rgb_histogram import (
    extract_rgb_histogram,
)
from handcrafted_features.glcm import (
    extract_glcm,
    get_glcm_feature_names,
)
from handcrafted_features.lbp import (
    extract_lbp,
    get_lbp_feature_names,
)
from handcrafted_features.gabor import (
    extract_gabor,
    get_gabor_feature_names,
)


# --------------------------------------------------
# Synthetic test images
# --------------------------------------------------

@pytest.fixture
def random_image():
    """Reproducible synthetic RGB image."""
    rng = np.random.default_rng(42)

    return rng.integers(
        0,
        256,
        size=(64, 64, 3),
        dtype=np.uint8,
    )


@pytest.fixture
def uniform_image():
    """Constant-intensity RGB image."""
    return np.full(
        (64, 64, 3),
        128,
        dtype=np.uint8,
    )


@pytest.fixture
def black_image():
    """Completely black RGB image."""
    return np.zeros(
        (64, 64, 3),
        dtype=np.uint8,
    )


# --------------------------------------------------
# General feature extraction tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "extractor, expected_features",
    [
        (extract_rgb_histogram, 48),
        (extract_glcm, 36),
        (extract_lbp, 54),
        (extract_gabor, 24),
    ],
)
def test_feature_shape(
    random_image,
    extractor,
    expected_features,
):
    features = extractor(random_image)

    assert isinstance(features, np.ndarray)
    assert features.shape == (expected_features,)


@pytest.mark.parametrize(
    "extractor",
    [
        extract_rgb_histogram,
        extract_glcm,
        extract_lbp,
        extract_gabor,
    ],
)
def test_features_are_finite(random_image, extractor):
    features = extractor(random_image)

    assert np.isfinite(features).all()


@pytest.mark.parametrize(
    "extractor",
    [
        extract_rgb_histogram,
        extract_glcm,
        extract_lbp,
        extract_gabor,
    ],
)
def test_deterministic_extraction(random_image, extractor):
    first = extractor(random_image)
    second = extractor(random_image)

    np.testing.assert_allclose(
        first,
        second,
        rtol=1e-6,
        atol=1e-8,
    )


# --------------------------------------------------
# RGB histogram tests
# --------------------------------------------------

def test_rgb_histogram_normalization(random_image):
    features = extract_rgb_histogram(random_image)
    histograms = features.reshape(3, 16)

    np.testing.assert_allclose(
        histograms.sum(axis=1),
        np.ones(3),
        atol=1e-6,
    )

    assert np.all(histograms >= 0)


def test_rgb_histogram_known_color():
    image = np.zeros((64, 64, 3), dtype=np.uint8)

    # Pure red image.
    image[:, :, 0] = 255

    features = extract_rgb_histogram(image)
    histograms = features.reshape(3, 16)

    expected = np.zeros((3, 16))

    expected[0, 15] = 1.0
    expected[1, 0] = 1.0
    expected[2, 0] = 1.0

    np.testing.assert_allclose(
        histograms,
        expected,
        atol=1e-6,
    )


def test_rgb_histogram_custom_bins(random_image):
    features = extract_rgb_histogram(
        random_image,
        bins=8,
    )

    assert features.shape == (24,)


def test_rgb_histogram_invalid_channels():
    grayscale = np.zeros((64, 64), dtype=np.uint8)

    with pytest.raises(ValueError):
        extract_rgb_histogram(grayscale)


# --------------------------------------------------
# GLCM tests
# --------------------------------------------------

def test_glcm_uniform_image(uniform_image):
    features = extract_glcm(uniform_image)

    names = get_glcm_feature_names()
    values = dict(zip(names, features))

    for distance in (1, 2, 4):
        prefix = f"glcm_d{distance}"

        assert values[f"{prefix}_contrast_mean"] == (
            pytest.approx(0.0)
        )

        assert values[f"{prefix}_dissimilarity_mean"] == (
            pytest.approx(0.0)
        )

        assert values[f"{prefix}_homogeneity_mean"] == (
            pytest.approx(1.0)
        )

        assert values[f"{prefix}_energy_mean"] == (
            pytest.approx(1.0)
        )

        assert values[f"{prefix}_asm_mean"] == (
            pytest.approx(1.0)
        )


def test_glcm_invalid_levels(random_image):
    with pytest.raises(ValueError):
        extract_glcm(random_image, levels=1)

    with pytest.raises(ValueError):
        extract_glcm(random_image, levels=257)


# --------------------------------------------------
# LBP tests
# --------------------------------------------------

def test_lbp_histogram_normalization(random_image):
    features = extract_lbp(random_image)

    histograms = [
        features[:10],
        features[10:28],
        features[28:54],
    ]

    for histogram in histograms:
        assert np.all(histogram >= 0)

        assert histogram.sum() == pytest.approx(
            1.0,
            abs=1e-6,
        )


# --------------------------------------------------
# Gabor tests
# --------------------------------------------------

def test_gabor_nonnegative_features(random_image):
    features = extract_gabor(random_image)

    assert np.all(features >= 0)


def test_gabor_black_image(black_image):
    features = extract_gabor(black_image)

    np.testing.assert_allclose(
        features,
        np.zeros(24),
        atol=1e-8,
    )


# --------------------------------------------------
# Feature name consistency tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "extractor, name_function, expected_features",
    [
        (extract_glcm, get_glcm_feature_names, 36),
        (extract_lbp, get_lbp_feature_names, 54),
        (extract_gabor, get_gabor_feature_names, 24),
    ],
)
def test_feature_names(
    random_image,
    extractor,
    name_function,
    expected_features,
):
    features = extractor(random_image)
    names = name_function()

    assert len(names) == expected_features
    assert len(names) == len(features)
    assert len(set(names)) == expected_features


# --------------------------------------------------
# Combined representation test
# --------------------------------------------------

def test_combined_feature_vector(random_image):
    combined = np.concatenate(
        [
            extract_rgb_histogram(random_image),
            extract_glcm(random_image),
            extract_lbp(random_image),
            extract_gabor(random_image),
        ]
    )

    assert combined.shape == (162,)
    assert np.isfinite(combined).all()
