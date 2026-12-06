
from pathlib import Path
from types import SimpleNamespace
import json
import shutil

import pandas as pd
import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from image_validation import validate_images as validation


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def issues():
    """Create an empty validation issue tracker."""

    return validation.create_issue_tracker()


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """Create an isolated temporary dataset directory."""

    data_dir = tmp_path / "data"
    full_dir = data_dir / "full"

    full_dir.mkdir(parents=True)

    monkeypatch.setattr(validation, "DATA_DIR", data_dir)
    monkeypatch.setattr(validation, "FULL_DIR", full_dir)

    return data_dir


@pytest.fixture
def valid_row(data_dir):
    """Create a valid synthetic metadata record."""

    dataset = "NCT-CRC-HE-100K"
    label = "ADI"
    image_id = "ADI-test.png"

    path = (
        data_dir / "full" / dataset / label / image_id
    )

    return SimpleNamespace(
        id=image_id,
        path=str(path),
        label=label,
        dataset=dataset,
        width=224,
        height=224,
        color_mode="RGB"
    )


@pytest.fixture
def valid_image(valid_row):
    """Create a valid synthetic RGB image."""

    path = Path(valid_row.path)
    path.parent.mkdir(parents=True, exist_ok=True)

    Image.new(
        "RGB",
        (224, 224),
        color=(120, 80, 160)
    ).save(path)

    return path


@pytest.fixture
def valid_dataframe(valid_row):
    """Create a valid synthetic metadata DataFrame."""

    return pd.DataFrame([vars(valid_row)])


# ============================================================
# Issue tracking tests
# ============================================================

def test_create_issue_tracker():
    issues = validation.create_issue_tracker()

    assert set(issues) == set(validation.ISSUE_TYPES)
    assert len(issues) == 9
    assert all(records == [] for records in issues.values())


def test_add_issue(issues):
    validation.add_issue(
        issues,
        "metadata",
        "example.png",
        issue="Invalid tissue label"
    )

    assert len(issues["metadata"]) == 1

    assert issues["metadata"][0] == {
        "path": "example.png",
        "issue": "Invalid tissue label"
    }


# ============================================================
# Path resolution tests
# ============================================================

def test_normalize_path():
    path = validation.normalize_path(
        r"full\NCT-CRC-HE-100K\ADI\ADI-test.png"
    )

    assert path.parts == (
        "full",
        "NCT-CRC-HE-100K",
        "ADI",
        "ADI-test.png"
    )


def test_resolve_absolute_path(valid_row):
    resolved = validation.resolve_image_path(valid_row.path)

    assert resolved == Path(valid_row.path).resolve()


def test_resolve_relative_path(data_dir, valid_row):
    relative_path = Path(valid_row.path).relative_to(data_dir)

    resolved = validation.resolve_image_path(relative_path)

    assert resolved == Path(valid_row.path).resolve()


# ============================================================
# Metadata completeness tests
# ============================================================

def test_valid_metadata_completeness(valid_dataframe, issues):
    validation.validate_metadata_completeness(
        valid_dataframe,
        issues
    )

    assert not issues["missing_metadata"]


def test_missing_required_column(valid_dataframe, issues):
    df = valid_dataframe.drop(columns=["label"])

    with pytest.raises(
        ValueError,
        match="Missing required metadata columns"
    ):
        validation.validate_metadata_completeness(df, issues)


@pytest.mark.parametrize(
    "column",
    validation.REQUIRED_COLUMNS
)
def test_missing_metadata_value(
    valid_dataframe,
    issues,
    column
):
    df = valid_dataframe.copy()
    df[column] = None

    validation.validate_metadata_completeness(df, issues)

    assert len(issues["missing_metadata"]) == 1
    assert issues["missing_metadata"][0]["column"] == column


# ============================================================
# Duplicate metadata tests
# ============================================================

def test_unique_metadata(valid_dataframe, issues):
    validation.validate_metadata_duplicates(
        valid_dataframe,
        issues
    )

    assert not issues["duplicate_metadata"]


def test_duplicate_metadata_path(valid_dataframe, issues):
    duplicate = valid_dataframe.copy()
    duplicate["id"] = "ADI-other.png"

    df = pd.concat(
        [valid_dataframe, duplicate],
        ignore_index=True
    )

    validation.validate_metadata_duplicates(df, issues)

    assert len(issues["duplicate_metadata"]) == 1

    assert (
        issues["duplicate_metadata"][0]["issue"]
        == "Duplicate image path"
    )


def test_duplicate_dataset_image_id(
    valid_dataframe,
    issues
):
    duplicate = valid_dataframe.copy()
    duplicate["path"] = "different/path/ADI-test.png"

    df = pd.concat(
        [valid_dataframe, duplicate],
        ignore_index=True
    )

    validation.validate_metadata_duplicates(df, issues)

    assert len(issues["duplicate_metadata"]) == 1

    assert (
        issues["duplicate_metadata"][0]["issue"]
        == "Duplicate dataset/image ID"
    )


def test_same_id_different_datasets(
    valid_dataframe,
    issues
):
    other = valid_dataframe.copy()

    other["dataset"] = "CRC-VAL-HE-7K"
    other["path"] = "different/path/ADI-test.png"

    df = pd.concat(
        [valid_dataframe, other],
        ignore_index=True
    )

    validation.validate_metadata_duplicates(df, issues)

    assert not issues["duplicate_metadata"]


# ============================================================
# Metadata consistency tests
# ============================================================

def test_valid_metadata_row(valid_row, issues):
    validation.validate_metadata_row(valid_row, issues)

    assert not issues["metadata"]


def test_valid_relative_metadata_row(
    data_dir,
    valid_row,
    issues
):
    valid_row.path = str(
        Path(valid_row.path).relative_to(data_dir)
    )

    validation.validate_metadata_row(valid_row, issues)

    assert not issues["metadata"]


def test_invalid_tissue_label(valid_row, issues):
    valid_row.label = "INVALID"

    validation.validate_metadata_row(valid_row, issues)

    assert any(
        record["issue"] == "Invalid tissue label"
        for record in issues["metadata"]
    )


def test_invalid_dataset(valid_row, issues):
    valid_row.dataset = "INVALID-DATASET"

    validation.validate_metadata_row(valid_row, issues)

    assert any(
        record["issue"] == "Invalid dataset"
        for record in issues["metadata"]
    )


def test_metadata_path_mismatch(valid_row, issues):
    valid_row.path = str(
        Path(valid_row.path).parent.parent
        / "wrong_directory"
        / valid_row.id
    )

    validation.validate_metadata_row(valid_row, issues)

    assert any(
        record["issue"] == "Path mismatch"
        for record in issues["metadata"]
    )


def test_metadata_filename_mismatch(valid_row, issues):
    valid_row.path = str(
        Path(valid_row.path).with_name("ADI-other.png")
    )

    validation.validate_metadata_row(valid_row, issues)

    assert any(
        record["issue"] == "Filename mismatch"
        for record in issues["metadata"]
    )


def test_filename_label_mismatch(valid_row, issues):
    valid_row.id = "TUM-test.png"

    valid_row.path = str(
        Path(valid_row.path).with_name(valid_row.id)
    )

    validation.validate_metadata_row(valid_row, issues)

    assert any(
        record["issue"] == "Filename label mismatch"
        for record in issues["metadata"]
    )


# ============================================================
# Image dimension tests
# ============================================================

def test_valid_dimensions(valid_row, issues):
    image = Image.new("RGB", (224, 224))

    validation.validate_dimensions(image, valid_row, issues)

    assert not issues["invalid_dimensions"]


def test_invalid_dimensions(valid_row, issues):
    image = Image.new("RGB", (128, 128))

    validation.validate_dimensions(image, valid_row, issues)

    assert len(issues["invalid_dimensions"]) == 1


def test_metadata_dimension_mismatch(valid_row, issues):
    image = Image.new("RGB", (224, 224))

    valid_row.width = 128
    valid_row.height = 128

    validation.validate_dimensions(image, valid_row, issues)

    assert len(issues["invalid_dimensions"]) == 1


def test_invalid_dimensions_with_missing_metadata(
    valid_row,
    issues
):
    image = Image.new("RGB", (128, 128))

    valid_row.width = None
    valid_row.height = None

    validation.validate_dimensions(image, valid_row, issues)

    assert len(issues["invalid_dimensions"]) == 1

    assert (
        issues["invalid_dimensions"][0]["metadata_size"]
        is None
    )


def test_valid_dimensions_with_missing_metadata(
    valid_row,
    issues
):
    image = Image.new("RGB", (224, 224))

    valid_row.width = None

    validation.validate_dimensions(image, valid_row, issues)

    assert not issues["invalid_dimensions"]


# ============================================================
# Image color mode tests
# ============================================================

def test_valid_color_mode(valid_row, issues):
    image = Image.new("RGB", (224, 224))

    validation.validate_color_mode(image, valid_row, issues)

    assert not issues["invalid_color_mode"]


def test_invalid_color_mode(valid_row, issues):
    image = Image.new("L", (224, 224))

    validation.validate_color_mode(image, valid_row, issues)

    assert len(issues["invalid_color_mode"]) == 1


def test_metadata_color_mode_mismatch(valid_row, issues):
    image = Image.new("RGB", (224, 224))

    valid_row.color_mode = "L"

    validation.validate_color_mode(image, valid_row, issues)

    assert len(issues["invalid_color_mode"]) == 1


def test_invalid_color_mode_with_missing_metadata(
    valid_row,
    issues
):
    image = Image.new("L", (224, 224))

    valid_row.color_mode = None

    validation.validate_color_mode(image, valid_row, issues)

    assert len(issues["invalid_color_mode"]) == 1

    assert (
        issues["invalid_color_mode"][0]["metadata_mode"]
        is None
    )


def test_valid_color_mode_with_missing_metadata(
    valid_row,
    issues
):
    image = Image.new("RGB", (224, 224))

    valid_row.color_mode = None

    validation.validate_color_mode(image, valid_row, issues)

    assert not issues["invalid_color_mode"]


# ============================================================
# File and pixel hashing tests
# ============================================================

def test_file_hash_deterministic(valid_image):
    first_hash = validation.calculate_file_hash(valid_image)
    second_hash = validation.calculate_file_hash(valid_image)

    assert first_hash == second_hash
    assert len(first_hash) == 64


def test_identical_file_hashes(valid_image, tmp_path):
    duplicate_path = tmp_path / "duplicate.png"

    shutil.copyfile(valid_image, duplicate_path)

    assert (
        validation.calculate_file_hash(valid_image)
        == validation.calculate_file_hash(duplicate_path)
    )


def test_different_file_hashes(valid_image, tmp_path):
    other_path = tmp_path / "different.png"

    Image.new(
        "RGB",
        (224, 224),
        color=(255, 255, 255)
    ).save(other_path)

    assert (
        validation.calculate_file_hash(valid_image)
        != validation.calculate_file_hash(other_path)
    )


def test_pixel_hash_deterministic():
    image = Image.new(
        "RGB",
        (224, 224),
        color=(120, 80, 160)
    )

    first_hash = validation.calculate_pixel_hash(image)
    second_hash = validation.calculate_pixel_hash(image)

    assert first_hash == second_hash
    assert len(first_hash) == 64


def test_different_pixel_hashes():
    first = Image.new("RGB", (224, 224), color="black")
    second = Image.new("RGB", (224, 224), color="white")

    assert (
        validation.calculate_pixel_hash(first)
        != validation.calculate_pixel_hash(second)
    )


def test_pixel_hash_includes_dimensions():
    first = Image.new("RGB", (16, 32), color="black")
    second = Image.new("RGB", (32, 16), color="black")

    assert first.tobytes() == second.tobytes()

    assert (
        validation.calculate_pixel_hash(first)
        != validation.calculate_pixel_hash(second)
    )


def test_pixel_hash_includes_color_mode():
    first = Image.new("L", (16, 16), color=0)
    second = Image.new("P", (16, 16), color=0)

    assert first.tobytes() == second.tobytes()

    assert (
        validation.calculate_pixel_hash(first)
        != validation.calculate_pixel_hash(second)
    )


def test_same_pixels_different_file_encoding(tmp_path):
    first_path = tmp_path / "first.png"
    second_path = tmp_path / "second.png"

    image = Image.new(
        "RGB",
        (224, 224),
        color=(120, 80, 160)
    )

    image.save(first_path)

    metadata = PngInfo()
    metadata.add_text("Description", "Synthetic test image")

    image.save(second_path, pnginfo=metadata)

    assert (
        validation.calculate_file_hash(first_path)
        != validation.calculate_file_hash(second_path)
    )

    with Image.open(first_path) as first:
        with Image.open(second_path) as second:
            assert (
                validation.calculate_pixel_hash(first)
                == validation.calculate_pixel_hash(second)
            )


# ============================================================
# Duplicate detection tests
# ============================================================

@pytest.mark.parametrize(
    "issue_type",
    ["exact_duplicate", "pixel_duplicate"]
)
def test_duplicate_detection(issues, issue_type):
    seen_hashes = {}

    validation.check_duplicate(
        "example_hash",
        "first.png",
        seen_hashes,
        issues,
        issue_type
    )

    assert not issues[issue_type]

    validation.check_duplicate(
        "example_hash",
        "second.png",
        seen_hashes,
        issues,
        issue_type
    )

    assert len(issues[issue_type]) == 1

    record = issues[issue_type][0]

    assert record["path"] == "second.png"
    assert record["original"] == "first.png"
    assert record["sha256"] == "example_hash"


# ============================================================
# Image readability and integration tests
# ============================================================

def test_validate_single_valid_image(
    valid_row,
    valid_image,
    issues
):
    file_hashes = {}
    pixel_hashes = {}

    validation.validate_single_image(
        valid_row,
        issues,
        file_hashes,
        pixel_hashes
    )

    assert all(
        not records
        for records in issues.values()
    )

    assert len(file_hashes) == 1
    assert len(pixel_hashes) == 1


def test_missing_image(valid_row, issues):
    validation.validate_single_image(
        valid_row,
        issues,
        {},
        {}
    )

    assert len(issues["unreadable_image"]) == 1


def test_corrupted_image(valid_row, issues):
    path = Path(valid_row.path)
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_bytes(b"This is not a valid image.")

    validation.validate_single_image(
        valid_row,
        issues,
        {},
        {}
    )

    assert len(issues["unreadable_image"]) == 1


def test_missing_image_path(valid_row, issues):
    valid_row.path = None

    validation.validate_single_image(
        valid_row,
        issues,
        {},
        {}
    )

    assert all(
        not records
        for records in issues.values()
    )


def test_file_access_error(
    valid_row,
    valid_image,
    issues,
    monkeypatch
):
    def failing_hash(image_path):
        raise OSError("Synthetic file access error")

    monkeypatch.setattr(
        validation,
        "calculate_file_hash",
        failing_hash
    )

    validation.validate_single_image(
        valid_row,
        issues,
        {},
        {}
    )

    assert len(issues["file_access_error"]) == 1


def test_validate_image_duplicates(
    valid_row,
    valid_image,
    issues
):
    duplicate_path = valid_image.with_name("ADI-copy.png")

    shutil.copyfile(valid_image, duplicate_path)

    duplicate_row = vars(valid_row).copy()

    duplicate_row["id"] = duplicate_path.name
    duplicate_row["path"] = str(duplicate_path)

    df = pd.DataFrame([
        vars(valid_row),
        duplicate_row
    ])

    validation.validate_images(df, issues)

    assert len(issues["exact_duplicate"]) == 1
    assert len(issues["pixel_duplicate"]) == 1


def test_validate_pixel_only_duplicates(
    valid_row,
    valid_image,
    issues
):
    duplicate_path = valid_image.with_name(
        "ADI-pixel-copy.png"
    )

    metadata = PngInfo()
    metadata.add_text("Description", "Different file metadata")

    with Image.open(valid_image) as image:
        image.save(duplicate_path, pnginfo=metadata)

    duplicate_row = vars(valid_row).copy()

    duplicate_row["id"] = duplicate_path.name
    duplicate_row["path"] = str(duplicate_path)

    df = pd.DataFrame([
        vars(valid_row),
        duplicate_row
    ])

    validation.validate_images(df, issues)

    assert not issues["exact_duplicate"]
    assert len(issues["pixel_duplicate"]) == 1


def test_complete_validation(
    valid_dataframe,
    valid_image,
    issues
):
    validation.validate_metadata(valid_dataframe, issues)
    validation.validate_images(valid_dataframe, issues)

    assert all(
        not records
        for records in issues.values()
    )


# ============================================================
# Report generation tests
# ============================================================

def test_build_summary(valid_dataframe, issues):
    validation.add_issue(
        issues,
        "invalid_dimensions",
        "example.png"
    )

    summary = validation.build_summary(
        valid_dataframe,
        issues
    )

    assert summary["total_images"] == 1

    assert summary["images_per_dataset"] == {
        "NCT-CRC-HE-100K": 1
    }

    assert "validation_timestamp_utc" in summary

    assert len(summary["validation_results"]) == 9

    assert (
        summary["validation_results"]["invalid_dimensions"]
        == 1
    )


def test_empty_issues_dataframe(issues):
    df = validation.build_issues_dataframe(issues)

    assert df.empty

    assert list(df.columns) == [
        "issue_type",
        "path",
        "details"
    ]


def test_populated_issues_dataframe(issues):
    validation.add_issue(
        issues,
        "metadata",
        "example.png",
        issue="Invalid tissue label"
    )

    df = validation.build_issues_dataframe(issues)

    assert len(df) == 1
    assert df.iloc[0]["issue_type"] == "metadata"
    assert df.iloc[0]["path"] == "example.png"

    details = json.loads(df.iloc[0]["details"])

    assert details["issue"] == "Invalid tissue label"


def test_generate_reports(
    valid_dataframe,
    issues,
    tmp_path,
    monkeypatch
):
    reports_dir = tmp_path / "reports"

    summary_path = (
        reports_dir / "image_quality_summary.json"
    )

    issues_path = (
        reports_dir / "image_quality_issues.csv"
    )

    monkeypatch.setattr(
        validation,
        "REPORTS_DIR",
        reports_dir
    )

    monkeypatch.setattr(
        validation,
        "SUMMARY_PATH",
        summary_path
    )

    monkeypatch.setattr(
        validation,
        "ISSUES_PATH",
        issues_path
    )

    validation.generate_reports(valid_dataframe, issues)

    assert summary_path.exists()
    assert issues_path.exists()

    with open(summary_path, encoding="utf-8") as file:
        summary = json.load(file)

    assert summary["total_images"] == 1

    assert all(
        count == 0
        for count in summary["validation_results"].values()
    )

    issues_df = pd.read_csv(issues_path)

    assert issues_df.empty

    assert list(issues_df.columns) == [
        "issue_type",
        "path",
        "details"
    ]
