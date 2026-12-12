# Image Preprocessing (October Check-In)

This directory holds the October check-in preprocessing step for the pixel-based SVD representation.
It downsamples histopathology images, flattens them into pixel vectors, and measures how much memory each resolution needs.
The full SVD pipeline in [`svd/`](../svd/README.md) uses the same downsampling and produces identical pixels.

## Session setup

From the repository root, install the project dependencies:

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

The script reads the 1% development sample produced by `data/` (see [`data/README.md`](../data/README.md)):

- `data/sample_1pct/image_metadata_1pct.csv`
- the images under `data/sample_1pct/`

Only the 996 NCT-CRC-HE-100K images in the sample are used.
The CRC-VAL-HE-7K images are left out because that dataset is reserved for final testing.

## Usage

```bash
python preprocessing/downsampling_histopathology_images.py
```

The script prints the matrix shapes, the size table, and the average size of an original `.tif` file on disk.

## Method

1. **Load.** Each image is opened and converted to RGB.
2. **Downsample.** Each 224x224 image is resized to 64x64 and 32x32 with box averaging (`PIL.Image.BOX`), so every output pixel is the mean of a block of original pixels.
3. **Flatten.** Each downsampled image becomes a vector in (row, column, channel) order.
   The script checks that every vector has the expected length: 32 x 32 x 3 = 3,072 values and 64 x 64 x 3 = 12,288 values.
4. **Compare.** One image per tissue class is chosen with a fixed seed (`random_state = 1`) and shown at 224x224, 64x64, and 32x32.

## Outputs

Pixel matrices go to `preprocessing/output/`, which is gitignored:

| File | Contents |
|---|---|
| `pixels_32.npz` | Downsampled 32x32 images as one matrix |
| `pixels_64.npz` | Downsampled 64x64 images as one matrix |

Each `.npz` file holds three arrays:

| Key | Shape | Contents |
|---|---|---|
| `X` | (996, 3072) or (996, 12288) | One row per image: the flattened 32x32 or 64x64 pixels, `uint8` |
| `image_id` | (996,) | Filename for each row, for example `ADI-AAAMHQMK.tif` |
| `label` | (996,) | Tissue class for each row, for example `ADI` |

Figures and tables go to `preprocessing/figures/`:

| File | Contents |
|---|---|
| `downsampling_comparison.png` | One image per tissue class at 224x224, 64x64, and 32x32 |
| `representation_sizes.csv` | Array shape, feature count, and memory needs for each resolution |

## Results

### Visual information loss

![Original vs downsampled images by tissue class](figures/downsampling_comparison.png)

- At 64x64, the spatial resolution is reduced by a factor of 3.5 along each dimension using box averaging.
  Fat cell outlines (ADI), individual lymphocytes (LYM), and nuclei in MUS, NORM, and STR are still recognizable.
- At 32x32, each output pixel averages a 7x7 block of original pixels.
  Nuclei shrink to one or two dark pixels and fine texture such as the DEB and LYM patterns becomes speckle.
  Overall color, brightness, and coarse layout (fat cell outlines, empty regions in MUC and TUM) remain.

### Memory needs

| Resolution | Features | Bytes per image (uint8) | Bytes per image (float32) | 1% sample matrix (float32) | Full NCT-CRC-HE-100K (float32) |
|---|---:|---:|---:|---:|---:|
| 224x224 | 150,528 | 150,528 | 602,112 | 599.7 MB | 60.21 GB |
| 64x64 | 12,288 | 12,288 | 49,152 | 49.0 MB | 4.92 GB |
| 32x32 | 3,072 | 3,072 | 12,288 | 12.2 MB | 1.23 GB |

- The original images average 152 KB each on disk.
- A float32 matrix of all 100,000 NCT-CRC-HE-100K images at full resolution would need about 60 GB, which does not fit in memory on a typical machine.
- Downsampling to 32x32 reduces the matrix by a factor of 49 to about 1.2 GB, which makes a randomized SVD on the full dataset practical.
- 64x64 needs four times the memory of 32x32, which is why 32x32 is the default resolution for the SVD.
