# Exploratory data analysis

## Session setup

For simpler EDA, check the root README. This assumes you want to run EDA right after data collection. Run all commands from the root directory.

After running `make install` and `make collect`, activate the virtual environment using the command appropriate for your operating system and shell.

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

## Usage

Run

```bash
python eda/exploratory_data_analysis.py
```

This will load `data/full/image_metadata.csv` and perform exploratory data analysis on all 100,000 images from NCT-CRC-HE-100K. Images from CRC-VAL-HE-7K are excluded because that dataset is reserved for final testing.

The script creates an `eda/figures/` directory containing `brightness_distribution.png`, `brightness_variability.png`, `class_distribution.csv`, `class_distribution.png`, and `image_statistics.csv`.

## Class distribution

![NCT class distribution](figures/class_distribution.png)

| Label | Count | Percentage |
|---|---|---:|
| ADI | 10,407 | 10.41 |
| BACK | 10,566 | 10.57 |
| DEB | 11,512 | 11.51 |
| LYM | 11,557 | 11.56 |
| MUC | 8,896 | 8.90 |
| MUS | 13,536 | 13.54 |
| NORM | 8,763 | 8.76 |
| STR | 10,446 | 10.45 |
| TUM | 14,317 | 14.32 |
| **Total** | **100,000** | **100.00** |

## Brightness

![Brightness distribution](figures/brightness_distribution.png)

![Brightness standard deviation](figures/brightness_variability.png)

## Image statistics

Each row of `figures/image_statistics.csv` has an image's mean red channel value, mean green channel value, mean blue channel value, mean brightness, brightness standard deviation, image ID, and class.