# Exploratory data analysis

## Session setup

For simpler EDA, check the root README. This assumes you want to run EDA right after data collection. Run all commands from the root directory.

After running `make install` and `make collect`, on Linux/macOS run

```bash
source env/bin/activate
```

and on Windows run

```bash
source env/Scripts/activate
```

## Usage

Run

```bash
python eda/exploratory_data_analysis.py
```

This will load `data/full/image_metadata.csv` and create a `figures/` directory. This contains `brightness_distribution.png`, `brightness_variability.png`, `class_distribution.csv`, `class_distribution.png`, and `image_statistics.csv`.

## Class distribution

![NCT class distribution](figures/class_distribution.png)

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

## Brightness

![Brightness distribution](figures/brightness_distribution.png)

![Brightness standard deviation](figures/brightness_variability.png)

## Image statistics

Each row of `figures/image_statistics.csv` has an image's mean red channel value, mean green channel value, mean blue channel value, mean brightness, brightness standard deviation, image ID, and class.