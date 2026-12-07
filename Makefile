VENV := env

ifeq ($(OS),Windows_NT)
    SYS_PYTHON ?= python
    VENV_PY    := $(VENV)/Scripts/python.exe
else
    SYS_PYTHON ?= python3
    VENV_PY    := $(VENV)/bin/python
endif

STAMP := $(VENV)/.requirements.stamp

.PHONY: install collect analyze extract classify all test clean

install: $(STAMP)

# Re-runs only when requirements.txt changes
$(STAMP): requirements.txt | $(VENV_PY)
	$(VENV_PY) -m pip install --upgrade pip
	$(VENV_PY) -m pip install -r requirements.txt
	$(VENV_PY) -c "open(r'$(STAMP)', 'w').close()"

# Create the venv if it doesn't exist
$(VENV_PY):
	$(SYS_PYTHON) -m venv $(VENV)

collect:
	$(VENV_PY) data/collect_sample_1pct.py
	$(VENV_PY) data/count_sample_1pct.py
	$(VENV_PY) data/build_metadata_1pct.py
	$(VENV_PY) data/collect_full.py
	$(VENV_PY) data/count_full.py
	$(VENV_PY) data/build_metadata_full.py
	$(VENV_PY) data/create_train_val_split.py

analyze:
	$(VENV_PY) image_validation/validate_images.py
	$(VENV_PY) preprocessing/downsampling_histopathology_images.py
	$(VENV_PY) eda/exploratory_data_analysis.py
	$(VENV_PY) visual_exploration/build_initial_figures.py

extract:
	$(VENV_PY) handcrafted_features/extract_features.py --method rgb_histogram --bins 16 --batch-size 1000
	$(VENV_PY) handcrafted_features/extract_features.py --method glcm --batch-size 1000
	$(VENV_PY) handcrafted_features/extract_features.py --method lbp --batch-size 1000
	$(VENV_PY) handcrafted_features/extract_features.py --method gabor --batch-size 1000
	$(VENV_PY) handcrafted_features/combine_features.py

classify:
	$(VENV_PY) svd/run_svd.py --sample full --size 32 --components 256
	$(VENV_PY) svd/benchmark.py --sample full
	$(VENV_PY) supervised_classification/train_models.py
	$(VENV_PY) supervised_classification/train_svd.py
	$(VENV_PY) unsupervised_clustering/run_clustering.py

all: install collect analyze extract classify

test:
	$(VENV_PY) -m pytest image_validation/tests handcrafted_features/tests svd/tests unsupervised_clustering/tests -v

clean:
	$(SYS_PYTHON) -c "import shutil; shutil.rmtree('$(VENV)', ignore_errors=True)"