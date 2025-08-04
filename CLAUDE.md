# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is an EEG signal processing and analysis repository for a master's thesis on inner speech detection. The main workflow centers around `mine.py`, which processes raw EEG data and generates preprocessed data that feeds into various `classifier_*.py` scripts for machine learning classification.

## Main Workflow

**Core Pipeline**: `mine.py` → `classifier_*.py`

1. **mine.py** - Main data processing script that:
   - Loads raw EEG data from `data/` folder
   - Preprocesses the data (filtering, ICA, epoching)
   - Saves preprocessed epochs to `preprocessed_*` folders
   - Splits epochs into classes and saves to `training_data/` folder
   - Generates ERP plots and spectrograms

2. **classifier_*.py** - ML training scripts that:
   - Load preprocessed data from `training_data/` folder
   - Train various classification models
   - Save results and model performance metrics

## Data Structure

### Raw Data (`data/` folder)
- Contains subject folders P001-P010
- Each subject has `.xdf` files (EEG recordings) and `.log` files (event markers)
- File naming: `sub-{subject}_ses-{session}_task-{task}_run-{run}_eeg.xdf`

### Training Data (`training_data/` folder)
- Pre-split train/test data ready for ML classifiers
- Two main classification scenarios:
  - `inner_vs_rest/` - Inner speech vs rest condition
  - `inner_vs_random/` - Inner speech vs random condition
- Files named: `{subject}-{condition}-{split}.npy` (e.g., `P005-inner-train.npy`)

### Preprocessed Data
- Various epoch lengths in folders like `preprocessed_0.8s_1-30/`
- Contains `.fif` files (MNE format) and `classes/` subfolders with class labels

## Key Dependencies (mine.py imports)

- `load_data.py` - Functions to read XDF files and create MNE objects
- `preprocessing.py` - EEG preprocessing pipeline (filtering, ICA, epoching)  
- `split_epochs.py` - Split epochs into different condition classes
- `annotation.py` - Mark bad epochs for exclusion
- `erp_plot.py` - Visualization and analysis functions

## Running the Pipeline

### Main Processing
```bash
python mine.py
```

This processes all subjects defined in the `subjects` list and generates:
- Preprocessed epoch files
- Class-separated training data
- ERP analysis plots
- Spectrograms and topographic maps

### Classification
After `mine.py` completes, run any classifier:
```bash
python classifier_lr_global.py
python classifier_ml.py
# etc.
```

## Configuration in mine.py

Key variables to modify:
- `subjects` - List of subject IDs to process (line 17)
- `redo_preprocessing` - Force reprocessing even if files exist (line 21)
- `preprocessing_path` - Output directory for preprocessed data (line 47)
- `channel_groups` - EEG channel groupings for analysis (line 242)

## Subject Information

Active subjects: P002, P005, P006, P007, P008, P009, P010
- Each subject has inner speech, performed speech, rest, and random conditions
- Data recorded at 500Hz sampling rate with 64-channel EEG setup
- Standard 10-20 electrode montage

## Analysis Features

mine.py generates:
- Event-related potentials (ERPs) for different brain regions
- Time-frequency analysis (spectrograms)
- Power spectral density topomaps
- Statistical comparisons between conditions
- Comprehensive visualization outputs in `figures/` directory

## Notes

- Processing requires manual ICA component selection (user input)
- Bad epoch detection can be enabled/disabled
- Most visualization functions are commented out by default for faster processing
- Results are extensively logged and saved for reproducibility

## Memory Notes

- There are two cases of the classes:
  1. Inner speech vs performed speech vs visual selection. In the code, the "visual selection" is mistakenly marked as "rest", inner speech is marked as "inner" and performed speech as "performed". However, in the graphs, remember to always use proper name (especially visual selection).
  2. Selection vs search. The search is denoted as "random", while "selection" is combination of inner, performed and visual selection.