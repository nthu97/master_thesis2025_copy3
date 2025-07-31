import numpy as np
from pathlib import Path

# Configuration
SUBJECT_IDS = ['P006']# 'P008', 'P009', 'P010', 'P005', 'P006']
TEST_SIZE = 0.2  # 20% test size
SOURCE_DIR = Path(r"C:\Users\bartek\GitHub\master_thesis\preprocessed_4s_no_bad_channels\classes")
OUTPUT_DIR = Path('training_data_no_bad_channels/inner_vs_random')

# Create output directory with parents
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Process each subject
for SUBJECT_ID in SUBJECT_IDS:
    # Load data
    inner_data = np.load(SOURCE_DIR / f'{SUBJECT_ID}-S001-inner-001-inner.npy')
    rest_data = np.load(SOURCE_DIR / f'{SUBJECT_ID}-S001-inner-001-random.npy')
    
    # Calculate step size for sampling
    inner_step = int(1 / TEST_SIZE)
    rest_step = int(1 / TEST_SIZE)
    
    # Split data by taking every nth sample for test
    inner_test = inner_data[::inner_step]
    inner_train = np.delete(inner_data, np.arange(0, len(inner_data), inner_step), axis=0)
    
    rest_test = rest_data[::rest_step]
    rest_train = np.delete(rest_data, np.arange(0, len(rest_data), rest_step), axis=0)
    
    # Save split data
    np.save(OUTPUT_DIR / f'{SUBJECT_ID}-inner-train.npy', inner_train)
    np.save(OUTPUT_DIR / f'{SUBJECT_ID}-inner-test.npy', inner_test)
    np.save(OUTPUT_DIR / f'{SUBJECT_ID}-rest-train.npy', rest_train)
    np.save(OUTPUT_DIR / f'{SUBJECT_ID}-rest-test.npy', rest_test)
    
    print(f"Data split completed for {SUBJECT_ID}")
    print(f"Inner: {len(inner_train)} train, {len(inner_test)} test")
    print(f"Rest: {len(rest_train)} train, {len(rest_test)} test")
