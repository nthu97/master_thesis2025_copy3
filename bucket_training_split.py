import numpy as np
from pathlib import Path

# Configuration for bucket data
SUBJECT_ID = 'P003'  # Only P003 for bucket analysis
TEST_SIZE = 1.0  # 100% into test to mimic pipeline perfectly
SOURCE_DIR = Path(r"C:\Users\bartek\GitHub\master_thesis\preprocessed_3s_bucket_P003\classes")
OUTPUT_DIR = Path('training_data/preprocessed_3s_bucket_P003/bucket_analysis')

# Create output directory with parents
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"Bucket Training Split for {SUBJECT_ID}")
print("=" * 50)
print(f"Source directory: {SOURCE_DIR}")
print(f"Output directory: {OUTPUT_DIR}")
print(f"Test size: {TEST_SIZE * 100}% (all data goes to test)")

# Find all bucket class files
bucket_files = list(SOURCE_DIR.glob(f"{SUBJECT_ID}*bucket_*.npy"))

if not bucket_files:
    print(f"No bucket files found in {SOURCE_DIR}")
    print("Available files:", list(SOURCE_DIR.glob("*.npy")))
    exit(1)

print(f"\nFound {len(bucket_files)} bucket class files:")

# Process each bucket class
for bucket_file in sorted(bucket_files):
    # Extract bucket class name from filename
    # e.g., "P003-S001-inner-001-bucket_1001.npy" -> "bucket_1001"
    bucket_class = bucket_file.stem.split('-')[-1]  # Get last part
    
    print(f"\nProcessing {bucket_class}...")
    
    # Load bucket data
    bucket_data = np.load(bucket_file)
    print(f"  Loaded data shape: {bucket_data.shape}")
    
    # Since TEST_SIZE = 1.0, all data goes to test, empty arrays for train
    if TEST_SIZE == 1.0:
        # All data goes to test
        bucket_test = bucket_data
        bucket_train = np.empty((0,) + bucket_data.shape[1:])  # Empty with same shape except first dimension
    else:
        # Calculate step size for sampling
        step = int(1 / TEST_SIZE)
        
        # Split data by taking every nth sample for test
        bucket_test = bucket_data[::step]
        bucket_train = np.delete(bucket_data, np.arange(0, len(bucket_data), step), axis=0)
    
    # Save split data - each bucket class gets its own train/test files
    train_file = OUTPUT_DIR / f'{SUBJECT_ID}-{bucket_class}-train.npy'
    test_file = OUTPUT_DIR / f'{SUBJECT_ID}-{bucket_class}-test.npy'
    
    np.save(train_file, bucket_train)
    np.save(test_file, bucket_test)
    
    print(f"  Saved: {len(bucket_train)} train, {len(bucket_test)} test samples")
    print(f"  Train file: {train_file}")
    print(f"  Test file: {test_file}")

print(f"\n{'='*50}")
print("BUCKET TRAINING SPLIT COMPLETED")  
print(f"{'='*50}")
print(f"All bucket classes processed for {SUBJECT_ID}")
print(f"Data saved to: {OUTPUT_DIR}")
print(f"Ready for bucket class testing!")