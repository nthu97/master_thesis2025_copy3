import numpy as np
from pathlib import Path

# Configuration
SUBJECT_IDS = ['P007', 'P008', 'P009', 'P010', 'P005', 'P006', 'P002']
TEST_SIZE = 0.2  # 20% test size

# Dataset versions to process
DATASET_VERSIONS = [
    "preprocessed_4s_ml_nobad",
    "preprocessed_3s_ml_nobad", 
    "preprocessed_1s_ml_nobad_all",
    "preprocessed_0.5s_ml_nobad_all"
]

def load_subject_data(source_dir, subject_id):
    """Load all class data for a subject"""
    data = {}
    class_files = {
        'inner': f'{subject_id}-S001-inner-001-inner.npy',
        'performed': f'{subject_id}-S001-inner-001-performed.npy', 
        'rest': f'{subject_id}-S001-inner-001-rest.npy',
        'random': f'{subject_id}-S001-inner-001-random.npy'
    }
    
    for class_name, filename in class_files.items():
        file_path = source_dir / filename
        if file_path.exists():
            data[class_name] = np.load(file_path)
            print(f"  Loaded {class_name}: {data[class_name].shape}")
        else:
            print(f"  Warning: {filename} not found, skipping {class_name}")
            data[class_name] = None
    
    return data

def split_data(data_array, test_size=0.2):
    """Split data into train and test sets"""
    if data_array is None or len(data_array) == 0:
        return None, None
    
    step = int(1 / test_size)
    test = data_array[::step]
    train = np.delete(data_array, np.arange(0, len(data_array), step), axis=0)
    return train, test

def process_inner_vs_rest(subject_data, output_dir, subject_id):
    """Process inner vs rest classification"""
    print(f"    Processing inner vs rest for {subject_id}")
    
    # Check if we have the required classes
    if subject_data['inner'] is None or subject_data['rest'] is None:
        print(f"    Skipping {subject_id} - missing inner or rest data")
        return
    
    # Split each class
    inner_train, inner_test = split_data(subject_data['inner'], TEST_SIZE)
    rest_train, rest_test = split_data(subject_data['rest'], TEST_SIZE)
    
    # Save split data
    np.save(output_dir / f'{subject_id}-inner-train.npy', inner_train)
    np.save(output_dir / f'{subject_id}-inner-test.npy', inner_test)
    np.save(output_dir / f'{subject_id}-rest-train.npy', rest_train)
    np.save(output_dir / f'{subject_id}-rest-test.npy', rest_test)
    
    print(f"    Inner: {len(inner_train)} train, {len(inner_test)} test")
    print(f"    Rest: {len(rest_train)} train, {len(rest_test)} test")

def process_search_vs_selection(subject_data, output_dir, subject_id):
    """Process search vs selection classification"""
    print(f"    Processing search vs selection for {subject_id}")
    
    # Check if we have the required classes
    required_classes = ['inner', 'performed', 'rest', 'random']
    missing_classes = [cls for cls in required_classes if subject_data[cls] is None]
    
    if missing_classes:
        print(f"    Skipping {subject_id} - missing classes: {missing_classes}")
        return
    
    # Combine selection classes (inner + performed + rest)
    selection_data = np.concatenate([
        subject_data['inner'],
        subject_data['performed'], 
        subject_data['rest']
    ], axis=0)
    
    # Search data is just random (rename from random to search)
    search_data = subject_data['random']
    
    print(f"    Combined selection data: {selection_data.shape}")
    print(f"    Search data: {search_data.shape}")
    
    # Split each class
    selection_train, selection_test = split_data(selection_data, TEST_SIZE)
    search_train, search_test = split_data(search_data, TEST_SIZE)
    
    # Save split data
    np.save(output_dir / f'{subject_id}-selection-train.npy', selection_train)
    np.save(output_dir / f'{subject_id}-selection-test.npy', selection_test)
    np.save(output_dir / f'{subject_id}-search-train.npy', search_train)
    np.save(output_dir / f'{subject_id}-search-test.npy', search_test)
    
    print(f"    Selection: {len(selection_train)} train, {len(selection_test)} test")
    print(f"    Search: {len(search_train)} train, {len(search_test)} test")

# Process each dataset version
for dataset_version in DATASET_VERSIONS:
    print(f"\n{'='*70}")
    print(f"Processing dataset version: {dataset_version}")
    print(f"{'='*70}")
    
    source_dir = Path(dataset_version) / "classes"
    
    # Check if source directory exists
    if not source_dir.exists():
        print(f"Source directory {source_dir} does not exist, skipping...")
        continue
    
    # Create output directories for both classification tasks
    output_dir_inner_rest = Path('training_data') / dataset_version / 'inner_vs_rest'
    output_dir_search_selection = Path('training_data') / dataset_version / 'search_vs_selection'
    
    output_dir_inner_rest.mkdir(parents=True, exist_ok=True)
    output_dir_search_selection.mkdir(parents=True, exist_ok=True)
    
    # Process each subject
    for subject_id in SUBJECT_IDS:
        print(f"\n  Processing subject: {subject_id}")
        
        # Load all class data for this subject
        subject_data = load_subject_data(source_dir, subject_id)
        
        # Process both classification scenarios
        process_inner_vs_rest(subject_data, output_dir_inner_rest, subject_id)
        process_search_vs_selection(subject_data, output_dir_search_selection, subject_id)

print(f"\n{'='*70}")
print("All dataset versions processed!")
print(f"{'='*70}")
print("Output structure:")
print("training_data/")
for dataset_version in DATASET_VERSIONS:
    print(f"  {dataset_version}/")
    print(f"    inner_vs_rest/")
    print(f"    search_vs_selection/")