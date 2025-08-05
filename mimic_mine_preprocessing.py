import numpy as np
import mne
from pathlib import Path
from load_data import read_streams, create_raw_eeg, create_events, parse_speech_log
from preprocessing import preprocess_data, filter_events, find_clean_windows_and_add_markers
from split_epochs import split_epochs_into_classes, save_class_epochs

def mimic_mine_preprocessing(subject_id, session_id="S001", task_id="inner", run_id="001"):
    """
    Mimic the exact preprocessing pipeline from mine.py to create training-style epochs.
    This creates the same data that would be in classes/*-inner.npy files.
    """
    
    print(f"Mimicking mine.py preprocessing for subject {subject_id}")
    print("=" * 70)
    
    # Step 1: Load streams (exactly as mine.py line 59)
    print("Loading streams...")
    eeg_stream, event_stream, eye_stream = read_streams(subject_id, session_id, task_id, run_id)
    
    # Step 2: Create raw EEG and events (exactly as mine.py lines 61-62)
    print("Creating raw EEG and events...")
    raw_eeg = create_raw_eeg(eeg_stream)
    events = create_events(eeg_stream, event_stream)
    
    # Step 3: Filter events (exactly as mine.py line 64)
    print("Filtering events...")
    events_filtered = filter_events(events)
    print(f"Events after filtering: {len(events_filtered)}")
    
    # Step 4: Find clean windows and add markers (exactly as mine.py line 65)
    print("Finding clean windows...")
    events_new = find_clean_windows_and_add_markers(events, window_duration_ms=3000, min_gap_ms=500)
    
    # Step 5: Merge and sort events (exactly as mine.py lines 68-69)
    print("Merging events...")
    events_new = np.concatenate((events_filtered, events_new), axis=0)
    events_new = events_new[np.argsort(events_new[:, 0])]
    
    print(f"Total events after merging: {len(events_new)}")
    print(f"Event types: {np.unique(events_new[:, 2])}")
    
    # Step 6: Preprocess data (exactly as mine.py line 72)
    print("Preprocessing data (filter + ICA + epoching)...")
    raw_eeg, epochs = preprocess_data(raw_eeg, events_new, subject_id=subject_id)
    
    # Step 7: Drop bad epochs (exactly as mine.py line 85)
    print("Dropping bad epochs...")
    epochs.drop_bad()
    print(f"Total number of epochs after dropping bad: {len(epochs)}")
    
    # Step 8: Parse speech log to get class indices (exactly as mine.py line 90)
    print("Parsing speech log...")
    classes_indices = parse_speech_log(subject_id, session_id, task_id, run_id)
    
    # Skip bad epoch handling for simplicity (mine.py lines 88-100)
    class_selections = {}
    for class_name, indices in classes_indices.items():
        class_selections[class_name] = indices
    
    print(f"Class selections: {[(k, len(v)) for k, v in class_selections.items()]}")
    
    # Step 9: Split epochs into classes (exactly as mine.py line 106)
    print("Splitting epochs into classes...")
    class_epochs, epoch_labels = split_epochs_into_classes(epochs, class_selections)
    
    # Print summary
    for class_name, class_epoch in class_epochs.items():
        print(f"Class '{class_name}': {len(class_epoch)} epochs")
    
    return raw_eeg, epochs, class_epochs, events_new

def extract_variable_epochs_comparison(subject_id, session_id="S001", task_id="inner", run_id="001"):
    """
    Extract variable epochs in the style you were doing originally.
    Get last 3 seconds of each epoch between events 98-99.
    """
    
    print(f"\nExtracting variable epochs for comparison - subject {subject_id}")
    print("=" * 70)
    
    # Load streams
    eeg_stream, event_stream, eye_stream = read_streams(subject_id, session_id, task_id, run_id)
    raw_eeg = create_raw_eeg(eeg_stream)
    events = create_events(eeg_stream, event_stream)
    
    # Basic preprocessing (filter + ICA) - same as in parse_variable_epochs.py
    print("Applying filters...")
    raw_eeg.filter(l_freq=0.5, h_freq=100, n_jobs=8)
    raw_eeg.notch_filter(freqs=[50], n_jobs=8)
    
    print("Applying ICA...")
    from preprocessing import ica_removal
    raw_eeg = ica_removal(raw_eeg, subject_id=subject_id)
    
    # Extract variable-length epochs between events 98-99
    print("Extracting variable-length epochs between events 98 and 99...")
    start_events = events[events[:, 2] == 98]
    end_events = events[events[:, 2] == 99]
    
    print(f"Found {len(start_events)} start events and {len(end_events)} end events")
    
    epochs_data = []
    epochs_info = []
    
    sfreq = raw_eeg.info['sfreq']
    raw_data = raw_eeg.get_data()
    
    # Extract full epochs between 98-99
    for i in range(min(len(start_events), len(end_events))):
        start_sample = start_events[i, 0]
        end_sample = end_events[i, 0]
        
        if end_sample > start_sample:
            # Extract data between start and end
            epoch_data = raw_data[:, start_sample:end_sample]
            duration_s = (end_sample - start_sample) / sfreq
            
            epochs_data.append(epoch_data)
            epochs_info.append({
                'start_sample': start_sample,
                'end_sample': end_sample,
                'duration_samples': end_sample - start_sample,
                'duration_seconds': duration_s
            })
            
            print(f"Epoch {i+1}: {duration_s:.2f}s ({end_sample - start_sample} samples)")
    
    # Now extract last 3 seconds of each variable epoch
    print("\nExtracting last 3 seconds of each variable epoch...")
    last_3s_epochs = []
    
    for i, (epoch_data, epoch_info) in enumerate(zip(epochs_data, epochs_info)):
        n_channels, n_times = epoch_data.shape
        # Match mine.py exactly: 3001 samples (tmin=-3, tmax=0 at 1000Hz)
        chunk_size = int(3 * sfreq) + 1  # 3001 samples to match mine.py
        
        if n_times >= chunk_size:
            # Get last 3001 samples (3 seconds including both endpoints)
            last_3s_data = epoch_data[:, -chunk_size:]
            last_3s_epochs.append(last_3s_data)
            print(f"Epoch {i+1}: Extracted last 3.001s chunk (shape: {last_3s_data.shape})")
        else:
            print(f"Epoch {i+1}: Too short for 3.001s chunk ({epoch_info['duration_seconds']:.2f}s)")
    
    return last_3s_epochs, epochs_data, epochs_info

def compare_preprocessing_methods(subject_id, session_id="S001", task_id="inner", run_id="001"):
    """
    Compare the two preprocessing methods and check if they produce similar results.
    """
    
    print(f"\n{'='*70}")
    print(f"COMPARING PREPROCESSING METHODS FOR SUBJECT {subject_id}")
    print(f"{'='*70}")
    
    # Method 1: Mimic mine.py preprocessing
    print("\n" + "="*50)
    print("METHOD 1: mine.py style preprocessing")
    print("="*50)
    
    raw_eeg_mine, epochs_mine, class_epochs_mine, events_mine = mimic_mine_preprocessing(
        subject_id, session_id, task_id, run_id
    )
    
    # Method 2: Variable epochs + last 3s extraction
    print("\n" + "="*50)
    print("METHOD 2: Variable epochs + last 3s")
    print("="*50)
    
    last_3s_epochs, full_epochs, epochs_info = extract_variable_epochs_comparison(
        subject_id, session_id, task_id, run_id
    )
    
    # Comparison
    print("\n" + "="*50)
    print("COMPARISON RESULTS")
    print("="*50)
    
    # Check if 'inner' class exists in mine.py results
    if 'inner' in class_epochs_mine:
        mine_inner_data = class_epochs_mine['inner'].get_data()
        print(f"Mine.py 'inner' epochs: {mine_inner_data.shape}")
        print(f"Mine.py 'inner' data range: [{mine_inner_data.min():.6f}, {mine_inner_data.max():.6f}]")
        
        if last_3s_epochs:
            last_3s_array = np.array(last_3s_epochs)
            print(f"Variable last-3s epochs: {last_3s_array.shape}")
            print(f"Variable last-3s data range: [{last_3s_array.min():.6f}, {last_3s_array.max():.6f}]")
            
            # Compare number of epochs
            print(f"\nNumber of epochs comparison:")
            print(f"  Mine.py 'inner': {len(mine_inner_data)}")
            print(f"  Variable last-3s: {len(last_3s_epochs)}")
            
            # Compare shapes
            if len(mine_inner_data) > 0 and len(last_3s_epochs) > 0:
                print(f"\nShape comparison:")
                print(f"  Mine.py epoch shape: {mine_inner_data[0].shape}")
                print(f"  Variable epoch shape: {last_3s_array[0].shape}")
                
                # If we have the same number of epochs, compare some data
                min_epochs = min(len(mine_inner_data), len(last_3s_epochs))
                if min_epochs > 0:
                    print(f"\nData correlation for first {min_epochs} epochs:")
                    for i in range(min(3, min_epochs)):  # Compare first 3 epochs
                        mine_epoch = mine_inner_data[i]
                        var_epoch = last_3s_array[i]
                        
                        # Flatten for correlation
                        corr = np.corrcoef(mine_epoch.flatten(), var_epoch.flatten())[0, 1]
                        mse = np.mean((mine_epoch - var_epoch) ** 2)
                        
                        print(f"  Epoch {i+1}: Correlation = {corr:.4f}, MSE = {mse:.8f}")
                        
                        # Check if they're nearly identical
                        if corr > 0.99:
                            print(f"    ✅ Very high correlation - methods likely equivalent")
                        elif corr > 0.8:
                            print(f"    ⚠️  Good correlation - methods similar but not identical")
                        else:
                            print(f"    ❌ Low correlation - methods produce different results")
            
        else:
            print("No variable epochs extracted for comparison")
    else:
        print("No 'inner' class found in mine.py results")
    
    # Save comparison data for manual inspection
    output_dir = Path("preprocessing_comparison")
    output_dir.mkdir(exist_ok=True)
    
    if 'inner' in class_epochs_mine:
        mine_data = class_epochs_mine['inner'].get_data()
        np.save(output_dir / f"{subject_id}_mine_inner_epochs.npy", mine_data)
        print(f"\nSaved mine.py inner epochs to: {output_dir}/{subject_id}_mine_inner_epochs.npy")
    
    if last_3s_epochs:
        last_3s_array = np.array(last_3s_epochs)
        np.save(output_dir / f"{subject_id}_variable_last3s_epochs.npy", last_3s_array)
        print(f"Saved variable last-3s epochs to: {output_dir}/{subject_id}_variable_last3s_epochs.npy")
    
    return class_epochs_mine, last_3s_epochs

def main():
    """Run the comparison for a test subject"""
    subject_id = "P006"  # Change this to test different subjects
    
    print("Preprocessing Methods Comparison")
    print("=" * 70)
    print(f"Testing with subject: {subject_id}")
    
    try:
        mine_results, variable_results = compare_preprocessing_methods(subject_id)
        
        print(f"\n{'='*70}")
        print("COMPARISON COMPLETED")
        print(f"{'='*70}")
        print("Check the 'preprocessing_comparison/' directory for saved numpy arrays")
        print("You can load and inspect these arrays to verify the preprocessing pipeline")
        
    except Exception as e:
        print(f"Error during comparison: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()