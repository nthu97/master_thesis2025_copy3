import mne
from load_data import read_streams, create_raw_eeg, create_events, CHANNEL_NAMES
from preprocessing import preprocess_data, filter_events, find_clean_windows_and_add_markers
from pathlib import Path
import numpy as np
from split_epochs import split_epochs_into_classes, save_class_epochs, print_class_distribution

# Configuration for pilot study
mne.cuda.init_cuda(verbose=False)
mne.set_config('MNE_PLOT_SHOW', 'false')

# Pilot study data configuration
subject_id = "P001"
session_id = "S001"
tasks = ["inner_speech", "performed_speech"]  # Two conditions to process
run_ids = ["002", "001"]  # Corresponding run IDs

# Create output directories
pilot_output_dir = Path("pilot_study")
pilot_output_dir.mkdir(parents=True, exist_ok=True)
pilot_figures_dir = pilot_output_dir / "figures"
pilot_figures_dir.mkdir(parents=True, exist_ok=True)
pilot_classes_dir = pilot_output_dir / "classes"
pilot_classes_dir.mkdir(parents=True, exist_ok=True)

print(f"{'='*60}")
print(f"Processing Pilot Study Data - Subject: {subject_id}")
print(f"{'='*60}")

# Store epochs from both conditions
all_epochs = {}
all_events = {}

# Process each condition
for task, run_id in zip(tasks, run_ids):
    print(f"\n{'='*40}")
    print(f"Processing {task} - Run {run_id}")
    print(f"{'='*40}")
    
    # Modify the read_streams function call for pilot study data structure
    try:
        # Try to read the pilot study data
        xdf_path = f"data/pilot_study/OneDrive_1_30.07.2025/sub-{subject_id}_ses-{session_id}_task-{task}_run-{run_id}_eeg.xdf"
        print(f"Loading data from: {xdf_path}")
        
        # Use the existing read_streams function but adapt for pilot study path
        # We'll need to temporarily modify the path structure or create a custom loader
        import pyxdf
        data, header = pyxdf.load_xdf(xdf_path)
        
        # Extract streams (same logic as in load_data.py)
        eeg_stream = None
        event_stream = None
        eye_stream = None
        
        for stream in data:
            stream_name = stream['info']['name'][0]
            if stream_name == 'CURRYStream':
                eeg_stream = stream
                print(f"Found EEG stream: {len(stream['time_series'])} samples")
            elif stream_name == 'VRMarkerStream':
                event_stream = stream
                print(f"Found Event stream: {len(stream['time_series'])} events")
            elif stream_name == 'EyeTrackerStream':
                eye_stream = stream
                print(f"Found Eye tracker stream: {len(stream['time_series'])} samples")
        
        if eeg_stream is None:
            print(f"ERROR: No EEG stream found in {task}")
            continue
            
        if event_stream is None:
            print(f"ERROR: No event stream found in {task}")
            continue
        
        # Create raw EEG object
        raw_eeg = create_raw_eeg(eeg_stream)
        print(f"Created raw EEG: {raw_eeg.info['sfreq']} Hz, {len(raw_eeg.ch_names)} channels")
        
        # Create events
        events = create_events(eeg_stream, event_stream)
        print(f"Created {len(events)} events")
        
        # Save events to CSV for inspection
        events_filename = pilot_output_dir / f"events_{subject_id}_{task}_run_{run_id}.csv"
        np.savetxt(events_filename, events, delimiter=",", fmt="%s")
        print(f"Saved events to: {events_filename}")
        
        # Filter events
        events_filtered = filter_events(events)
        print(f"Filtered events: {len(events_filtered)} remaining")
        
        # Add clean window markers if needed
        events_new = find_clean_windows_and_add_markers(events, window_duration_ms=500, min_gap_ms=500)
        print(f"Added {len(events_new)} clean window markers")
        
        # Combine and sort events
        all_events_combined = np.concatenate((events_filtered, events_new), axis=0)
        all_events_combined = all_events_combined[np.argsort(all_events_combined[:, 0])]
        
        # Save combined events
        events_combined_filename = pilot_output_dir / f"events_{subject_id}_{task}_run_{run_id}_combined.csv"
        np.savetxt(events_combined_filename, all_events_combined, delimiter=",", fmt="%s")
        print(f"Saved combined events to: {events_combined_filename}")
        
        # Apply preprocessing
        print(f"Starting preprocessing for {task}...")
        try:
            raw_eeg_processed, epochs = preprocess_data(raw_eeg, all_events_combined)
            print(f"Preprocessing completed. Created {len(epochs)} epochs")
            
            # Save preprocessed epochs
            epochs_filename = pilot_output_dir / f"{subject_id}_{task}_run_{run_id}_epochs.fif"
            epochs.save(epochs_filename, overwrite=True)
            print(f"Saved epochs to: {epochs_filename}")
            
            # Store for later processing
            all_epochs[task] = epochs
            all_events[task] = all_events_combined
            
        except Exception as e:
            print(f"ERROR during preprocessing for {task}: {str(e)}")
            continue
            
    except Exception as e:
        print(f"ERROR loading {task}: {str(e)}")
        continue

# Process epochs into classes
if len(all_epochs) >= 2:
    print(f"\n{'='*40}")
    print("Processing epochs into classes")
    print(f"{'='*40}")
    
    # Create class selections - simple approach: all epochs from each condition
    class_selections = {}
    epoch_counter = 0
    
    for task, epochs in all_epochs.items():
        condition_name = "inner" if "inner" in task else "performed"
        class_selections[condition_name] = list(range(epoch_counter, epoch_counter + len(epochs)))
        epoch_counter += len(epochs)
        print(f"Class '{condition_name}': {len(epochs)} epochs (indices {class_selections[condition_name][0]}-{class_selections[condition_name][-1]})")
    
    # Combine all epochs
    print("Combining epochs from both conditions...")
    combined_epochs_list = []
    for task in ["inner_speech", "performed_speech"]:
        if task in all_epochs:
            combined_epochs_list.extend(all_epochs[task])
    
    if combined_epochs_list:
        # Create a combined epochs object
        # This is a simplified approach - in practice you might want to concatenate differently
        first_epochs = list(all_epochs.values())[0]
        combined_epochs = first_epochs.copy()
        
        # For now, let's save each condition separately and create class labels
        for task, epochs in all_epochs.items():
            condition_name = "inner" if "inner" in task else "performed"
            
            # Save epochs as numpy array for ML classifiers
            epochs_data = epochs.get_data()  # Shape: (n_epochs, n_channels, n_times)
            
            # Split into train/test (simple 80/20 split)
            n_epochs = len(epochs_data)
            n_train = int(0.8 * n_epochs)
            
            train_data = epochs_data[:n_train]
            test_data = epochs_data[n_train:]
            
            # Save training data
            train_filename = pilot_classes_dir / f"pilot_{condition_name}_train.npy"
            test_filename = pilot_classes_dir / f"pilot_{condition_name}_test.npy"
            
            np.save(train_filename, train_data)
            np.save(test_filename, test_data)
            
            print(f"Saved {condition_name} training data: {train_data.shape} -> {train_filename}")
            print(f"Saved {condition_name} test data: {test_data.shape} -> {test_filename}")

print(f"\n{'='*60}")
print("Pilot Study Processing Complete!")
print(f"{'='*60}")
print(f"Output directory: {pilot_output_dir}")
print(f"Events saved: Check CSV files for event codes and timestamps")
print(f"Preprocessed epochs: Check .fif files")
print(f"ML-ready data: Check classes/ folder for .npy files")