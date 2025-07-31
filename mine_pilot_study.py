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

def parse_pilot_events(events, task):
    """
    Parse pilot study events to create class markers.
    Filter events in range 1-4:
    - Events 1,3 = 'select' class (code 1)
    - Events 2,4 = 'no_select' class (code 2)
    """
    # Filter events in range 1-4
    class_events = events[np.isin(events[:, 2], [1, 2, 3, 4])]
    
    print(f"Found {len(class_events)} class events in range 1-4")
    
    parsed_events = []
    
    for event in class_events:
        sample = event[0]
        original_code = event[2]
        
        # Map events to classes: 1,3 -> select (code 1), 2,4 -> no_select (code 2)
        if original_code in [1, 3]:
            event_code = 1  # select
            class_name = "select"
        elif original_code in [2, 4]:
            event_code = 2  # no_select 
            class_name = "no_select"
        
        parsed_events.append([sample, 0, event_code])
        print(f"Event at sample {sample}: original code {original_code} -> class '{class_name}' (code {event_code})")
    
    print(f"Total parsed events: {len(parsed_events)}")
    return np.array(parsed_events)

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
        
        # Parse pilot study events to create class markers
        pilot_events = parse_pilot_events(events, task)
        print(f"Parsed {len(pilot_events)} class events")
        
        # Save parsed events
        parsed_events_filename = pilot_output_dir / f"events_{subject_id}_{task}_run_{run_id}_parsed.csv"
        np.savetxt(parsed_events_filename, pilot_events, delimiter=",", fmt="%s")
        print(f"Saved parsed events to: {parsed_events_filename}")
        
        # Apply preprocessing with parsed events
        print(f"Starting preprocessing for {task}...")
        try:
            # Create event_id dictionary for the parsed events
            event_id = {'select': 1, 'no_select': 2}  # Same mapping for both tasks
            
            # Note: preprocess_data function is hardcoded to use event_id=99, so we need to modify our events
            # Temporarily change event codes to 99 for preprocessing, then change back
            pilot_events_for_preprocessing = pilot_events.copy()
            pilot_events_for_preprocessing[:, 2] = 99  # Change all event codes to 99 for preprocess_data
            
            raw_eeg, epochs = preprocess_data(raw_eeg, pilot_events_for_preprocessing)
            
            # Now manually recreate epochs with our actual event codes and event_id
            epochs = mne.Epochs(raw_eeg, pilot_events, event_id=event_id, tmin=-0.8, tmax=0, 
                              baseline=None, preload=True)
            
            # Verify we have the expected number of epochs matching events
            print(f"Events: {len(pilot_events)}, Epochs: {len(epochs)}")
            if len(pilot_events) != len(epochs):
                print(f"WARNING: Mismatch between events ({len(pilot_events)}) and epochs ({len(epochs)})")
            print(f"Preprocessing completed. Created {len(epochs)} epochs")
            
            # Save preprocessed epochs
            epochs_filename = pilot_output_dir / f"{subject_id}_{task}_run_{run_id}_epochs.fif"
            epochs.save(epochs_filename, overwrite=True)
            print(f"Saved epochs to: {epochs_filename}")
            
            # Store for later processing
            all_epochs[task] = epochs
            all_events[task] = pilot_events
            
        except Exception as e:
            print(f"ERROR during preprocessing for {task}: {str(e)}")
            continue
            
    except Exception as e:
        print(f"ERROR loading {task}: {str(e)}")
        continue

# Process epochs into classes for each task separately
for task, epochs in all_epochs.items():
    print(f"\n{'='*40}")
    print(f"Processing epochs into classes for {task}")
    print(f"{'='*40}")
    
    # Create class selections based on event codes in epochs
    # Get events that were used to create these epochs
    epoch_events = epochs.events[:, 2]  # Extract event codes
    
    # Create class selections based on event codes
    select_indices = [i for i, code in enumerate(epoch_events) if code == 1]
    no_select_indices = [i for i, code in enumerate(epoch_events) if code == 2]
    
    class_selections = {
        'select': select_indices,
        'no_select': no_select_indices
    }
    
    print(f"Class 'select': {len(select_indices)} epochs")
    print(f"Class 'no_select': {len(no_select_indices)} epochs")
    
    # Use the split_epochs_into_classes function to properly split epochs
    class_epochs_dict, epoch_labels = split_epochs_into_classes(epochs, class_selections)
    
    # Print class distribution
    print_class_distribution(epoch_labels, class_selections)
    
    # Save class epochs using the proper function
    task_classes_dir = pilot_classes_dir / task
    task_classes_dir.mkdir(parents=True, exist_ok=True)
    
    save_class_epochs(class_epochs_dict, task_classes_dir, f"pilot_{subject_id}", session_id, task, run_id)
    
    print(f"Saved class epochs to: {task_classes_dir}")

# Create a combined epochs file for compatibility with training_data structure
if len(all_epochs) >= 2:
    print(f"\n{'='*40}")
    print("Creating combined training data structure")
    print(f"{'='*40}")
    
    # Create training_data directory structure similar to main pipeline
    training_data_dir = Path("pilot_study") / "training_data"
    training_data_dir.mkdir(parents=True, exist_ok=True)
    
    # For each task, save in training_data format
    for task, epochs in all_epochs.items():
        task_name = "inner" if "inner" in task else "performed"
        
        # Get class epochs
        epoch_events = epochs.events[:, 2]
        select_epochs = epochs[epoch_events == 1]
        no_select_epochs = epochs[epoch_events == 2]
        
        # Save select vs no_select data
        condition_dir = training_data_dir / f"{task_name}_vs_no_select"
        condition_dir.mkdir(parents=True, exist_ok=True)
        
        # Simple train/test split (80/20)
        select_data = select_epochs.get_data()
        no_select_data = no_select_epochs.get_data()
        
        select_n_train = int(0.8 * len(select_data))
        no_select_n_train = int(0.8 * len(no_select_data))
        
        # Save training data
        np.save(condition_dir / f"pilot-{task_name}-train.npy", select_data[:select_n_train])
        np.save(condition_dir / f"pilot-no_select-train.npy", no_select_data[:no_select_n_train])
        
        # Save test data  
        np.save(condition_dir / f"pilot-{task_name}-test.npy", select_data[select_n_train:])
        np.save(condition_dir / f"pilot-no_select-test.npy", no_select_data[no_select_n_train:])
        
        print(f"Saved {task_name} vs no_select training data to: {condition_dir}")
        print(f"  - {task_name} train: {select_data[:select_n_train].shape}")
        print(f"  - {task_name} test: {select_data[select_n_train:].shape}")
        print(f"  - no_select train: {no_select_data[:no_select_n_train].shape}")
        print(f"  - no_select test: {no_select_data[no_select_n_train:].shape}")

print(f"\n{'='*60}")
print("Pilot Study Processing Complete!")
print(f"{'='*60}")
print(f"Output directory: {pilot_output_dir}")
print(f"Events saved: Check CSV files for event codes and timestamps")
print(f"Preprocessed epochs: Check .fif files")
print(f"Class data: Check classes/ folder for split epochs (.npy files)")