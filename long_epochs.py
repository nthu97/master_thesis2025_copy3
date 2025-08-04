import numpy as np
import mne
from pathlib import Path
from load_data import read_streams, create_raw_eeg, create_events
from preprocessing import ica_removal

def get_variable_length_events(events_array):
    """
    Extract start-stop pairs for epochs using event codes 98 (start) and 99 (stop).
    
    Args:
        events_array (numpy.ndarray): Events array with columns [timestamp, 0, event_code]
        
    Returns:
        numpy.ndarray: Epoch events with format [start_sample, 0, 999], where 999 marks custom epoch
    """
    starts = events_array[events_array[:, 2] == 98]
    stops = events_array[events_array[:, 2] == 99]

    if len(starts) != len(stops):
        raise ValueError("Number of start (98) and stop (99) events must be equal")
    
    epoch_events = []
    for start, stop in zip(starts, stops):
        if stop[0] <= start[0]:
            continue  # Ignore invalid cases
        duration_samples = stop[0] - start[0]
        epoch_events.append([start[0], 0, 999])  # Custom event ID 999 for MNE
    
    print(f"Created {len(epoch_events)} variable-length epochs from event 98 to 99")
    return np.array(epoch_events, dtype=int)

def preprocess_and_save_variable_epochs_numpy(raw_eeg, events_array, save_path, subject_id=None):
    """
    Preprocess EEG data and save variable-length epochs from event 98 to 99 as numpy arrays.
    
    Args:
        raw_eeg (mne.io.Raw): Raw EEG data
        events_array (numpy.ndarray): Events array (should contain event 98 and 99)
        save_path (str or Path): Path to save the .npy file
        subject_id (str, optional): Subject identifier for ICA caching
        
    Returns:
        numpy.ndarray: Epoch data array with shape (n_epochs, n_channels, n_times)
    """
    print("Starting preprocessing for variable-length epochs...")
    
    # Basic preprocessing - filters + ICA
    print("Applying filters...")
    raw_eeg.filter(l_freq=1, h_freq=30, n_jobs=8)
    raw_eeg.notch_filter(freqs=[50], n_jobs=8)
    
    print("Applying ICA...")
    raw_eeg = ica_removal(raw_eeg, subject_id=subject_id)
    
    # Create events for variable-length epochs
    epoch_events = get_variable_length_events(events_array)
    
    if len(epoch_events) == 0:
        raise ValueError("No valid event 98–99 pairs found for epoching")
    
    # Define fixed event_id for labeling
    event_id = {"custom_epoch": 999}
    
    # Create epochs using event start points and extract correct durations manually
    epochs = mne.Epochs(
        raw_eeg,
        epoch_events,
        event_id=event_id,
        tmin=0.0,
        tmax=None,  # Will truncate manually
        baseline=None,
        preload=True,
        reject=None,
        verbose=True
    )
    
    # Truncate each epoch to its correct duration
    start_stops = [
        (start[0], stop[0]) for start, stop in zip(
            events_array[events_array[:, 2] == 98],
            events_array[events_array[:, 2] == 99]
        ) if stop[0] > start[0]
    ]
    
    truncated_data = []
    sfreq = raw_eeg.info['sfreq']
    for i, (start_sample, stop_sample) in enumerate(start_stops):
        duration_samples = stop_sample - start_sample
        truncated_data.append(epochs.get_data()[i, :, :duration_samples])
    
    # Pad to the maximum length if needed
    max_len = max(epoch.shape[1] for epoch in truncated_data)
    padded_epochs = np.zeros((len(truncated_data), raw_eeg.info['nchan'], max_len), dtype=np.float32)
    for i, epoch in enumerate(truncated_data):
        padded_epochs[i, :, :epoch.shape[1]] = epoch
    
    print(f"Created {len(padded_epochs)} padded epochs with max length: {max_len} samples")
    
    # Save to .npy file
    np.save(save_path, padded_epochs)
    print(f"Saved variable-length epochs to {save_path}")
    print(f"Epoch data shape: {padded_epochs.shape}")
    print(f"Memory usage: {padded_epochs.nbytes / (1024**2):.2f} MB")
    
    return padded_epochs

def process_subject_save_numpy(subject_id, session_id="S001", task_id="inner", 
                              run_id="001", redo_preprocessing=True):
    """
    Complete processing pipeline: preprocess EEG and save variable-length epochs.
    
    Args:
        subject_id (str): Subject identifier
        session_id (str): Session identifier  
        task_id (str): Task identifier
        run_id (str): Run identifier
        redo_preprocessing (bool): Whether to redo preprocessing
        
    Returns:
        numpy.ndarray: Epoch data array
    """
    print(f"Processing {subject_id} for variable-length epochs from event 98 to 99...")
    
    # Define save path
    save_dir = Path("numpy_epochs")
    save_dir.mkdir(exist_ok=True)
    
    numpy_path = save_dir / f"{subject_id}_{session_id}_{task_id}_{run_id}_variable_epochs.npy"
    
    if redo_preprocessing or not numpy_path.exists():
        print("Loading and preprocessing raw data...")
        
        # Load raw data
        eeg_stream, event_stream, eye_stream = read_streams(subject_id, session_id, task_id, run_id)
        raw_eeg = create_raw_eeg(eeg_stream)
        events = create_events(eeg_stream, event_stream)
        
        # Preprocess and save variable-length epochs as numpy
        epoch_data = preprocess_and_save_variable_epochs_numpy(
            raw_eeg, events, numpy_path, subject_id=subject_id
        )
        
    else:
        print(f"Loading existing numpy data from {numpy_path}")
        epoch_data = np.load(numpy_path)
        print(f"Loaded epoch data shape: {epoch_data.shape}")
    
    return epoch_data

def load_epoch_data(subject_id, session_id="S001", task_id="inner", run_id="001"):
    """
    Load previously saved variable-length epoch data for a subject.
    
    Args:
        subject_id (str): Subject identifier
        session_id (str): Session identifier
        task_id (str): Task identifier  
        run_id (str): Run identifier
        
    Returns:
        numpy.ndarray: Loaded epoch data array
    """
    save_dir = Path("numpy_epochs")
    numpy_path = save_dir / f"{subject_id}_{session_id}_{task_id}_{run_id}_variable_epochs.npy"
    
    if not numpy_path.exists():
        raise FileNotFoundError(f"No saved data found at {numpy_path}")
    
    epoch_data = np.load(numpy_path)
    print(f"Loaded {subject_id} epoch data: {epoch_data.shape}")
    return epoch_data

def batch_process_subjects(subjects, redo_preprocessing=True):
    """
    Process multiple subjects and save their variable-length epoch data.
    
    Args:
        subjects (list): List of subject IDs
        redo_preprocessing (bool): Whether to redo preprocessing
        
    Returns:
        dict: Dictionary with subject IDs as keys and epoch data as values
    """
    all_subject_data = {}
    
    for subject_id in subjects:
        print(f"\n{'='*50}")
        print(f"Processing subject: {subject_id}")
        print(f"{'='*50}")
        
        try:
            epoch_data = process_subject_save_numpy(
                subject_id=subject_id,
                redo_preprocessing=redo_preprocessing
            )
            all_subject_data[subject_id] = epoch_data
            print(f"✓ Successfully processed {subject_id}")
            
        except Exception as e:
            print(f"✗ Error processing {subject_id}: {str(e)}")
            all_subject_data[subject_id] = None
    
    return all_subject_data

# Example usage
if __name__ == "__main__":
    # Process a single subject
    subject_id = "P006"
    epoch_data = process_subject_save_numpy(
        subject_id=subject_id,
        redo_preprocessing=True
    )
    
    print(f"\nEpoch data shape: {epoch_data.shape}")
    print("Data saved as .npy file and ready for analysis!")
    
    # Or process multiple subjects
    subjects = ["P007", "P006", "P005"]
    all_data = batch_process_subjects(subjects)
    
    # Load data later
    loaded_data = load_epoch_data("P006")
