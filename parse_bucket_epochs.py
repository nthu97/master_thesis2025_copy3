import numpy as np
import mne
from pathlib import Path

# Import existing modules
from load_data import read_streams, create_raw_eeg, create_events
from preprocessing import ica_removal

def add_bucket_events(events, sfreq=1000):
    """Add synthetic events for 3-second buckets working backwards from event 99"""
    
    print("Adding synthetic bucket events...")
    
    # Find events 98 (start) and 99 (end)
    start_events = events[events[:, 2] == 98]
    end_events = events[events[:, 2] == 99]
    
    print(f"Found {len(start_events)} start events (98) and {len(end_events)} end events (99)")
    
    new_events = []
    samples_per_bucket = int(3 * sfreq)  # 3000 samples for 3 seconds
    
    for i in range(min(len(start_events), len(end_events))):
        start_sample = start_events[i, 0]
        end_sample = end_events[i, 0]
        
        trial_duration_samples = end_sample - start_sample
        trial_duration_s = trial_duration_samples / sfreq
        
        print(f"\nTrial {i+1}: Duration = {trial_duration_s:.2f}s ({trial_duration_samples} samples)")
        
        # Work backwards from end event (99) to create buckets
        bucket_id = 1001
        current_end = end_sample
        
        while True:
            current_start = current_end - samples_per_bucket
            
            # Stop if we would go past the start event (98)
            if current_start <= start_sample:
                print(f"  Bucket {bucket_id}: Would overlap with start event (98) - stopping")
                break
            
            # Add this bucket event at the end of the bucket (like event 99)
            new_events.append([current_end, 0, bucket_id])
            
            time_from_end = (end_sample - current_end) / sfreq
            print(f"  Bucket {bucket_id}: t={time_from_end:.1f}s to {time_from_end+3:.1f}s before trial end")
            
            # Move to next bucket
            current_end = current_start
            bucket_id += 1
    
    if new_events:
        new_events_array = np.array(new_events)
        all_events = np.concatenate([events, new_events_array])
        all_events = all_events[np.argsort(all_events[:, 0])]  # Sort by time
        
        print(f"\nAdded {len(new_events)} bucket events")
        print(f"Bucket event codes: {sorted(set(new_events_array[:, 2]))}")
        
        return all_events
    else:
        print("No bucket events could be added")
        return events

def load_and_preprocess_with_buckets(subject_id, session_id="S001", task="inner", run_id="001"):
    """Load EEG data, add bucket events, and preprocess exactly like mine.py"""
    
    print(f"Loading and preprocessing EEG data for {subject_id} with bucket events...")
    print("=" * 70)
    
    # Step 1: Load streams
    eeg_stream, event_stream, eye_stream = read_streams(subject_id, session_id, task, run_id)
    raw_eeg = create_raw_eeg(eeg_stream)
    events = create_events(eeg_stream, event_stream)
    
    # Step 2: Add bucket events
    events_with_buckets = add_bucket_events(events, raw_eeg.info['sfreq'])
    
    # Step 3: Apply filters (exact same as mine.py)
    print("\nApplying filters...")
    raw_eeg.filter(l_freq=0.5, h_freq=100, n_jobs=8)
    raw_eeg.notch_filter(freqs=[50], n_jobs=8)
    
    # Step 4: Apply ICA
    print("Applying ICA...")
    raw_eeg = ica_removal(raw_eeg, subject_id=subject_id)
    
    return raw_eeg, events_with_buckets

def extract_bucket_epochs(raw_eeg, events_with_buckets):
    """Extract epochs for each bucket event using standard MNE (exact mine.py style)"""
    
    print("\nExtracting bucket epochs using standard MNE...")
    
    # Find all bucket events (1001, 1002, etc.)
    bucket_events = events_with_buckets[events_with_buckets[:, 2] >= 1001]
    unique_buckets = sorted(set(bucket_events[:, 2]))
    
    print(f"Found bucket events: {unique_buckets}")
    
    if len(bucket_events) == 0:
        print("No bucket events found!")
        return None, None
    
    # Create MNE epochs exactly like mine.py: tmin=-3, tmax=0 (3s before each bucket event)
    epochs = mne.Epochs(
        raw_eeg, 
        bucket_events,
        event_id={str(code): code for code in unique_buckets},
        tmin=-3.0,
        tmax=0.0,
        baseline=None,
        preload=True,
        reject=None  # No automatic rejection for now
    )
    
    print(f"Created epochs: {epochs}")
    print(f"Epoch shape: {epochs.get_data().shape}")
    
    return epochs, unique_buckets

def save_bucket_epochs(epochs, bucket_codes, subject_id, output_dir="bucket_epochs_data"):
    """Save bucket epochs and metadata for inference"""
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Save epoch data
    epoch_data = epochs.get_data()  # Shape: (n_epochs, n_channels, n_times)
    epochs_file = output_path / f"{subject_id}_bucket_epochs.npy"
    np.save(epochs_file, epoch_data)
    
    # Save epoch events (contains bucket codes)
    events_file = output_path / f"{subject_id}_bucket_events.npy"
    np.save(events_file, epochs.events)
    
    # Save metadata
    metadata = {
        'subject_id': subject_id,
        'bucket_codes': bucket_codes,
        'n_epochs': len(epoch_data),
        'n_channels': epoch_data.shape[1],
        'n_timepoints': epoch_data.shape[2],
        'sfreq': epochs.info['sfreq'],
        'tmin': epochs.tmin,
        'tmax': epochs.tmax,
        'channel_names': epochs.ch_names
    }
    
    metadata_file = output_path / f"{subject_id}_bucket_metadata.npy"
    np.save(metadata_file, metadata, allow_pickle=True)
    
    print(f"\nSaved bucket epochs data:")
    print(f"  Epochs: {epochs_file}")
    print(f"  Events: {events_file}")
    print(f"  Metadata: {metadata_file}")
    
    return epochs_file, events_file, metadata_file

def process_subject_bucket_epochs(subject_id, session_id="S001", task="inner", run_id="001"):
    """Complete pipeline: load EEG, add bucket events, extract epochs, save for inference"""
    
    print(f"Starting bucket epoch parsing pipeline for subject {subject_id}")
    print("=" * 70)
    
    # Step 1: Load and preprocess EEG with bucket events
    raw_eeg, events_with_buckets = load_and_preprocess_with_buckets(subject_id, session_id, task, run_id)
    
    # Step 2: Extract epochs for each bucket
    epochs, bucket_codes = extract_bucket_epochs(raw_eeg, events_with_buckets)
    
    if epochs is None:
        print("Failed to extract bucket epochs")
        return None, None, None
    
    # Step 3: Save epochs for inference
    epochs_file, events_file, metadata_file = save_bucket_epochs(epochs, bucket_codes, subject_id)
    
    print(f"\n{'='*70}")
    print("BUCKET EPOCH PARSING COMPLETE")
    print(f"{'='*70}")
    print(f"Subject: {subject_id}")
    print(f"Total bucket epochs: {len(epochs)}")
    print(f"Bucket codes: {bucket_codes}")
    print(f"Epoch shape: {epochs.get_data().shape}")
    print("Data saved for MiRepNet inference")
    
    return epochs_file, events_file, metadata_file

# Example usage
if __name__ == "__main__":
    # Process a subject for bucket-based MiRepNet inference
    subject_id = "P006"  # Change this to the desired subject
    
    print("Bucket Epoch Parsing Pipeline")
    print("=" * 50)
    print(f"Processing subject: {subject_id}")
    
    # Run the parsing pipeline
    epochs_file, events_file, metadata_file = process_subject_bucket_epochs(
        subject_id=subject_id,
        session_id="S001",
        task="inner", 
        run_id="001"
    )
    
    if epochs_file:
        print(f"\nBucket epoch parsing completed successfully for {subject_id}")
        print(f"Ready for MiRepNet inference!")
        print(f"Next step: Run bucket_inference.py")
    else:
        print(f"Bucket epoch parsing failed for {subject_id}")