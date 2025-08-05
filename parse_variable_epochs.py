import numpy as np
import mne
from pathlib import Path
from scipy.linalg import fractional_matrix_power
from scipy.spatial.distance import cdist

# Import existing modules
from load_data import read_streams, create_raw_eeg, create_events
from preprocessing import ica_removal

# Standard 10-20 electrode positions (approximate coordinates)
CHANNEL_POSITIONS = {
    'Fp1': (-0.3, 0.9), 'Fpz': (0.0, 0.9), 'Fp2': (0.3, 0.9),
    'F7': (-0.7, 0.6), 'F3': (-0.4, 0.6), 'Fz': (0.0, 0.6), 'F4': (0.4, 0.6), 'F8': (0.7, 0.6),
    'FC5': (-0.5, 0.4), 'FC1': (-0.2, 0.4), 'FCz': (0.0, 0.4), 'FC2': (0.2, 0.4), 'FC6': (0.5, 0.4),
    'T7': (-0.8, 0.0), 'C3': (-0.4, 0.0), 'Cz': (0.0, 0.0), 'C4': (0.4, 0.0), 'T8': (0.8, 0.0),
    'CP5': (-0.5, -0.4), 'CP1': (-0.2, -0.4), 'CPz': (0.0, -0.4), 'CP2': (0.2, -0.4), 'CP6': (0.5, -0.4),
    'P7': (-0.7, -0.6), 'P3': (-0.4, -0.6), 'Pz': (0.0, -0.6), 'P4': (0.4, -0.6), 'P8': (0.7, -0.6),
    'PO7': (-0.5, -0.8), 'PO3': (-0.2, -0.8), 'POz': (0.0, -0.8), 'PO4': (0.2, -0.8), 'PO8': (0.5, -0.8),
    'O1': (-0.3, -0.9), 'Oz': (0.0, -0.9), 'O2': (0.3, -0.9),
    'AF7': (-0.5, 0.8), 'AF3': (-0.2, 0.8), 'AF4': (0.2, 0.8), 'AF8': (0.5, 0.8),
    'FT7': (-0.7, 0.3), 'FT8': (0.7, 0.3), 'FT10': (0.8, 0.3),
    'TP7': (-0.7, -0.3), 'TP8': (0.7, -0.3), 'TP9': (-0.8, -0.3), 'TP10': (0.8, -0.3),
    'F1': (-0.2, 0.6), 'F2': (0.2, 0.6), 'F5': (-0.6, 0.6), 'F6': (0.6, 0.6),
    'C1': (-0.2, 0.0), 'C2': (0.2, 0.0), 'C5': (-0.6, 0.0), 'C6': (0.6, 0.0),
    'P1': (-0.2, -0.6), 'P2': (0.2, -0.6), 'P5': (-0.6, -0.6), 'P6': (0.6, -0.6),
    'MGFP': (0.0, 0.0)  # Reference channel
}

# Our channel names (63 channels)
OUR_CHANNELS = [
    "O1", "Oz", "O2", "PO7", "PO3", "POz", "PO4", "PO8",
    "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
    "TP9", "TP7", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
    "TP8", "TP10", "T7", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "T8", "FT7", "FC5", "FC3", "FC1", "FC2", "FC4", "FC6",
    "FT8", "FT10", "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8",
    "AF7", "AF3", "AF4", "AF8", "Fp1", "Fpz", "Fp2", "MGFP"
]

# Standard 45 channels used by MIRepNet (common motor imagery setup)
MIREPNET_CHANNELS = [
    'Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'FC5', 'FC1', 'FC2', 'FC6',
    'T7', 'C3', 'Cz', 'C4', 'T8', 'CP5', 'CP1', 'CP2', 'CP6',
    'P7', 'P3', 'Pz', 'P4', 'P8', 'PO7', 'PO3', 'POz', 'PO4', 'PO8',
    'O1', 'Oz', 'O2', 'AF7', 'AF3', 'AF4', 'AF8', 'F1', 'F2', 'F5', 'F6',
    'FT7', 'FT8', 'C1', 'C2'
]

def load_and_preprocess_eeg(subject_id, session_id="S001", task="inner", run_id="001"):
    """Load raw EEG data and perform basic preprocessing (filter + ICA)"""
    print(f"Loading EEG data for {subject_id}...")
    
    # Load streams
    eeg_stream, event_stream, eye_stream = read_streams(subject_id, session_id, task, run_id)
    
    # Create raw EEG object
    raw_eeg = create_raw_eeg(eeg_stream)
    
    # Create events
    events = create_events(eeg_stream, event_stream)
    
    print("Applying filters...")
    # Apply filters (EXACT same as in mine.py preprocessing)
    raw_eeg.filter(l_freq=0.5, h_freq=100, n_jobs=8)
    raw_eeg.notch_filter(freqs=[50], n_jobs=8)  # power line noise
    
    print("Applying ICA...")
    # Apply ICA with subject-specific caching
    raw_eeg = ica_removal(raw_eeg, subject_id=subject_id)
    
    return raw_eeg, events

def extract_training_style_epochs(raw_eeg, events):
    """Extract 3-second epochs exactly as in training: 3 seconds before each event 99"""
    print("Extracting 3s epochs before event 99 markers (matching training)...")
    
    # Filter to only event 99 (end events) - exactly like training
    end_events = events[events[:, 2] == 99]
    print(f"Found {len(end_events)} end events (99)")
    
    # Extract 3-second epochs ending at each event 99
    epochs_data = []
    epochs_info = []
    
    sfreq = raw_eeg.info['sfreq']
    raw_data = raw_eeg.get_data()
    
    # Calculate samples for 3-second window (match training exactly)
    epoch_samples = int(3 * sfreq) + 1  # 3001 samples to match mine.py (tmin=-3, tmax=0)
    
    for i, event in enumerate(end_events):
        end_sample = event[0]
        start_sample = end_sample - epoch_samples
        
        # Make sure we don't go below 0
        if start_sample >= 0:
            # Extract 3 seconds of data ending at event 99
            epoch_data = raw_data[:, start_sample:end_sample]
            
            epochs_data.append(epoch_data)
            epochs_info.append({
                'start_sample': start_sample,
                'end_sample': end_sample,
                'duration_samples': epoch_samples,
                'duration_seconds': 3.0,
                'event_time': end_sample / sfreq
            })
            
            print(f"Epoch {i+1}: 3.0s ending at event 99 (t={end_sample/sfreq:.2f}s)")
        else:
            print(f"Skipping epoch {i+1}: would start before recording begins")
    
    print(f"Extracted {len(epochs_data)} 3-second epochs (training-style)")
    return epochs_data, epochs_info

def chunk_epoch_to_3s(epoch_data, sfreq=1000, chunk_duration=3, overlap=0):
    """Split a variable-length epoch into 3-second chunks working backwards from the end"""
    n_channels, n_times = epoch_data.shape
    chunk_size = int(sfreq * chunk_duration)
    step_size = int(chunk_size * (1 - overlap))
    
    chunks = []
    chunk_times = []
    
    # Work backwards from the end
    for end in range(n_times, chunk_size - 1, -step_size):
        start = end - chunk_size
        if start >= 0:  # Make sure we don't go below 0
            chunk = epoch_data[:, start:end]
            chunks.append(chunk)
            chunk_times.append((start / sfreq, end / sfreq))  # Convert to seconds
    
    # Reverse the lists to maintain chronological order for output
    chunks.reverse()
    chunk_times.reverse()
    
    return np.array(chunks), chunk_times

def pad_missing_channels(x, target_channels, actual_channels):
    """Pad missing channels using spatial interpolation"""
    B, C, T = x.shape
    num_target = len(target_channels)
    
    # Get positions for existing channels
    existing_pos = np.array([CHANNEL_POSITIONS.get(ch, (0, 0)) for ch in actual_channels])
    target_pos = np.array([CHANNEL_POSITIONS.get(ch, (0, 0)) for ch in target_channels])
    
    # Create interpolation weight matrix
    W = np.zeros((num_target, C))
    for i, (target_ch, pos) in enumerate(zip(target_channels, target_pos)):
        if target_ch in actual_channels:
            src_idx = actual_channels.index(target_ch)
            W[i, src_idx] = 1.0
        else:
            # Spatial interpolation based on distances
            dist = cdist([pos], existing_pos)[0]
            weights = 1 / (dist + 1e-6)
            weights /= weights.sum()
            W[i] = weights
    
    # Apply interpolation
    padded = np.zeros((B, num_target, T))
    for b in range(B):
        padded[b] = W @ x[b]
    
    return padded

def euclidean_alignment(x):
    """Apply Euclidean Alignment preprocessing"""
    cov = np.zeros((x.shape[0], x.shape[1], x.shape[1]))
    for i in range(x.shape[0]):
        cov[i] = np.cov(x[i])
    
    refEA = np.mean(cov, 0)
    sqrtRefEA = fractional_matrix_power(refEA, -0.5)
    
    XEA = np.zeros(x.shape)
    for i in range(x.shape[0]):
        XEA[i] = np.dot(sqrtRefEA, x[i])
    
    return XEA

def save_raw_chunks(chunks_raw, chunk_times, epochs_info, subject_id, output_dir="mirepnet_test_data"):
    """Save raw 3s chunks to .npy files for MiRepNet inference (preprocessing will be done in inference)"""
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Save raw chunks (after filter + ICA only)
    chunks_file = output_path / f"{subject_id}_raw_chunks.npy"
    np.save(chunks_file, chunks_raw)
    
    # Save chunk timing information
    timing_info = {
        'chunk_times': chunk_times,
        'epochs_info': epochs_info,
        'n_chunks': len(chunks_raw),
        'chunk_duration': 3.0,
        'n_channels': chunks_raw.shape[1],
        'n_timepoints': chunks_raw.shape[2],
        'sfreq': 1000  # Use actual sampling rate from raw data
    }
    
    timing_file = output_path / f"{subject_id}_chunk_timing.npy"
    np.save(timing_file, timing_info, allow_pickle=True)
    
    print(f"Saved {len(chunks_raw)} raw chunks to {chunks_file}")
    print(f"Saved timing info to {timing_file}")
    
    return chunks_file, timing_file

def process_subject_for_mirepnet(subject_id, session_id="S001", task="inner", run_id="001"):
    """Complete pipeline: load EEG, extract epochs, chunk to 3s (no MiRepNet preprocessing yet)"""
    
    print(f"Starting epoch parsing pipeline for subject {subject_id}")
    print("=" * 70)
    
    # Step 1: Load and preprocess EEG (filter + ICA only)
    raw_eeg, events = load_and_preprocess_eeg(subject_id, session_id, task, run_id)
    
    # Step 2: Extract variable-length epochs between events 98-99
    epochs_data, epochs_info = extract_variable_epochs(raw_eeg, events)
    
    if not epochs_data:
        print("No epochs found between events 98 and 99")
        return None, None
    
    # Step 3: Chunk all epochs into 3s segments (working backwards from end)
    print(f"\nChunking {len(epochs_data)} epochs into 3s segments (from end)...")
    
    all_chunks = []
    all_chunk_times = []
    chunk_to_epoch_mapping = []
    
    sfreq = raw_eeg.info['sfreq']
    
    for epoch_idx, (epoch_data, epoch_info) in enumerate(zip(epochs_data, epochs_info)):
        print(f"Processing epoch {epoch_idx+1}: {epoch_info['duration_seconds']:.2f}s")
        
        # Chunk this epoch (backwards from end)
        chunks, chunk_times = chunk_epoch_to_3s(epoch_data, sfreq, chunk_duration=3, overlap=0)
        
        if len(chunks) > 0:
            all_chunks.extend(chunks)
            all_chunk_times.extend(chunk_times)
            
            # Track which epoch each chunk came from
            for chunk_idx in range(len(chunks)):
                chunk_to_epoch_mapping.append({
                    'epoch_idx': epoch_idx,
                    'chunk_idx_in_epoch': chunk_idx,
                    'global_chunk_idx': len(all_chunks) - len(chunks) + chunk_idx,
                    'epoch_info': epoch_info
                })
            
            print(f"  Generated {len(chunks)} chunks from this epoch")
    
    if not all_chunks:
        print("No 3s chunks could be generated from any epoch")
        return None, None
    
    # Convert to numpy array
    all_chunks = np.array(all_chunks)
    print(f"\nTotal chunks generated: {len(all_chunks)}")
    print(f"Chunks shape: {all_chunks.shape}")
    
    # Step 4: Save raw chunks (preprocessing will be done in inference file)
    chunks_file, timing_file = save_raw_chunks(
        all_chunks, all_chunk_times, chunk_to_epoch_mapping, subject_id
    )
    
    print(f"\n{'='*70}")
    print("EPOCH PARSING COMPLETE")
    print(f"{'='*70}")
    print(f"Saved {len(all_chunks)} raw chunks from {len(epochs_data)} epochs")
    print(f"Data saved for MiRepNet inference:")
    print(f"  - Raw chunks: {chunks_file}")
    print(f"  - Timing: {timing_file}")
    print("Note: MiRepNet preprocessing will be done in inference script")
    
    return chunks_file, timing_file

# Example usage
if __name__ == "__main__":
    # Process a subject for MiRepNet inference
    subject_id = "P006"  # Change this to the desired subject
    
    # Run the preprocessing pipeline
    chunks_file, timing_file = process_subject_for_mirepnet(
        subject_id=subject_id,
        session_id="S001",
        task="inner",
        run_id="001"
    )
    
    if chunks_file:
        print(f"\nEpoch parsing completed successfully for {subject_id}")
        print(f"Ready for MiRepNet inference!")
    else:
        print(f"Epoch parsing failed for {subject_id}")