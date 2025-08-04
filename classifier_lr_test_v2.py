import numpy as np
import pickle
import mne
from pathlib import Path
from scipy import signal
from scipy.stats import skew, kurtosis
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.metrics import classification_report, accuracy_score

# Import existing modules
from load_data import read_streams, create_raw_eeg, create_events
from preprocessing import ica_removal

# Configuration
CHANNEL_NAMES = [
    "O1", "Oz", "O2", "PO7", "PO3", "POz", "PO4", "PO8",
    "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
    "TP9", "TP7", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
    "TP8", "TP10", "T7", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "T8", "FT7", "FC5", "FC3", "FC1", "FC2", "FC4", "FC6",
    "FT8", "FT10", "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8",
    "AF7", "AF3", "AF4", "AF8", "Fp1", "Fpz", "Fp2", "MGFP"
]

FREQUENCY_BANDS = {
    'delta': (0.5, 4), 'theta': (4, 8), 'alpha': (8, 13),
    'beta': (13, 30), 'gamma': (30, 50), 'high_gamma': (50, 100)
}

def load_and_preprocess_eeg(subject_id, session_id="001", task="inner", run_id="001"):
    """Load raw EEG data and perform basic preprocessing (filter + ICA)"""
    print(f"Loading EEG data for {subject_id}...")
    
    # Load streams
    eeg_stream, event_stream, eye_stream = read_streams(subject_id, session_id, task, run_id)
    
    # Create raw EEG object
    raw_eeg = create_raw_eeg(eeg_stream)
    
    # Create events
    events = create_events(eeg_stream, event_stream)
    
    print("Applying filters...")
    # Apply filters
    raw_eeg.filter(l_freq=0.5, h_freq=100, n_jobs=8)
    raw_eeg.notch_filter(freqs=[50], n_jobs=8)  # power line noise
    
    print("Applying ICA...")
    # Apply ICA with subject-specific caching
    raw_eeg = ica_removal(raw_eeg, subject_id=subject_id)
    
    return raw_eeg, events

def extract_variable_epochs(raw_eeg, events):
    """Extract variable-length epochs between event 98 (start) and event 99 (end)"""
    print("Extracting variable-length epochs between events 98 and 99...")
    
    # Find start (98) and end (99) events
    start_events = events[events[:, 2] == 98]
    end_events = events[events[:, 2] == 99]
    
    print(f"Found {len(start_events)} start events and {len(end_events)} end events")
    
    # Extract epochs between start and end events
    epochs_data = []
    epochs_info = []
    
    sfreq = raw_eeg.info['sfreq']
    raw_data = raw_eeg.get_data()
    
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
    
    print(f"Extracted {len(epochs_data)} variable-length epochs")
    return epochs_data, epochs_info

def save_epochs_to_npy(epochs_data, epochs_info, subject_id, output_dir="test_data_epochs"):
    """Save variable-length epochs to .npy files using object arrays"""
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Convert list to object array to handle variable lengths
    epochs_array = np.empty(len(epochs_data), dtype=object)
    for i, epoch in enumerate(epochs_data):
        epochs_array[i] = epoch
    
    # Save epochs data as object array
    epochs_file = output_path / f"{subject_id}_variable_epochs.npy"
    np.save(epochs_file, epochs_array, allow_pickle=True)
    
    # Save epoch information
    info_file = output_path / f"{subject_id}_epoch_info.npy"
    np.save(info_file, epochs_info, allow_pickle=True)
    
    print(f"Saved {len(epochs_data)} epochs to {epochs_file}")
    print(f"Saved epoch info to {info_file}")
    
    return epochs_file, info_file

def load_epochs_from_npy(subject_id, input_dir="test_data_epochs"):
    """Load variable-length epochs from .npy files"""
    input_path = Path(input_dir)
    
    epochs_file = input_path / f"{subject_id}_variable_epochs.npy"
    info_file = input_path / f"{subject_id}_epoch_info.npy"
    
    if not epochs_file.exists() or not info_file.exists():
        print(f"Epoch files not found for {subject_id} in {input_dir}")
        return None, None
    
    # Load epochs data (object array)
    epochs_array = np.load(epochs_file, allow_pickle=True)
    epochs_data = [epochs_array[i] for i in range(len(epochs_array))]
    
    # Load epoch information
    epochs_info = np.load(info_file, allow_pickle=True).tolist()
    
    print(f"Loaded {len(epochs_data)} epochs from {epochs_file}")
    return epochs_data, epochs_info

def chunk_epoch_to_4s(epoch_data, sfreq=1000, chunk_duration=4, overlap=0):
    """Split a variable-length epoch into 1-second chunks with optional overlap"""
    n_channels, n_times = epoch_data.shape
    chunk_size = int(sfreq * chunk_duration)
    step_size = int(chunk_size * (1 - overlap))
    
    chunks = []
    chunk_times = []
    
    for start in range(0, n_times - chunk_size + 1, step_size):
        end = start + chunk_size
        chunk = epoch_data[:, start:end]
        chunks.append(chunk)
        chunk_times.append((start / sfreq, end / sfreq))  # Convert to seconds
    
    return np.array(chunks), chunk_times

def extract_features_single_chunk(chunk_data, sfreq=1000):
    """Extract features from a single 4-second chunk (similar to classifier_lr_test.py)"""
    n_channels, n_times = chunk_data.shape
    features = []
    
    for ch in range(n_channels):
        ch_data = chunk_data[ch]
        
        # Statistical features
        features.extend([
            np.mean(ch_data), np.std(ch_data), np.var(ch_data),
            skew(ch_data), kurtosis(ch_data), np.sqrt(np.mean(ch_data**2)),
            np.max(ch_data) - np.min(ch_data)
        ])
        
        # PSD features
        freqs, psd = signal.welch(ch_data, fs=sfreq, nperseg=min(256, len(ch_data)//4))
        freq_mask = (freqs >= 0.5) & (freqs <= 50)
        freqs, psd = freqs[freq_mask], psd[freq_mask]
        
        total_power = np.trapz(psd, freqs)
        psd_norm = psd / (np.sum(psd) + 1e-12)
        spectral_entropy = -np.sum(psd_norm * np.log2(psd_norm + 1e-12))
        
        features.extend([
            np.mean(psd), np.std(psd), np.max(psd),
            freqs[np.argmax(psd)], total_power, spectral_entropy
        ])
        
        # Band power features
        band_powers = {}
        for band_name, (low, high) in FREQUENCY_BANDS.items():
            band_mask = (freqs >= low) & (freqs <= high)
            band_power = np.trapz(psd[band_mask], freqs[band_mask])
            band_powers[band_name] = band_power
            features.append(band_power)  # Absolute power
        
        # Relative band powers
        for band_power in band_powers.values():
            features.append(band_power / (total_power + 1e-12))
        
        # Band ratios
        features.extend([
            band_powers['theta'] / (band_powers['alpha'] + 1e-12),
            band_powers['beta'] / (band_powers['alpha'] + 1e-12),
            band_powers['gamma'] / (band_powers['beta'] + 1e-12)
        ])
        
        # Hjorth parameters
        diff1 = np.diff(ch_data)
        diff2 = np.diff(diff1)
        activity = np.var(ch_data)
        mobility = np.std(diff1) / (np.std(ch_data) + 1e-12)
        complexity = (np.std(diff2) / (np.std(diff1) + 1e-12)) / (mobility + 1e-12)
        features.extend([activity, mobility, complexity])
        
        # AR coefficients
        try:
            autocorr = np.correlate(ch_data - np.mean(ch_data), ch_data - np.mean(ch_data), mode='full')
            autocorr = autocorr[autocorr.size // 2:]
            autocorr = autocorr / (autocorr[0] + 1e-12)
            
            if len(autocorr) > 6:
                R_matrix = np.array([[autocorr[abs(i-j)] for j in range(6)] for i in range(6)])
                r = autocorr[1:7]
                ar_coeffs = np.linalg.solve(R_matrix + 1e-12 * np.eye(6), r)
                features.extend(ar_coeffs)
            else:
                features.extend([0.0] * 6)
        except:
            features.extend([0.0] * 6)
    
    features = np.array(features)
    # Clean features
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    
    return features

def normalize_chunk(chunk_data):
    """Normalize chunk data (channel-wise z-score)"""
    mean_val = np.mean(chunk_data, axis=1, keepdims=True)
    std_val = np.std(chunk_data, axis=1, keepdims=True)
    normalized = (chunk_data - mean_val) / (std_val + 1e-8)
    return np.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0)

def continuous_classify_epoch(epoch_data, epoch_info, model_path='models/eeg_classifier.pkl', 
                            sfreq=1000, chunk_duration=4, overlap=0):
    """Continuously classify an epoch by chunking it into 1s segments"""
    
    # Load the trained model
    print("Loading trained model...")
    try:
        with open(model_path, 'rb') as f:
            model_package = pickle.load(f)
        model = model_package['model']
        scaler = model_package['scaler']
        selector = model_package['selector']
    except FileNotFoundError:
        print(f"Model file not found: {model_path}")
        print("Please train a model first using one of the classifier_*.py scripts")
        return None, None, None
    
    print(f"Processing epoch: {epoch_info['duration_seconds']:.2f}s duration")
    
    # Chunk the epoch into 4s segments
    chunks, chunk_times = chunk_epoch_to_4s(epoch_data, sfreq, chunk_duration, overlap)
    n_chunks = len(chunks)
    
    if n_chunks == 0:
        print(f"Epoch too short for {chunk_duration}s chunks")
        return None, None, None
    
    print(f"Created {n_chunks} chunks of {chunk_duration}s each")
    
    # Extract features for each chunk
    print("Extracting features for each chunk...")
    chunk_features = []
    for i, chunk in enumerate(chunks):
        # Normalize chunk
        chunk_normalized = normalize_chunk(chunk)
        # Extract features
        features = extract_features_single_chunk(chunk_normalized, sfreq)
        chunk_features.append(features)
    
    chunk_features = np.array(chunk_features)
    print(f"Feature matrix shape: {chunk_features.shape}")
    
    # Scale and select features
    chunk_features_scaled = scaler.transform(chunk_features)
    chunk_features_selected = selector.transform(chunk_features_scaled)
    
    # Classify each chunk
    print("Classifying chunks...")
    predictions = model.predict(chunk_features_selected)
    probabilities = model.predict_proba(chunk_features_selected)
    
    # Display results
    print("\nContinuous Classification Results:")
    print("=" * 60)
    print("Chunk |   Time (s)    | Prediction | Rest Prob | Inner Prob")
    print("-" * 60)
    
    for i in range(n_chunks):
        pred_label = "Inner" if predictions[i] == 1 else "Rest"
        rest_prob = probabilities[i, 0]
        inner_prob = probabilities[i, 1]
        start_time, end_time = chunk_times[i]
        indicator = " ***" if predictions[i] == 1 else ""
        print(f"{i:5d} | {start_time:6.1f}-{end_time:6.1f} | {pred_label:10s} | "
              f"{rest_prob:9.3f} | {inner_prob:10.3f}{indicator}")
    
    # Summary statistics
    n_inner = np.sum(predictions)
    n_rest = n_chunks - n_inner
    print("-" * 60)
    print(f"Summary: {n_rest} Rest, {n_inner} Inner")
    print(f"Percentage: {n_rest/n_chunks*100:.1f}% Rest, {n_inner/n_chunks*100:.1f}% Inner")
    
    return predictions, probabilities, chunk_times

def visualize_continuous_classification(predictions, probabilities, chunk_times, epoch_info):
    """Create visualization of continuous classification results"""
    
    n_chunks = len(predictions)
    if n_chunks == 0:
        return
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    
    # Time points for x-axis (center of each chunk)
    time_centers = [(start + end) / 2 for start, end in chunk_times]
    chunk_duration = chunk_times[0][1] - chunk_times[0][0]
    
    # Top plot: Binary predictions
    colors = ['blue' if p == 0 else 'red' for p in predictions]
    bars = ax1.bar(time_centers, predictions, width=chunk_duration*0.8, color=colors, 
                   alpha=0.7, edgecolor='black')
    ax1.set_ylabel('Prediction')
    ax1.set_ylim(-0.1, 1.1)
    ax1.set_yticks([0, 1])
    ax1.set_yticklabels(['Rest', 'Inner'])
    ax1.set_title(f'Continuous Classification - Epoch Duration: {epoch_info["duration_seconds"]:.1f}s')
    ax1.grid(True, alpha=0.3)
    
    # Bottom plot: Probabilities
    ax2.plot(time_centers, probabilities[:, 0], 'b-o', label='Rest Probability', 
             linewidth=2, markersize=6)
    ax2.plot(time_centers, probabilities[:, 1], 'r-o', label='Inner Probability', 
             linewidth=2, markersize=6)
    ax2.axhline(y=0.5, color='k', linestyle='--', alpha=0.5)
    ax2.set_xlabel('Time (seconds)')
    ax2.set_ylabel('Probability')
    ax2.set_ylim(0, 1)
    ax2.set_xlim(0, epoch_info['duration_seconds'])
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_title('Classification Probabilities')
    
    plt.tight_layout()
    
    # Save plot
    plot_filename = f'continuous_classification_epoch_{epoch_info["duration_seconds"]:.1f}s.png'
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    print(f"Visualization saved as: {plot_filename}")
    # plt.show()

def process_subject_complete_pipeline(subject_id, session_id="001", task="inner", run_id="001"):
    """Complete pipeline: load EEG, extract variable epochs, chunk and classify"""
    
    print(f"Starting complete pipeline for subject {subject_id}")
    print("=" * 70)
    
    # Step 1: Load and preprocess EEG
    raw_eeg, events = load_and_preprocess_eeg(subject_id, session_id, task, run_id)
    
    # Step 2: Extract variable-length epochs between events 98-99
    epochs_data, epochs_info = extract_variable_epochs(raw_eeg, events)
    
    if not epochs_data:
        print("No epochs found between events 98 and 99")
        return
    
    # Step 3: Save epochs to test_data_epochs
    epochs_file, info_file = save_epochs_to_npy(epochs_data, epochs_info, subject_id)
    
    # Step 4: Process each epoch with continuous classification
    sfreq = raw_eeg.info['sfreq']
    
    all_results = []
    for i, (epoch_data, epoch_info) in enumerate(zip(epochs_data, epochs_info)):
        print(f"\n{'='*70}")
        print(f"PROCESSING EPOCH {i+1}/{len(epochs_data)}")
        print(f"{'='*70}")
        
        # Continuous classification
        predictions, probabilities, chunk_times = continuous_classify_epoch(
            epoch_data, epoch_info, sfreq=sfreq
        )
        
        if predictions is not None:
            # Store results
            result = {
                'epoch_idx': i,
                'epoch_info': epoch_info,
                'predictions': predictions,
                'probabilities': probabilities,
                'chunk_times': chunk_times
            }
            all_results.append(result)
            
            # Create visualization for this epoch
            visualize_continuous_classification(predictions, probabilities, chunk_times, epoch_info)
    
    # Summary across all epochs
    if all_results:
        print(f"\n{'='*70}")
        print("OVERALL SUMMARY")
        print(f"{'='*70}")
        
        total_chunks = sum(len(r['predictions']) for r in all_results)
        total_inner = sum(np.sum(r['predictions']) for r in all_results)
        
        print(f"Total epochs processed: {len(all_results)}")
        print(f"Total chunks analyzed: {total_chunks}")
        print(f"Overall Inner classification: {total_inner}/{total_chunks} ({total_inner/total_chunks*100:.1f}%)")
        
        # Additional statistics: Analyze last epochs pattern
        num_last_epochs_inner = 2  # Assume last 2 epochs are always "inner"
        false_positives_count = 0  # Count of rest chunks classified as inner
        
        print(f"\n{'='*70}")
        print("ADDITIONAL STATISTICS")
        print(f"{'='*70}")
        
        # Analyze each epoch to understand the pattern
        print(f"Assuming last {num_last_epochs_inner} epochs are 'inner' trials:")
        
        for r in all_results:
            epoch_idx = r['epoch_idx']
            predictions = r['predictions']
            n_epochs = len(all_results)
            
            # Determine if this epoch should be "rest" or "inner"
            # Assume: first (n_epochs - num_last_epochs_inner) epochs are "rest"
            # and last num_last_epochs_inner epochs are "inner"
            is_inner_epoch = epoch_idx >= (n_epochs - num_last_epochs_inner)
            
            if not is_inner_epoch:  # This should be a "rest" epoch
                # Count how many chunks were classified as "inner" (false positives)
                false_positives_in_epoch = np.sum(predictions)
                false_positives_count += false_positives_in_epoch
                
                if false_positives_in_epoch > 0:
                    print(f"  Epoch {epoch_idx + 1} (should be REST): {false_positives_in_epoch} chunks classified as INNER (false positives)")
        
        # Calculate total rest chunks that should exist
        num_rest_epochs = len(all_results) - num_last_epochs_inner
        total_rest_chunks = sum(len(r['predictions']) for i, r in enumerate(all_results) 
                               if i < num_rest_epochs)
        
        # Per-epoch summary
        print("\nPer-epoch summary:")
        print("Epoch | Duration (s) | Chunks | Inner | Inner % | Expected")
        print("-" * 65)
        for r in all_results:
            n_chunks = len(r['predictions'])
            n_inner = np.sum(r['predictions'])
            duration = r['epoch_info']['duration_seconds']
            inner_pct = n_inner / n_chunks * 100 if n_chunks > 0 else 0
            epoch_idx = r['epoch_idx']
            expected = "INNER" if epoch_idx >= (len(all_results) - num_last_epochs_inner) else "REST"
            print(f"{r['epoch_idx']+1:5d} | {duration:11.1f} | {n_chunks:6d} | "
                  f"{n_inner:5d} | {inner_pct:7.1f} | {expected:8s}")
        
        print(f"\n{'='*70}")
        print("FINAL STATISTICS")
        print(f"{'='*70}")
        print(f"Number of last epochs assumed to be 'inner': {num_last_epochs_inner}")
        print(f"Total epochs: {len(all_results)}")
        print(f"Expected 'rest' epochs: {len(all_results) - num_last_epochs_inner}")
        print(f"Expected 'inner' epochs: {num_last_epochs_inner}")
        print(f"Total chunks in 'rest' epochs: {total_rest_chunks}")
        print(f"False positives (rest classified as inner): {false_positives_count}")
        if total_rest_chunks > 0:
            print(f"False positive rate: {false_positives_count}/{total_rest_chunks} ({false_positives_count/total_rest_chunks*100:.2f}%)")
        else:
            print("False positive rate: N/A (no rest chunks)")
    
    return all_results

# Example usage and main execution
if __name__ == "__main__":
    # Process a complete subject through the pipeline
    subject_id = "P006"  # Change this to the desired subject
    
    # Run the complete pipeline
    results = process_subject_complete_pipeline(
        subject_id=subject_id,
        session_id="S001",
        task="inner",
        run_id="001"
    )
    
    if results:
        print(f"\nPipeline completed successfully for {subject_id}")
        print(f"Results saved in test_data_epochs/ directory")
    else:
        print(f"Pipeline failed for {subject_id}")