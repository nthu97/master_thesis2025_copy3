import numpy as np
import pickle
from scipy import signal
from scipy.stats import skew, kurtosis
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

# Configuration matching the training script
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

def extract_features_single_epoch(epoch_data, sfreq=500):
    """Extract features from a single epoch (matches training features)"""
    n_channels, n_times = epoch_data.shape
    features = []
    
    for ch in range(n_channels):
        ch_data = epoch_data[ch]
        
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
    # Clean features - this is done in training too
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    
    return features

def normalize_epoch(epoch_data):
    """Normalize epoch data (channel-wise z-score)"""
    mean_val = np.mean(epoch_data, axis=1, keepdims=True)
    std_val = np.std(epoch_data, axis=1, keepdims=True)
    normalized = (epoch_data - mean_val) / (std_val + 1e-8)
    return np.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0)

def chunk_epoch_to_seconds(epoch_data, sfreq=500, chunk_duration=4):
    """Split a 30-second epoch into chunks of specified duration"""
    n_channels, n_times = epoch_data.shape
    chunk_size = sfreq * chunk_duration  # chunk_duration seconds = sfreq * chunk_duration samples
    n_chunks = n_times // chunk_size
    
    chunks = []
    for i in range(n_chunks):
        start = i * chunk_size
        end = start + chunk_size
        chunk = epoch_data[:, start:end]
        chunks.append(chunk)
    
    return np.array(chunks)

def classify_epoch_chunks(epoch_file, epoch_index=0, sfreq=500, chunk_duration=4):
    """Load an epoch file and classify each 1-second chunk"""
    
    # Load the saved model
    print("Loading model...")
    with open('models/eeg_classifier.pkl', 'rb') as f:
        model_package = pickle.load(f)
    
    model = model_package['model']
    scaler = model_package['scaler']
    selector = model_package['selector']
    selected_features = model_package['selected_features']
    
    # Load epoch data
    print(f"\nLoading epoch file: {epoch_file}")
    epochs_data = np.load(epoch_file)
    print(f"Epochs shape: {epochs_data.shape}")
    
    # Select specific epoch
    if epoch_index >= len(epochs_data):
        print(f"Error: Epoch index {epoch_index} out of range (max: {len(epochs_data)-1})")
        return
    
    epoch_data = epochs_data[epoch_index]
    print(f"Selected epoch {epoch_index}, shape: {epoch_data.shape}")
    
    # Normalize the epoch
    epoch_normalized = normalize_epoch(epoch_data)
    
    # Split into chunks
    chunks = chunk_epoch_to_seconds(epoch_normalized, sfreq, chunk_duration)
    n_chunks = len(chunks)
    print(f"\nSplit into {n_chunks} chunks of {chunk_duration} seconds each")
    
    # Extract features for each chunk
    print("\nExtracting features for each chunk...")
    chunk_features = []
    for i, chunk in enumerate(chunks):
        features = extract_features_single_epoch(chunk, sfreq)
        chunk_features.append(features)
    
    chunk_features = np.array(chunk_features)
    print(f"Feature matrix shape: {chunk_features.shape}")
    
    # Scale features
    chunk_features_scaled = scaler.transform(chunk_features)
    
    # Select features
    chunk_features_selected = selector.transform(chunk_features_scaled)
    
    # Classify each chunk
    print("\nClassifying chunks...")
    predictions = model.predict(chunk_features_selected)
    probabilities = model.predict_proba(chunk_features_selected)
    
    # Display results
    print("\nClassification Results:")
    print("=" * 50)
    print("Chunk | Time (s) | Prediction | Rest Prob | Inner Prob")
    print("-" * 50)
    
    for i in range(n_chunks):
        pred_label = "Inner" if predictions[i] == 1 else "Rest"
        rest_prob = probabilities[i, 0]
        inner_prob = probabilities[i, 1]
        time_start = i * chunk_duration
        time_end = (i + 1) * chunk_duration
        print(f"{i:5d} | {time_start:3d}-{time_end:3d} | {pred_label:10s} | {rest_prob:9.3f} | {inner_prob:10.3f}")
    
    # Summary statistics
    n_inner = np.sum(predictions)
    n_rest = n_chunks - n_inner
    print("-" * 50)
    print(f"Summary: {n_rest} Rest, {n_inner} Inner")
    print(f"Percentage: {n_rest/n_chunks*100:.1f}% Rest, {n_inner/n_chunks*100:.1f}% Inner")
    
    # Create visualization
    visualize_results(predictions, probabilities, n_chunks, chunk_duration)
    
    return predictions, probabilities

def visualize_results(predictions, probabilities, n_chunks, chunk_duration=4):
    """Create a visualization of the classification results"""
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    
    # Create time points for x-axis (center of each chunk)
    time_points = [(i + 0.5) * chunk_duration for i in range(n_chunks)]
    
    # Top plot: Binary predictions
    colors = ['blue' if p == 0 else 'red' for p in predictions]
    bars = ax1.bar(time_points, predictions, width=chunk_duration*0.8, color=colors, alpha=0.7, edgecolor='black')
    ax1.set_ylabel('Prediction')
    ax1.set_ylim(-0.1, 1.1)
    ax1.set_yticks([0, 1])
    ax1.set_yticklabels(['Rest', 'Inner'])
    ax1.set_title(f'Classification per {chunk_duration}-second Chunk')
    ax1.grid(True, alpha=0.3)
    
    # Bottom plot: Probabilities
    ax2.plot(time_points, probabilities[:, 0], 'b-o', label='Rest Probability', linewidth=2, markersize=8)
    ax2.plot(time_points, probabilities[:, 1], 'r-o', label='Inner Probability', linewidth=2, markersize=8)
    ax2.axhline(y=0.5, color='k', linestyle='--', alpha=0.5)
    ax2.set_xlabel('Time (seconds)')
    ax2.set_ylabel('Probability')
    ax2.set_ylim(0, 1)
    ax2.set_xlim(0, n_chunks * chunk_duration)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_title('Classification Probabilities')
    
    plt.tight_layout()
    plt.savefig('epoch_classification_results.png', dpi=300, bbox_inches='tight')
    plt.show()

def batch_classify_epochs(epoch_file, n_epochs=None, sfreq=500, chunk_duration=4):
    """Classify multiple epochs and aggregate results"""
    
    # Load the saved model
    print("Loading model...")
    with open('models/eeg_classifier.pkl', 'rb') as f:
        model_package = pickle.load(f)
    
    # Load epoch data
    print(f"\nLoading epoch file: {epoch_file}")
    epochs_data = np.load(epoch_file)
    total_epochs = len(epochs_data)
    
    if n_epochs is None:
        n_epochs = total_epochs
    else:
        n_epochs = min(n_epochs, total_epochs)
    
    print(f"Processing {n_epochs} epochs out of {total_epochs} total")
    
    all_predictions = []
    all_probabilities = []
    
    for epoch_idx in range(n_epochs):
        print(f"\nProcessing epoch {epoch_idx + 1}/{n_epochs}...")
        
        # Get predictions for this epoch
        predictions, probabilities = classify_epoch_chunks(
            epoch_file, 
            epoch_index=epoch_idx, 
            sfreq=sfreq,
            chunk_duration=chunk_duration
        )
        
        all_predictions.append(predictions)
        all_probabilities.append(probabilities)
    
    # Aggregate results
    all_predictions = np.array(all_predictions)
    all_probabilities = np.array(all_probabilities)
    
    # Calculate statistics
    mean_inner_per_epoch = np.mean(all_predictions, axis=1)
    overall_mean_inner = np.mean(mean_inner_per_epoch)
    
    print(f"\n{'='*50}")
    print("BATCH PROCESSING SUMMARY")
    print(f"{'='*50}")
    print(f"Total epochs processed: {n_epochs}")
    print(f"Overall Inner classification rate: {overall_mean_inner:.3f}")
    print(f"Epoch-wise Inner rates: {mean_inner_per_epoch}")
    
    return all_predictions, all_probabilities

def process_all_epochs(epoch_file, sfreq=500, chunk_duration=4, show_details=True):
    """Process all epochs in a file and show aggregate results"""
    
    # Load the saved model
    print("Loading model...")
    with open('models/eeg_classifier.pkl', 'rb') as f:
        model_package = pickle.load(f)
    
    model = model_package['model']
    scaler = model_package['scaler']
    selector = model_package['selector']
    
    # Load epoch data
    print(f"\nLoading epoch file: {epoch_file}")
    epochs_data = np.load(epoch_file)
    n_epochs = len(epochs_data)
    print(f"Total epochs in file: {n_epochs}")
    print(f"Epochs shape: {epochs_data.shape}")
    
    # Store results for all epochs
    all_predictions = []
    all_probabilities = []
    epoch_summaries = []
    
    # Process each epoch
    for epoch_idx in range(n_epochs):
        print(f"\n{'='*70}")
        print(f"EPOCH {epoch_idx + 1}/{n_epochs}")
        print(f"{'='*70}")
        
        epoch_data = epochs_data[epoch_idx]
        
        # Normalize the epoch
        epoch_normalized = normalize_epoch(epoch_data)
        
        # Split into chunks
        chunks = chunk_epoch_to_seconds(epoch_normalized, sfreq, chunk_duration)
        n_chunks = len(chunks)
        
        # Extract features for each chunk
        chunk_features = []
        for chunk in chunks:
            features = extract_features_single_epoch(chunk, sfreq)
            chunk_features.append(features)
        
        chunk_features = np.array(chunk_features)
        
        # Scale and select features
        chunk_features_scaled = scaler.transform(chunk_features)
        chunk_features_selected = selector.transform(chunk_features_scaled)
        
        # Classify
        predictions = model.predict(chunk_features_selected)
        probabilities = model.predict_proba(chunk_features_selected)
        
        # Store results
        all_predictions.append(predictions)
        all_probabilities.append(probabilities)
        
        # Show detailed results if requested
        if show_details:
            print("\nChunk-by-chunk classification:")
            print("Chunk | Time (s) | Prediction | Rest Prob | Inner Prob")
            print("-" * 55)
            
            for i in range(n_chunks):
                pred_label = "Inner" if predictions[i] == 1 else "Rest"
                rest_prob = probabilities[i, 0]
                inner_prob = probabilities[i, 1]
                time_start = i * chunk_duration
                time_end = (i + 1) * chunk_duration
                
                # Add visual indicator for Inner predictions
                indicator = " ***" if predictions[i] == 1 else ""
                print(f"{i:5d} | {time_start:3d}-{time_end:3d} | {pred_label:10s} | "
                      f"{rest_prob:9.3f} | {inner_prob:10.3f}{indicator}")
        
        # Calculate summary for this epoch
        n_inner = np.sum(predictions)
        n_rest = n_chunks - n_inner
        inner_percentage = n_inner / n_chunks * 100
        mean_inner_prob = np.mean(probabilities[:, 1])
        
        epoch_summaries.append({
            'epoch': epoch_idx,
            'n_inner': n_inner,
            'n_rest': n_rest,
            'inner_percentage': inner_percentage,
            'mean_inner_prob': mean_inner_prob
        })
        
        print(f"\nEpoch {epoch_idx + 1} Summary:")
        print(f"  Chunks: {n_rest} Rest, {n_inner} Inner")
        print(f"  Inner percentage: {inner_percentage:.1f}%")
        print(f"  Mean Inner probability: {mean_inner_prob:.3f}")
    
    # Convert to arrays
    all_predictions = np.array(all_predictions)
    all_probabilities = np.array(all_probabilities)
    
    # Overall statistics
    print(f"\n{'='*70}")
    print("OVERALL SUMMARY")
    print(f"{'='*70}")
    print(f"Total epochs processed: {n_epochs}")
    print(f"Chunks per epoch: {all_predictions.shape[1]}")
    print(f"Total chunks analyzed: {all_predictions.size}")
    
    # Calculate overall statistics
    overall_inner_rate = np.mean([s['inner_percentage'] for s in epoch_summaries])
    std_inner_rate = np.std([s['inner_percentage'] for s in epoch_summaries])
    
    print(f"\nInner classification rate:")
    print(f"  Mean: {overall_inner_rate:.1f}%")
    print(f"  Std:  {std_inner_rate:.1f}%")
    print(f"  Min:  {min(s['inner_percentage'] for s in epoch_summaries):.1f}%")
    print(f"  Max:  {max(s['inner_percentage'] for s in epoch_summaries):.1f}%")
    
    # Show epochs with highest/lowest Inner rates
    sorted_summaries = sorted(epoch_summaries, key=lambda x: x['inner_percentage'], reverse=True)
    print(f"\nTop 5 epochs with highest Inner rate:")
    for i in range(min(5, len(sorted_summaries))):
        s = sorted_summaries[i]
        print(f"  Epoch {s['epoch']+1}: {s['inner_percentage']:.1f}% Inner")
    
    print(f"\nTop 5 epochs with lowest Inner rate:")
    for i in range(min(5, len(sorted_summaries))):
        s = sorted_summaries[-(i+1)]
        print(f"  Epoch {s['epoch']+1}: {s['inner_percentage']:.1f}% Inner")
    
    # Create summary visualization
    create_summary_visualization(epoch_summaries, chunk_duration)
    
    # Save detailed results to file
    save_detailed_results(epoch_summaries, all_predictions, all_probabilities, chunk_duration)
    
    return all_predictions, all_probabilities, epoch_summaries

def save_detailed_results(epoch_summaries, all_predictions, all_probabilities, chunk_duration):
    """Save detailed results to a text file"""
    
    with open('epoch_classification_detailed_results.txt', 'w') as f:
        f.write("EEG Epoch Classification Results\n")
        f.write("=" * 70 + "\n")
        f.write(f"Total epochs: {len(epoch_summaries)}\n")
        f.write(f"Chunk duration: {chunk_duration} seconds\n")
        f.write(f"Chunks per epoch: {all_predictions.shape[1]}\n")
        f.write("\n")
        
        # Write summary statistics
        overall_inner_rate = np.mean([s['inner_percentage'] for s in epoch_summaries])
        std_inner_rate = np.std([s['inner_percentage'] for s in epoch_summaries])
        
        f.write("Overall Statistics:\n")
        f.write(f"  Mean Inner rate: {overall_inner_rate:.1f}%\n")
        f.write(f"  Std Inner rate: {std_inner_rate:.1f}%\n")
        f.write(f"  Min Inner rate: {min(s['inner_percentage'] for s in epoch_summaries):.1f}%\n")
        f.write(f"  Max Inner rate: {max(s['inner_percentage'] for s in epoch_summaries):.1f}%\n")
        f.write("\n")
        
        # Write per-epoch summaries
        f.write("Per-Epoch Summary:\n")
        f.write("Epoch | Rest | Inner | Inner% | Mean Inner Prob\n")
        f.write("-" * 50 + "\n")
        
        for s in epoch_summaries:
            f.write(f"{s['epoch']+1:5d} | {s['n_rest']:4d} | {s['n_inner']:5d} | "
                   f"{s['inner_percentage']:6.1f} | {s['mean_inner_prob']:15.3f}\n")
    
    print(f"\nDetailed results saved to: epoch_classification_detailed_results.txt")

# Example usage
if __name__ == "__main__":
    # Example: Process all epochs in a file
    epoch_file = "numpy_epochs/P007_S001_inner_001_30.0s_epochs.npy"
    
    # Process all epochs with detailed chunk-by-chunk output
    all_predictions, all_probabilities, summaries = process_all_epochs(
        epoch_file, 
        chunk_duration=4,
        show_details=True  # Set to False to only show summaries
    )