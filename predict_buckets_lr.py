import numpy as np
from scipy import signal
from scipy.stats import skew, kurtosis
import pickle
import os
from pathlib import Path
import pandas as pd

# Configuration from classifier_lr_comprehensive.py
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

def extract_all_features(X, sfreq=1000):
    """Extract comprehensive EEG features (same as in classifier_lr_comprehensive.py)"""
    n_trials, n_channels, n_times = X.shape
    all_features = []
    
    # Extract features for each trial
    for trial in range(n_trials):
        trial_data = X[trial]
        trial_features = []
        
        for ch in range(n_channels):
            ch_data = trial_data[ch]
            
            # Statistical features
            trial_features.extend([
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
            
            trial_features.extend([
                np.mean(psd), np.std(psd), np.max(psd),
                freqs[np.argmax(psd)], total_power, spectral_entropy
            ])
            
            # Band power features
            band_powers = {}
            for band_name, (low, high) in FREQUENCY_BANDS.items():
                band_mask = (freqs >= low) & (freqs <= high)
                band_power = np.trapz(psd[band_mask], freqs[band_mask])
                band_powers[band_name] = band_power
                trial_features.append(band_power)  # Absolute power
            
            # Relative band powers
            for band_power in band_powers.values():
                trial_features.append(band_power / (total_power + 1e-12))
            
            # Band ratios
            trial_features.extend([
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
            trial_features.extend([activity, mobility, complexity])
            
            # AR coefficients
            try:
                autocorr = np.correlate(ch_data - np.mean(ch_data), ch_data - np.mean(ch_data), mode='full')
                autocorr = autocorr[autocorr.size // 2:]
                autocorr = autocorr / (autocorr[0] + 1e-12)
                
                if len(autocorr) > 6:
                    R_matrix = np.array([[autocorr[abs(i-j)] for j in range(6)] for i in range(6)])
                    r = autocorr[1:7]
                    ar_coeffs = np.linalg.solve(R_matrix + 1e-12 * np.eye(6), r)
                    trial_features.extend(ar_coeffs)
                else:
                    trial_features.extend([0.0] * 6)
            except:
                trial_features.extend([0.0] * 6)
        
        all_features.append(trial_features)
    
    features = np.array(all_features)
    # Clean features
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    
    return features

def normalize_trials(X):
    """Normalize each trial (same as in classifier_lr_comprehensive.py)"""
    X_norm = X.copy()
    for trial in range(X_norm.shape[0]):
        mean_val = np.mean(X_norm[trial], axis=1, keepdims=True)
        std_val = np.std(X_norm[trial], axis=1, keepdims=True)
        X_norm[trial] = (X_norm[trial] - mean_val) / (std_val + 1e-8)
    return np.nan_to_num(X_norm, nan=0.0, posinf=0.0, neginf=0.0)

def main():
    # Load the best model (checking both options)
    model_dir = Path('classification_models/preprocessed_3s_ml_nobad/search_vs_selection')
    
    # Try to load top50 model first (usually better performance)
    try:
        with open(model_dir / 'top50_features_model.pkl', 'rb') as f:
            model_package = pickle.load(f)
        model_type = "top50_features"
        print(f"Loaded {model_type} model")
    except:
        # Fall back to all features model
        with open(model_dir / 'all_features_model.pkl', 'rb') as f:
            model_package = pickle.load(f)
        model_type = "all_features"
        print(f"Loaded {model_type} model")
    
    # Extract model components
    model = model_package['model']
    scaler = model_package['scaler']
    if model_type == "top50_features":
        selector = model_package['selector']
    
    # Find all bucket files
    bucket_dir = Path('preprocessed_3s_bucket_P006/classes')
    bucket_files = sorted([f for f in os.listdir(bucket_dir) if f.startswith('P006-S001-inner-001-bucket_')])
    
    print(f"Found {len(bucket_files)} bucket files")
    
    results = []
    
    for bucket_file in bucket_files:
        print(f"Processing {bucket_file}...")
        
        # Load bucket data
        X_bucket = np.load(bucket_dir / bucket_file)
        print(f"  Shape: {X_bucket.shape}")
        
        # Normalize trials
        X_bucket_norm = normalize_trials(X_bucket)
        
        # Extract features
        features = extract_all_features(X_bucket_norm, sfreq=1000)
        
        # Scale features first
        features_scaled = scaler.transform(features)
        
        # Apply feature selection if using top50 model
        if model_type == "top50_features":
            features_scaled = selector.transform(features_scaled)
        
        # Predict probabilities
        proba = model.predict_proba(features_scaled)
        class_1_proba = proba[:, 1]  # Probability of class 1 (search)
        
        # Calculate share of class 1 predictions
        class_1_share = np.mean(class_1_proba)
        
        # Extract bucket number from filename
        bucket_num = bucket_file.split('_')[-1].replace('.npy', '')
        
        results.append({
            'bucket': bucket_num,
            'filename': bucket_file,
            'n_epochs': len(X_bucket),
            'class_1_share': class_1_share,
            'mean_proba': np.mean(class_1_proba),
            'std_proba': np.std(class_1_proba)
        })
        
        print(f"  Epochs: {len(X_bucket)}, Class 1 share: {class_1_share:.3f}")
    
    # Convert to DataFrame and save
    df_results = pd.DataFrame(results)
    df_results = df_results.sort_values('bucket')
    
    # Save results
    output_file = f'bucket_predictions_{model_type}.csv'
    df_results.to_csv(output_file, index=False)
    
    print(f"\nResults saved to: {output_file}")
    print("\nSummary:")
    print(df_results[['bucket', 'n_epochs', 'class_1_share']].to_string(index=False))
    
    # Also save as numpy arrays for easy loading
    np.save(f'bucket_numbers_{model_type}.npy', df_results['bucket'].values)
    np.save(f'class_1_shares_{model_type}.npy', df_results['class_1_share'].values)
    
    print(f"\nAlso saved numpy arrays: bucket_numbers_{model_type}.npy, class_1_shares_{model_type}.npy")

if __name__ == "__main__":
    main()