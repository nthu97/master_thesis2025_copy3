import numpy as np
from scipy import signal
from scipy.stats import skew, kurtosis
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix
import pickle
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Configuration
SUBJECT_IDS = ['P005', 'P006', 'P007', 'P008', 'P009', 'P010']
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
    """Extract comprehensive EEG features (same as training)"""
    n_trials, n_channels, n_times = X.shape
    all_features = []
    feature_names = []
    
    print(f"Extracting features from {n_trials} trials, {n_channels} channels...")
    
    # Build feature names
    for ch_idx in range(n_channels):
        ch_name = CHANNEL_NAMES[ch_idx] if ch_idx < len(CHANNEL_NAMES) else f'Ch{ch_idx+1}'
        
        # Statistical features
        for feat in ['Mean', 'Std', 'Var', 'Skew', 'Kurt', 'RMS', 'PtP']:
            feature_names.append(f'{ch_name}_{feat}')
        
        # PSD features  
        for feat in ['PSD_Mean', 'PSD_Std', 'PSD_Max', 'Dom_Freq', 'Total_Power', 'Spect_Entropy']:
            feature_names.append(f'{ch_name}_{feat}')
        
        # Band power features
        for band in FREQUENCY_BANDS.keys():
            feature_names.append(f'{ch_name}_{band.title()}_Power')
        for band in FREQUENCY_BANDS.keys():
            feature_names.append(f'{ch_name}_{band.title()}_RelPower')
        
        # Band ratios
        feature_names.extend([f'{ch_name}_Theta_Alpha_Ratio', f'{ch_name}_Beta_Alpha_Ratio', f'{ch_name}_Gamma_Beta_Ratio'])
        
        # Hjorth parameters
        for feat in ['Activity', 'Mobility', 'Complexity']:
            feature_names.append(f'{ch_name}_Hjorth_{feat}')
        
        # AR coefficients
        for i in range(6):
            feature_names.append(f'{ch_name}_AR_Coeff_{i+1}')
    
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
    
    print(f"Extracted {features.shape[1]} features per trial")
    return features, feature_names

def load_model():
    """Load the trained model package"""
    try:
        with open('models/eeg_classifier.pkl', 'rb') as f:
            model_package = pickle.load(f)
        print("Model loaded successfully!")
        print(f"Model components: {list(model_package.keys())}")
        return model_package
    except Exception as e:
        print(f"Error loading model: {e}")
        return None

def load_test_data(subject_ids):
    """Load test data exactly as done in training"""
    print(f"Loading test data for subjects: {subject_ids}")
    
    X_test_list, y_test_list = [], []
    subject_info = {}
    
    for subject_id in subject_ids:
        try:
            # Load test data (same as in classifier_lr_global.py)
            rest_test = np.load(f'training_data/inner_vs_random/{subject_id}-rest-test.npy')
            inner_test = np.load(f'training_data/inner_vs_random/{subject_id}-inner-test.npy')
            
            # Normalize each trial (same normalization as training)
            def normalize_trials(X):
                for trial in range(X.shape[0]):
                    mean_val = np.mean(X[trial], axis=1, keepdims=True)
                    std_val = np.std(X[trial], axis=1, keepdims=True)
                    X[trial] = (X[trial] - mean_val) / (std_val + 1e-8)
                return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
            
            rest_test = normalize_trials(rest_test)
            inner_test = normalize_trials(inner_test)
            
            # Combine
            X_test_list.append(np.concatenate([rest_test, inner_test]))
            y_test_list.append(np.concatenate([np.zeros(len(rest_test)), np.ones(len(inner_test))]))
            
            # Store subject info
            subject_info[subject_id] = {
                'rest_samples': len(rest_test),
                'inner_samples': len(inner_test),
                'total_samples': len(rest_test) + len(inner_test)
            }
            
            print(f"  {subject_id}: Rest {len(rest_test)}, Inner {len(inner_test)}")
            
        except Exception as e:
            print(f"  Error loading {subject_id}: {e}")
    
    X_test = np.concatenate(X_test_list)
    y_test = np.concatenate(y_test_list)
    
    print(f"Total test data: {X_test.shape}")
    print(f"Class distribution: Rest={np.sum(y_test==0)}, Inner={np.sum(y_test==1)}")
    
    return X_test, y_test, subject_info

def run_sanity_test():
    """Run the complete sanity test"""
    print("="*60)
    print("EEG CLASSIFIER SANITY TEST")
    print("="*60)
    
    # 1. Load the trained model
    print("\n1. LOADING TRAINED MODEL:")
    print("-" * 30)
    model_package = load_model()
    if model_package is None:
        print("ERROR: Could not load model. Run classifier_lr_global.py first.")
        return
    
    # Extract components
    model = model_package['model']
    scaler = model_package['scaler']
    selector = model_package['selector']
    selected_features = model_package['selected_features']
    feature_names = model_package['all_feature_names']
    
    print(f"Selected features: {len(selected_features)}")
    print(f"Total features available: {len(feature_names)}")
    
    # 2. Load test data
    print("\n2. LOADING TEST DATA:")
    print("-" * 25)
    X_test, y_test, subject_info = load_test_data(SUBJECT_IDS)
    
    # 3. Extract features
    print("\n3. EXTRACTING FEATURES:")
    print("-" * 28)
    test_features, _ = extract_all_features(X_test)
    
    # 4. Preprocess features (same as training)
    print("\n4. PREPROCESSING FEATURES:")
    print("-" * 30)
    X_test_scaled = scaler.transform(test_features)
    X_test_selected = selector.transform(X_test_scaled)
    
    print(f"Original features: {test_features.shape[1]}")
    print(f"After scaling: {X_test_scaled.shape[1]}")
    print(f"After selection: {X_test_selected.shape[1]}")
    
    # 5. Make predictions
    print("\n5. MAKING PREDICTIONS:")
    print("-" * 25)
    y_pred = model.predict(X_test_selected)
    y_pred_proba = model.predict_proba(X_test_selected)
    
    # 6. Calculate metrics
    print("\n6. RESULTS:")
    print("-" * 15)
    accuracy = accuracy_score(y_test, y_pred)
    balanced_accuracy = balanced_accuracy_score(y_test, y_pred)
    
    print(f"Accuracy: {accuracy:.3f} ({accuracy*100:.1f}%)")
    print(f"Balanced Accuracy: {balanced_accuracy:.3f} ({balanced_accuracy*100:.1f}%)")
    
    # 7. Detailed analysis
    print("\n7. DETAILED ANALYSIS:")
    print("-" * 23)
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Rest (Random)', 'Inner']))
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print(f"\nConfusion Matrix:")
    print(f"                 Predicted")
    print(f"               Rest  Inner")
    print(f"Actual Rest   {cm[0,0]:4d}  {cm[0,1]:4d}")
    print(f"       Inner  {cm[1,0]:4d}  {cm[1,1]:4d}")
    
    # Per-subject breakdown
    print("\n8. PER-SUBJECT BREAKDOWN:")
    print("-" * 30)
    
    start_idx = 0
    for subject_id in SUBJECT_IDS:
        if subject_id in subject_info:
            info = subject_info[subject_id]
            end_idx = start_idx + info['total_samples']
            
            # Get subject predictions
            subj_y_true = y_test[start_idx:end_idx]
            subj_y_pred = y_pred[start_idx:end_idx]
            
            subj_accuracy = accuracy_score(subj_y_true, subj_y_pred)
            subj_balanced = balanced_accuracy_score(subj_y_true, subj_y_pred)
            
            print(f"{subject_id}: Acc={subj_accuracy:.3f}, Bal={subj_balanced:.3f} "
                  f"(n={info['total_samples']}: {info['rest_samples']} rest, {info['inner_samples']} inner)")
            
            start_idx = end_idx
    
    # 9. Prediction confidence analysis
    print("\n9. PREDICTION CONFIDENCE:")
    print("-" * 27)
    
    rest_confidences = y_pred_proba[y_test == 0, 0]  # Confidence for true rest samples
    inner_confidences = y_pred_proba[y_test == 1, 1]  # Confidence for true inner samples
    
    print(f"Rest samples - Mean confidence: {np.mean(rest_confidences):.3f} ± {np.std(rest_confidences):.3f}")
    print(f"Inner samples - Mean confidence: {np.mean(inner_confidences):.3f} ± {np.std(inner_confidences):.3f}")
    
    # Low confidence predictions
    low_conf_threshold = 0.6
    low_conf_mask = np.max(y_pred_proba, axis=1) < low_conf_threshold
    n_low_conf = np.sum(low_conf_mask)
    
    print(f"\nLow confidence predictions (< {low_conf_threshold}): {n_low_conf}/{len(y_pred)} ({n_low_conf/len(y_pred)*100:.1f}%)")
    
    # 10. Sanity checks
    print("\n10. SANITY CHECKS:")
    print("-" * 18)
    
    # Check if all rest predictions are 0 and all inner predictions are 1
    perfect_rest = np.sum((y_test == 0) & (y_pred == 0))
    perfect_inner = np.sum((y_test == 1) & (y_pred == 1))
    total_rest = np.sum(y_test == 0)
    total_inner = np.sum(y_test == 1)
    
    print(f"Perfect rest predictions: {perfect_rest}/{total_rest} ({perfect_rest/total_rest*100:.1f}%)")
    print(f"Perfect inner predictions: {perfect_inner}/{total_inner} ({perfect_inner/total_inner*100:.1f}%)")
    
    # Feature importance check
    if hasattr(model, 'coef_'):
        feature_importance = np.abs(model.coef_[0])
        top_feature_idx = np.argmax(feature_importance)
        top_feature = selected_features[top_feature_idx]
        print(f"\nMost important feature: {top_feature} (coef: {model.coef_[0][top_feature_idx]:.3f})")
    
    print(f"\n{'='*60}")
    print("SANITY TEST COMPLETE")
    
    if accuracy > 0.8:
        print("✓ Model appears to be working as expected (accuracy > 80%)")
    else:
        print("⚠ Model performance seems lower than expected")
    
    print(f"✓ Successfully tested on {len(y_test)} samples from {len(SUBJECT_IDS)} subjects")
    print(f"{'='*60}")
    
    return {
        'accuracy': accuracy,
        'balanced_accuracy': balanced_accuracy,
        'predictions': y_pred,
        'probabilities': y_pred_proba,
        'true_labels': y_test,
        'subject_info': subject_info
    }

if __name__ == '__main__':
    results = run_sanity_test()