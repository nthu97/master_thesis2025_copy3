import numpy as np
from scipy import signal
from scipy.stats import skew, kurtosis
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
import os
import pickle
import json
from datetime import datetime

# Configuration for pilot study
SUBJECT_IDS = ['pilot_P001']  # Only one pilot subject
TASKS = ['inner_speech']  # Only inner speech for pilot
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
    """Extract comprehensive EEG features (same as original)"""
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

def load_pilot_data():
    """Load pilot study data for inner speech only"""
    print(f"Loading pilot study data for inner speech task")
    
    task_name = "inner"
    
    try:
        # Load training data - using the combined training_data structure
        select_train = np.load(f'training_data/{task_name}_vs_no_select/pilot-{task_name}-train.npy')
        no_select_train = np.load(f'training_data/{task_name}_vs_no_select/pilot-no_select-train.npy')
        
        # Load test data  
        select_test = np.load(f'training_data/{task_name}_vs_no_select/pilot-{task_name}-test.npy')
        no_select_test = np.load(f'training_data/{task_name}_vs_no_select/pilot-no_select-test.npy')
        
        # Normalize each trial
        def normalize_trials(X):
            for trial in range(X.shape[0]):
                mean_val = np.mean(X[trial], axis=1, keepdims=True)
                std_val = np.std(X[trial], axis=1, keepdims=True)
                X[trial] = (X[trial] - mean_val) / (std_val + 1e-8)
            return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        
        select_train = normalize_trials(select_train)
        no_select_train = normalize_trials(no_select_train)
        select_test = normalize_trials(select_test)
        no_select_test = normalize_trials(no_select_test)
        
        # Combine - no_select=0, select=1
        X_train = np.concatenate([no_select_train, select_train])
        y_train = np.concatenate([np.zeros(len(no_select_train)), np.ones(len(select_train))])
        X_test = np.concatenate([no_select_test, select_test])
        y_test = np.concatenate([np.zeros(len(no_select_test)), np.ones(len(select_test))])
        
        print(f"  Inner speech: Train {len(no_select_train)+len(select_train)}, Test {len(no_select_test)+len(select_test)}")
        print(f"    - Train: {len(no_select_train)} no_select, {len(select_train)} select")
        print(f"    - Test: {len(no_select_test)} no_select, {len(select_test)} select")
        
    except Exception as e:
        print(f"  Error loading inner speech data: {e}")
        raise ValueError("Failed to load pilot data")
    
    print(f"Pilot inner speech dataset: Train {X_train.shape}, Test {X_test.shape}")
    return X_train, y_train, X_test, y_test

def save_pilot_models(lr_selected, scaler, selector, selected_features, feature_names):
    """Save essential models and components for inference"""
    
    # Create models directory
    models_dir = 'models'
    os.makedirs(models_dir, exist_ok=True)
    
    # Save everything in a single file for simplicity
    model_package = {
        'model': lr_selected,
        'scaler': scaler,
        'selector': selector,
        'selected_features': selected_features,
        'all_feature_names': feature_names,
        'channel_names': CHANNEL_NAMES,
        'frequency_bands': FREQUENCY_BANDS,
        'data_type': 'pilot_study'
    }
    
    with open(f'{models_dir}/pilot_eeg_classifier.pkl', 'wb') as f:
        pickle.dump(model_package, f)
    
    print(f"Pilot model saved to: models/pilot_eeg_classifier.pkl")

def main():
    print("Pilot Study EEG Feature Selection with Logistic Regression - Inner Speech Only")
    print("=" * 70)
    
    # Load pilot data
    X_train, y_train, X_test, y_test = load_pilot_data()
    
    # Extract features
    train_features, feature_names = extract_all_features(X_train, sfreq=1000)
    test_features, _ = extract_all_features(X_test, sfreq=1000)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(train_features)
    X_test_scaled = scaler.transform(test_features)
    
    print(f"\nFeature matrix: {X_train_scaled.shape}")
    print(f"Class distribution: No_Select={np.sum(y_train==0)}, Select={np.sum(y_train==1)}")
    
    # Step 1: Train logistic regression with all features
    print("\n1. LOGISTIC REGRESSION WITH ALL FEATURES:")
    print("-" * 45)
    
    lr_all = LogisticRegression(max_iter=1000, random_state=42)
    lr_all.fit(X_train_scaled, y_train)
    
    y_pred_all = lr_all.predict(X_test_scaled)
    acc_all = accuracy_score(y_test, y_pred_all)
    bal_acc_all = balanced_accuracy_score(y_test, y_pred_all)
    
    print(f"Accuracy: {acc_all:.3f}")
    print(f"Balanced Accuracy: {bal_acc_all:.3f}")
    
    # Step 2: Select top 50 features using F-score
    print("\n2. FEATURE SELECTION (TOP 50):")
    print("-" * 30)
    
    # Adjust k based on available features (in case we have less than 50)
    k = min(50, X_train_scaled.shape[1])
    selector = SelectKBest(f_classif, k=k)
    X_train_selected = selector.fit_transform(X_train_scaled, y_train)
    X_test_selected = selector.transform(X_test_scaled)
    
    # Get selected features
    selected_indices = selector.get_support(indices=True)
    selected_features = [feature_names[i] for i in selected_indices]
    f_scores = selector.scores_[selected_indices]
    
    print(f"Top {k} Selected Features:")
    for i, (feat, score) in enumerate(zip(selected_features, f_scores)):
        print(f"{i+1:2d}. {feat:<40} F-score: {score:.3f}")
    
    # Step 3: Train logistic regression with selected features
    print(f"\n3. LOGISTIC REGRESSION WITH TOP {k} FEATURES:")
    print("-" * 48)
    
    lr_selected = LogisticRegression(max_iter=1000, random_state=42)
    lr_selected.fit(X_train_selected, y_train)
    
    y_pred_selected = lr_selected.predict(X_test_selected)
    acc_selected = accuracy_score(y_test, y_pred_selected)
    bal_acc_selected = balanced_accuracy_score(y_test, y_pred_selected)
    
    print(f"Accuracy: {acc_selected:.3f}")
    print(f"Balanced Accuracy: {bal_acc_selected:.3f}")
    
    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY:")
    print(f"All Features     - Accuracy: {acc_all:.3f}, Balanced: {bal_acc_all:.3f}")
    print(f"Top {k} Features - Accuracy: {acc_selected:.3f}, Balanced: {bal_acc_selected:.3f}")
    print(f"Improvement: {acc_selected - acc_all:+.3f} (Accuracy), {bal_acc_selected - bal_acc_all:+.3f} (Balanced)")
    
    # Classification report
    print(f"\nClassification Report (Top {k} Features):")
    print(classification_report(y_test, y_pred_selected, target_names=['No_Select', 'Select']))
    
    # Save results
    os.makedirs('results', exist_ok=True)
    
    with open('results/pilot_feature_selection_results.txt', 'w') as f:
        f.write("Pilot Study EEG Feature Selection Results - Inner Speech Only\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"All Features     - Accuracy: {acc_all:.3f}, Balanced: {bal_acc_all:.3f}\n")
        f.write(f"Top {k} Features - Accuracy: {acc_selected:.3f}, Balanced: {bal_acc_selected:.3f}\n")
        f.write(f"Improvement: {acc_selected - acc_all:+.3f} (Accuracy), {bal_acc_selected - bal_acc_all:+.3f} (Balanced)\n\n")
        f.write("Selected Features:\n")
        f.write("-" * 20 + "\n")
        for i, (feat, score) in enumerate(zip(selected_features, f_scores)):
            f.write(f"{i+1:2d}. {feat:<40} F-score: {score:.3f}\n")
        f.write(f"\nClassification Report:\n")
        f.write(classification_report(y_test, y_pred_selected, target_names=['No_Select', 'Select']))
    
    print(f"\nResults saved to: results/pilot_feature_selection_results.txt")
    
    # Save models
    print("\n4. SAVING MODELS:")
    print("-" * 17)
    save_pilot_models(lr_selected, scaler, selector, selected_features, feature_names)
    
    print(f"\nAll pilot models saved successfully!")
    
    return lr_all, lr_selected, selected_features, f_scores

if __name__ == '__main__':
    main()