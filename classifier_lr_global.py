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

# Configuration
SUBJECT_IDS = ['P006']# 'P006', 'P007', 'P008', 'P009', 'P010']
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
    """Extract comprehensive EEG features"""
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

def load_data(subject_ids):
    """Load and combine data for all subjects"""
    print(f"Loading data for subjects: {subject_ids}")
    
    X_train_list, y_train_list, X_test_list, y_test_list = [], [], [], []
    
    for subject_id in subject_ids:
        try:
            # Load training data
            rest_train = np.load(f'training_data_no_bad_channels/inner_vs_random/{subject_id}-rest-train.npy')
            inner_train = np.load(f'training_data_no_bad_channels/inner_vs_random/{subject_id}-inner-train.npy')
            
            # Load test data  
            rest_test = np.load(f'training_data_no_bad_channels/inner_vs_random/{subject_id}-rest-test.npy')
            inner_test = np.load(f'training_data_no_bad_channels/inner_vs_random/{subject_id}-inner-test.npy')
            
            # Normalize each trial
            def normalize_trials(X):
                for trial in range(X.shape[0]):
                    mean_val = np.mean(X[trial], axis=1, keepdims=True)
                    std_val = np.std(X[trial], axis=1, keepdims=True)
                    X[trial] = (X[trial] - mean_val) / (std_val + 1e-8)
                return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
            
            rest_train = normalize_trials(rest_train)
            inner_train = normalize_trials(inner_train)
            rest_test = normalize_trials(rest_test)
            inner_test = normalize_trials(inner_test)
            
            # Combine
            X_train_list.append(np.concatenate([rest_train, inner_train]))
            y_train_list.append(np.concatenate([np.zeros(len(rest_train)), np.ones(len(inner_train))]))
            X_test_list.append(np.concatenate([rest_test, inner_test]))
            y_test_list.append(np.concatenate([np.zeros(len(rest_test)), np.ones(len(inner_test))]))
            
            print(f"  {subject_id}: Train {len(rest_train)+len(inner_train)}, Test {len(rest_test)+len(inner_test)}")
            
        except Exception as e:
            print(f"  Error loading {subject_id}: {e}")
    
    X_train = np.concatenate(X_train_list)
    y_train = np.concatenate(y_train_list)
    X_test = np.concatenate(X_test_list)
    y_test = np.concatenate(y_test_list)
    
    print(f"Global dataset: Train {X_train.shape}, Test {X_test.shape}")
    return X_train, y_train, X_test, y_test

def save_models(lr_selected, scaler, selector, selected_features, feature_names):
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
        'frequency_bands': FREQUENCY_BANDS
    }
    
    with open(f'{models_dir}/eeg_classifier.pkl', 'wb') as f:
        pickle.dump(model_package, f)
    
    print(f"Model saved to: models/eeg_classifier.pkl")
    
def load_model():
    """Load saved model package"""
    with open('models/eeg_classifier.pkl', 'rb') as f:
        model_package = pickle.load(f)
    return model_package

def test_30s_epochs(lr_selected, scaler, selector, sfreq=1000):
    """Test the model on 30-second epochs chunked into 4-second segments"""
    print("\n5. TESTING ON 30-SECOND EPOCHS:")
    print("=" * 50)
    
    # Load the 30-second epochs file
    try:
        epochs_data = np.load('numpy_epochs/P007_S001_inner_001_30.0s_epochs.npy')
        print(f"Loaded epochs data shape: {epochs_data.shape}")
    except Exception as e:
        print(f"Error loading 30s epochs file: {e}")
        return
    
    # Normalize each trial (same as training data)
    def normalize_trials(X):
        for trial in range(X.shape[0]):
            mean_val = np.mean(X[trial], axis=1, keepdims=True)
            std_val = np.std(X[trial], axis=1, keepdims=True)
            X[trial] = (X[trial] - mean_val) / (std_val + 1e-8)
        return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    
    epochs_data = normalize_trials(epochs_data)
    
    # Calculate chunk parameters
    chunk_duration = 4  # seconds
    chunk_samples = chunk_duration * sfreq  # 4s * 1000Hz = 4000 samples
    
    n_epochs, n_channels, n_times = epochs_data.shape
    n_chunks_per_epoch = n_times // chunk_samples
    
    print(f"\nChunking parameters:")
    print(f"  - Chunk duration: {chunk_duration}s ({chunk_samples} samples)")
    print(f"  - Chunks per epoch: {n_chunks_per_epoch}")
    print(f"  - Total chunks to test: {n_epochs * n_chunks_per_epoch}")
    
    # Store results for each epoch
    epoch_results = []
    all_predictions = []
    all_probabilities = []
    
    print(f"\nProcessing each 30s epoch:")
    print("-" * 70)
    import sys

    sys.exit()
    for epoch_idx in range(n_epochs):
        epoch_data = epochs_data[epoch_idx]
        chunk_predictions = []
        chunk_probabilities = []
        
        print(f"\nEpoch {epoch_idx + 1}/{n_epochs}:")
        
        # Process each 4-second chunk
        for chunk_idx in range(n_chunks_per_epoch):
            start_idx = chunk_idx * chunk_samples
            end_idx = start_idx + chunk_samples
            
            # Extract chunk
            chunk = epoch_data[:, start_idx:end_idx]
            chunk_reshaped = chunk.reshape(1, n_channels, chunk_samples)
            
            # Extract features
            chunk_features, _ = extract_all_features(chunk_reshaped, sfreq=sfreq)
            
            # Scale features
            chunk_features_scaled = scaler.transform(chunk_features)
            
            # Select features
            chunk_features_selected = selector.transform(chunk_features_scaled)
            
            # Predict
            prediction = lr_selected.predict(chunk_features_selected)[0]
            probability = lr_selected.predict_proba(chunk_features_selected)[0]
            
            chunk_predictions.append(prediction)
            chunk_probabilities.append(probability)
            
            # Print chunk result
            class_label = "Inner" if prediction == 1 else "Rest"
            confidence = probability[int(prediction)]
            print(f"  Chunk {chunk_idx + 1}: {class_label} (confidence: {confidence:.3f})")
        
        # Calculate epoch-level statistics
        epoch_predictions = np.array(chunk_predictions)
        epoch_probabilities = np.array(chunk_probabilities)
        
        # Majority vote for the epoch
        majority_vote = 1 if np.sum(epoch_predictions) > n_chunks_per_epoch / 2 else 0
        avg_inner_prob = np.mean(epoch_probabilities[:, 1])
        
        # Store results
        epoch_result = {
            'epoch_idx': epoch_idx,
            'chunk_predictions': chunk_predictions,
            'chunk_probabilities': chunk_probabilities,
            'majority_vote': majority_vote,
            'avg_inner_prob': avg_inner_prob,
            'inner_chunks': int(np.sum(epoch_predictions)),
            'rest_chunks': int(n_chunks_per_epoch - np.sum(epoch_predictions))
        }
        epoch_results.append(epoch_result)
        
        print(f"  Summary: {epoch_result['inner_chunks']} Inner, {epoch_result['rest_chunks']} Rest chunks")
        print(f"  Majority vote: {'Inner' if majority_vote == 1 else 'Rest'} (avg Inner prob: {avg_inner_prob:.3f})")
        
        all_predictions.extend(chunk_predictions)
        all_probabilities.extend(chunk_probabilities)
    
    # Overall statistics
    print(f"\n{'='*70}")
    print("OVERALL STATISTICS:")
    print(f"  - Total chunks analyzed: {len(all_predictions)}")
    print(f"  - Inner chunks: {np.sum(all_predictions)} ({np.sum(all_predictions)/len(all_predictions)*100:.1f}%)")
    print(f"  - Rest chunks: {len(all_predictions) - np.sum(all_predictions)} ({(1-np.sum(all_predictions)/len(all_predictions))*100:.1f}%)")
    
    # Epoch-level statistics
    majority_votes = [r['majority_vote'] for r in epoch_results]
    print(f"\n  - Epochs classified as Inner: {np.sum(majority_votes)} ({np.sum(majority_votes)/len(majority_votes)*100:.1f}%)")
    print(f"  - Epochs classified as Rest: {len(majority_votes) - np.sum(majority_votes)} ({(1-np.sum(majority_votes)/len(majority_votes))*100:.1f}%)")
    
    # Save detailed results
    os.makedirs('results', exist_ok=True)
    
    # Save summary to text file
    with open('results/30s_epoch_test_results.txt', 'w') as f:
        f.write("30-Second Epoch Test Results\n")
        f.write("=" * 50 + "\n\n")
        
        for result in epoch_results:
            f.write(f"Epoch {result['epoch_idx'] + 1}:\n")
            f.write(f"  Chunk predictions: {result['chunk_predictions']}\n")
            f.write(f"  Inner chunks: {result['inner_chunks']}, Rest chunks: {result['rest_chunks']}\n")
            f.write(f"  Majority vote: {'Inner' if result['majority_vote'] == 1 else 'Rest'}\n")
            f.write(f"  Average Inner probability: {result['avg_inner_prob']:.3f}\n\n")
        
        f.write("\nOverall Statistics:\n")
        f.write(f"  Total chunks: {len(all_predictions)}\n")
        f.write(f"  Inner chunks: {np.sum(all_predictions)} ({np.sum(all_predictions)/len(all_predictions)*100:.1f}%)\n")
        f.write(f"  Rest chunks: {len(all_predictions) - np.sum(all_predictions)} ({(1-np.sum(all_predictions)/len(all_predictions))*100:.1f}%)\n")
        f.write(f"  Epochs as Inner: {np.sum(majority_votes)} ({np.sum(majority_votes)/len(majority_votes)*100:.1f}%)\n")
        f.write(f"  Epochs as Rest: {len(majority_votes) - np.sum(majority_votes)} ({(1-np.sum(majority_votes)/len(majority_votes))*100:.1f}%)\n")
    
    # Save detailed results as pickle
    with open('results/30s_epoch_detailed_results.pkl', 'wb') as f:
        pickle.dump({
            'epoch_results': epoch_results,
            'all_predictions': all_predictions,
            'all_probabilities': all_probabilities
        }, f)
    
    print(f"\nDetailed results saved to:")
    print(f"  - results/30s_epoch_test_results.txt")
    print(f"  - results/30s_epoch_detailed_results.pkl")
    
    return epoch_results

def main():
    print("EEG Feature Selection with Logistic Regression")
    print("=" * 50)
    
    # Load data
    X_train, y_train, X_test, y_test = load_data(SUBJECT_IDS)
    
    # Extract features
    train_features, feature_names = extract_all_features(X_train)
    test_features, _ = extract_all_features(X_test)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(train_features)
    X_test_scaled = scaler.transform(test_features)
    
    print(f"\nFeature matrix: {X_train_scaled.shape}")
    print(f"Class distribution: Rest={np.sum(y_train==0)}, Inner={np.sum(y_train==1)}")
    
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
    
    selector = SelectKBest(f_classif, k=50)
    X_train_selected = selector.fit_transform(X_train_scaled, y_train)
    X_test_selected = selector.transform(X_test_scaled)
    
    # Get selected features
    selected_indices = selector.get_support(indices=True)
    selected_features = [feature_names[i] for i in selected_indices]
    f_scores = selector.scores_[selected_indices]
    
    print("Top 50 Selected Features:")
    for i, (feat, score) in enumerate(zip(selected_features, f_scores)):
        print(f"{i+1:2d}. {feat:<40} F-score: {score:.3f}")
    
    # Step 3: Train logistic regression with selected features
    print(f"\n3. LOGISTIC REGRESSION WITH TOP 50 FEATURES:")
    print("-" * 48)
    
    lr_selected = LogisticRegression(max_iter=1000, random_state=42)
    lr_selected.fit(X_train_selected, y_train)
    
    y_pred_selected = lr_selected.predict(X_test_selected)
    acc_selected = accuracy_score(y_test, y_pred_selected)
    bal_acc_selected = balanced_accuracy_score(y_test, y_pred_selected)
    
    print(f"Accuracy: {acc_selected:.3f}")
    print(f"Balanced Accuracy: {bal_acc_selected:.3f}")
    
    # Summary
    print(f"\n{'='*50}")
    print("SUMMARY:")
    print(f"All Features    - Accuracy: {acc_all:.3f}, Balanced: {bal_acc_all:.3f}")
    print(f"Top 50 Features - Accuracy: {acc_selected:.3f}, Balanced: {bal_acc_selected:.3f}")
    print(f"Improvement: {acc_selected - acc_all:+.3f} (Accuracy), {bal_acc_selected - bal_acc_all:+.3f} (Balanced)")
    
    # Classification report
    print(f"\nClassification Report (Top 50 Features):")
    print(classification_report(y_test, y_pred_selected, target_names=['Rest', 'Inner']))
    
    # Save results
    os.makedirs('results', exist_ok=True)
    
    with open('results/feature_selection_results.txt', 'w') as f:
        f.write("EEG Feature Selection Results\n")
        f.write("=" * 30 + "\n\n")
        f.write(f"All Features    - Accuracy: {acc_all:.3f}, Balanced: {bal_acc_all:.3f}\n")
        f.write(f"Top 50 Features - Accuracy: {acc_selected:.3f}, Balanced: {bal_acc_selected:.3f}\n")
        f.write(f"Improvement: {acc_selected - acc_all:+.3f} (Accuracy), {bal_acc_selected - bal_acc_all:+.3f} (Balanced)\n\n")
        f.write("Selected Features:\n")
        f.write("-" * 20 + "\n")
        for i, (feat, score) in enumerate(zip(selected_features, f_scores)):
            f.write(f"{i+1:2d}. {feat:<40} F-score: {score:.3f}\n")
    
    print(f"\nResults saved to: results/feature_selection_results.txt")
    
    # Save models
    print("\n4. SAVING MODELS:")
    print("-" * 17)
    save_models(lr_selected, scaler, selector, selected_features, feature_names)
    
    print(f"\nAll models saved successfully!")
    
    # Test on 30-second epochs
    test_30s_epochs(lr_selected, scaler, selector)
    
    return lr_all, lr_selected, selected_features, f_scores

if __name__ == '__main__':
    main()