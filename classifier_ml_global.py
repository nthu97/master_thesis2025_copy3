import numpy as np
from scipy import signal
from scipy.stats import skew, kurtosis
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Configuration - Global model for subjects P005-P010
SUBJECT_IDS = ['P005', 'P006', 'P007', 'P008', 'P009', 'P010']

# Trial duration configuration
TRIAL_DURATION_SECONDS = 0.25  # Use only the first 1 second of each 4-second epoch
ORIGINAL_TRIAL_DURATION = 4.0  # Original trial duration in the data

# Create results directory
RESULTS_DIR = 'results_global_P005_P010'
os.makedirs(RESULTS_DIR, exist_ok=True)

# Channel names in order
CHANNEL_NAMES = [
    "O1", "Oz", "O2",
    "PO7", "PO3", "POz", "PO4", "PO8",
    "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
    "TP9", "TP7", 
    "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
    "TP8", "TP10",
    "T7",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "T8",
    "FT7",
    "FC5", "FC3", "FC1", "FC2", "FC4", "FC6",
    "FT8", "FT10",
    "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8",
    "AF7", "AF3", "AF4", "AF8",
    "Fp1", "Fpz", "Fp2", "MGFP"
]

# Frequency bands with proper names
FREQUENCY_BANDS = {
    'delta': {'range': (0.5, 4), 'name': 'Delta'},
    'theta': {'range': (4, 8), 'name': 'Theta'},
    'alpha': {'range': (8, 13), 'name': 'Alpha'},
    'beta': {'range': (13, 30), 'name': 'Beta'},
    'gamma': {'range': (30, 50), 'name': 'Gamma'},
    'high_gamma': {'range': (50, 100), 'name': 'HighGamma'}
}

# Statistical feature names
STATISTICAL_FEATURES = ['Mean', 'Std', 'Var', 'Skew', 'Kurt', 'RMS', 'PtP']

# PSD feature names
PSD_FEATURES = ['PSD_Mean', 'PSD_Std', 'PSD_Max', 'Dom_Freq', 'Total_Power', 'Spect_Entropy']

# Hjorth parameter names
HJORTH_FEATURES = ['Activity', 'Mobility', 'Complexity']

# Class names
CLASS_NAMES = ['Rest', 'Inner']

class SimpleEEGFeatures:
    """
    Extract simple but effective EEG features for classification
    """
    def __init__(self, sfreq=500, channel_names=None):
        self.sfreq = sfreq
        self.channel_names = channel_names or CHANNEL_NAMES
        self.feature_names = []
        
    def extract_features(self, X):
        """
        Extract comprehensive set of simple features
        
        Parameters:
        X: EEG data (trials x channels x time_points)
        
        Returns:
        features: Feature matrix (trials x features)
        """
        n_trials, n_channels, n_times = X.shape
        all_features = []
        self.feature_names = []
        
        print(f"Extracting features from {n_trials} trials, {n_channels} channels, {n_times} time points")
        
        # Build feature names first
        self._build_feature_names(n_channels)
        
        for trial in range(n_trials):
            trial_features = []
            trial_data = X[trial]  # (channels x time_points)
            
            # 1. Statistical Features (per channel)
            stats_features = self._extract_statistical_features(trial_data)
            trial_features.extend(stats_features)
            
            # 2. Power Spectral Density Features
            psd_features = self._extract_psd_features(trial_data)
            trial_features.extend(psd_features)
            
            # 3. Frequency Band Power Features
            band_power_features = self._extract_band_power_features(trial_data)
            trial_features.extend(band_power_features)
            
            # 4. Hjorth Parameters
            hjorth_features = self._extract_hjorth_features(trial_data)
            trial_features.extend(hjorth_features)
            
            # 5. Autoregressive Coefficients
            ar_features = self._extract_ar_features(trial_data)
            trial_features.extend(ar_features)
            
            all_features.append(trial_features)
        
        features = np.array(all_features)
        print(f"Extracted {features.shape[1]} features per trial")
        print(f"Feature categories: Statistical({len(stats_features)}), PSD({len(psd_features)}), "
              f"Band Power({len(band_power_features)}), Hjorth({len(hjorth_features)}), AR({len(ar_features)})")
        
        return features
    
    def _build_feature_names(self, n_channels):
        """Build comprehensive feature names"""
        self.feature_names = []
        
        # Statistical features
        for ch_idx in range(n_channels):
            ch_name = self.channel_names[ch_idx] if ch_idx < len(self.channel_names) else f'Ch{ch_idx+1}'
            for feat_name in STATISTICAL_FEATURES:
                self.feature_names.append(f'{ch_name}_{feat_name}')
        
        # PSD features
        for ch_idx in range(n_channels):
            ch_name = self.channel_names[ch_idx] if ch_idx < len(self.channel_names) else f'Ch{ch_idx+1}'
            for feat_name in PSD_FEATURES:
                self.feature_names.append(f'{ch_name}_{feat_name}')
        
        # Band power features
        for ch_idx in range(n_channels):
            ch_name = self.channel_names[ch_idx] if ch_idx < len(self.channel_names) else f'Ch{ch_idx+1}'
            
            # Absolute band powers
            for band_key in FREQUENCY_BANDS.keys():
                band_name = FREQUENCY_BANDS[band_key]['name']
                self.feature_names.append(f'{ch_name}_{band_name}_Power')
            
            # Relative band powers
            for band_key in FREQUENCY_BANDS.keys():
                band_name = FREQUENCY_BANDS[band_key]['name']
                self.feature_names.append(f'{ch_name}_{band_name}_RelPower')
            
            # Band ratios
            self.feature_names.append(f'{ch_name}_Theta_Alpha_Ratio')
            self.feature_names.append(f'{ch_name}_Beta_Alpha_Ratio')
            self.feature_names.append(f'{ch_name}_Gamma_Beta_Ratio')
        
        # Hjorth features
        for ch_idx in range(n_channels):
            ch_name = self.channel_names[ch_idx] if ch_idx < len(self.channel_names) else f'Ch{ch_idx+1}'
            for feat_name in HJORTH_FEATURES:
                self.feature_names.append(f'{ch_name}_Hjorth_{feat_name}')
        
        # AR features
        ar_order = 6
        for ch_idx in range(n_channels):
            ch_name = self.channel_names[ch_idx] if ch_idx < len(self.channel_names) else f'Ch{ch_idx+1}'
            for ar_coeff in range(ar_order):
                self.feature_names.append(f'{ch_name}_AR_Coeff_{ar_coeff+1}')
    
    def _extract_statistical_features(self, data):
        """Extract basic statistical features per channel"""
        features = []
        
        for ch in range(data.shape[0]):
            ch_data = data[ch]
            
            # Basic statistics
            features.append(np.mean(ch_data))           # Mean
            features.append(np.std(ch_data))            # Standard deviation
            features.append(np.var(ch_data))            # Variance
            features.append(skew(ch_data))              # Skewness
            features.append(kurtosis(ch_data))          # Kurtosis
            features.append(np.sqrt(np.mean(ch_data**2))) # RMS
            features.append(np.max(ch_data) - np.min(ch_data)) # Peak-to-peak
            
        return features
    
    def _extract_psd_features(self, data):
        """Extract Power Spectral Density features"""
        features = []
        
        for ch in range(data.shape[0]):
            ch_data = data[ch]
            
            # Compute PSD using Welch's method
            freqs, psd = signal.welch(ch_data, fs=self.sfreq, nperseg=min(256, len(ch_data)//4))
            
            # Limit to relevant frequency range (0.5-50 Hz)
            freq_mask = (freqs >= 0.5) & (freqs <= 50)
            freqs = freqs[freq_mask]
            psd = psd[freq_mask]
            
            # PSD statistics
            features.append(np.mean(psd))               # Mean PSD
            features.append(np.std(psd))                # PSD variability
            features.append(np.max(psd))                # Peak PSD
            features.append(freqs[np.argmax(psd)])      # Dominant frequency
            
            # Spectral measures
            total_power = np.trapz(psd, freqs)
            features.append(total_power)               # Total power
            
            # Spectral entropy
            psd_norm = psd / np.sum(psd)
            spectral_entropy = -np.sum(psd_norm * np.log2(psd_norm + 1e-12))
            features.append(spectral_entropy)
            
        return features
    
    def _extract_band_power_features(self, data):
        """Extract power in specific frequency bands"""
        features = []
        
        for ch in range(data.shape[0]):
            ch_data = data[ch]
            
            # Compute PSD
            freqs, psd = signal.welch(ch_data, fs=self.sfreq, nperseg=min(256, len(ch_data)//4))
            
            # Calculate power in each band
            band_powers = {}
            for band_key, band_info in FREQUENCY_BANDS.items():
                low_freq, high_freq = band_info['range']
                band_mask = (freqs >= low_freq) & (freqs <= high_freq)
                band_power = np.trapz(psd[band_mask], freqs[band_mask])
                band_powers[band_key] = band_power
                features.append(band_power)  # Absolute power
            
            # Total power
            total_power = sum(band_powers.values())
            
            # Relative power (normalized by total power)
            for band_key in FREQUENCY_BANDS.keys():
                rel_power = band_powers[band_key] / (total_power + 1e-12)
                features.append(rel_power)
            
            # Band power ratios (commonly used in EEG analysis)
            features.append(band_powers['theta'] / (band_powers['alpha'] + 1e-12))  # Theta/Alpha
            features.append(band_powers['beta'] / (band_powers['alpha'] + 1e-12))   # Beta/Alpha
            features.append(band_powers['gamma'] / (band_powers['beta'] + 1e-12))   # Gamma/Beta
            
        return features
    
    def _extract_hjorth_features(self, data):
        """Extract Hjorth parameters (Activity, Mobility, Complexity)"""
        features = []
        
        for ch in range(data.shape[0]):
            ch_data = data[ch]
            
            # First and second derivatives
            diff1 = np.diff(ch_data)
            diff2 = np.diff(diff1)
            
            # Hjorth Activity (variance of signal)
            activity = np.var(ch_data)
            
            # Hjorth Mobility (standard deviation of first derivative / standard deviation of signal)
            mobility = np.std(diff1) / (np.std(ch_data) + 1e-12)
            
            # Hjorth Complexity (mobility of first derivative / mobility of signal)
            mobility_diff1 = np.std(diff2) / (np.std(diff1) + 1e-12)
            complexity = mobility_diff1 / (mobility + 1e-12)
            
            features.extend([activity, mobility, complexity])
            
        return features
    
    def _extract_ar_features(self, data, order=6):
        """Extract Autoregressive model coefficients"""
        features = []
        
        for ch in range(data.shape[0]):
            ch_data = data[ch]
            
            try:
                # Fit AR model using Yule-Walker method
                ar_coeffs = self._fit_ar_model(ch_data, order)
                features.extend(ar_coeffs)
            except:
                # If AR fitting fails, use zeros
                features.extend([0.0] * order)
                
        return features
    
    def _fit_ar_model(self, data, order):
        """Fit AR model using Yule-Walker equations"""
        # Remove DC component
        data_centered = data - np.mean(data)
        
        # Compute autocorrelation
        autocorr = np.correlate(data_centered, data_centered, mode='full')
        autocorr = autocorr[autocorr.size // 2:]
        autocorr = autocorr / autocorr[0]  # Normalize
        
        # Solve Yule-Walker equations
        if len(autocorr) > order:
            R = autocorr[:order]
            r = autocorr[1:order+1]
            
            # Create autocorrelation matrix
            R_matrix = np.zeros((order, order))
            for i in range(order):
                for j in range(order):
                    R_matrix[i, j] = autocorr[abs(i - j)]
            
            try:
                # Solve for AR coefficients
                ar_coeffs = np.linalg.solve(R_matrix, r)
                return ar_coeffs.tolist()
            except:
                return [0.0] * order
        else:
            return [0.0] * order

def truncate_trials_to_duration(X, original_duration, target_duration, sfreq):
    """
    Truncate trials to the specified duration
    
    Parameters:
    X: EEG data (trials x channels x time_points)
    original_duration: Original trial duration in seconds
    target_duration: Target trial duration in seconds
    sfreq: Sampling frequency in Hz
    
    Returns:
    X_truncated: Truncated EEG data
    """
    n_trials, n_channels, n_times = X.shape
    
    # Calculate number of samples for target duration
    target_samples = int(target_duration * sfreq)
    
    if target_samples > n_times:
        print(f"Warning: Target duration {target_duration}s requires {target_samples} samples, "
              f"but data only has {n_times} samples. Using all available data.")
        return X
    
    # Truncate to target duration
    X_truncated = X[:, :, :target_samples]
    
    print(f"Truncated trials from {original_duration}s ({n_times} samples) to "
          f"{target_duration}s ({target_samples} samples)")
    
    return X_truncated

def load_all_subjects_data(subject_ids):
    """
    Load data for all subjects and combine into global dataset
    """
    print(f"Loading data for subjects: {subject_ids}")
    print(f"Will use first {TRIAL_DURATION_SECONDS} seconds of each {ORIGINAL_TRIAL_DURATION}-second trial")
    
    all_X_train = []
    all_y_train = []
    all_X_test = []
    all_y_test = []
    all_subject_train_ids = []
    all_subject_test_ids = []
    
    for subject_id in subject_ids:
        print(f"\n--- Loading {subject_id} ---")
        
        try:
            # Load training data
            rest_train_file = f'training_data/inner_vs_random/{subject_id}-rest-train.npy'
            inner_train_file = f'training_data/inner_vs_random/{subject_id}-inner-train.npy'
            
            rest_train_data = np.load(rest_train_file)
            inner_train_data = np.load(inner_train_file)
            
            print(f"  Train - Rest: {rest_train_data.shape}, Inner: {inner_train_data.shape}")
            
            # Load test data
            rest_test_file = f'training_data/inner_vs_random/{subject_id}-rest-test.npy'
            inner_test_file = f'training_data/inner_vs_random/{subject_id}-inner-test.npy'
            
            rest_test_data = np.load(rest_test_file)
            inner_test_data = np.load(inner_test_file)
            
            print(f"  Test  - Rest: {rest_test_data.shape}, Inner: {inner_test_data.shape}")
            
            # Determine sampling frequency from data shape
            sfreq = int(rest_train_data.shape[2] / ORIGINAL_TRIAL_DURATION)
            print(f"  Sampling frequency: {sfreq} Hz")
            
            # Truncate trials to target duration
            rest_train_data = truncate_trials_to_duration(rest_train_data, ORIGINAL_TRIAL_DURATION, 
                                                         TRIAL_DURATION_SECONDS, sfreq)
            inner_train_data = truncate_trials_to_duration(inner_train_data, ORIGINAL_TRIAL_DURATION, 
                                                          TRIAL_DURATION_SECONDS, sfreq)
            rest_test_data = truncate_trials_to_duration(rest_test_data, ORIGINAL_TRIAL_DURATION, 
                                                        TRIAL_DURATION_SECONDS, sfreq)
            inner_test_data = truncate_trials_to_duration(inner_test_data, ORIGINAL_TRIAL_DURATION, 
                                                         TRIAL_DURATION_SECONDS, sfreq)
            
            # Combine training data for this subject
            X_train_subj = np.concatenate([rest_train_data, inner_train_data], axis=0)
            y_train_subj = np.concatenate([
                np.zeros(len(rest_train_data)),
                np.ones(len(inner_train_data))
            ])
            
            # Combine test data for this subject
            X_test_subj = np.concatenate([rest_test_data, inner_test_data], axis=0)
            y_test_subj = np.concatenate([
                np.zeros(len(rest_test_data)),
                np.ones(len(inner_test_data))
            ])
            
            # Preprocess this subject's data
            X_train_subj, X_test_subj = preprocess_subject_data(X_train_subj, X_test_subj, subject_id)
            
            # Add to global datasets
            all_X_train.append(X_train_subj)
            all_y_train.append(y_train_subj.astype(int))
            all_X_test.append(X_test_subj)
            all_y_test.append(y_test_subj.astype(int))
            
            # Keep track of subject IDs for each trial
            all_subject_train_ids.extend([subject_id] * len(X_train_subj))
            all_subject_test_ids.extend([subject_id] * len(X_test_subj))
            
        except Exception as e:
            print(f"  Error loading {subject_id}: {e}")
            continue
    
    if not all_X_train:
        print("No subjects loaded successfully!")
        return None, None, None, None, None, None
    
    # Combine all subjects
    X_train_global = np.concatenate(all_X_train, axis=0)
    y_train_global = np.concatenate(all_y_train, axis=0)
    X_test_global = np.concatenate(all_X_test, axis=0)
    y_test_global = np.concatenate(all_y_test, axis=0)
    
    print(f"\n{'='*60}")
    print(f"GLOBAL DATASET SUMMARY:")
    print(f"Trial duration: {TRIAL_DURATION_SECONDS} seconds")
    print(f"Training data shape: {X_train_global.shape}")
    print(f"Test data shape: {X_test_global.shape}")
    print(f"Training class distribution: {CLASS_NAMES[0]}={np.sum(y_train_global==0)}, {CLASS_NAMES[1]}={np.sum(y_train_global==1)}")
    print(f"Test class distribution: {CLASS_NAMES[0]}={np.sum(y_test_global==0)}, {CLASS_NAMES[1]}={np.sum(y_test_global==1)}")
    print(f"Total subjects: {len(subject_ids)}")
    print(f"Total training trials: {len(X_train_global)}")
    print(f"Total test trials: {len(X_test_global)}")
    print(f"{'='*60}")
    
    return X_train_global, y_train_global, X_test_global, y_test_global, all_subject_train_ids, all_subject_test_ids

def preprocess_subject_data(X_train, X_test, subject_id):
    """
    Preprocess data for a single subject
    """
    # Handle NaN and Inf values
    if np.isnan(X_train).any() or np.isinf(X_train).any():
        print(f"    Warning: Found NaN or Inf values in {subject_id} training data, replacing with zeros")
        X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
    
    if np.isnan(X_test).any() or np.isinf(X_test).any():
        print(f"    Warning: Found NaN or Inf values in {subject_id} test data, replacing with zeros")
        X_test = np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Normalize each trial
    for trial in range(X_train.shape[0]):
        trial_data = X_train[trial]
        mean_val = np.mean(trial_data, axis=1, keepdims=True)
        std_val = np.std(trial_data, axis=1, keepdims=True)
        X_train[trial] = (trial_data - mean_val) / (std_val + 1e-8)
    
    for trial in range(X_test.shape[0]):
        trial_data = X_test[trial]
        mean_val = np.mean(trial_data, axis=1, keepdims=True)
        std_val = np.std(trial_data, axis=1, keepdims=True)
        X_test[trial] = (trial_data - mean_val) / (std_val + 1e-8)
    
    return X_train, X_test

def evaluate_global_model(X_train, y_train, X_test, y_test, subject_train_ids, subject_test_ids, sfreq=500):
    """
    Evaluate global classifier using simple features
    """
    print(f"\nEvaluating Global Model...")
    print(f"Training data shape: {X_train.shape}")
    print(f"Test data shape: {X_test.shape}")
    print(f"Sampling frequency: {sfreq} Hz")
    print(f"Trial duration: {TRIAL_DURATION_SECONDS} seconds")
    
    # Extract features from training data
    feature_extractor = SimpleEEGFeatures(sfreq=sfreq, channel_names=CHANNEL_NAMES)
    print("\nExtracting training features...")
    train_features = feature_extractor.extract_features(X_train)
    
    print("\nExtracting test features...")
    test_features = feature_extractor.extract_features(X_test)
    
    # Check for invalid features
    train_features = np.nan_to_num(train_features, nan=0.0, posinf=0.0, neginf=0.0)
    test_features = np.nan_to_num(test_features, nan=0.0, posinf=0.0, neginf=0.0)
    
    print(f"Training feature matrix shape: {train_features.shape}")
    print(f"Test feature matrix shape: {test_features.shape}")
    print(f"Feature statistics: mean={np.mean(train_features):.3f}, std={np.std(train_features):.3f}")
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(train_features)
    X_test_scaled = scaler.transform(test_features)
    
    # Test different feature selection strategies
    feature_configs = [
        ('Best 20 Features', 20),
        ('Best 50 Features', 50),
        # ('Best 100 Features', 100),
        # ('Best 200 Features', 200),
        # ('All Features', None),
    ]
    
    classifiers = {
        'LDA': LinearDiscriminantAnalysis(),
        'SVM (RBF)': SVC(kernel='rbf', C=1.0, gamma='scale'),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    }
    
    best_score = 0
    best_config = None
    all_results = []
    
    for feat_name, n_features in feature_configs:
        print(f"\n--- Testing {feat_name} ---")
        
        # Feature selection
        if n_features is not None:
            if n_features >= X_train_scaled.shape[1]:
                print(f"Requested {n_features} features, but only {X_train_scaled.shape[1]} available. Using all.")
                X_train_selected = X_train_scaled
                X_test_selected = X_test_scaled
            else:
                selector = SelectKBest(f_classif, k=n_features)
                X_train_selected = selector.fit_transform(X_train_scaled, y_train)
                X_test_selected = selector.transform(X_test_scaled)
        else:
            X_train_selected = X_train_scaled
            X_test_selected = X_test_scaled
            
        print(f"Using {X_train_selected.shape[1]} features")
        
        for clf_name, clf in classifiers.items():
            try:
                # Cross-validation on training data
                cv_scores = cross_val_score(clf, X_train_selected, y_train, cv=5)
                
                # Train and test
                clf.fit(X_train_selected, y_train)
                y_pred = clf.predict(X_test_selected)
                
                test_acc = accuracy_score(y_test, y_pred)
                balanced_acc = balanced_accuracy_score(y_test, y_pred)
                
                print(f"  {clf_name:15} - CV: {np.mean(cv_scores):.3f} ± {np.std(cv_scores):.3f}, "
                      f"Test: {test_acc:.3f}, Balanced: {balanced_acc:.3f}")
                
                # Store results
                result = {
                    'feature_config': feat_name,
                    'n_features': n_features if n_features is not None else X_train_selected.shape[1],
                    'classifier': clf,
                    'clf_name': clf_name,
                    'cv_mean': np.mean(cv_scores),
                    'cv_std': np.std(cv_scores),
                    'test_acc': test_acc,
                    'balanced_acc': balanced_acc,
                    'y_pred': y_pred,
                    'y_test': y_test,
                    'cv_scores': cv_scores,
                    'feature_extractor': feature_extractor,
                    'selector': selector if n_features is not None and n_features < X_train_scaled.shape[1] else None
                }
                all_results.append(result)
                
                # Track best configuration
                if balanced_acc > best_score:
                    best_score = balanced_acc
                    best_config = result
                    
            except Exception as e:
                print(f"  {clf_name:15} - Error: {e}")
    
    if best_config:
        print(f"\n{'='*60}")
        print(f"BEST GLOBAL MODEL CONFIGURATION:")
        print(f"Features: {best_config['feature_config']}")
        print(f"Classifier: {best_config['clf_name']}")
        print(f"CV Score: {best_config['cv_mean']:.3f} ± {best_config['cv_std']:.3f}")
        print(f"Test Accuracy: {best_config['test_acc']:.3f}")
        print(f"Balanced Accuracy: {best_config['balanced_acc']:.3f}")
        print(f"{'='*60}")
        
        # Classification report
        print("\nGlobal Model Classification Report:")
        print(classification_report(best_config['y_test'], best_config['y_pred'], 
                                  target_names=CLASS_NAMES))
        
        # Analyze per-subject performance
        analyze_per_subject_performance(best_config['y_test'], best_config['y_pred'], 
                                      subject_test_ids, SUBJECT_IDS)
        
        # Save and show confusion matrix
        cm = confusion_matrix(best_config['y_test'], best_config['y_pred'])
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='viridis', 
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
        plt.title(f'Global Model Confusion Matrix (Subjects {SUBJECT_IDS[0]}-{SUBJECT_IDS[-1]})\n'
                 f'{best_config["clf_name"]} - Accuracy: {best_config["test_acc"]:.3f}\n'
                 f'Trial Duration: {TRIAL_DURATION_SECONDS}s')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        
        # Save confusion matrix
        confusion_path = os.path.join(RESULTS_DIR, f'confusion_matrix_global_{TRIAL_DURATION_SECONDS}s.png')
        plt.savefig(confusion_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to: {confusion_path}")
        plt.show()
        
        return best_config, train_features, all_results
    else:
        print("No successful configurations found!")
        return None, train_features, all_results

def analyze_per_subject_performance(y_test, y_pred, subject_test_ids, subject_ids):
    """
    Analyze performance per individual subject
    """
    print(f"\n{'='*50}")
    print("PER-SUBJECT PERFORMANCE ANALYSIS:")
    print(f"{'='*50}")
    
    per_subject_results = []
    
    for subject_id in subject_ids:
        # Get indices for this subject
        subject_mask = [sid == subject_id for sid in subject_test_ids]
        
        if not any(subject_mask):
            print(f"{subject_id}: No test data")
            continue
            
        y_test_subj = np.array(y_test)[subject_mask]
        y_pred_subj = np.array(y_pred)[subject_mask]
        
        # Calculate metrics
        acc = accuracy_score(y_test_subj, y_pred_subj)
        balanced_acc = balanced_accuracy_score(y_test_subj, y_pred_subj)
        
        # Class distribution
        rest_count = np.sum(y_test_subj == 0)
        inner_count = np.sum(y_test_subj == 1)
        total_count = len(y_test_subj)
        
        print(f"{subject_id}: Acc={acc:.3f}, Balanced={balanced_acc:.3f}, "
              f"Trials={total_count} ({rest_count} Rest, {inner_count} Inner)")
        
        per_subject_results.append({
            'subject': subject_id,
            'accuracy': acc,
            'balanced_accuracy': balanced_acc,
            'total_trials': total_count,
            'rest_trials': rest_count,
            'inner_trials': inner_count
        })
    
    # Plot per-subject performance
    subjects = [r['subject'] for r in per_subject_results]
    accuracies = [r['balanced_accuracy'] for r in per_subject_results]
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(subjects, accuracies, color='skyblue', alpha=0.7)
    plt.axhline(y=0.5, color='red', linestyle='--', alpha=0.7, label='Chance Level')
    plt.ylabel('Balanced Accuracy')
    plt.xlabel('Subject')
    plt.title(f'Global Model Performance per Subject (Trial Duration: {TRIAL_DURATION_SECONDS}s)')
    plt.ylim([0, 1])
    plt.legend()
    
    # Add value labels on bars
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                f'{acc:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    
    # Save plot
    subject_perf_path = os.path.join(RESULTS_DIR, f'per_subject_performance_{TRIAL_DURATION_SECONDS}s.png')
    plt.savefig(subject_perf_path, dpi=300, bbox_inches='tight')
    print(f"Per-subject performance plot saved to: {subject_perf_path}")
    plt.show()
    
    return per_subject_results

def plot_feature_importance(features, y, feature_extractor, top_n=20):
    """
    Plot most important features with proper names and save to file
    """
    # Calculate feature importance using F-statistic
    selector = SelectKBest(f_classif, k='all')
    selector.fit(features, y)
    
    # Get F-scores
    f_scores = selector.scores_
    
    # Get feature names
    feature_names = feature_extractor.feature_names
    
    # Ensure we have enough feature names
    if len(feature_names) < len(f_scores):
        print(f"Warning: Only {len(feature_names)} feature names for {len(f_scores)} features")
        # Add generic names for missing features
        for i in range(len(feature_names), len(f_scores)):
            feature_names.append(f'Feature_{i}')
    
    # Get top features
    top_indices = np.argsort(f_scores)[-top_n:]
    top_scores = f_scores[top_indices]
    top_names = [feature_names[i] for i in top_indices]
    
    # Plot
    plt.figure(figsize=(12, 10))
    plt.barh(range(top_n), top_scores)
    plt.yticks(range(top_n), top_names, fontsize=9)
    plt.xlabel('F-score')
    plt.title(f'Top {top_n} Most Important Features - Global Model ({SUBJECT_IDS[0]}-{SUBJECT_IDS[-1]})\n'
             f'Trial Duration: {TRIAL_DURATION_SECONDS}s')
    plt.tight_layout()
    
    # Save plot
    feature_plot_path = os.path.join(RESULTS_DIR, f'feature_importance_global_{TRIAL_DURATION_SECONDS}s.png')
    plt.savefig(feature_plot_path, dpi=300, bbox_inches='tight')
    print(f"Feature importance plot saved to: {feature_plot_path}")
    plt.show()
    
    # Save feature importance to text file
    feature_text_path = os.path.join(RESULTS_DIR, f'feature_importance_global_{TRIAL_DURATION_SECONDS}s.txt')
    with open(feature_text_path, 'w') as f:
        f.write(f"Top {top_n} Most Important Features - Global Model ({SUBJECT_IDS[0]}-{SUBJECT_IDS[-1]})\n")
        f.write(f"Trial Duration: {TRIAL_DURATION_SECONDS} seconds\n")
        f.write("=" * 60 + "\n")
        
        for i, (name, score) in enumerate(zip(top_names, top_scores)):
            f.write(f"{i+1:2d}. {name:<35} F-score: {score:.6f}\n")
    
    print(f"Feature importance saved to: {feature_text_path}")
    
    # Print top features
    print(f"\nTop {top_n} Most Important Features:")
    print("-" * 50)
    for i, (name, score) in enumerate(zip(top_names, top_scores)):
        print(f"{i+1:2d}. {name:<35} F-score: {score:.3f}")
    
    return top_names, top_scores

def analyze_channel_contributions(features, y, feature_extractor, top_n=15):
    """
    Analyze which channels contribute most to classification and save results
    """
    # Calculate feature importance
    selector = SelectKBest(f_classif, k='all')
    selector.fit(features, y)
    f_scores = selector.scores_
    
    # Group features by channel
    channel_scores = {}
    for i, feature_name in enumerate(feature_extractor.feature_names):
        if i < len(f_scores):
            channel = feature_name.split('_')[0]  # Extract channel name
            if channel not in channel_scores:
                channel_scores[channel] = []
            channel_scores[channel].append(f_scores[i])
    
    # Calculate mean F-score per channel
    channel_mean_scores = {}
    for channel, scores in channel_scores.items():
        channel_mean_scores[channel] = np.mean(scores)
    
    # Sort channels by importance
    sorted_channels = sorted(channel_mean_scores.items(), key=lambda x: x[1], reverse=True)
    
    # Plot top channels
    top_channels = sorted_channels[:top_n]
    channels, scores = zip(*top_channels)
    
    plt.figure(figsize=(12, 8))
    plt.bar(range(len(channels)), scores)
    plt.xticks(range(len(channels)), channels, rotation=45)
    plt.xlabel('EEG Channel')
    plt.ylabel('Mean F-score')
    plt.title(f'Top {top_n} Most Important Channels - Global Model ({SUBJECT_IDS[0]}-{SUBJECT_IDS[-1]})\n'
             f'Trial Duration: {TRIAL_DURATION_SECONDS}s')
    plt.tight_layout()
    
    # Save plot
    channel_plot_path = os.path.join(RESULTS_DIR, f'channel_importance_global_{TRIAL_DURATION_SECONDS}s.png')
    plt.savefig(channel_plot_path, dpi=300, bbox_inches='tight')
    print(f"Channel importance plot saved to: {channel_plot_path}")
    plt.show()
    
    # Save channel importance to text file
    channel_text_path = os.path.join(RESULTS_DIR, f'channel_importance_global_{TRIAL_DURATION_SECONDS}s.txt')
    with open(channel_text_path, 'w') as f:
        f.write(f"Channel Importance Rankings - Global Model ({SUBJECT_IDS[0]}-{SUBJECT_IDS[-1]})\n")
        f.write(f"Trial Duration: {TRIAL_DURATION_SECONDS} seconds\n")
        f.write("=" * 50 + "\n")
        
        for i, (channel, score) in enumerate(sorted_channels):
            f.write(f"{i+1:2d}. {channel:<10} Mean F-score: {score:.6f}\n")
    
    print(f"Channel importance saved to: {channel_text_path}")
    
    # Print channel rankings
    print(f"\nChannel Importance Rankings:")
    print("-" * 40)
    for i, (channel, score) in enumerate(sorted_channels[:top_n]):
        print(f"{i+1:2d}. {channel:<10} Mean F-score: {score:.3f}")
    
    return sorted_channels

def save_comprehensive_results(best_config, all_results, per_subject_results, chance_level):
    """
    Save comprehensive results to multiple text files
    """
    
    # 1. Main summary file
    summary_path = os.path.join(RESULTS_DIR, f'global_model_summary_{TRIAL_DURATION_SECONDS}s.txt')
    with open(summary_path, 'w') as f:
        f.write(f"Global EEG Classification Model - Subjects {SUBJECT_IDS[0]} to {SUBJECT_IDS[-1]}\n")
        f.write(f"Trial Duration: {TRIAL_DURATION_SECONDS} seconds (from {ORIGINAL_TRIAL_DURATION}s original)\n")
        f.write("=" * 70 + "\n\n")
        
        if best_config:
            f.write("BEST GLOBAL MODEL CONFIGURATION:\n")
            f.write("-" * 35 + "\n")
            f.write(f"Method: Simple Features + {best_config['clf_name']}\n")
            f.write(f"Feature Selection: {best_config['feature_config']}\n")
            f.write(f"Number of Features: {best_config['n_features']}\n")
            f.write(f"Cross-Validation Score: {best_config['cv_mean']:.4f} ± {best_config['cv_std']:.4f}\n")
            f.write(f"Test Accuracy: {best_config['test_acc']:.4f}\n")
            f.write(f"Balanced Accuracy: {best_config['balanced_acc']:.4f}\n")
            f.write(f"Chance Level: {chance_level:.4f}\n")
            
            improvement = (best_config['balanced_acc'] - 0.5) / 0.5 * 100
            f.write(f"Improvement over chance: {improvement:.1f}%\n\n")
            
            f.write("CLASSIFICATION REPORT:\n")
            f.write("-" * 20 + "\n")
            from sklearn.metrics import classification_report
            report = classification_report(best_config['y_test'], best_config['y_pred'], 
                                         target_names=CLASS_NAMES)
            f.write(report)
            f.write("\n")
            
            f.write("CONFUSION MATRIX:\n")
            f.write("-" * 16 + "\n")
            cm = confusion_matrix(best_config['y_test'], best_config['y_pred'])
            f.write(f"True\\Predicted  {CLASS_NAMES[0]:<8} {CLASS_NAMES[1]:<8}\n")
            f.write(f"{CLASS_NAMES[0]:<13}  {cm[0,0]:<8} {cm[0,1]:<8}\n")
            f.write(f"{CLASS_NAMES[1]:<13}  {cm[1,0]:<8} {cm[1,1]:<8}\n\n")
        else:
            f.write("ANALYSIS FAILED:\n")
            f.write("-" * 16 + "\n")
            f.write("No successful configurations found!\n\n")
        
        # Per-subject performance
        f.write("PER-SUBJECT PERFORMANCE:\n")
        f.write("-" * 24 + "\n")
        f.write(f"{'Subject':<8} {'Accuracy':<10} {'Balanced':<10} {'Trials':<8} {'Rest':<6} {'Inner':<6}\n")
        f.write("-" * 60 + "\n")
        for result in per_subject_results:
            f.write(f"{result['subject']:<8} {result['accuracy']:<10.3f} {result['balanced_accuracy']:<10.3f} "
                   f"{result['total_trials']:<8} {result['rest_trials']:<6} {result['inner_trials']:<6}\n")
    
    # 2. Detailed results file
    detailed_path = os.path.join(RESULTS_DIR, f'all_model_results_{TRIAL_DURATION_SECONDS}s.txt')
    with open(detailed_path, 'w') as f:
        f.write(f"Complete Model Evaluation Results - Global Model\n")
        f.write(f"Subjects: {SUBJECT_IDS[0]} to {SUBJECT_IDS[-1]}\n")
        f.write(f"Trial Duration: {TRIAL_DURATION_SECONDS} seconds\n")
        f.write("=" * 60 + "\n\n")
        
        f.write(f"{'Feature Config':<20} {'Classifier':<15} {'CV Score':<12} {'Test Acc':<10} {'Balanced':<10}\n")
        f.write("-" * 80 + "\n")
        
        for result in all_results:
            f.write(f"{result['feature_config']:<20} {result['clf_name']:<15} "
                   f"{result['cv_mean']:.3f}±{result['cv_std']:.3f}  "
                   f"{result['test_acc']:<10.3f} {result['balanced_acc']:<10.3f}\n")
    
    # 3. Per-subject detailed results
    subject_detail_path = os.path.join(RESULTS_DIR, f'per_subject_detailed_{TRIAL_DURATION_SECONDS}s.txt')
    with open(subject_detail_path, 'w') as f:
        f.write(f"Per-Subject Detailed Performance - Global Model\n")
        f.write(f"Subjects: {SUBJECT_IDS[0]} to {SUBJECT_IDS[-1]}\n")
        f.write(f"Trial Duration: {TRIAL_DURATION_SECONDS} seconds\n")
        f.write("=" * 50 + "\n\n")
        
        total_trials = sum(r['total_trials'] for r in per_subject_results)
        mean_accuracy = np.mean([r['accuracy'] for r in per_subject_results])
        mean_balanced = np.mean([r['balanced_accuracy'] for r in per_subject_results])
        std_accuracy = np.std([r['accuracy'] for r in per_subject_results])
        std_balanced = np.std([r['balanced_accuracy'] for r in per_subject_results])
        
        f.write("SUMMARY STATISTICS:\n")
        f.write("-" * 19 + "\n")
        f.write(f"Total subjects: {len(per_subject_results)}\n")
        f.write(f"Total test trials: {total_trials}\n")
        f.write(f"Mean accuracy: {mean_accuracy:.3f} ± {std_accuracy:.3f}\n")
        f.write(f"Mean balanced accuracy: {mean_balanced:.3f} ± {std_balanced:.3f}\n\n")
        
        f.write("INDIVIDUAL SUBJECT RESULTS:\n")
        f.write("-" * 28 + "\n")
        for result in per_subject_results:
            f.write(f"Subject {result['subject']}:\n")
            f.write(f"  Accuracy: {result['accuracy']:.4f}\n")
            f.write(f"  Balanced Accuracy: {result['balanced_accuracy']:.4f}\n")
            f.write(f"  Total trials: {result['total_trials']}\n")
            f.write(f"  Class distribution: {result['rest_trials']} Rest, {result['inner_trials']} Inner\n")
            f.write(f"  Improvement over chance: {((result['balanced_accuracy'] - 0.5) / 0.5 * 100):.1f}%\n\n")
    
    print(f"Comprehensive results saved:")
    print(f"  Main summary: {summary_path}")
    print(f"  All results: {detailed_path}")
    print(f"  Per-subject details: {subject_detail_path}")

def main():
    print(f"Global EEG Classification Model")
    print(f"Subjects: {SUBJECT_IDS[0]} to {SUBJECT_IDS[-1]}")
    print(f"Trial Duration: {TRIAL_DURATION_SECONDS} seconds (from {ORIGINAL_TRIAL_DURATION}s original)")
    print("="*60)
    print(f"Results will be saved to: {RESULTS_DIR}/")
    
    # Load data for all subjects
    data_result = load_all_subjects_data(SUBJECT_IDS)
    if data_result[0] is None:
        print("Failed to load data. Check file paths and subject IDs.")
        return
    
    X_train, y_train, X_test, y_test, subject_train_ids, subject_test_ids = data_result
    
    # Validate channel count
    n_channels = X_train.shape[1]
    if n_channels != len(CHANNEL_NAMES):
        print(f"Warning: Data has {n_channels} channels but {len(CHANNEL_NAMES)} channel names provided")
        print("Using available channel names and generic names for remaining channels")
    
    # Calculate chance level
    chance_level = max(np.mean(y_train), 1 - np.mean(y_train))
    print(f"Global chance level: {chance_level:.3f}")
    
    # Determine sampling frequency
    sfreq = int(X_train.shape[2] / TRIAL_DURATION_SECONDS)
    print(f"Sampling frequency: {sfreq} Hz")
    
    # Evaluate global model
    result = evaluate_global_model(X_train, y_train, X_test, y_test, 
                                 subject_train_ids, subject_test_ids, sfreq=sfreq)
    
    if result[0] is None:
        print("Global model evaluation failed!")
        return
    
    best_config, features, all_results = result
    
    # Get per-subject results from the analysis function
    per_subject_results = analyze_per_subject_performance(best_config['y_test'], best_config['y_pred'],
                                                        subject_test_ids, SUBJECT_IDS)
    
    # Plot and save feature importance
    print("\nAnalyzing and saving feature importance...")
    top_features, top_scores = plot_feature_importance(features, y_train, best_config['feature_extractor'])
    
    # Analyze and save channel contributions
    print("\nAnalyzing and saving channel contributions...")
    sorted_channels = analyze_channel_contributions(features, y_train, best_config['feature_extractor'])
    
    # Save comprehensive results
    print("\nSaving comprehensive results...")
    save_comprehensive_results(best_config, all_results, per_subject_results, chance_level)
    
    # Console summary
    print(f"\n{'='*60}")
    print(f"FINAL GLOBAL MODEL SUMMARY")
    print(f"Subjects: {SUBJECT_IDS[0]} to {SUBJECT_IDS[-1]}")
    print(f"Trial Duration: {TRIAL_DURATION_SECONDS} seconds")
    print(f"Method: Simple Features + {best_config['clf_name']}")
    print(f"Feature Selection: {best_config['feature_config']}")
    print(f"Test Accuracy: {best_config['test_acc']:.3f}")
    print(f"Balanced Accuracy: {best_config['balanced_acc']:.3f}")
    print(f"Chance Level: {chance_level:.3f}")
    improvement = (best_config['balanced_acc'] - 0.5) / 0.5 * 100
    print(f"Improvement over chance: {improvement:.1f}%")
    print(f"Total test trials: {len(y_test)}")
    print(f"Total subjects: {len(SUBJECT_IDS)}")
    
    # Per-subject summary
    per_subj_accs = [r['balanced_accuracy'] for r in per_subject_results]
    print(f"Per-subject performance: {np.mean(per_subj_accs):.3f} ± {np.std(per_subj_accs):.3f}")
    print(f"{'='*60}")
    
    print(f"\nAll results saved to directory: {RESULTS_DIR}/")
    print("Files created:")
    print(f"  - confusion_matrix_global_{TRIAL_DURATION_SECONDS}s.png")
    print(f"  - per_subject_performance_{TRIAL_DURATION_SECONDS}s.png") 
    print(f"  - feature_importance_global_{TRIAL_DURATION_SECONDS}s.png")
    print(f"  - feature_importance_global_{TRIAL_DURATION_SECONDS}s.txt")
    print(f"  - channel_importance_global_{TRIAL_DURATION_SECONDS}s.png")
    print(f"  - channel_importance_global_{TRIAL_DURATION_SECONDS}s.txt")
    print(f"  - global_model_summary_{TRIAL_DURATION_SECONDS}s.txt")
    print(f"  - all_model_results_{TRIAL_DURATION_SECONDS}s.txt")
    print(f"  - per_subject_detailed_{TRIAL_DURATION_SECONDS}s.txt")
    
    return best_config, features, all_results, per_subject_results

if __name__ == '__main__':
    result = main()