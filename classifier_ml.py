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

# Configuration
SUBJECT_ID = 'P007'  # Change this to analyze different subjects

# Create results directory
RESULTS_DIR = f'results_{SUBJECT_ID}'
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

def load_subject_data(subject_id):
    """
    Load data for a single subject
    """
    rest_file = f'preprocessed_4sv2/classes/{subject_id}-S001-inner-001-random.npy'
    inner_file = f'preprocessed_4sv2/classes/{subject_id}-S001-inner-001-inner.npy'
    
    try:
        # Load data
        rest_data = np.load(rest_file)
        inner_data = np.load(inner_file)
        
        print(f"Loaded {rest_file}: {rest_data.shape}")
        print(f"Loaded {inner_file}: {inner_data.shape}")
        
        # Combine data and create labels
        X = np.concatenate([rest_data, inner_data], axis=0)
        y = np.concatenate([
            np.zeros(len(rest_data)),
            np.ones(len(inner_data))
        ])
        
        # Basic preprocessing
        if np.isnan(X).any() or np.isinf(X).any():
            print("Warning: Found NaN or Inf values, replacing with zeros")
            X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Normalize each trial
        for trial in range(X.shape[0]):
            trial_data = X[trial]
            mean_val = np.mean(trial_data, axis=1, keepdims=True)
            std_val = np.std(trial_data, axis=1, keepdims=True)
            X[trial] = (trial_data - mean_val) / (std_val + 1e-8)
        
        print(f"Final data shape: {X.shape}")
        print(f"Class distribution: {CLASS_NAMES[0]}={np.sum(y==0)}, {CLASS_NAMES[1]}={np.sum(y==1)}")
        
        return X, y.astype(int)
        
    except Exception as e:
        print(f"Error loading data for {subject_id}: {e}")
        return None, None

def evaluate_simple_features_classifier(X, y, sfreq=500):
    """
    Evaluate classifier using simple features
    """
    print(f"\nEvaluating Simple Features classifier...")
    print(f"Data shape: {X.shape}")
    print(f"Sampling frequency: {sfreq} Hz")
    
    # Extract features
    feature_extractor = SimpleEEGFeatures(sfreq=sfreq, channel_names=CHANNEL_NAMES)
    print("\nExtracting features...")
    features = feature_extractor.extract_features(X)
    
    # Check for invalid features
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    
    print(f"Feature matrix shape: {features.shape}")
    print(f"Feature statistics: mean={np.mean(features):.3f}, std={np.std(features):.3f}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        features, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Test different feature selection strategies
    feature_configs = [
        ('Best 10 Features', 10),
        ('Best 20 Features', 20),
        ('Best 50 Features', 50),
        ('Best 100 Features', 100),

    ]
    
    classifiers = {
        'LDA': LinearDiscriminantAnalysis(),
        'SVM (RBF)': SVC(kernel='rbf', C=1.0, gamma='scale'),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    }
    
    best_score = 0
    best_config = None
    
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
                # Cross-validation
                cv_scores = cross_val_score(clf, X_train_selected, y_train, cv=5)
                
                # Train and test
                clf.fit(X_train_selected, y_train)
                y_pred = clf.predict(X_test_selected)
                
                test_acc = accuracy_score(y_test, y_pred)
                balanced_acc = balanced_accuracy_score(y_test, y_pred)
                
                print(f"  {clf_name:15} - CV: {np.mean(cv_scores):.3f} ± {np.std(cv_scores):.3f}, "
                      f"Test: {test_acc:.3f}, Balanced: {balanced_acc:.3f}")
                
                # Track best configuration
                if balanced_acc > best_score:
                    best_score = balanced_acc
                    best_config = {
                        'feature_config': feat_name,
                        'n_features': n_features,
                        'classifier': clf,
                        'clf_name': clf_name,
                        'test_acc': test_acc,
                        'balanced_acc': balanced_acc,
                        'y_pred': y_pred,
                        'y_test': y_test,
                        'cv_scores': cv_scores,
                        'feature_extractor': feature_extractor
                    }
                    
            except Exception as e:
                print(f"  {clf_name:15} - Error: {e}")
    
    if best_config:
        print(f"\n{'='*60}")
        print(f"BEST SIMPLE FEATURES CONFIGURATION:")
        print(f"Features: {best_config['feature_config']}")
        print(f"Classifier: {best_config['clf_name']}")
        print(f"CV Score: {np.mean(best_config['cv_scores']):.3f} ± {np.std(best_config['cv_scores']):.3f}")
        print(f"Test Accuracy: {best_config['test_acc']:.3f}")
        print(f"Balanced Accuracy: {best_config['balanced_acc']:.3f}")
        print(f"{'='*60}")
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(best_config['y_test'], best_config['y_pred'], 
                                  target_names=CLASS_NAMES))
        
        # Save and show confusion matrix
        cm = confusion_matrix(best_config['y_test'], best_config['y_pred'])
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
        plt.title(f'Simple Features Confusion Matrix - Subject {SUBJECT_ID}\n'
                 f'{best_config["clf_name"]} - Accuracy: {best_config["test_acc"]:.3f}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        
        # Save confusion matrix
        confusion_path = os.path.join(RESULTS_DIR, f'confusion_matrix_{SUBJECT_ID}.png')
        plt.savefig(confusion_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to: {confusion_path}")
        plt.show()
        
        return best_config, features
    else:
        print("No successful configurations found!")
        return None, features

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
    plt.title(f'Top {top_n} Most Important Features - Subject {SUBJECT_ID}')
    plt.tight_layout()
    
    # Save plot
    feature_plot_path = os.path.join(RESULTS_DIR, f'feature_importance_{SUBJECT_ID}.png')
    plt.savefig(feature_plot_path, dpi=300, bbox_inches='tight')
    print(f"Feature importance plot saved to: {feature_plot_path}")
    plt.show()
    
    # Save feature importance to text file
    feature_text_path = os.path.join(RESULTS_DIR, f'feature_importance_{SUBJECT_ID}.txt')
    with open(feature_text_path, 'w') as f:
        f.write(f"Top {top_n} Most Important Features - Subject {SUBJECT_ID}\n")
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

def analyze_channel_contributions(features, y, feature_extractor, top_n=10):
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
    
    plt.figure(figsize=(12, 6))
    plt.bar(range(len(channels)), scores)
    plt.xticks(range(len(channels)), channels, rotation=45)
    plt.xlabel('EEG Channel')
    plt.ylabel('Mean F-score')
    plt.title(f'Top {top_n} Most Important Channels - Subject {SUBJECT_ID}')
    plt.tight_layout()
    
    # Save plot
    channel_plot_path = os.path.join(RESULTS_DIR, f'channel_importance_{SUBJECT_ID}.png')
    plt.savefig(channel_plot_path, dpi=300, bbox_inches='tight')
    print(f"Channel importance plot saved to: {channel_plot_path}")
    plt.show()
    
    # Save channel importance to text file
    channel_text_path = os.path.join(RESULTS_DIR, f'channel_importance_{SUBJECT_ID}.txt')
    with open(channel_text_path, 'w') as f:
        f.write(f"Channel Importance Rankings - Subject {SUBJECT_ID}\n")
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

def save_final_summary(best_config, chance_level):
    """
    Save final summary to text file
    """
    summary_path = os.path.join(RESULTS_DIR, f'final_summary_{SUBJECT_ID}.txt')
    
    with open(summary_path, 'w') as f:
        f.write(f"EEG Classification Analysis - Subject {SUBJECT_ID}\n")
        f.write("=" * 60 + "\n")
        
        if best_config:
            f.write("BEST CONFIGURATION RESULTS:\n")
            f.write("-" * 30 + "\n")
            f.write(f"Method: Simple Features + {best_config['clf_name']}\n")
            f.write(f"Feature Selection: {best_config['feature_config']}\n")
            f.write(f"Cross-Validation Score: {np.mean(best_config['cv_scores']):.4f} ± {np.std(best_config['cv_scores']):.4f}\n")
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
            f.write(f"{CLASS_NAMES[1]:<13}  {cm[1,0]:<8} {cm[1,1]:<8}\n")
        else:
            f.write("ANALYSIS FAILED:\n")
            f.write("-" * 16 + "\n")
            f.write("No successful configurations found!\n")
    
    print(f"Final summary saved to: {summary_path}")

def main():
    print(f"Simple Features Analysis for Subject: {SUBJECT_ID}")
    print("="*50)
    print(f"Results will be saved to: {RESULTS_DIR}/")
    
    # Load data
    X, y = load_subject_data(SUBJECT_ID)
    
    if X is None:
        print("Failed to load data. Check file paths and subject ID.")
        return
    
    # Validate channel count
    n_channels = X.shape[1]
    if n_channels != len(CHANNEL_NAMES):
        print(f"Warning: Data has {n_channels} channels but {len(CHANNEL_NAMES)} channel names provided")
        print("Using available channel names and generic names for remaining channels")
    
    # Calculate chance level
    chance_level = max(np.mean(y), 1 - np.mean(y))
    print(f"Chance level: {chance_level:.3f}")
    
    # Determine sampling frequency
    trial_length_seconds = 3
    sfreq = int(X.shape[2] / trial_length_seconds)
    print(f"Estimated sampling frequency: {sfreq} Hz")
    
    # Evaluate classifier
    best_config, features = evaluate_simple_features_classifier(X, y, sfreq=sfreq)
    
    if best_config:
        # Plot and save feature importance
        print("\nAnalyzing and saving feature importance...")
        top_features, top_scores = plot_feature_importance(features, y, best_config['feature_extractor'])
        
        # Analyze and save channel contributions
        print("\nAnalyzing and saving channel contributions...")
        sorted_channels = analyze_channel_contributions(features, y, best_config['feature_extractor'])
        
        # Save final summary
        print("\nSaving final summary...")
        save_final_summary(best_config, chance_level)
        
        # Console summary
        print(f"\n{'='*50}")
        print(f"FINAL SUMMARY FOR SUBJECT {SUBJECT_ID}")
        print(f"Method: Simple Features + {best_config['clf_name']}")
        print(f"Feature Selection: {best_config['feature_config']}")
        print(f"Test Accuracy: {best_config['test_acc']:.3f}")
        print(f"Balanced Accuracy: {best_config['balanced_acc']:.3f}")
        print(f"Chance Level: {chance_level:.3f}")
        improvement = (best_config['balanced_acc'] - 0.5) / 0.5 * 100
        print(f"Improvement over chance: {improvement:.1f}%")
        print(f"{'='*50}")
        
        print(f"\nAll results saved to directory: {RESULTS_DIR}/")
        print("Files created:")
        print(f"  - confusion_matrix_{SUBJECT_ID}.png")
        print(f"  - feature_importance_{SUBJECT_ID}.png")
        print(f"  - feature_importance_{SUBJECT_ID}.txt")
        print(f"  - channel_importance_{SUBJECT_ID}.png")
        print(f"  - channel_importance_{SUBJECT_ID}.txt")
        print(f"  - final_summary_{SUBJECT_ID}.txt")
    
    return best_config, features

if __name__ == '__main__':
    result, features = main()