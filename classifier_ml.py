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

# Configuration
SUBJECT_ID = 'P007'  # Change this to analyze different subjects

class SimpleEEGFeatures:
    """
    Extract simple but effective EEG features for classification
    """
    def __init__(self, sfreq=500):
        self.sfreq = sfreq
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
        
        # Define frequency bands (Hz)
        bands = {
            'delta': (0.5, 4),
            'theta': (4, 8),
            'alpha': (8, 13),
            'beta': (13, 30),
            'gamma': (30, 50)
        }
        
        for ch in range(data.shape[0]):
            ch_data = data[ch]
            
            # Compute PSD
            freqs, psd = signal.welch(ch_data, fs=self.sfreq, nperseg=min(256, len(ch_data)//4))
            
            # Calculate power in each band
            band_powers = {}
            for band_name, (low_freq, high_freq) in bands.items():
                band_mask = (freqs >= low_freq) & (freqs <= high_freq)
                band_power = np.trapz(psd[band_mask], freqs[band_mask])
                band_powers[band_name] = band_power
                features.append(band_power)  # Absolute power
            
            # Total power
            total_power = sum(band_powers.values())
            
            # Relative power (normalized by total power)
            for band_name in bands.keys():
                rel_power = band_powers[band_name] / (total_power + 1e-12)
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
    rest_file = f'preprocessed_3s_lowpass/classes/{subject_id}-S001-inner-001-rest.npy'
    inner_file = f'preprocessed_3s_lowpass/classes/{subject_id}-S001-inner-001-inner.npy'
    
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
        print(f"Class distribution: Rest={np.sum(y==0)}, Inner={np.sum(y==1)}")
        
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
    feature_extractor = SimpleEEGFeatures(sfreq=sfreq)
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
        ('All Features', None),
        ('Best 50 Features', 50),
        ('Best 100 Features', 100),
        ('Best 20 Features', 20),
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
                        'cv_scores': cv_scores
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
                                  target_names=['Rest', 'Inner']))
        
        # Confusion matrix
        cm = confusion_matrix(best_config['y_test'], best_config['y_pred'])
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Rest', 'Inner'], yticklabels=['Rest', 'Inner'])
        plt.title(f'Simple Features Confusion Matrix - Subject {SUBJECT_ID}\n'
                 f'{best_config["clf_name"]} - Accuracy: {best_config["test_acc"]:.3f}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.show()
        
        return best_config, features
    else:
        print("No successful configurations found!")
        return None, features

def plot_feature_importance(features, y, feature_extractor, top_n=20):
    """
    Plot most important features
    """
    # Calculate feature importance using F-statistic
    selector = SelectKBest(f_classif, k='all')
    selector.fit(features, y)
    
    # Get F-scores
    f_scores = selector.scores_
    
    # Create feature names (simplified)
    n_channels = 63  # Based on your data
    feature_categories = ['Statistical', 'PSD', 'Band Power', 'Hjorth', 'AR']
    features_per_category = [7, 6, 13, 3, 6]  # Per channel
    
    feature_names = []
    for i in range(n_channels):
        for cat, n_feat in zip(feature_categories, features_per_category):
            for j in range(n_feat):
                feature_names.append(f'Ch{i+1}_{cat}_{j+1}')
    
    # Get top features
    top_indices = np.argsort(f_scores)[-top_n:]
    top_scores = f_scores[top_indices]
    top_names = [feature_names[i] if i < len(feature_names) else f'Feature_{i}' for i in top_indices]
    
    # Plot
    plt.figure(figsize=(12, 8))
    plt.barh(range(top_n), top_scores)
    plt.yticks(range(top_n), top_names, fontsize=8)
    plt.xlabel('F-score')
    plt.title(f'Top {top_n} Most Important Features - Subject {SUBJECT_ID}')
    plt.tight_layout()
    plt.show()

def main():
    print(f"Simple Features Analysis for Subject: {SUBJECT_ID}")
    print("="*50)
    
    # Load data
    X, y = load_subject_data(SUBJECT_ID)
    
    if X is None:
        print("Failed to load data. Check file paths and subject ID.")
        return
    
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
        # Plot feature importance
        print("\nPlotting feature importance...")
        plot_feature_importance(features, y, None)
        
        # Summary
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
    
    return best_config, features

if __name__ == '__main__':
    result, features = main()