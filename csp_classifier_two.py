import numpy as np
from scipy import signal
from scipy.linalg import eigh
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, balanced_accuracy_score
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import seaborn as sns

# Configuration
SUBJECT_ID = 'P007'  # Change this to analyze different subjects

class FilterBank:
    """
    Create filter bank for FBCSP
    """
    def __init__(self, sfreq=500):
        self.sfreq = sfreq
        self.filter_bands = [
            (8, 12),   # Alpha
            (12, 16),  # Low Beta  
            (16, 20),  # Mid Beta
            (20, 24),  # High Beta
            (24, 30),  # Low Gamma
            (30, 40),  # Mid Gamma
            (40, 50),  # High Gamma
            (50, 70),  # Very High Gamma (most discriminative for inner speech)
            (70, 100), # Ultra High Gamma (if needed)
            (100, 150), # Ultra Ultra High Gamma (if needed)
            (150, 200), # Extreme High Gamma (if needed)
            (200, 250)  # Extreme Extreme High Gamma (if needed)
        ]
        
    def apply_filters(self, X):
        """
        Apply bandpass filters to create filter bank
        
        Parameters:
        X: EEG data (trials x channels x time_points)
        
        Returns:
        filtered_data: list of filtered data for each band
        """
        filtered_data = []
        
        for low_freq, high_freq in self.filter_bands:
            # Design Chebyshev Type II filter (as used in research)
            nyquist = self.sfreq / 2
            low = low_freq / nyquist
            high = high_freq / nyquist
            
            # Ensure frequencies are valid
            if high >= 1.0:
                high = 0.99
            if low <= 0:
                low = 0.01
                
            try:
                # Use elliptic filter for sharp frequency response
                b, a = signal.ellip(4, 1, 40, [low, high], btype='band')
                
                # Apply filter to each trial
                filtered_trials = []
                for trial in range(X.shape[0]):
                    filtered_trial = signal.filtfilt(b, a, X[trial], axis=1)
                    filtered_trials.append(filtered_trial)
                
                filtered_data.append(np.array(filtered_trials))
                print(f"Applied filter for band {low_freq}-{high_freq} Hz")
                
            except Exception as e:
                print(f"Warning: Could not apply filter for band {low_freq}-{high_freq} Hz: {e}")
                # Use original data if filtering fails
                filtered_data.append(X.copy())
        
        return filtered_data

class CSPFilter:
    """
    Common Spatial Patterns filter  
    """
    def __init__(self, n_components=4):
        self.n_components = n_components
        self.W = None
        self.eigenvalues = None
        
    def fit(self, X, y):
        """
        Fit CSP filter
        
        Parameters:
        X: EEG data (trials x channels x time_points)
        y: Labels (0s and 1s)
        """
        print(f"  CSP input shape: {X.shape}")
        print(f"  Labels shape: {y.shape}, unique labels: {np.unique(y)}")
        
        # Ensure we have exactly 2 classes
        classes = np.unique(y)
        if len(classes) != 2:
            raise ValueError(f"CSP requires exactly 2 classes, got {len(classes)}")
        
        # Separate data by class
        X_class0 = X[y == classes[0]]
        X_class1 = X[y == classes[1]]
        
        print(f"  Class 0 samples: {X_class0.shape[0]}")
        print(f"  Class 1 samples: {X_class1.shape[0]}")
        
        if X_class0.shape[0] < 2 or X_class1.shape[0] < 2:
            raise ValueError("Need at least 2 samples per class for CSP")
        
        # Compute covariance matrices
        C0 = self._compute_covariance(X_class0)
        C1 = self._compute_covariance(X_class1)
        
        print(f"  Covariance matrices shape: {C0.shape}")
        
        # Check for rank deficiency
        if np.linalg.matrix_rank(C0 + C1) < X.shape[1]:
            print("  Warning: Covariance matrix is rank deficient")
        
        # Solve generalized eigenvalue problem
        try:
            eigenvalues, eigenvectors = eigh(C0, C0 + C1)
        except np.linalg.LinAlgError as e:
            print(f"  Error in eigenvalue decomposition: {e}")
            # Try regularization
            reg = 1e-6
            eigenvalues, eigenvectors = eigh(C0 + reg * np.eye(C0.shape[0]), 
                                           C0 + C1 + reg * np.eye(C0.shape[0]))
        
        # Sort eigenvalues and eigenvectors
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        
        # Select most discriminative components
        n_select = self.n_components // 2
        if n_select == 0:
            n_select = 1
            
        max_components = min(self.n_components, len(eigenvalues))
        
        if max_components < self.n_components:
            print(f"  Warning: Reducing n_components from {self.n_components} to {max_components}")
            self.n_components = max_components
            n_select = max_components // 2
            if n_select == 0:
                n_select = 1
        
        # Select components from both ends of eigenvalue spectrum
        if self.n_components == 1:
            selected_idx = [0]  # Just take the best one
        elif n_select * 2 >= len(eigenvalues):
            # Take all available components
            selected_idx = np.arange(min(self.n_components, len(eigenvalues)))
        else:
            selected_idx = np.concatenate([
                np.arange(n_select),  # First n_select
                np.arange(len(eigenvalues) - n_select, len(eigenvalues))  # Last n_select
            ])
        
        self.W = eigenvectors[:, selected_idx]
        self.eigenvalues = eigenvalues[selected_idx]
        
        print(f"  Selected {len(selected_idx)} CSP components")
        print(f"  CSP filter shape: {self.W.shape}")
        
        return self
    
    def transform(self, X):
        """
        Apply CSP filter and extract log-variance features
        
        Parameters:
        X: EEG data (trials x channels x time_points)
        
        Returns:
        features: CSP features (trials x n_components)
        """
        if self.W is None:
            raise ValueError("CSP filter must be fitted first")
        
        n_trials, n_channels, n_times = X.shape
        
        # Apply spatial filter to each trial
        X_filtered = np.zeros((n_trials, self.W.shape[1], n_times))
        
        for trial in range(n_trials):
            # Apply CSP filter: W.T @ trial_data
            X_filtered[trial] = np.dot(self.W.T, X[trial])
        
        # Compute log-variance features
        features = np.log(np.var(X_filtered, axis=2) + 1e-8)  # Add small epsilon to avoid log(0)
        
        return features
    
    def fit_transform(self, X, y):
        """
        Fit CSP filter and transform data
        """
        return self.fit(X, y).transform(X)
    
    def _compute_covariance(self, X):
        """
        Compute normalized covariance matrix
        """
        n_trials, n_channels, n_times = X.shape
        covariances = []
        
        for trial in range(n_trials):
            trial_data = X[trial]
            # Compute covariance
            cov = np.dot(trial_data, trial_data.T)
            # Normalize by trace to avoid numerical issues
            trace = np.trace(cov)
            if trace > 1e-12:  # Avoid division by zero
                cov = cov / trace
            else:
                print(f"    Warning: Very small trace ({trace}) in trial {trial}")
                cov = cov / (trace + 1e-12)
            covariances.append(cov)
        
        mean_cov = np.mean(covariances, axis=0)
        
        # Add small regularization to diagonal for numerical stability
        mean_cov += 1e-8 * np.eye(n_channels)
        
        return mean_cov

class FBCSP:
    """
    Filter Bank Common Spatial Patterns
    """
    def __init__(self, sfreq=500, n_components=4, n_features='auto'):
        self.filter_bank = FilterBank(sfreq)
        self.csp_filters = []
        self.feature_selector = None
        self.n_components = n_components
        self.n_features = n_features
        
    def fit(self, X, y):
        """
        Fit FBCSP
        
        Parameters:
        X: EEG data (trials x channels x time_points)
        y: Labels
        """
        print("Applying filter bank...")
        # Apply filter bank
        filtered_data = self.filter_bank.apply_filters(X)
        
        print("Training CSP filters for each frequency band...")
        # Train CSP for each frequency band
        self.csp_filters = []
        all_features = []
        
        for i, band_data in enumerate(filtered_data):
            print(f"Training CSP for band {i+1}/{len(filtered_data)}")
            
            # Check data shape
            print(f"  Band {i+1} data shape: {band_data.shape}")
            
            # Create and fit CSP filter
            csp = CSPFilter(n_components=self.n_components)
            try:
                csp.fit(band_data, y)
                self.csp_filters.append(csp)
                
                # Extract features
                features = csp.transform(band_data)
                all_features.append(features)
                print(f"  Band {i+1} features shape: {features.shape}")
                
            except Exception as e:
                print(f"  Error training CSP for band {i+1}: {e}")
                # Skip this band
                continue
        
        # Concatenate features from all bands
        if not all_features:
            raise ValueError("No valid CSP filters were trained!")
            
        X_features = np.concatenate(all_features, axis=1)
        print(f"Combined features shape: {X_features.shape}")
        
        # Feature selection using mutual information
        if self.n_features == 'auto':
            # Select top features (typically 2-4 per band)
            n_select = min(len(all_features) * 2, X_features.shape[1])
        else:
            n_select = min(self.n_features, X_features.shape[1])
            
        print(f"Selecting {n_select} best features from {X_features.shape[1]} total features")
        self.feature_selector = SelectKBest(mutual_info_classif, k=n_select)
        self.feature_selector.fit(X_features, y)
        
        return self
    
    def transform(self, X):
        """
        Transform data using fitted FBCSP
        
        Parameters:
        X: EEG data (trials x channels x time_points)
        
        Returns:
        features: FBCSP features
        """
        # Apply filter bank
        filtered_data = self.filter_bank.apply_filters(X)
        
        # Extract CSP features from each band
        all_features = []
        for i, (band_data, csp) in enumerate(zip(filtered_data, self.csp_filters)):
            features = csp.transform(band_data)
            all_features.append(features)
        
        # Concatenate features
        X_features = np.concatenate(all_features, axis=1)
        
        # Apply feature selection
        if self.feature_selector is not None:
            X_features = self.feature_selector.transform(X_features)
        
        return X_features
    
    def fit_transform(self, X, y):
        """
        Fit FBCSP and transform data
        """
        return self.fit(X, y).transform(X)

def load_subject_data(subject_id):
    """
    Load data for a single subject
    """
    rest_file = f'preprocessed_4sv2/classes/{subject_id}-S001-inner-001-rest.npy'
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
        print(f"Class distribution: Rest={np.sum(y==0)}, Inner={np.sum(y==1)}")
        
        return X, y.astype(int)
        
    except Exception as e:
        print(f"Error loading data for {subject_id}: {e}")
        return None, None

def evaluate_fbcsp_classifier(X, y, sfreq=500):
    """
    Evaluate FBCSP classifier with different settings
    """
    print(f"\nEvaluating FBCSP classifier...")
    print(f"Data shape: {X.shape}")
    print(f"Sampling frequency: {sfreq} Hz")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # Test different FBCSP configurations
    configs = [
        {'n_components': 4, 'n_features': 'auto'},
        {'n_components': 6, 'n_features': 'auto'},
        {'n_components': 4, 'n_features': 16},
        {'n_components': 6, 'n_features': 20},
    ]
    
    classifiers = {
        'LDA': LinearDiscriminantAnalysis(),
        'SVM': SVC(kernel='rbf', C=1.0, gamma='scale'),
    }
    
    best_score = 0
    best_config = None
    
    for config in configs:
        print(f"\n--- Testing FBCSP config: {config} ---")
        
        # Create FBCSP
        fbcsp = FBCSP(sfreq=sfreq, **config)
        
        for clf_name, clf in classifiers.items():
            print(f"\nTesting with {clf_name}...")
            
            try:
                # Fit FBCSP and extract features
                fbcsp.fit(X_train, y_train)
                X_train_features = fbcsp.transform(X_train)
                X_test_features = fbcsp.transform(X_test)
                
                print(f"Feature shape: {X_train_features.shape}")
                
                # Train classifier
                clf.fit(X_train_features, y_train)
                
                # Cross-validation
                cv_scores = cross_val_score(clf, X_train_features, y_train, cv=5)
                
                # Test performance
                y_pred = clf.predict(X_test_features)
                test_acc = accuracy_score(y_test, y_pred)
                balanced_acc = balanced_accuracy_score(y_test, y_pred)
                
                print(f"CV accuracy: {np.mean(cv_scores):.3f} ± {np.std(cv_scores):.3f}")
                print(f"Test accuracy: {test_acc:.3f}")
                print(f"Balanced accuracy: {balanced_acc:.3f}")
                
                # Track best configuration
                if balanced_acc > best_score:
                    best_score = balanced_acc
                    best_config = {
                        'fbcsp': fbcsp,
                        'classifier': clf,
                        'clf_name': clf_name,
                        'config': config,
                        'test_acc': test_acc,
                        'balanced_acc': balanced_acc,
                        'y_pred': y_pred,
                        'y_test': y_test
                    }
                
            except Exception as e:
                print(f"Error with config {config} and {clf_name}: {e}")
    
    if best_config:
        print(f"\n{'='*60}")
        print(f"BEST FBCSP CONFIGURATION:")
        print(f"Config: {best_config['config']}")
        print(f"Classifier: {best_config['clf_name']}")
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
        plt.title(f'FBCSP Confusion Matrix - Subject {SUBJECT_ID}\n'
                 f'{best_config["clf_name"]} - Accuracy: {best_config["test_acc"]:.3f}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.show()
        
        return best_config
    else:
        print("No successful configurations found!")
        return None

def plot_filter_responses(fbcsp):
    """
    Plot frequency responses of the filter bank
    """
    fig, axes = plt.subplots(2, 4, figsize=(15, 8))
    axes = axes.flatten()
    
    for i, (low_freq, high_freq) in enumerate(fbcsp.filter_bank.filter_bands):
        # Create filter
        nyquist = fbcsp.filter_bank.sfreq / 2
        low = low_freq / nyquist
        high = high_freq / nyquist
        
        if high >= 1.0:
            high = 0.99
        if low <= 0:
            low = 0.01
            
        try:
            b, a = signal.ellip(4, 1, 40, [low, high], btype='band')
            
            # Compute frequency response
            w, h = signal.freqz(b, a, worN=2048)
            frequencies = w * fbcsp.filter_bank.sfreq / (2 * np.pi)
            
            axes[i].plot(frequencies, 20 * np.log10(abs(h)))
            axes[i].set_title(f'Band {i+1}: {low_freq}-{high_freq} Hz')
            axes[i].set_xlabel('Frequency (Hz)')
            axes[i].set_ylabel('Magnitude (dB)')
            axes[i].grid(True, alpha=0.3)
            axes[i].set_xlim(0, 100)
            
        except Exception as e:
            axes[i].text(0.5, 0.5, f'Filter error:\n{str(e)[:30]}...', 
                        transform=axes[i].transAxes, ha='center', va='center')
            axes[i].set_title(f'Band {i+1}: {low_freq}-{high_freq} Hz (Error)')
    
    plt.suptitle(f'FBCSP Filter Bank Frequency Responses - Subject {SUBJECT_ID}')
    plt.tight_layout()
    plt.show()

def main():
    print(f"FBCSP Analysis for Subject: {SUBJECT_ID}")
    print("="*50)
    
    # Load data
    X, y = load_subject_data(SUBJECT_ID)
    
    if X is None:
        print("Failed to load data. Check file paths and subject ID.")
        return
    
    # Calculate chance level
    chance_level = max(np.mean(y), 1 - np.mean(y))
    print(f"Chance level: {chance_level:.3f}")
    
    # Determine sampling frequency from data shape
    # Assuming 3-second trials
    trial_length_seconds = 4.0
    sfreq = int(X.shape[2] / trial_length_seconds)
    print(f"Estimated sampling frequency: {sfreq} Hz")
    
    # Evaluate FBCSP classifier
    best_config = evaluate_fbcsp_classifier(X, y, sfreq=sfreq)
    
    if best_config:
        # Plot filter bank responses
        print("\nPlotting filter bank frequency responses...")
        plot_filter_responses(best_config['fbcsp'])
        
        # Summary
        print(f"\n{'='*50}")
        print(f"FINAL SUMMARY FOR SUBJECT {SUBJECT_ID}")
        print(f"Method: FBCSP + {best_config['clf_name']}")
        print(f"Test Accuracy: {best_config['test_acc']:.3f}")
        print(f"Balanced Accuracy: {best_config['balanced_acc']:.3f}")
        print(f"Chance Level: {chance_level:.3f}")
        improvement = (best_config['balanced_acc'] - 0.5) / 0.5 * 100
        print(f"Improvement over chance: {improvement:.1f}%")
        print(f"{'='*50}")
    
    return best_config

if __name__ == '__main__':
    result = main()