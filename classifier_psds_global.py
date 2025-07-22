import numpy as np
import pandas as pd
from scipy import signal
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.feature_selection import SelectKBest, f_classif
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.signal import welch
import warnings
warnings.filterwarnings('ignore')

class EEGClassificationPipeline:
    def __init__(self, subject_ids, fs=500):
        """
        Initialize the EEG classification pipeline for multiple subjects
        
        Parameters:
        - subject_ids: List of subject identifiers (e.g., ['P009', 'P010', 'P011'])
        - fs: Sampling frequency (default 500 Hz)
        """
        self.subject_ids = subject_ids if isinstance(subject_ids, list) else [subject_ids]
        self.fs = fs
        self.channel_names = [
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
        self.frequency_bands = [
            (8, 12),   # Alpha
            (12, 16),  # Low Beta  
            (16, 20),  # Mid Beta
            (20, 24),  # High Beta
            (24, 30),  # Low Gamma
            (30, 40),  # Mid Gamma
            (40, 50),  # High Gamma
            (50, 70),  # Very High Gamma (most discriminative for inner speech)
            (70, 100), # Ultra High Gamma
            (100, 150), # Ultra Ultra High Gamma
            (150, 200), # Extreme High Gamma
            (200, 250)  # Extreme Extreme High Gamma
        ]
        self.band_names = [
            'Alpha', 'Low_Beta', 'Mid_Beta', 'High_Beta',
            'Low_Gamma', 'Mid_Gamma', 'High_Gamma', 'Very_High_Gamma',
            'Ultra_High_Gamma', 'Ultra_Ultra_High_Gamma', 
            'Extreme_High_Gamma', 'Extreme_Extreme_High_Gamma'
        ]
        self.chunk_duration = 0.5  # seconds
        self.total_duration = 4.0  # seconds
        self.scaler = StandardScaler()
        
    def load_data(self):
        """Load training and test data from multiple subjects"""
        all_rest_train = []
        all_inner_train = []
        all_rest_test = []
        all_inner_test = []
        
        subject_stats = {}
        
        print(f"Loading data for {len(self.subject_ids)} subjects: {', '.join(self.subject_ids)}")
        print("-" * 70)
        
        for subject_id in self.subject_ids:
            try:
                # Load training data for this subject
                rest_train = np.load(f'training_data/inner_vs_rest/{subject_id}-rest-train.npy')
                inner_train = np.load(f'training_data/inner_vs_rest/{subject_id}-inner-train.npy')
                
                # Load test data for this subject
                rest_test = np.load(f'training_data/inner_vs_rest/{subject_id}-rest-test.npy')
                inner_test = np.load(f'training_data/inner_vs_rest/{subject_id}-inner-test.npy')
                
                # Store stats for this subject
                subject_stats[subject_id] = {
                    'rest_train': len(rest_train),
                    'inner_train': len(inner_train),
                    'rest_test': len(rest_test),
                    'inner_test': len(inner_test),
                    'data_shape': rest_train.shape[1:]  # channels x time_points
                }
                
                # Add to combined lists
                all_rest_train.append(rest_train)
                all_inner_train.append(inner_train)
                all_rest_test.append(rest_test)
                all_inner_test.append(inner_test)
                
                print(f"{subject_id}: Train(Rest:{len(rest_train)}, Inner:{len(inner_train)}), "
                      f"Test(Rest:{len(rest_test)}, Inner:{len(inner_test)}), "
                      f"Shape:{rest_train.shape[1:]}")
                
            except FileNotFoundError as e:
                print(f"Warning: Could not load data for subject {subject_id}: {e}")
                continue
        
        if not all_rest_train:
            raise ValueError("No data could be loaded for any subject!")
        
        # Combine all subjects' data
        combined_rest_train = np.concatenate(all_rest_train, axis=0)
        combined_inner_train = np.concatenate(all_inner_train, axis=0)
        combined_rest_test = np.concatenate(all_rest_test, axis=0)
        combined_inner_test = np.concatenate(all_inner_test, axis=0)
        
        # Create final training and test sets
        X_train = np.concatenate([combined_rest_train, combined_inner_train], axis=0)
        y_train = np.concatenate([np.zeros(len(combined_rest_train)), np.ones(len(combined_inner_train))])
        
        X_test = np.concatenate([combined_rest_test, combined_inner_test], axis=0)
        y_test = np.concatenate([np.zeros(len(combined_rest_test)), np.ones(len(combined_inner_test))])
        
        # Print summary statistics
        print("\n" + "="*70)
        print("COMBINED DATASET SUMMARY")
        print("="*70)
        print(f"Total subjects loaded: {len(subject_stats)}")
        print(f"Combined training data shape: {X_train.shape}")
        print(f"Combined test data shape: {X_test.shape}")
        print(f"Training labels: Rest={len(combined_rest_train)}, Inner={len(combined_inner_train)}")
        print(f"Test labels: Rest={len(combined_rest_test)}, Inner={len(combined_inner_test)}")
        
        # Store subject stats for later reference
        self.subject_stats = subject_stats
        
        return X_train, y_train, X_test, y_test
    
    def extract_power_features(self, data):
        """
        Extract power features from EEG data
        
        Parameters:
        - data: EEG data array (trials x channels x time_points)
        
        Returns:
        - features: Feature matrix (trials x features)
        - feature_names: List of feature names
        """
        n_trials, n_channels, n_timepoints = data.shape
        chunk_size = int(self.chunk_duration * self.fs)
        n_chunks = int(self.total_duration / self.chunk_duration)
        
        features = []
        feature_names = []
        
        for trial in range(n_trials):
            trial_features = []
            
            for chunk_idx in range(n_chunks):
                start_idx = chunk_idx * chunk_size
                end_idx = min(start_idx + chunk_size, n_timepoints)
                
                for ch in range(n_channels):
                    # Get channel name
                    ch_name = self.channel_names[ch] if ch < len(self.channel_names) else f"Ch{ch}"
                    
                    # Extract chunk data
                    chunk_data = data[trial, ch, start_idx:end_idx]
                    
                    # Create time window label
                    start_time = chunk_idx * self.chunk_duration
                    end_time = start_time + self.chunk_duration
                    time_window = f"{start_time:.1f}-{end_time:.1f}s"
                    
                    # Compute power spectral density using Welch's method
                    freqs, psd = welch(chunk_data, fs=self.fs, nperseg=min(256, len(chunk_data)))
                    
                    # Extract power in each frequency band
                    for band_idx, (low_freq, high_freq) in enumerate(self.frequency_bands):
                        # Find frequency indices for this band
                        freq_mask = (freqs >= low_freq) & (freqs <= high_freq)
                        
                        if np.any(freq_mask):
                            # Calculate mean power in this band
                            band_power = np.mean(psd[freq_mask])
                            trial_features.append(band_power)
                            
                            # Create feature name (only for first trial)
                            if trial == 0:
                                feature_names.append(f'{ch_name}_{time_window}_{self.band_names[band_idx]}')
                        else:
                            # If no frequencies in this band, append zero
                            trial_features.append(0.0)
                            if trial == 0:
                                feature_names.append(f'{ch_name}_{time_window}_{self.band_names[band_idx]}')
            
            features.append(trial_features)
        
        return np.array(features), feature_names
    
    def train_classifiers(self, X_train, y_train):
        """Train multiple classifiers and perform cross-validation"""
        
        classifiers = {
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'SVM (RBF)': SVC(kernel='rbf', random_state=42),
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5)
        }
        
        cv_scores = {}
        trained_models = {}
        
        # 5-fold cross-validation
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        print("Cross-validation results:")
        print("-" * 50)
        
        for name, classifier in classifiers.items():
            # Perform cross-validation
            scores = cross_val_score(classifier, X_train, y_train, cv=cv, scoring='accuracy')
            cv_scores[name] = scores
            
            # Train on full training set
            classifier.fit(X_train, y_train)
            trained_models[name] = classifier
            
            print(f"{name}:")
            print(f"  CV Accuracy: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")
            print(f"  CV Scores: {scores}")
            print()
        
        return trained_models, cv_scores
    
    def evaluate_test_set(self, models, X_test, y_test):
        """Evaluate trained models on test set"""
        print("Test set evaluation:")
        print("-" * 50)
        
        test_scores = {}
        
        for name, model in models.items():
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            test_scores[name] = accuracy
            
            print(f"{name}:")
            print(f"  Test Accuracy: {accuracy:.4f}")
            print(f"  Classification Report:")
            print(classification_report(y_test, y_pred, target_names=['Rest', 'Inner']))
            print()
        
        return test_scores
    
    def find_discriminatory_features(self, X_train, y_train, feature_names, top_k=20):
        """Find the most discriminatory features using univariate feature selection"""
        
        # Use SelectKBest with f_classif to find most discriminatory features
        selector = SelectKBest(score_func=f_classif, k='all')
        selector.fit(X_train, y_train)
        
        # Get feature scores
        feature_scores = selector.scores_
        
        # Create feature importance dataframe
        feature_importance = pd.DataFrame({
            'feature': feature_names,
            'score': feature_scores
        }).sort_values('score', ascending=False)
        
        print(f"Top {top_k} most discriminatory features:")
        print("-" * 70)
        
        for i, (_, row) in enumerate(feature_importance.head(top_k).iterrows()):
            print(f"{i+1:2d}. {row['feature']:<40} Score: {row['score']:.4f}")
        
        return feature_importance
    
    def plot_feature_importance(self, feature_importance, top_k=15):
        """Plot feature importance"""
        plt.figure(figsize=(12, 8))
        
        top_features = feature_importance.head(top_k)
        
        plt.barh(range(len(top_features)), top_features['score'].values)
        plt.yticks(range(len(top_features)), top_features['feature'].values)
        plt.xlabel('F-Score')
        
        # Create title showing all subjects
        subjects_str = '_'.join(self.subject_ids) if len(self.subject_ids) <= 3 else f"{len(self.subject_ids)}_subjects"
        plt.title(f'Top {top_k} Most Discriminatory Features (Multi-Subject: {subjects_str})')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(f'feature_importance_multi_subject_{subjects_str}.png')
        plt.show()
    
    def analyze_band_importance(self, feature_importance):
        """Analyze which frequency bands are most important"""
        band_scores = {}
        
        for band_name in self.band_names:
            band_features = feature_importance[feature_importance['feature'].str.contains(band_name)]
            if len(band_features) > 0:
                band_scores[band_name] = band_features['score'].mean()
        
        band_importance = pd.DataFrame({
            'band': list(band_scores.keys()),
            'avg_score': list(band_scores.values())
        }).sort_values('avg_score', ascending=False)
        
        print("\nFrequency band importance (average F-score):")
        print("-" * 50)
        
        for _, row in band_importance.iterrows():
            print(f"{row['band']:<25} Avg Score: {row['avg_score']:.4f}")
        
        return band_importance
        
    def analyze_best_model_features(self, trained_models, test_scores, X_train_scaled, feature_names, top_k=20):
        """
        Analyze feature importance for the best performing model
        
        Parameters:
        - trained_models: Dictionary of trained models
        - test_scores: Dictionary of test accuracies
        - X_train_scaled: Scaled training features
        - feature_names: List of feature names
        - top_k: Number of top features to display
        """
        # Find best model based on test performance
        best_model_name = max(test_scores.items(), key=lambda x: x[1])[0]
        best_model = trained_models[best_model_name]
        
        print(f"\nFeature importance analysis for best model: {best_model_name}")
        print(f"Test accuracy: {test_scores[best_model_name]:.4f}")
        print("=" * 70)
        
        # Get feature importance based on model type
        if best_model_name == 'Random Forest':
            # Random Forest has built-in feature importance
            importances = best_model.feature_importances_
            
        elif best_model_name == 'Logistic Regression':
            # For logistic regression, use absolute values of coefficients
            importances = np.abs(best_model.coef_[0])
            
        elif best_model_name == 'SVM (RBF)':
            # For SVM, use permutation importance as approximation
            from sklearn.inspection import permutation_importance
            perm_importance = permutation_importance(best_model, X_train_scaled, 
                                                    self.y_train_stored, n_repeats=10, 
                                                    random_state=42)
            importances = perm_importance.importances_mean
            
        elif best_model_name == 'K-Nearest Neighbors':
            # For KNN, use permutation importance
            from sklearn.inspection import permutation_importance
            perm_importance = permutation_importance(best_model, X_train_scaled, 
                                                    self.y_train_stored, n_repeats=10, 
                                                    random_state=42)
            importances = perm_importance.importances_mean
        
        # Create dataframe with features and their importance
        feature_importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        # Display top features
        print(f"\nTop {top_k} most important features for {best_model_name}:")
        print("-" * 70)
        
        for i, (_, row) in enumerate(feature_importance_df.head(top_k).iterrows()):
            print(f"{i+1:2d}. {row['feature']:<50} Importance: {row['importance']:.6f}")
        
        # Analyze by frequency band
        print(f"\nFrequency band importance for {best_model_name}:")
        print("-" * 50)
        
        band_importances = {}
        for band_name in self.band_names:
            band_features = feature_importance_df[feature_importance_df['feature'].str.contains(band_name)]
            if len(band_features) > 0:
                band_importances[band_name] = {
                    'mean': band_features['importance'].mean(),
                    'sum': band_features['importance'].sum(),
                    'count': len(band_features)
                }
        
        # Sort by mean importance
        sorted_bands = sorted(band_importances.items(), key=lambda x: x[1]['mean'], reverse=True)
        
        for band, stats in sorted_bands:
            print(f"{band:<25} Mean: {stats['mean']:.6f}, Sum: {stats['sum']:.6f}, Count: {stats['count']}")
        
        # Analyze by channel
        print(f"\nChannel importance for {best_model_name} (top 10):")
        print("-" * 50)
        
        channel_importances = {}
        for ch_name in self.channel_names:
            ch_features = feature_importance_df[feature_importance_df['feature'].str.startswith(ch_name + '_')]
            if len(ch_features) > 0:
                channel_importances[ch_name] = ch_features['importance'].mean()
        
        # Sort channels by importance
        sorted_channels = sorted(channel_importances.items(), key=lambda x: x[1], reverse=True)[:10]
        
        for ch_name, importance in sorted_channels:
            print(f"{ch_name:<10} Mean importance: {importance:.6f}")
        
        # Plot feature importance
        plt.figure(figsize=(12, 8))
        top_features_plot = feature_importance_df.head(15)
        
        plt.barh(range(len(top_features_plot)), top_features_plot['importance'].values)
        plt.yticks(range(len(top_features_plot)), top_features_plot['feature'].values)
        plt.xlabel('Feature Importance')
        
        # Create filename for multi-subject analysis
        subjects_str = '_'.join(self.subject_ids) if len(self.subject_ids) <= 3 else f"{len(self.subject_ids)}_subjects"
        plt.title(f'Top 15 Features for {best_model_name} (Multi-Subject: {subjects_str})')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(f'feature_importance_multi_subject_{subjects_str}_{best_model_name}.png')
        plt.show()
        
        return feature_importance_df
    
    def print_subject_contribution_summary(self):
        """Print summary of each subject's contribution to the dataset"""
        print("\n" + "="*70)
        print("SUBJECT CONTRIBUTION SUMMARY")
        print("="*70)
        
        total_train_rest = sum(stats['rest_train'] for stats in self.subject_stats.values())
        total_train_inner = sum(stats['inner_train'] for stats in self.subject_stats.values())
        total_test_rest = sum(stats['rest_test'] for stats in self.subject_stats.values())
        total_test_inner = sum(stats['inner_test'] for stats in self.subject_stats.values())
        
        for subject_id, stats in self.subject_stats.items():
            train_contribution = ((stats['rest_train'] + stats['inner_train']) / 
                                (total_train_rest + total_train_inner)) * 100
            test_contribution = ((stats['rest_test'] + stats['inner_test']) / 
                               (total_test_rest + total_test_inner)) * 100
            
            print(f"{subject_id}:")
            print(f"  Training contribution: {train_contribution:.1f}% "
                  f"({stats['rest_train'] + stats['inner_train']} trials)")
            print(f"  Test contribution: {test_contribution:.1f}% "
                  f"({stats['rest_test'] + stats['inner_test']} trials)")
            print(f"  Data shape: {stats['data_shape']}")
            print()
    
    def run_pipeline(self):
        """Run the complete classification pipeline"""
        subjects_str = ', '.join(self.subject_ids)
        print(f"Running Multi-Subject EEG Classification Pipeline")
        print(f"Subjects: {subjects_str}")
        print("=" * 70)
        
        # Load data
        X_train, y_train, X_test, y_test = self.load_data()
        
        # Print subject contribution summary
        self.print_subject_contribution_summary()
        
        # Store y_train for later use in feature importance analysis
        self.y_train_stored = y_train
        
        # Extract features
        print("\nExtracting power features...")
        X_train_features, feature_names = self.extract_power_features(X_train)
        X_test_features, _ = self.extract_power_features(X_test)
        
        print(f"Extracted {X_train_features.shape[1]} features")
        
        # Normalize features
        print("\nNormalizing features...")
        X_train_scaled = self.scaler.fit_transform(X_train_features)
        X_test_scaled = self.scaler.transform(X_test_features)
        
        # Train classifiers
        print("\nTraining classifiers...")
        trained_models, cv_scores = self.train_classifiers(X_train_scaled, y_train)
        
        # Evaluate on test set
        test_scores = self.evaluate_test_set(trained_models, X_test_scaled, y_test)
        
        # Find discriminatory features
        print("\nAnalyzing feature importance...")
        feature_importance = self.find_discriminatory_features(X_train_scaled, y_train, feature_names)
        
        # Analyze band importance
        band_importance = self.analyze_band_importance(feature_importance)
        
        # Plot results
        self.plot_feature_importance(feature_importance)
        
        # Analyze features for best model
        best_model_features = self.analyze_best_model_features(
            trained_models, test_scores, X_train_scaled, feature_names, top_k=20
        )
        
        return {
            'cv_scores': cv_scores,
            'test_scores': test_scores,
            'feature_importance': feature_importance,
            'band_importance': band_importance,
            'trained_models': trained_models,
            'best_model_features': best_model_features,
            'subject_stats': self.subject_stats
        }

# Example usage
if __name__ == "__main__":
    # List of subject IDs to analyze together
    subject_ids = ["P007", "P006", "P005", "P008", "P009", "P010"]  # Add your actual subject IDs here
    
    # Create log filename for multi-subject analysis
    subjects_str = '_'.join(subject_ids) if len(subject_ids) <= 3 else f"{len(subject_ids)}_subjects"
    
    import sys
    f = open(f'logs/classifier_multi_subject_{subjects_str}.log', 'w')
    # sys.stdout = f
    
    # Initialize pipeline
    pipeline = EEGClassificationPipeline(subject_ids, fs=500)
    
    # Run the complete pipeline
    results = pipeline.run_pipeline()
    
    # Print summary
    print("\n" + "="*70)
    print("FINAL SUMMARY")
    print("="*70)
    
    print(f"\nAnalyzed subjects: {', '.join(subject_ids)}")
    print(f"Total subjects: {len(subject_ids)}")
    
    print("\nBest performing classifier (CV):")
    best_cv_model = max(results['cv_scores'].items(), key=lambda x: np.mean(x[1]))
    print(f"  {best_cv_model[0]}: {np.mean(best_cv_model[1]):.4f}")
    
    print("\nBest performing classifier (Test):")
    best_test_model = max(results['test_scores'].items(), key=lambda x: x[1])
    print(f"  {best_test_model[0]}: {best_test_model[1]:.4f}")
    
    print(f"\nMost discriminatory frequency band:")
    best_band = results['band_importance'].iloc[0]
    print(f"  {best_band['band']}: {best_band['avg_score']:.4f}")
    
    f.close()