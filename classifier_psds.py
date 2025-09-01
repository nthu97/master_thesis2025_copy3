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
    def __init__(self, subject_id, fs=500):
        """
        Initialize the EEG classification pipeline
        
        Parameters:
        - subject_id: Subject identifier
        - fs: Sampling frequency (default 500 Hz)
        """
        self.subject_id = subject_id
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
        """Load training and test data"""
        # Load training data
        rest_train = np.load(f'training_data_blabla/inner_vs_rest/{self.subject_id}-rest-train.npy')
        inner_train = np.load(f'training_data_blabla/inner_vs_rest/{self.subject_id}-inner-train.npy')
        
        # Load test data
        rest_test = np.load(f'training_data_blabla/inner_vs_rest/{self.subject_id}-rest-test.npy')
        inner_test = np.load(f'training_data_blabla/inner_vs_rest/{self.subject_id}-inner-test.npy')
        
        # Combine training data
        X_train = np.concatenate([rest_train, inner_train], axis=0)
        y_train = np.concatenate([np.zeros(len(rest_train)), np.ones(len(inner_train))])
        
        # Combine test data
        X_test = np.concatenate([rest_test, inner_test], axis=0)
        y_test = np.concatenate([np.zeros(len(rest_test)), np.ones(len(inner_test))])
        
        print(f"Training data shape: {X_train.shape}")
        print(f"Test data shape: {X_test.shape}")
        print(f"Training labels: Rest={len(rest_train)}, Inner={len(inner_train)}")
        print(f"Test labels: Rest={len(rest_test)}, Inner={len(inner_test)}")
        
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
        plt.title(f'Top {top_k} Most Discriminatory Features (Subject {self.subject_id})')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(f'feature_importance_{self.subject_id}.png')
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
        plt.title(f'Top 15 Features for {best_model_name} (Subject {self.subject_id})')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(f'feature_importance_{self.subject_id}_{best_model_name}.png')
        plt.show()
        
        return feature_importance_df
    
    def run_pipeline(self):
        """Run the complete classification pipeline"""
        print(f"Running EEG Classification Pipeline for Subject {self.subject_id}")
        print("=" * 70)
        
        # Load data
        X_train, y_train, X_test, y_test = self.load_data()
        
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
            'best_model_features': best_model_features
        }
# Example usage
if __name__ == "__main__":
    # Replace 'subject_01' with your actual subject ID
    subject_id = 'P007'
    import sys
    f = open(f'logs/classifier_{subject_id}.log', 'w')
    sys.stdout = f
    # Initialize pipeline
    pipeline = EEGClassificationPipeline(subject_id, fs=500)
    
    # Run the complete pipeline
    results = pipeline.run_pipeline()
    
    # Print summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    print("\nBest performing classifier (CV):")
    best_cv_model = max(results['cv_scores'].items(), key=lambda x: np.mean(x[1]))
    print(f"  {best_cv_model[0]}: {np.mean(best_cv_model[1]):.4f}")
    
    print("\nBest performing classifier (Test):")
    best_test_model = max(results['test_scores'].items(), key=lambda x: x[1])
    print(f"  {best_test_model[0]}: {best_test_model[1]:.4f}")
    
    print(f"\nMost discriminatory frequency band:")
    best_band = results['band_importance'].iloc[0]
    print(f"  {best_band['band']}: {best_band['avg_score']:.4f}")