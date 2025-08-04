import numpy as np
import pandas as pd
from scipy import signal
from scipy.linalg import eigh
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
import warnings
import os
import pickle
import json
from datetime import datetime
from pathlib import Path

warnings.filterwarnings('ignore')

# Configuration
SUBJECT_IDS = ['P005', 'P006', 'P007', 'P008', 'P009', 'P010', 'P002']
CHANNEL_NAMES = [
    "O1", "Oz", "O2", "PO7", "PO3", "POz", "PO4", "PO8",
    "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
    "TP9", "TP7", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
    "TP8", "TP10", "T7", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "T8", "FT7", "FC5", "FC3", "FC1", "FC2", "FC4", "FC6",
    "FT8", "FT10", "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8",
    "AF7", "AF3", "AF4", "AF8", "Fp1", "Fpz", "Fp2", "MGFP"
]

# Dataset configurations
DATASET_CONFIGS = [
    {
        'name': 'preprocessed_4s_ml_nobad',
        'duration': '4s',
        'sfreq': 1000
    },
    {
        'name': 'preprocessed_3s_ml_nobad', 
        'duration': '3s',
        'sfreq': 1000
    },
    {
        'name': 'preprocessed_1s_ml_nobad_all',
        'duration': '1s', 
        'sfreq': 1000
    },
    {
        'name': 'preprocessed_0.5s_ml_nobad_all',
        'duration': '0.5s',
        'sfreq': 1000
    }
]

CLASSIFICATION_SCENARIOS = [
    {
        'name': 'inner_vs_rest',
        'class1': 'inner',
        'class2': 'rest',
        'class1_label': 'Inner Speech',
        'class2_label': 'Visual Selection'
    },
    {
        'name': 'search_vs_selection', 
        'class1': 'search',
        'class2': 'selection',
        'class1_label': 'Search',
        'class2_label': 'Selection'
    }
]

# Removed FilterBank class - using regular CSP instead of FBCSP

class CSPFilter:
    """Common Spatial Patterns filter"""
    def __init__(self, n_components=4):
        self.n_components = n_components
        self.W = None
        self.eigenvalues = None
        
    def fit(self, X, y):
        """Fit CSP filter"""
        # Ensure we have exactly 2 classes
        classes = np.unique(y)
        if len(classes) != 2:
            raise ValueError(f"CSP requires exactly 2 classes, got {len(classes)}")
        
        # Separate data by class
        X_class0 = X[y == classes[0]]
        X_class1 = X[y == classes[1]]
        
        if X_class0.shape[0] < 2 or X_class1.shape[0] < 2:
            raise ValueError("Need at least 2 samples per class for CSP")
        
        # Compute covariance matrices
        C0 = self._compute_covariance(X_class0)
        C1 = self._compute_covariance(X_class1)
        
        # Check for rank deficiency
        if np.linalg.matrix_rank(C0 + C1) < X.shape[1]:
            print("        Warning: Covariance matrix is rank deficient")
        
        # Solve generalized eigenvalue problem
        try:
            eigenvalues, eigenvectors = eigh(C0, C0 + C1)
        except np.linalg.LinAlgError as e:
            print(f"        Error in eigenvalue decomposition: {e}")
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
        
        return self
    
    def transform(self, X):
        """Apply CSP filter and extract log-variance features"""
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
        """Fit CSP filter and transform data"""
        return self.fit(X, y).transform(X)
    
    def _compute_covariance(self, X):
        """Compute normalized covariance matrix"""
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
                cov = cov / (trace + 1e-12)
            covariances.append(cov)
        
        mean_cov = np.mean(covariances, axis=0)
        
        # Add small regularization to diagonal for numerical stability
        mean_cov += 1e-8 * np.eye(n_channels)
        
        return mean_cov

# Removed FBCSP class - using regular CSP instead

def load_data(dataset_name, scenario_name, subject_ids):
    """Load data for given dataset and scenario"""
    print(f"  Loading data for {dataset_name}, scenario: {scenario_name}")
    
    data_dir = Path("training_data") / dataset_name / scenario_name
    if not data_dir.exists():
        print(f"    Data directory not found: {data_dir}")
        return None, None, None, None
    
    X_train_list, y_train_list, X_test_list, y_test_list = [], [], [], []
    
    for subject_id in subject_ids:
        try:
            # Define file patterns based on scenario
            if scenario_name == 'inner_vs_rest':
                class1_files = {'train': f'{subject_id}-inner-train.npy', 'test': f'{subject_id}-inner-test.npy'}
                class2_files = {'train': f'{subject_id}-rest-train.npy', 'test': f'{subject_id}-rest-test.npy'}
            else:  # search_vs_selection
                class1_files = {'train': f'{subject_id}-search-train.npy', 'test': f'{subject_id}-search-test.npy'}
                class2_files = {'train': f'{subject_id}-selection-train.npy', 'test': f'{subject_id}-selection-test.npy'}
            
            # Load training data
            class1_train = np.load(data_dir / class1_files['train'])
            class2_train = np.load(data_dir / class2_files['train'])
            
            # Load test data  
            class1_test = np.load(data_dir / class1_files['test'])
            class2_test = np.load(data_dir / class2_files['test'])
            
            # Normalize each trial
            def normalize_trials(X):
                for trial in range(X.shape[0]):
                    mean_val = np.mean(X[trial], axis=1, keepdims=True)
                    std_val = np.std(X[trial], axis=1, keepdims=True)
                    X[trial] = (X[trial] - mean_val) / (std_val + 1e-8)
                return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
            
            class1_train = normalize_trials(class1_train)
            class2_train = normalize_trials(class2_train)
            class1_test = normalize_trials(class1_test)
            class2_test = normalize_trials(class2_test)
            
            # Combine (class1=1, class2=0)
            X_train_list.append(np.concatenate([class2_train, class1_train]))
            y_train_list.append(np.concatenate([np.zeros(len(class2_train)), np.ones(len(class1_train))]))
            X_test_list.append(np.concatenate([class2_test, class1_test]))
            y_test_list.append(np.concatenate([np.zeros(len(class2_test)), np.ones(len(class1_test))]))
            
            print(f"    {subject_id}: Train {len(class1_train)+len(class2_train)}, Test {len(class1_test)+len(class2_test)}")
            
        except Exception as e:
            print(f"    Error loading {subject_id}: {e}")
    
    if not X_train_list:
        print("  No data loaded successfully")
        return None, None, None, None
    
    X_train = np.concatenate(X_train_list)
    y_train = np.concatenate(y_train_list)
    X_test = np.concatenate(X_test_list)
    y_test = np.concatenate(y_test_list)
    
    print(f"  Global dataset: Train {X_train.shape}, Test {X_test.shape}")
    return X_train, y_train, X_test, y_test

def train_and_evaluate_models(X_train, y_train, X_test, y_test, dataset_config, scenario_config):
    """Train CSP+LDA classifier and return results"""
    results = {}
    
    print(f"  Feature matrix: {X_train.shape}")
    print(f"  Class distribution: Class0={np.sum(y_train==0)}, Class1={np.sum(y_train==1)}")
    
    # Define CSP configurations to test
    csp_configs = [
        {'n_components': 4},
        {'n_components': 6},
        {'n_components': 8},
    ]
    
    # Only LDA classifier
    classifier = LinearDiscriminantAnalysis()
    
    # Test different CSP configurations
    all_results = []
    
    for config_idx, csp_config in enumerate(csp_configs):
        print(f"    Testing CSP config {config_idx+1}/{len(csp_configs)}: {csp_config}")
        
        try:
            # Create and fit CSP
            csp = CSPFilter(**csp_config)
            csp.fit(X_train, y_train)
            
            # Extract features
            X_train_features = csp.transform(X_train)
            X_test_features = csp.transform(X_test)
            
            print(f"      Extracted features shape: {X_train_features.shape}")
            
            # Train LDA classifier
            classifier.fit(X_train_features, y_train)
            
            # Evaluate
            y_pred = classifier.predict(X_test_features)
            accuracy = accuracy_score(y_test, y_pred)
            balanced_accuracy = balanced_accuracy_score(y_test, y_pred)
            
            # Cross-validation
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            cv_scores = cross_val_score(classifier, X_train_features, y_train, cv=cv, scoring='balanced_accuracy')
            
            result = {
                'csp_config': csp_config,
                'classifier_name': 'LDA',
                'classifier': classifier,
                'csp': csp,
                'accuracy': accuracy,
                'balanced_accuracy': balanced_accuracy,
                'cv_mean': np.mean(cv_scores),
                'cv_std': np.std(cv_scores),
                'y_pred': y_pred,
                'n_features': X_train_features.shape[1]
            }
            
            all_results.append(result)
            
            print(f"        LDA: Acc={accuracy:.3f}, Bal_Acc={balanced_accuracy:.3f}, CV={np.mean(cv_scores):.3f}±{np.std(cv_scores):.3f}")
            
        except Exception as e:
            print(f"      Error with CSP config: {e}")
    
    if not all_results:
        raise ValueError("No successful model configurations!")
    
    # Find best configurations
    best_accuracy = max(all_results, key=lambda x: x['accuracy'])
    best_balanced = max(all_results, key=lambda x: x['balanced_accuracy'])
    best_cv = max(all_results, key=lambda x: x['cv_mean'])
    
    # Store results
    results = {
        'dataset': dataset_config['name'],
        'duration': dataset_config['duration'],
        'scenario': scenario_config['name'],
        'class1_label': scenario_config['class1_label'],
        'class2_label': scenario_config['class2_label'],
        'n_train_samples': len(y_train),
        'n_test_samples': len(y_test),
        'all_results': all_results,
        'best_accuracy': best_accuracy,
        'best_balanced_accuracy': best_balanced,
        'best_cv': best_cv,
        'n_configurations_tested': len(all_results)
    }
    
    print(f"    Best Accuracy: {best_accuracy['classifier_name']} ({best_accuracy['accuracy']:.3f})")
    print(f"    Best Balanced Acc: {best_balanced['classifier_name']} ({best_balanced['balanced_accuracy']:.3f})")
    print(f"    Best CV: {best_cv['classifier_name']} ({best_cv['cv_mean']:.3f})")
    
    return results

def save_models(results, models_dir):
    """Save trained models and results"""
    dataset_name = results['dataset']
    scenario_name = results['scenario']
    
    # Create model directory
    model_dir = models_dir / f"{dataset_name}_{scenario_name}_csp"
    model_dir.mkdir(exist_ok=True)
    
    # Save best models for each metric
    for metric in ['best_accuracy', 'best_balanced_accuracy', 'best_cv']:
        best_result = results[metric]
        
        model_package = {
            'csp': best_result['csp'],
            'classifier': best_result['classifier'],
            'classifier_name': best_result['classifier_name'],
            'csp_config': best_result['csp_config'],
            'accuracy': best_result['accuracy'],
            'balanced_accuracy': best_result['balanced_accuracy'],
            'cv_mean': best_result['cv_mean'],
            'cv_std': best_result['cv_std'],
            'n_features': best_result['n_features'],
            'dataset': dataset_name,
            'scenario': scenario_name,
            'model_type': f'csp_{metric}',
            'metadata': results
        }
        
        with open(model_dir / f'{metric}_model.pkl', 'wb') as f:
            pickle.dump(model_package, f)
    
    print(f"    Models saved to: {model_dir}")

def main():
    print("Comprehensive EEG CSP Classification Pipeline")
    print("=" * 50)
    
    # Create output directories
    models_dir = Path("classification_models_csp")
    results_dir = Path("classification_results_csp") 
    models_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)
    
    # Store all results
    all_results = []
    summary_data = []
    
    # Process each dataset version
    for dataset_config in DATASET_CONFIGS:
        print(f"\n{'='*70}")
        print(f"Processing Dataset: {dataset_config['name']} ({dataset_config['duration']})")
        print(f"{'='*70}")
        
        # Process each classification scenario
        for scenario_config in CLASSIFICATION_SCENARIOS:
            print(f"\n{'-'*50}")
            print(f"Scenario: {scenario_config['name']}")
            print(f"Classes: {scenario_config['class1_label']} vs {scenario_config['class2_label']}")
            print(f"{'-'*50}")
            
            # Load data
            X_train, y_train, X_test, y_test = load_data(
                dataset_config['name'], 
                scenario_config['name'], 
                SUBJECT_IDS
            )
            
            if X_train is None:
                print("  Skipping due to data loading error")
                continue
            
            # Train and evaluate models
            print("  Training CSP models...")
            try:
                results = train_and_evaluate_models(
                    X_train, y_train, X_test, y_test,
                    dataset_config, scenario_config
                )
                
                # Save models
                print("  Saving models...")
                save_models(results, models_dir)
                
                # Store results
                all_results.append(results)
                
                # Add to summary
                summary_data.append({
                    'Dataset': dataset_config['name'],
                    'Duration': dataset_config['duration'],
                    'Scenario': scenario_config['name'],
                    'Class1': scenario_config['class1_label'],
                    'Class2': scenario_config['class2_label'],
                    'N_Train': results['n_train_samples'],
                    'N_Test': results['n_test_samples'],
                    'N_Configs_Tested': results['n_configurations_tested'],
                    'Best_Accuracy': results['best_accuracy']['accuracy'],
                    'Best_Accuracy_Model': f"{results['best_accuracy']['classifier_name']}_{results['best_accuracy']['csp_config']}",
                    'Best_Balanced_Acc': results['best_balanced_accuracy']['balanced_accuracy'],
                    'Best_Balanced_Model': f"{results['best_balanced_accuracy']['classifier_name']}_{results['best_balanced_accuracy']['csp_config']}",
                    'Best_CV_Score': results['best_cv']['cv_mean'],
                    'Best_CV_Model': f"{results['best_cv']['classifier_name']}_{results['best_cv']['csp_config']}"
                })
                
            except Exception as e:
                print(f"  Error processing this configuration: {e}")
                continue
    
    # Create summary report
    print(f"\n{'='*70}")
    print("GENERATING SUMMARY REPORT")
    print(f"{'='*70}")
    
    # Save detailed results
    with open(results_dir / 'detailed_results.json', 'w') as f:
        # Convert non-serializable objects to strings
        serializable_results = []
        for result in all_results:
            clean_result = result.copy()
            # Remove model objects and keep only essential data
            clean_result['best_accuracy'] = {
                'classifier_name': result['best_accuracy']['classifier_name'],
                'csp_config': result['best_accuracy']['csp_config'],
                'accuracy': result['best_accuracy']['accuracy'],
                'balanced_accuracy': result['best_accuracy']['balanced_accuracy'],
                'cv_mean': result['best_accuracy']['cv_mean'],
                'n_features': result['best_accuracy']['n_features']
            }
            clean_result['best_balanced_accuracy'] = {
                'classifier_name': result['best_balanced_accuracy']['classifier_name'],
                'csp_config': result['best_balanced_accuracy']['csp_config'],
                'accuracy': result['best_balanced_accuracy']['accuracy'],
                'balanced_accuracy': result['best_balanced_accuracy']['balanced_accuracy'],
                'cv_mean': result['best_balanced_accuracy']['cv_mean'],
                'n_features': result['best_balanced_accuracy']['n_features']
            }
            clean_result['best_cv'] = {
                'classifier_name': result['best_cv']['classifier_name'],
                'csp_config': result['best_cv']['csp_config'],
                'accuracy': result['best_cv']['accuracy'],
                'balanced_accuracy': result['best_cv']['balanced_accuracy'],
                'cv_mean': result['best_cv']['cv_mean'],
                'n_features': result['best_cv']['n_features']
            }
            # Remove the all_results as it contains model objects
            del clean_result['all_results']
            serializable_results.append(clean_result)
        
        json.dump(serializable_results, f, indent=2)
    
    # Create summary CSV
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv(results_dir / 'summary_metrics.csv', index=False)
    
    # Create readable summary report
    with open(results_dir / 'summary_report.txt', 'w') as f:
        f.write("EEG CSP Classification Summary Report\n")
        f.write("=" * 50 + "\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write(f"Total Model Configurations Tested: {sum(r['n_configurations_tested'] for r in all_results)}\n")
        f.write(f"Datasets: {len(DATASET_CONFIGS)}\n")
        f.write(f"Scenarios: {len(CLASSIFICATION_SCENARIOS)}\n")
        f.write(f"Subjects: {len(SUBJECT_IDS)}\n\n")
        
        # Summary by dataset
        for dataset_config in DATASET_CONFIGS:
            f.write(f"\n{dataset_config['name']} ({dataset_config['duration']}):\n")
            f.write("-" * 40 + "\n")
            
            dataset_results = [r for r in summary_data if r['Dataset'] == dataset_config['name']]
            for result in dataset_results:
                f.write(f"  {result['Scenario']}:\n")
                f.write(f"    Best Accuracy: {result['Best_Accuracy']:.3f} ({result['Best_Accuracy_Model']})\n")
                f.write(f"    Best Balanced: {result['Best_Balanced_Acc']:.3f} ({result['Best_Balanced_Model']})\n")
                f.write(f"    Best CV Score: {result['Best_CV_Score']:.3f} ({result['Best_CV_Model']})\n")
                f.write(f"    Configurations Tested: {result['N_Configs_Tested']}\n\n")
    
    print(f"Results saved to:")
    print(f"  - {results_dir}/summary_metrics.csv")
    print(f"  - {results_dir}/summary_report.txt") 
    print(f"  - {results_dir}/detailed_results.json")
    print(f"  - {models_dir}/ (all trained models)")
    
    print(f"\n{'='*70}")
    print("CSP PIPELINE COMPLETED SUCCESSFULLY")
    print(f"{'='*70}")
    
    return all_results

if __name__ == '__main__':
    main()