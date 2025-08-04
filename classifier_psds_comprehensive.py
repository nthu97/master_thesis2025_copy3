import numpy as np
import pandas as pd
from scipy import signal
from scipy.signal import welch
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix
from sklearn.feature_selection import SelectKBest, f_classif
import matplotlib.pyplot as plt
import seaborn as sns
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

# Frequency bands for PSD analysis
FREQUENCY_BANDS = [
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

BAND_NAMES = [
    'Alpha', 'Low_Beta', 'Mid_Beta', 'High_Beta',
    'Low_Gamma', 'Mid_Gamma', 'High_Gamma', 'Very_High_Gamma',
    'Ultra_High_Gamma', 'Ultra_Ultra_High_Gamma', 
    'Extreme_High_Gamma', 'Extreme_Extreme_High_Gamma'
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

def extract_power_features(data, sfreq=1000, chunk_duration=0.5):
    """
    Extract power spectral density features from EEG data
    
    Parameters:
    - data: EEG data array (trials x channels x time_points)
    - sfreq: Sampling frequency
    - chunk_duration: Duration of chunks for temporal analysis
    
    Returns:
    - features: Feature matrix (trials x features)
    - feature_names: List of feature names
    """
    n_trials, n_channels, n_timepoints = data.shape
    chunk_size = int(chunk_duration * sfreq)
    total_duration = n_timepoints / sfreq
    n_chunks = int(total_duration / chunk_duration)
    
    features = []
    feature_names = []
    
    print(f"    Extracting PSD features: {n_trials} trials, {n_channels} channels, {n_chunks} chunks")
    
    for trial in range(n_trials):
        trial_features = []
        
        for chunk_idx in range(n_chunks):
            start_idx = chunk_idx * chunk_size
            end_idx = min(start_idx + chunk_size, n_timepoints)
            
            for ch in range(n_channels):
                # Get channel name
                ch_name = CHANNEL_NAMES[ch] if ch < len(CHANNEL_NAMES) else f"Ch{ch}"
                
                # Extract chunk data
                chunk_data = data[trial, ch, start_idx:end_idx]
                
                # Create time window label
                start_time = chunk_idx * chunk_duration
                end_time = start_time + chunk_duration
                time_window = f"{start_time:.1f}-{end_time:.1f}s"
                
                # Compute power spectral density using Welch's method
                freqs, psd = welch(chunk_data, fs=sfreq, nperseg=min(256, len(chunk_data)))
                
                # Extract power in each frequency band
                for band_idx, (low_freq, high_freq) in enumerate(FREQUENCY_BANDS):
                    # Find frequency indices for this band
                    freq_mask = (freqs >= low_freq) & (freqs <= high_freq)
                    
                    if np.any(freq_mask):
                        # Calculate mean power in this band
                        band_power = np.mean(psd[freq_mask])
                        trial_features.append(band_power)
                        
                        # Create feature name (only for first trial)
                        if trial == 0:
                            feature_names.append(f'{ch_name}_{time_window}_{BAND_NAMES[band_idx]}')
                    else:
                        # If no frequencies in this band, append zero
                        trial_features.append(0.0)
                        if trial == 0:
                            feature_names.append(f'{ch_name}_{time_window}_{BAND_NAMES[band_idx]}')
        
        features.append(trial_features)
    
    return np.array(features), feature_names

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

def train_and_evaluate_models(X_train, y_train, X_test, y_test, feature_names, dataset_config, scenario_config):
    """Train multiple classifiers and return results"""
    results = {}
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"  Feature matrix: {X_train_scaled.shape}")
    print(f"  Class distribution: Class0={np.sum(y_train==0)}, Class1={np.sum(y_train==1)}")
    
    # Define classifiers
    classifiers = {
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'SVM (RBF)': SVC(kernel='rbf', random_state=42),
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5)
    }
    
    # Model 1: All features
    print("    Training models with ALL features...")
    all_features_results = {}
    
    for name, classifier in classifiers.items():
        # Train model
        classifier.fit(X_train_scaled, y_train)
        
        # Evaluate
        y_pred = classifier.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)
        balanced_accuracy = balanced_accuracy_score(y_test, y_pred)
        
        all_features_results[name] = {
            'model': classifier,
            'accuracy': accuracy,
            'balanced_accuracy': balanced_accuracy,
            'y_pred': y_pred
        }
        
        print(f"      {name}: Acc={accuracy:.3f}, Bal_Acc={balanced_accuracy:.3f}")
    
    # Model 2: Top 50 features
    print("    Training models with TOP 50 features...")
    selector = SelectKBest(f_classif, k=min(50, X_train_scaled.shape[1]))
    X_train_selected = selector.fit_transform(X_train_scaled, y_train)
    X_test_selected = selector.transform(X_test_scaled)
    
    # Get selected features
    selected_indices = selector.get_support(indices=True)
    selected_features = [feature_names[i] for i in selected_indices]
    f_scores = selector.scores_[selected_indices]
    
    top50_results = {}
    
    for name, classifier_class in classifiers.items():
        # Create new instance for top50 training
        if name == 'Random Forest':
            classifier = RandomForestClassifier(n_estimators=100, random_state=42)
        elif name == 'SVM (RBF)':
            classifier = SVC(kernel='rbf', random_state=42)
        elif name == 'Logistic Regression':
            classifier = LogisticRegression(random_state=42, max_iter=1000)
        else:  # KNN
            classifier = KNeighborsClassifier(n_neighbors=5)
        
        # Train model
        classifier.fit(X_train_selected, y_train)
        
        # Evaluate
        y_pred = classifier.predict(X_test_selected)
        accuracy = accuracy_score(y_test, y_pred)
        balanced_accuracy = balanced_accuracy_score(y_test, y_pred)
        
        top50_results[name] = {
            'model': classifier,
            'accuracy': accuracy,
            'balanced_accuracy': balanced_accuracy,
            'y_pred': y_pred
        }
        
        print(f"      {name}: Acc={accuracy:.3f}, Bal_Acc={balanced_accuracy:.3f}")
    
    # Find best performing models
    best_all_name = max(all_features_results.items(), key=lambda x: x[1]['balanced_accuracy'])[0]
    best_top50_name = max(top50_results.items(), key=lambda x: x[1]['balanced_accuracy'])[0]
    
    # Store results
    results = {
        'dataset': dataset_config['name'],
        'duration': dataset_config['duration'],
        'scenario': scenario_config['name'],
        'class1_label': scenario_config['class1_label'],
        'class2_label': scenario_config['class2_label'],
        'n_features_total': len(feature_names),
        'n_features_selected': len(selected_features),
        'n_train_samples': len(y_train),
        'n_test_samples': len(y_test),
        'all_features': {
            'results': all_features_results,
            'best_model': best_all_name,
            'best_accuracy': all_features_results[best_all_name]['accuracy'],
            'best_balanced_accuracy': all_features_results[best_all_name]['balanced_accuracy'],
            'scaler': scaler
        },
        'top50_features': {
            'results': top50_results,
            'best_model': best_top50_name,
            'best_accuracy': top50_results[best_top50_name]['accuracy'],
            'best_balanced_accuracy': top50_results[best_top50_name]['balanced_accuracy'],
            'selector': selector,
            'selected_features': selected_features,
            'f_scores': f_scores.tolist(),
            'scaler': scaler
        }
    }
    
    print(f"    Best All Features: {best_all_name} (Bal_Acc={all_features_results[best_all_name]['balanced_accuracy']:.3f})")
    print(f"    Best Top50: {best_top50_name} (Bal_Acc={top50_results[best_top50_name]['balanced_accuracy']:.3f})")
    
    return results

def save_models(results, models_dir):
    """Save trained models and results"""
    dataset_name = results['dataset']
    scenario_name = results['scenario']
    
    # Create model directory
    model_dir = models_dir / f"{dataset_name}_{scenario_name}_psd"
    model_dir.mkdir(exist_ok=True)
    
    # Save all features models
    all_features_package = {
        'models': results['all_features']['results'],
        'scaler': results['all_features']['scaler'],
        'best_model_name': results['all_features']['best_model'],
        'dataset': dataset_name,
        'scenario': scenario_name,
        'model_type': 'all_features_psd',
        'n_features': results['n_features_total'],
        'metadata': results
    }
    
    with open(model_dir / 'all_features_models.pkl', 'wb') as f:
        pickle.dump(all_features_package, f)
    
    # Save top50 models
    top50_package = {
        'models': results['top50_features']['results'],
        'scaler': results['top50_features']['scaler'],
        'selector': results['top50_features']['selector'],
        'selected_features': results['top50_features']['selected_features'],
        'best_model_name': results['top50_features']['best_model'],
        'dataset': dataset_name,
        'scenario': scenario_name,
        'model_type': 'top50_features_psd',
        'n_features': results['n_features_selected'],
        'metadata': results
    }
    
    with open(model_dir / 'top50_features_models.pkl', 'wb') as f:
        pickle.dump(top50_package, f)
    
    print(f"    Models saved to: {model_dir}")

def main():
    print("Comprehensive EEG PSD Classification Pipeline")
    print("=" * 50)
    
    # Create output directories
    models_dir = Path("classification_models_psd")
    results_dir = Path("classification_results_psd") 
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
            
            # Extract PSD features
            print("  Extracting PSD features...")
            chunk_duration = 0.5 if dataset_config['duration'] != '0.5s' else 0.25  # Adjust for very short epochs
            train_features, feature_names = extract_power_features(
                X_train, dataset_config['sfreq'], chunk_duration
            )
            test_features, _ = extract_power_features(
                X_test, dataset_config['sfreq'], chunk_duration
            )
            
            # Train and evaluate models
            print("  Training models...")
            results = train_and_evaluate_models(
                train_features, y_train, test_features, y_test,
                feature_names, dataset_config, scenario_config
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
                'N_Features_Total': results['n_features_total'],
                'N_Train': results['n_train_samples'],
                'N_Test': results['n_test_samples'],
                'All_Features_Best_Model': results['all_features']['best_model'],
                'All_Features_Acc': results['all_features']['best_accuracy'],
                'All_Features_Bal_Acc': results['all_features']['best_balanced_accuracy'],
                'Top50_Best_Model': results['top50_features']['best_model'],
                'Top50_Features_Acc': results['top50_features']['best_accuracy'],
                'Top50_Features_Bal_Acc': results['top50_features']['best_balanced_accuracy'],
                'Improvement_Acc': results['top50_features']['best_accuracy'] - results['all_features']['best_accuracy'],
                'Improvement_Bal_Acc': results['top50_features']['best_balanced_accuracy'] - results['all_features']['best_balanced_accuracy']
            })
    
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
            clean_result['all_features'] = {
                'best_model': result['all_features']['best_model'],
                'best_accuracy': result['all_features']['best_accuracy'],
                'best_balanced_accuracy': result['all_features']['best_balanced_accuracy']
            }
            clean_result['top50_features'] = {
                'best_model': result['top50_features']['best_model'],
                'best_accuracy': result['top50_features']['best_accuracy'],
                'best_balanced_accuracy': result['top50_features']['best_balanced_accuracy'],
                'selected_features': result['top50_features']['selected_features'],
                'f_scores': result['top50_features']['f_scores']
            }
            serializable_results.append(clean_result)
        
        json.dump(serializable_results, f, indent=2)
    
    # Create summary CSV
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv(results_dir / 'summary_metrics.csv', index=False)
    
    # Create readable summary report
    with open(results_dir / 'summary_report.txt', 'w') as f:
        f.write("EEG PSD Classification Summary Report\n")
        f.write("=" * 50 + "\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write(f"Total Models Trained: {len(all_results) * 8}\n")  # 4 classifiers × 2 feature sets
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
                f.write(f"    All Features ({result['All_Features_Best_Model']}): Acc={result['All_Features_Acc']:.3f}, Bal_Acc={result['All_Features_Bal_Acc']:.3f}\n")
                f.write(f"    Top 50 ({result['Top50_Best_Model']}):       Acc={result['Top50_Features_Acc']:.3f}, Bal_Acc={result['Top50_Features_Bal_Acc']:.3f}\n")
                f.write(f"    Improvement:  Acc={result['Improvement_Acc']:+.3f}, Bal_Acc={result['Improvement_Bal_Acc']:+.3f}\n\n")
    
    print(f"Results saved to:")
    print(f"  - {results_dir}/summary_metrics.csv")
    print(f"  - {results_dir}/summary_report.txt") 
    print(f"  - {results_dir}/detailed_results.json")
    print(f"  - {models_dir}/ (all trained models)")
    
    print(f"\n{'='*70}")
    print("PSD PIPELINE COMPLETED SUCCESSFULLY")
    print(f"{'='*70}")
    
    return all_results

if __name__ == '__main__':
    main()