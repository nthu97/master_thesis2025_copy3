import numpy as np
from scipy import signal
from scipy.stats import skew, kurtosis
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import os
import pickle
import json
import pandas as pd
from datetime import datetime
from pathlib import Path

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
FREQUENCY_BANDS = {
    'delta': (0.5, 4), 'theta': (4, 8), 'alpha': (8, 13),
    'beta': (13, 30), 'gamma': (30, 50), 'high_gamma': (50, 100)
}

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

def extract_all_features(X, sfreq=1000):
    """Extract comprehensive EEG features"""
    n_trials, n_channels, n_times = X.shape
    all_features = []
    feature_names = []
    
    print(f"  Extracting features from {n_trials} trials, {n_channels} channels...")
    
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
    
    print(f"  Extracted {features.shape[1]} features per trial")
    return features, feature_names

def load_data(dataset_name, scenario_name, subject_ids):
    """Load and combine data for specific dataset and scenario"""
    print(f"  Loading data for scenario: {scenario_name}")
    
    data_dir = Path('training_data') / dataset_name / scenario_name
    
    if not data_dir.exists():
        print(f"  Error: Directory {data_dir} does not exist")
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
    """Train both top50 and all-features models and return results"""
    results = {}
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"  Feature matrix: {X_train_scaled.shape}")
    print(f"  Class distribution: Class0={np.sum(y_train==0)}, Class1={np.sum(y_train==1)}")
    
    # Model 1: All features
    print("    Training model with ALL features...")
    lr_all = LogisticRegression(max_iter=1000, random_state=42)
    lr_all.fit(X_train_scaled, y_train)
    
    y_pred_all = lr_all.predict(X_test_scaled)
    acc_all = accuracy_score(y_test, y_pred_all)
    bal_acc_all = balanced_accuracy_score(y_test, y_pred_all)
    
    # Model 2: Top 50 features
    print("    Training model with TOP 50 features...")
    selector = SelectKBest(f_classif, k=min(50, X_train_scaled.shape[1]))
    X_train_selected = selector.fit_transform(X_train_scaled, y_train)
    X_test_selected = selector.transform(X_test_scaled)
    
    # Get selected features
    selected_indices = selector.get_support(indices=True)
    selected_features = [feature_names[i] for i in selected_indices]
    f_scores = selector.scores_[selected_indices]
    
    lr_selected = LogisticRegression(max_iter=1000, random_state=42)
    lr_selected.fit(X_train_selected, y_train)
    
    y_pred_selected = lr_selected.predict(X_test_selected)
    acc_selected = accuracy_score(y_test, y_pred_selected)
    bal_acc_selected = balanced_accuracy_score(y_test, y_pred_selected)
    
    # Store results
    results = {
        'dataset': dataset_config['name'],
        'duration': dataset_config['duration'],
        'scenario': scenario_config['name'],
        'class1_label': scenario_config['class1_label'],
        'class2_label': scenario_config['class2_label'],
        'n_features_total': X_train_scaled.shape[1],
        'n_features_selected': len(selected_features),
        'n_train_samples': len(X_train),
        'n_test_samples': len(X_test),
        'class0_train': int(np.sum(y_train==0)),
        'class1_train': int(np.sum(y_train==1)),
        'class0_test': int(np.sum(y_test==0)),
        'class1_test': int(np.sum(y_test==1)),
        'all_features': {
            'accuracy': acc_all,
            'balanced_accuracy': bal_acc_all,
            'model': lr_all,
            'scaler': scaler
        },
        'top50_features': {
            'accuracy': acc_selected,
            'balanced_accuracy': bal_acc_selected,
            'model': lr_selected,
            'scaler': scaler,
            'selector': selector,
            'selected_features': selected_features,
            'f_scores': f_scores.tolist()
        }
    }
    
    print(f"    ALL features: Acc={acc_all:.3f}, Bal_Acc={bal_acc_all:.3f}")
    print(f"    TOP 50 features: Acc={acc_selected:.3f}, Bal_Acc={bal_acc_selected:.3f}")
    
    return results

def save_models(results, models_dir):
    """Save models to disk"""
    dataset_name = results['dataset']
    scenario_name = results['scenario']
    
    # Create specific directory for this combination
    model_dir = Path(models_dir) / dataset_name / scenario_name
    model_dir.mkdir(parents=True, exist_ok=True)
    
    # Save all-features model
    all_features_package = {
        'model': results['all_features']['model'],
        'scaler': results['all_features']['scaler'],
        'feature_names': None,  # All features used
        'dataset': dataset_name,
        'scenario': scenario_name,
        'model_type': 'all_features',
        'n_features': results['n_features_total'],
        'metadata': results
    }
    
    with open(model_dir / 'all_features_model.pkl', 'wb') as f:
        pickle.dump(all_features_package, f)
    
    # Save top50 model
    top50_package = {
        'model': results['top50_features']['model'],
        'scaler': results['top50_features']['scaler'],
        'selector': results['top50_features']['selector'],
        'selected_features': results['top50_features']['selected_features'],
        'dataset': dataset_name,
        'scenario': scenario_name,
        'model_type': 'top50_features',
        'n_features': results['n_features_selected'],
        'metadata': results
    }
    
    with open(model_dir / 'top50_features_model.pkl', 'wb') as f:
        pickle.dump(top50_package, f)
    
    print(f"    Models saved to: {model_dir}")

def main():
    print("Comprehensive EEG Classification Pipeline")
    print("=" * 50)
    
    # Create output directories
    models_dir = Path("classification_models")
    results_dir = Path("classification_results") 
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
            
            # Extract features
            print("  Extracting features...")
            train_features, feature_names = extract_all_features(X_train, dataset_config['sfreq'])
            test_features, _ = extract_all_features(X_test, dataset_config['sfreq'])
            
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
                'All_Features_Acc': results['all_features']['accuracy'],
                'All_Features_Bal_Acc': results['all_features']['balanced_accuracy'],
                'Top50_Features_Acc': results['top50_features']['accuracy'],
                'Top50_Features_Bal_Acc': results['top50_features']['balanced_accuracy'],
                'Improvement_Acc': results['top50_features']['accuracy'] - results['all_features']['accuracy'],
                'Improvement_Bal_Acc': results['top50_features']['balanced_accuracy'] - results['all_features']['balanced_accuracy']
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
            # Remove model objects
            clean_result['all_features'] = {
                'accuracy': result['all_features']['accuracy'],
                'balanced_accuracy': result['all_features']['balanced_accuracy']
            }
            clean_result['top50_features'] = {
                'accuracy': result['top50_features']['accuracy'],
                'balanced_accuracy': result['top50_features']['balanced_accuracy'],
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
        f.write("EEG Classification Summary Report\n")
        f.write("=" * 50 + "\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write(f"Total Models Trained: {len(all_results) * 2}\n")  # 2 models per result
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
                f.write(f"    All Features: Acc={result['All_Features_Acc']:.3f}, Bal_Acc={result['All_Features_Bal_Acc']:.3f}\n")
                f.write(f"    Top 50:       Acc={result['Top50_Features_Acc']:.3f}, Bal_Acc={result['Top50_Features_Bal_Acc']:.3f}\n")
                f.write(f"    Improvement:  Acc={result['Improvement_Acc']:+.3f}, Bal_Acc={result['Improvement_Bal_Acc']:+.3f}\n\n")
    
    print(f"Results saved to:")
    print(f"  - {results_dir}/summary_metrics.csv")
    print(f"  - {results_dir}/summary_report.txt") 
    print(f"  - {results_dir}/detailed_results.json")
    print(f"  - {models_dir}/ (all trained models)")
    
    print(f"\n{'='*70}")
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print(f"{'='*70}")
    
    return all_results

if __name__ == '__main__':
    main()