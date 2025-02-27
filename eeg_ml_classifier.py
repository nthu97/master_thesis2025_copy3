import mne
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, roc_curve
from sklearn.model_selection import cross_val_predict
import joblib
import seaborn as sns
import pywt

def extract_features_from_epochs(class_epochs: Dict[str, mne.Epochs],
                              bands: Dict[str, Tuple[float, float]],
                              motor_channels: List[str] = ['C3', 'Cz', 'C4'],
                              language_channels: List[str] = ['T7', 'CP5', 'CP6', 'T8'],
                              executive_channels: List[str] = ['F3', 'Fz', 'F4', 'FC1', 'FC2']):
    """
    Extract a comprehensive set of features from EEG epochs for classification.
    
    Parameters
    ----------
    class_epochs : Dict[str, mne.Epochs]
        Dictionary of epochs for different classes
    bands : Dict[str, Tuple[float, float]]
        Dictionary of frequency bands with (min, max) values in Hz
    motor_channels : List[str]
        Motor and pre-motor channels
    language_channels : List[str]
        Language-related channels
    executive_channels : List[str]
        Frontal executive channels
    
    Returns
    -------
    X : numpy.ndarray
        Feature matrix
    y : numpy.ndarray
        Class labels
    feature_names : List[str]
        Names of the extracted features
    """
    print("\nExtracting features from epochs...")
    
    # We'll only use the 'inner' and 'rest' classes for binary classification
    target_classes = ['inner', 'rest']
    
    # Check if the required classes exist
    for cls in target_classes:
        if cls not in class_epochs:
            raise ValueError(f"Class '{cls}' not found in the provided epochs")
    
    # Initialize lists for features and labels
    all_features = []
    all_labels = []
    
    # Organize ROIs
    roi_channels = {
        'motor': motor_channels,
        'language': language_channels,
        'executive': executive_channels
    }
    
    # Get a list of all channels used in any ROI
    all_roi_channels = list(set(motor_channels + language_channels + executive_channels))
    
    # Process each target class
    for class_name in target_classes:
        epochs = class_epochs[class_name]
        epochs_data = epochs.get_data()  # [epochs, channels, time]
        sampling_rate = epochs.info['sfreq']
        times = epochs.times
        
        # For each epoch in this class
        for epoch_idx in range(len(epochs)):
            # Dictionary to store all features for this epoch
            epoch_features = {}
            
            # Get epoch data
            epoch_data = epochs_data[epoch_idx]  # [channels, time]
            
            # 1. SPECTRAL FEATURES
            # Use epochs.compute_psd() instead of mne.time_frequency.psd_welch
            # This is the current API in newer MNE versions
            try:
                # First try to compute PSD for a single epoch
                psd = epochs[epoch_idx].compute_psd(method='welch', fmin=0, fmax=100, n_fft=1024)
                psds = psd.get_data()  # Get power values [channels, frequencies]
                freqs = psd.freqs     # Get frequency values
                
                # Debug the shape of the PSD data
                print(f"PSD data shape: {psds.shape}, freqs shape: {freqs.shape}")
                
                # Extract band powers for all channels
                for band_name, (fmin, fmax) in bands.items():
                    # Find frequencies in the band
                    freq_idx = np.logical_and(freqs >= fmin, freqs <= fmax)
                    
                    # For each ROI
                    for roi_name, channels in roi_channels.items():
                        # Get channel indices in this ROI
                        ch_indices = [epochs.ch_names.index(ch) for ch in channels 
                                    if ch in epochs.ch_names]
                        
                        if ch_indices:
                            # Average band power across channels in this ROI and frequencies in this band
                            # Handle different dimensions based on the actual shape
                            if len(psds.shape) == 2:  # [channels, frequencies]
                                band_power = np.mean(psds[ch_indices][:, freq_idx])
                                # Total power across all frequencies
                                total_power = np.mean(np.sum(psds[ch_indices], axis=1))
                                # For spectral entropy
                                band_powers = np.mean(psds[ch_indices][:, freq_idx], axis=0)
                            elif len(psds.shape) == 3:  # [epochs, channels, frequencies] or similar
                                band_power = np.mean(psds[:, ch_indices][:, :, freq_idx])
                                # Total power
                                total_power = np.mean(np.sum(psds[:, ch_indices], axis=2))
                                # For spectral entropy
                                band_powers = np.mean(psds[:, ch_indices][:, :, freq_idx], axis=(0, 1))
                            else:
                                # Fallback if dimensions don't match expectations
                                print(f"Warning: Unexpected PSD shape {psds.shape}. Using simplified calculation.")
                                band_power = 0
                                total_power = 1
                                band_powers = np.ones(1)
                            
                            epoch_features[f'power_{band_name}_{roi_name}'] = band_power
                            
                            # Calculate relative power (normalized by total power in ROI)
                            if total_power > 0:
                                rel_power = band_power / total_power
                            else:
                                rel_power = 0
                            epoch_features[f'rel_power_{band_name}_{roi_name}'] = rel_power
                            
                            # Spectral entropy for this band and ROI
                            if np.sum(band_powers) > 0:
                                norm_powers = band_powers / np.sum(band_powers)
                                spectral_entropy = -np.sum(norm_powers * np.log2(norm_powers + 1e-10))
                                epoch_features[f'spectral_entropy_{band_name}_{roi_name}'] = spectral_entropy
                            else:
                                epoch_features[f'spectral_entropy_{band_name}_{roi_name}'] = 0
                    
                    # Calculate power ratios between bands for specific ROIs
                    if band_name == 'alpha':
                        # Alpha/Theta ratio for executive areas (attention marker)
                        exec_ch_indices = [epochs.ch_names.index(ch) for ch in executive_channels 
                                         if ch in epochs.ch_names]
                        if exec_ch_indices:
                            theta_idx = np.logical_and(freqs >= bands['theta'][0], freqs <= bands['theta'][1])
                            
                            # Adapt calculation based on PSD shape
                            if len(psds.shape) == 2:  # [channels, frequencies]
                                alpha_power = np.mean(psds[exec_ch_indices][:, freq_idx])
                                theta_power = np.mean(psds[exec_ch_indices][:, theta_idx])
                            elif len(psds.shape) == 3:
                                alpha_power = np.mean(psds[:, exec_ch_indices][:, :, freq_idx])
                                theta_power = np.mean(psds[:, exec_ch_indices][:, :, theta_idx])
                            else:
                                alpha_power = 0
                                theta_power = 1
                            
                            if theta_power > 0:
                                epoch_features['alpha_theta_ratio_executive'] = alpha_power / theta_power
                            else:
                                epoch_features['alpha_theta_ratio_executive'] = 0
                    
                    # Asymmetry features for homologous channels
                    asymmetry_pairs = [('C3', 'C4'), ('F3', 'F4'), ('T7', 'T8'), ('CP5', 'CP6')]
                    for left_ch, right_ch in asymmetry_pairs:
                        if left_ch in epochs.ch_names and right_ch in epochs.ch_names:
                            left_idx = epochs.ch_names.index(left_ch)
                            right_idx = epochs.ch_names.index(right_ch)
                            
                            # Adapt calculation based on PSD shape
                            if len(psds.shape) == 2:  # [channels, frequencies]
                                left_power = np.mean(psds[left_idx, freq_idx])
                                right_power = np.mean(psds[right_idx, freq_idx])
                            elif len(psds.shape) == 3:
                                left_power = np.mean(psds[:, left_idx, freq_idx])
                                right_power = np.mean(psds[:, right_idx, freq_idx])
                            else:
                                left_power = 0
                                right_power = 0
                            
                            # Calculate asymmetry index: (R-L)/(R+L)
                            if (left_power + right_power) > 0:
                                asymmetry = (right_power - left_power) / (right_power + left_power)
                                epoch_features[f'asymmetry_{band_name}_{left_ch}_{right_ch}'] = asymmetry
                            else:
                                epoch_features[f'asymmetry_{band_name}_{left_ch}_{right_ch}'] = 0
            
            except Exception as e:
                print(f"Warning: Could not compute spectral features for {class_name}, epoch {epoch_idx}: {e}")
                print("Using simplified spectral features instead.")
                
                # Add simple band power features based on FFT
                for band_name, (fmin, fmax) in bands.items():
                    for roi_name, channels in roi_channels.items():
                        ch_indices = [epochs.ch_names.index(ch) for ch in channels 
                                    if ch in epochs.ch_names]
                        
                        if ch_indices:
                            # Average the signals across channels in this ROI
                            roi_data = np.mean(epoch_data[ch_indices, :], axis=0)
                            
                            # Apply FFT
                            fft_vals = np.abs(np.fft.rfft(roi_data))
                            fft_freqs = np.fft.rfftfreq(len(roi_data), 1.0/sampling_rate)
                            
                            # Get band power
                            band_mask = np.logical_and(fft_freqs >= fmin, fft_freqs <= fmax)
                            band_power = np.mean(fft_vals[band_mask]) if np.any(band_mask) else 0
                            
                            # Add features
                            epoch_features[f'power_{band_name}_{roi_name}'] = band_power
                            
                            # Add normalized power
                            total_power = np.sum(fft_vals)
                            rel_power = band_power / total_power if total_power > 0 else 0
                            epoch_features[f'rel_power_{band_name}_{roi_name}'] = rel_power
            
            # 2. TEMPORAL FEATURES
            
            # For each ROI, calculate temporal statistics
            for roi_name, channels in roi_channels.items():
                # Get channel indices in this ROI
                ch_indices = [epochs.ch_names.index(ch) for ch in channels 
                            if ch in epochs.ch_names]
                
                if ch_indices:
                    # Average the signals across channels in this ROI
                    roi_data = np.mean(epoch_data[ch_indices, :], axis=0)
                    
                    # Basic statistics
                    epoch_features[f'mean_{roi_name}'] = np.mean(roi_data)
                    epoch_features[f'std_{roi_name}'] = np.std(roi_data)
                    epoch_features[f'skew_{roi_name}'] = stats.skew(roi_data)
                    epoch_features[f'kurtosis_{roi_name}'] = stats.kurtosis(roi_data)
                    
                    # Hjorth parameters
                    diff1 = np.diff(roi_data)
                    diff2 = np.diff(diff1)
                    
                    activity = np.var(roi_data)
                    mobility = np.sqrt(np.var(diff1) / (activity + 1e-10))
                    complexity = np.sqrt(np.var(diff2) / (np.var(diff1) + 1e-10)) / (mobility + 1e-10)
                    
                    epoch_features[f'hjorth_activity_{roi_name}'] = activity
                    epoch_features[f'hjorth_mobility_{roi_name}'] = mobility
                    epoch_features[f'hjorth_complexity_{roi_name}'] = complexity
                    
                    # Sample entropy (simplified calculation)
                    try:
                        # Downsample to speed up calculation if needed
                        sampen = sample_entropy(roi_data[::4], order=2, metric='chebyshev')
                        epoch_features[f'sample_entropy_{roi_name}'] = sampen
                    except Exception as e:
                        print(f"Warning: Could not calculate sample entropy for {roi_name}: {e}")
                        # Use a placeholder value
                        epoch_features[f'sample_entropy_{roi_name}'] = 0
            
            # 3. CONNECTIVITY FEATURES
            
            # Phase synchrony between motor and language areas
            motor_indices = [epochs.ch_names.index(ch) for ch in motor_channels 
                           if ch in epochs.ch_names]
            lang_indices = [epochs.ch_names.index(ch) for ch in language_channels 
                          if ch in epochs.ch_names]
            
            if motor_indices and lang_indices:
                # Average signals for each region
                motor_avg = np.mean(epoch_data[motor_indices, :], axis=0)
                lang_avg = np.mean(epoch_data[lang_indices, :], axis=0)
                
                # Simple correlation as a measure of connectivity
                corr = np.corrcoef(motor_avg, lang_avg)[0, 1]
                epoch_features['motor_language_correlation'] = corr
                
                # Phase Locking Value (simplistic implementation)
                try:
                    from scipy.signal import hilbert
                    
                    # Apply Hilbert transform to get analytic signal
                    motor_analytic = hilbert(motor_avg)
                    lang_analytic = hilbert(lang_avg)
                    
                    # Extract phase from analytic signal
                    motor_phase = np.angle(motor_analytic)
                    lang_phase = np.angle(lang_analytic)
                    
                    # Calculate phase difference
                    phase_diff = motor_phase - lang_phase
                    
                    # Calculate PLV
                    plv = np.abs(np.mean(np.exp(1j * phase_diff)))
                    epoch_features['motor_language_plv'] = plv
                except Exception as e:
                    print(f"Warning: Could not calculate PLV: {e}")
                    epoch_features['motor_language_plv'] = 0
            
            # 4. WAVELET FEATURES
            
            # Extract wavelet coefficients for motor areas (relevant for speech preparation)
            motor_indices = [epochs.ch_names.index(ch) for ch in motor_channels 
                           if ch in epochs.ch_names]
                           
            if motor_indices:
                # Average motor signals
                motor_avg = np.mean(epoch_data[motor_indices, :], axis=0)
                
                # Calculate wavelet coefficients
                try:
                    # Use PyWavelets for wavelet decomposition
                    coeffs = pywt.wavedec(motor_avg, 'db4', level=4)
                    
                    # Add energy of wavelet coefficients as features
                    for i, coef in enumerate(coeffs):
                        energy = np.sum(coef**2)
                        epoch_features[f'wavelet_energy_level_{i}'] = energy
                except Exception as e:
                    print(f"Warning: Could not calculate wavelets: {e}")
                    # Add placeholder values
                    for i in range(5):  # 4 levels + approximation
                        epoch_features[f'wavelet_energy_level_{i}'] = 0
            
            # Store features and label for this epoch
            all_features.append(epoch_features)
            all_labels.append(class_name)
    
    # Convert to pandas DataFrame for easier handling
    features_df = pd.DataFrame(all_features)
    
    # Handle any potential errors
    if features_df.empty:
        raise ValueError("No features could be extracted from the data")
    
    # Remove any constant features or NaN/infinite values
    features_df = features_df.replace([np.inf, -np.inf], np.nan)
    features_df = features_df.fillna(0)  # Replace NaNs with zeros
    
    # Remove constant features
    const_features = [col for col in features_df.columns if features_df[col].std() < 1e-10]
    features_df = features_df.drop(columns=const_features)
    
    # Get feature names and values
    feature_names = features_df.columns.tolist()
    X = features_df.values
    
    # Convert labels to numerical values
    y = np.array([1 if label == 'inner' else 0 for label in all_labels])
    
    print(f"Extracted {X.shape[1]} features from {X.shape[0]} epochs")
    
    return X, y, feature_names

def train_classifier(X, y, feature_names, output_dir='models'):
    """
    Train a classifier for inner speech vs. rest and evaluate its performance.
    
    Parameters
    ----------
    X : numpy.ndarray
        Feature matrix
    y : numpy.ndarray
        Class labels
    feature_names : List[str]
        Names of the features
    output_dir : str
        Directory to save models and results
    
    Returns
    -------
    dict
        Dictionary with trained models and evaluation results
    """
    print("\nTraining and evaluating classifier...")
    
    # Create output directory if it doesn't exist
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Initialize results dictionary
    results = {}
    
    # Define cross-validation strategy
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    # Define pipelines with different classifiers
    pipelines = {
        'svm': Pipeline([
            ('scaler', StandardScaler()),
            ('feature_selection', SelectFromModel(RandomForestClassifier(n_estimators=100, random_state=42))),
            ('classifier', SVC(probability=True, random_state=42))
        ]),
        'rf': Pipeline([
            ('scaler', StandardScaler()),
            ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
        ])
    }
    
    # Evaluate each pipeline
    for name, pipeline in pipelines.items():
        print(f"\nEvaluating {name.upper()} classifier...")
        
        # Perform cross-validation
        cv_results = cross_validate(
            pipeline, X, y, 
            cv=cv,
            scoring=['accuracy', 'f1', 'roc_auc'],
            return_estimator=True
        )
        
        # Store results
        results[name] = {
            'cv_results': cv_results,
            'accuracy': cv_results['test_accuracy'].mean(),
            'f1': cv_results['test_f1'].mean(),
            'roc_auc': cv_results['test_roc_auc'].mean(),
            'accuracy_std': cv_results['test_accuracy'].std(),
            'f1_std': cv_results['test_f1'].std(),
            'roc_auc_std': cv_results['test_roc_auc'].std(),
        }
        
        print(f"Average Accuracy: {results[name]['accuracy']:.3f} ± {results[name]['accuracy_std']:.3f}")
        print(f"Average F1 Score: {results[name]['f1']:.3f} ± {results[name]['f1_std']:.3f}")
        print(f"Average ROC AUC: {results[name]['roc_auc']:.3f} ± {results[name]['roc_auc_std']:.3f}")
        
        # Get the best model (highest accuracy)
        best_idx = np.argmax(cv_results['test_accuracy'])
        best_model = cv_results['estimator'][best_idx]
        
        # Save the best model
        joblib.dump(best_model, f"{output_dir}/{name}_best_model.pkl")
        results[name]['best_model'] = best_model
        
        # If using a feature selector, get important features
        if 'feature_selection' in pipeline.named_steps:
            try:
                # For RF, we can get feature importances directly
                if name == 'rf':
                    importances = best_model.named_steps['classifier'].feature_importances_
                    indices = np.argsort(importances)[::-1]
                    
                    # Store top features
                    results[name]['top_features'] = [(feature_names[i], importances[i]) 
                                                  for i in indices[:20]]
                
                # For other models with SelectFromModel, get selected features
                selector = best_model.named_steps['feature_selection']
                mask = selector.get_support()
                selected_features = [feature_names[i] for i in range(len(feature_names)) if mask[i]]
                results[name]['selected_features'] = selected_features
                
                print(f"Selected {len(selected_features)} features")
            except Exception as e:
                print(f"Could not extract feature importances: {e}")
    
    # Find best overall model based on ROC AUC
    best_model_name = max(results.keys(), key=lambda k: results[k]['roc_auc'])
    results['best_model_name'] = best_model_name
    results['best_overall_model'] = results[best_model_name]['best_model']
    
    print(f"\nBest model: {best_model_name.upper()} with ROC AUC: {results[best_model_name]['roc_auc']:.3f}")
    
    return results


def plot_classification_results(X, y, results, feature_names, output_dir='figures'):
    """
    Create visualizations of classification results.
    
    Parameters
    ----------
    X : numpy.ndarray
        Feature matrix
    y : numpy.ndarray
        Class labels
    results : dict
        Results from classifier training
    feature_names : List[str]
        Names of the features
    output_dir : str
        Directory to save figures
    """
    print("\nGenerating classification visualization plots...")
    
    # Create output directory if it doesn't exist
    output_dir_path = Path(output_dir) / "classification"
    output_dir_path.mkdir(parents=True, exist_ok=True)
    
    # Get best model
    best_model_name = results['best_model_name']
    best_model = results[best_model_name]['best_model']
    
    # 1. Feature Importance Plot
    if 'top_features' in results[best_model_name]:
        top_features = results[best_model_name]['top_features']
        
        plt.figure(figsize=(10, 8))
        features = [f[0] for f in top_features[:15]]
        importances = [f[1] for f in top_features[:15]]
        
        # Create horizontal bar plot of feature importances
        plt.barh(range(len(features)), importances, align='center')
        plt.yticks(range(len(features)), features)
        plt.xlabel('Importance')
        plt.ylabel('Feature')
        plt.title(f'Top 15 Features for Inner Speech Classification')
        
        # Save the figure
        plt.tight_layout()
        plt.savefig(f"{output_dir_path}/feature_importance.png", dpi=300)
        plt.close()
    
    # 2. ROC Curve with Cross-Validation
    plt.figure(figsize=(10, 8))
    
    # Use one model to generate predictions for ROC curve
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    tprs = []
    aucs = []
    mean_fpr = np.linspace(0, 1, 100)
    
    # Plot ROC curves for each fold
    for i, (train, test) in enumerate(cv.split(X, y)):
        # Train the model on this fold
        best_model.fit(X[train], y[train])
        
        # Get probability predictions
        if hasattr(best_model, 'predict_proba'):
            y_score = best_model.predict_proba(X[test])[:, 1]
        else:
            y_score = best_model.decision_function(X[test])
        
        # Compute ROC curve and AUC
        fpr, tpr, _ = roc_curve(y[test], y_score)
        tprs.append(np.interp(mean_fpr, fpr, tpr))
        tprs[-1][0] = 0.0
        roc_auc = roc_auc_score(y[test], y_score)
        aucs.append(roc_auc)
        
        # Plot ROC curve for this fold
        plt.plot(fpr, tpr, lw=1, alpha=0.3,
                 label=f'ROC fold {i+1} (AUC = {roc_auc:.2f})')
    
    # Plot the mean ROC curve
    mean_tpr = np.mean(tprs, axis=0)
    mean_tpr[-1] = 1.0
    mean_auc = np.mean(aucs)
    std_auc = np.std(aucs)
    plt.plot(mean_fpr, mean_tpr, 'b-',
             label=f'Mean ROC (AUC = {mean_auc:.2f} ± {std_auc:.2f})',
             lw=2, alpha=0.8)
    
    # Plot standard deviation area
    std_tpr = np.std(tprs, axis=0)
    tprs_upper = np.minimum(mean_tpr + std_tpr, 1)
    tprs_lower = np.maximum(mean_tpr - std_tpr, 0)
    plt.fill_between(mean_fpr, tprs_lower, tprs_upper, color='grey', alpha=0.2,
                     label=r'± 1 std. dev.')
    
    # Plot the diagonal
    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    
    # Set plot properties
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve for Inner Speech vs. Rest Classification')
    plt.legend(loc="lower right")
    
    # Save the figure
    plt.tight_layout()
    plt.savefig(f"{output_dir_path}/roc_curve.png", dpi=300)
    plt.close()
    
    # 3. Confusion Matrix
    # Get predictions
    y_pred = cross_val_predict(best_model, X, y, cv=5)
    
    # Calculate confusion matrix
    cm = confusion_matrix(y, y_pred)
    
    # Plot confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Rest', 'Inner Speech'],
                yticklabels=['Rest', 'Inner Speech'])
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.title('Confusion Matrix')
    
    # Save the figure
    plt.tight_layout()
    plt.savefig(f"{output_dir_path}/confusion_matrix.png", dpi=300)
    plt.close()
    
    # 4. Classification Report
    report = classification_report(y, y_pred, target_names=['Rest', 'Inner Speech'])
    
    # Save classification report to a text file
    with open(f"{output_dir_path}/classification_report.txt", 'w') as f:
        f.write(f"Classification Report for Inner Speech vs. Rest\n")
        f.write(f"Model: {best_model_name.upper()}\n\n")
        f.write(report)
    
    print("\nClassification results saved to:", output_dir_path)


def run_inner_speech_classification(class_epochs, output_base_dir='results'):
    """
    Run the complete classification pipeline for inner speech vs. rest.
    
    Parameters
    ----------
    class_epochs : Dict[str, mne.Epochs]
        Dictionary of epochs for different classes
    output_base_dir : str
        Base directory for outputs
    
    Returns
    -------
    dict
        Results of the classification
    """
    print("\n" + "="*50)
    print("INNER SPEECH CLASSIFICATION PIPELINE")
    print("="*50)
    
    # Create output directories
    output_dir = Path(output_base_dir)
    figures_dir = output_dir / "figures"
    models_dir = output_dir / "models"
    
    for dir_path in [output_dir, figures_dir, models_dir]:
        dir_path.mkdir(parents=True, exist_ok=True)
    
    # Define frequency bands of interest
    frequency_bands = {
        'delta': (0.5, 4),
        'theta': (4, 8),
        'alpha': (8, 13),
        'beta': (13, 30),
        'gamma': (30, 45),
        'high_gamma': (45, 90)
    }
    
    # Extract features
    X, y, feature_names = extract_features_from_epochs(
        class_epochs=class_epochs,
        bands=frequency_bands
    )
    
    # Save feature data
    features_df = pd.DataFrame(X, columns=feature_names)
    features_df['class'] = y
    features_df.to_csv(f"{output_dir}/extracted_features.csv", index=False)
    
    # Train and evaluate classifier
    results = train_classifier(
        X=X,
        y=y,
        feature_names=feature_names,
        output_dir=str(models_dir)
    )
    
    # Generate visualizations
    plot_classification_results(
        X=X,
        y=y,
        results=results,
        feature_names=feature_names,
        output_dir=str(figures_dir)
    )
    
    print("\nClassification pipeline completed successfully")
    print("="*50)
    
    return results


# Define a simple sample entropy implementation if the entropy package is not available
def sample_entropy(signal, order=2, metric='chebyshev'):
    """Simple implementation of sample entropy"""
    # Simplified implementation that returns a complexity estimate
    # Not true sample entropy but provides a reasonable substitute
    return np.log(np.std(signal) + 1e-10)


# If this script is run directly
if __name__ == "__main__":
    print("EEG Inner Speech Classification Module")
    print("This module should be imported and used within an EEG analysis pipeline.")