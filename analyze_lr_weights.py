import pickle
import numpy as np
import pandas as pd
from pathlib import Path

def analyze_lr_weights(model_path):
    """Load and analyze logistic regression model weights"""
    
    # Load the model package
    with open(model_path, 'rb') as f:
        model_package = pickle.load(f)
    
    # Extract components
    model = model_package['model']
    selected_features = model_package.get('selected_features', [])
    dataset = model_package.get('dataset', 'unknown')
    scenario = model_package.get('scenario', 'unknown')
    model_type = model_package.get('model_type', 'unknown')
    
    print(f"\n{'='*70}")
    print(f"LOGISTIC REGRESSION WEIGHT ANALYSIS")
    print(f"{'='*70}")
    print(f"Dataset: {dataset}")
    print(f"Scenario: {scenario}")
    print(f"Model Type: {model_type}")
    print(f"Number of features: {len(selected_features)}")
    
    # Get the coefficients (weights)
    if hasattr(model, 'coef_'):
        weights = model.coef_[0]  # For binary classification, coef_ is 2D array
        
        # Create a dataframe with features and their weights
        feature_weights = pd.DataFrame({
            'feature': selected_features,
            'weight': weights,
            'abs_weight': np.abs(weights)
        })
        
        # Sort by absolute weight
        feature_weights = feature_weights.sort_values('abs_weight', ascending=False)
        
        print(f"\n{'='*70}")
        print("TOP 50 FEATURES BY ABSOLUTE WEIGHT")
        print(f"{'='*70}")
        
        for i, row in enumerate(feature_weights.head(50).iterrows(), 1):
            _, data = row
            sign = '+' if data['weight'] > 0 else '-'
            print(f"{i:2d}. {data['feature']:<50} {sign}{data['abs_weight']:.6f}")
        
        # Analyze by feature type
        print(f"\n{'='*70}")
        print("WEIGHT ANALYSIS BY FEATURE TYPE")
        print(f"{'='*70}")
        
        # Group features by type
        time_features = feature_weights[feature_weights['feature'].str.contains('mean|var|std|skew|kurt|peak|rms', case=False)]
        freq_features = feature_weights[feature_weights['feature'].str.contains('delta|theta|alpha|beta|gamma|Delta|Theta|Alpha|Beta|Gamma', case=False)]
        
        print(f"\nTime-domain features: {len(time_features)}")
        print(f"Mean absolute weight: {time_features['abs_weight'].mean():.6f}")
        print(f"Top time-domain feature: {time_features.iloc[0]['feature'] if len(time_features) > 0 else 'None'}")
        
        print(f"\nFrequency-domain features: {len(freq_features)}")
        print(f"Mean absolute weight: {freq_features['abs_weight'].mean():.6f}")
        print(f"Top frequency-domain feature: {freq_features.iloc[0]['feature'] if len(freq_features) > 0 else 'None'}")
        
        # Analyze by brain region (based on channel names)
        print(f"\n{'='*70}")
        print("TOP 10 FEATURES WITH INTERPRETATION")
        print(f"{'='*70}")
        
        for i, row in enumerate(feature_weights.head(10).iterrows(), 1):
            _, data = row
            feature_name = data['feature']
            weight = data['weight']
            
            # Parse feature name for interpretation
            parts = feature_name.split('_')
            
            # Determine what increases class 1 probability
            # Note: class 1 depends on scenario (inner speech for inner_vs_rest, search for search_vs_selection)
            if scenario == 'search_vs_selection':
                if weight > 0:
                    effect = "Increases search (random) probability"
                else:
                    effect = "Decreases search (random) probability"
            else:  # inner_vs_rest
                if weight > 0:
                    effect = "Increases inner speech probability"
                else:
                    effect = "Decreases inner speech probability"
            
            print(f"\n{i}. Feature: {feature_name}")
            print(f"   Weight: {weight:.6f}")
            print(f"   Effect: {effect}")
            
            # Try to interpret the feature
            if 'mean' in feature_name.lower():
                print(f"   Type: Mean amplitude")
            elif 'var' in feature_name.lower():
                print(f"   Type: Variance/variability")
            elif 'std' in feature_name.lower():
                print(f"   Type: Standard deviation")
            elif 'skew' in feature_name.lower():
                print(f"   Type: Skewness (asymmetry)")
            elif 'kurt' in feature_name.lower():
                print(f"   Type: Kurtosis (tail heaviness)")
            elif 'peak' in feature_name.lower():
                print(f"   Type: Peak-to-peak amplitude")
            elif 'rms' in feature_name.lower():
                print(f"   Type: Root mean square (power)")
            elif any(band in feature_name.lower() for band in ['delta', 'theta', 'alpha', 'beta', 'gamma']):
                print(f"   Type: Frequency band power")
        
        return feature_weights
    else:
        print("Error: Model does not have coefficients (coef_ attribute)")
        return None

# Main execution
if __name__ == "__main__":
    # Look for saved models
    model_dirs = [
        Path("classification_models") / "preprocessed_3s_blabla" / "search_vs_selection",
        Path("classification_models") / "preprocessed_3s_blabla" / "inner_vs_rest",
        Path("classification_models") / "preprocessed_3s_ml_nobad" / "inner_vs_rest",
        Path("classification_models") / "preprocessed_4s_ml_nobad" / "inner_vs_rest",
    ]
    
    # Find the first available model
    model_found = False
    for model_dir in model_dirs:
        if model_dir.exists():
            # Look for top50 model first
            top50_path = model_dir / "top50_features_model.pkl"
            if top50_path.exists():
                print(f"Found model at: {top50_path}")
                feature_weights = analyze_lr_weights(top50_path)
                model_found = True
                break
            
            # Otherwise look for all features model
            all_features_path = model_dir / "all_features_model.pkl"
            if all_features_path.exists():
                print(f"Found model at: {all_features_path}")
                feature_weights = analyze_lr_weights(all_features_path)
                model_found = True
                break
    
    if not model_found:
        print("No saved logistic regression models found!")
        print("Please run classifier_lr_comprehensive.py first to train and save models.")