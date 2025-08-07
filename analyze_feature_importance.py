import pickle
import numpy as np
import pandas as pd
from pathlib import Path

def analyze_feature_importance(model_path):
    """Analyze feature importance from a trained logistic regression model"""
    
    # Load the model
    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)
    
    model = model_data['model']
    selected_features = model_data.get('selected_features', None)
    
    # Get coefficients (feature importance)
    coef = model.coef_[0]  # For binary classification
    
    # Create feature importance dataframe
    if selected_features:
        # Top 50 model - we have feature names
        feature_importance = pd.DataFrame({
            'feature': selected_features,
            'coefficient': coef,
            'abs_coefficient': np.abs(coef)
        })
    else:
        # All features model - generate generic names
        feature_importance = pd.DataFrame({
            'feature': [f'Feature_{i}' for i in range(len(coef))],
            'coefficient': coef,
            'abs_coefficient': np.abs(coef)
        })
    
    # Sort by absolute importance
    feature_importance = feature_importance.sort_values('abs_coefficient', ascending=False)
    
    return feature_importance

# Analyze all search_vs_selection models
print("Feature Importance Analysis for Search vs Selection Classification")
print("=" * 80)

models_dir = Path("classification_models")

# Process each dataset
for dataset_dir in sorted(models_dir.iterdir()):
    if dataset_dir.is_dir():
        search_vs_selection_dir = dataset_dir / "search_vs_selection"
        
        if search_vs_selection_dir.exists():
            print(f"\nDataset: {dataset_dir.name}")
            print("-" * 60)
            
            # Analyze top50 model (has feature names)
            top50_path = search_vs_selection_dir / "top50_features_model.pkl"
            if top50_path.exists():
                print("\nTop 10 Most Important Features (from Top 50 model):")
                print("-" * 40)
                
                importance_df = analyze_feature_importance(top50_path)
                
                # Display top 10
                for idx, row in importance_df.head(10).iterrows():
                    sign = "+" if row['coefficient'] > 0 else "-"
                    print(f"{importance_df.index.get_loc(idx)+1:2d}. {row['feature']:40s} {sign} {row['abs_coefficient']:.4f}")
                
                # Save full results to CSV
                output_file = f"feature_importance_{dataset_dir.name}_search_vs_selection.csv"
                importance_df.to_csv(output_file, index=False)
                print(f"\nFull feature importance saved to: {output_file}")

print("\n" + "=" * 80)
print("Analysis complete!")