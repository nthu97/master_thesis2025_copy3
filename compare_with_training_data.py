import numpy as np
from pathlib import Path

def load_training_data(subject_id, scenario="search_vs_selection"):
    """Load the actual training data from preprocessed_3s_ml_nobad"""
    
    data_dir = Path("training_data") / "preprocessed_3s_ml_nobad" / scenario
    
    if not data_dir.exists():
        print(f"Training data directory not found: {data_dir}")
        return None, None
    
    # Load both classes for this subject
    try:
        if scenario == "search_vs_selection":
            search_train = np.load(data_dir / f"{subject_id}-search-train.npy")
            search_test = np.load(data_dir / f"{subject_id}-search-test.npy")
            selection_train = np.load(data_dir / f"{subject_id}-selection-train.npy")
            selection_test = np.load(data_dir / f"{subject_id}-selection-test.npy")
            
            # Combine train and test for each class
            search_all = np.concatenate([search_train, search_test])
            selection_all = np.concatenate([selection_train, selection_test])
            
            print(f"Loaded training data for {subject_id}:")
            print(f"  Search: {search_all.shape}")
            print(f"  Selection: {selection_all.shape}")
            
            return search_all, selection_all
            
        elif scenario == "inner_vs_rest":
            inner_train = np.load(data_dir / f"{subject_id}-inner-train.npy")
            inner_test = np.load(data_dir / f"{subject_id}-inner-test.npy")
            rest_train = np.load(data_dir / f"{subject_id}-rest-train.npy")
            rest_test = np.load(data_dir / f"{subject_id}-rest-test.npy")
            
            # Combine train and test for each class
            inner_all = np.concatenate([inner_train, inner_test])
            rest_all = np.concatenate([rest_train, rest_test])
            
            print(f"Loaded training data for {subject_id}:")
            print(f"  Inner: {inner_all.shape}")
            print(f"  Rest: {rest_all.shape}")
            
            return inner_all, rest_all
            
    except Exception as e:
        print(f"Error loading training data: {e}")
        return None, None

def find_epoch_matches(generated_epochs, training_epochs, class_name, tolerance=0.95):
    """Find matches between generated epochs and training data"""
    
    print(f"\nSearching for matches with {class_name} training data...")
    print(f"  Generated epochs: {len(generated_epochs)}")
    print(f"  Training epochs: {len(training_epochs)}")
    
    matches = []
    
    for i, gen_epoch in enumerate(generated_epochs):
        gen_flat = gen_epoch.flatten()
        best_match_idx = -1
        best_correlation = -1
        best_mse = float('inf')
        
        for j, train_epoch in enumerate(training_epochs):
            train_flat = train_epoch.flatten()
            
            # Check if shapes match
            if gen_flat.shape != train_flat.shape:
                continue
            
            # Calculate correlation and MSE
            try:
                corr = np.corrcoef(gen_flat, train_flat)[0, 1]
                mse = np.mean((gen_flat - train_flat) ** 2)
                
                if corr > best_correlation:
                    best_correlation = corr
                    best_match_idx = j
                    best_mse = mse
            except:
                continue
        
        if best_correlation > tolerance:
            matches.append({
                'gen_idx': i,
                'train_idx': best_match_idx,
                'correlation': best_correlation,
                'mse': best_mse,
                'class': class_name
            })
            print(f"  Generated epoch {i:2d} matches {class_name} epoch {best_match_idx:2d} (corr: {best_correlation:.6f}, mse: {best_mse:.2e})")
    
    return matches

def compare_all_data(subject_id="P006"):
    """Compare our generated data with all training data"""
    
    print(f"Comparing generated epochs with training data for {subject_id}")
    print("=" * 80)
    
    # Load our generated data
    comparison_dir = Path("preprocessing_comparison")
    mine_file = comparison_dir / f"{subject_id}_mine_inner_epochs.npy"
    var_file = comparison_dir / f"{subject_id}_variable_last3s_epochs.npy"
    
    if not mine_file.exists() or not var_file.exists():
        print("Generated comparison data not found. Run mimic_mine_preprocessing.py first.")
        return
    
    mine_epochs = np.load(mine_file)
    variable_epochs = np.load(var_file)
    
    print(f"Loaded generated data:")
    print(f"  Mine.py style: {mine_epochs.shape}")
    print(f"  Variable style: {variable_epochs.shape}")
    
    # Test both scenarios
    scenarios = [
        ("search_vs_selection", ["search", "selection"]),
        ("inner_vs_rest", ["inner", "rest"])
    ]
    
    all_matches = []
    
    for scenario, classes in scenarios:
        print(f"\n{'='*60}")
        print(f"Testing scenario: {scenario}")
        print(f"{'='*60}")
        
        # Load training data for this scenario
        class1_data, class2_data = load_training_data(subject_id, scenario)
        
        if class1_data is None:
            print(f"Skipping {scenario} - no training data found")
            continue
        
        training_data = {
            classes[0]: class1_data,
            classes[1]: class2_data
        }
        
        # Test mine.py generated epochs
        print(f"\n--- Comparing Mine.py epochs with {scenario} ---")
        for class_name, train_epochs in training_data.items():
            matches = find_epoch_matches(mine_epochs, train_epochs, f"{scenario}-{class_name}")
            all_matches.extend(matches)
        
        # Test variable generated epochs  
        print(f"\n--- Comparing Variable epochs with {scenario} ---")
        for class_name, train_epochs in training_data.items():
            matches = find_epoch_matches(variable_epochs, train_epochs, f"{scenario}-{class_name}")
            all_matches.extend(matches)
    
    # Summary
    print(f"\n{'='*80}")
    print("FINAL COMPARISON SUMMARY")
    print(f"{'='*80}")
    
    if all_matches:
        # Group matches by source and class
        mine_matches = [m for m in all_matches if m['gen_idx'] < len(mine_epochs)]
        var_matches = [m for m in all_matches if m['gen_idx'] >= len(mine_epochs)]
        
        print(f"Total matches found: {len(all_matches)}")
        print(f"  Mine.py epoch matches: {len(mine_matches)}")
        print(f"  Variable epoch matches: {len(var_matches)}")
        
        if mine_matches:
            mine_corrs = [m['correlation'] for m in mine_matches]
            print(f"  Mine.py avg correlation: {np.mean(mine_corrs):.6f} (range: {np.min(mine_corrs):.6f} - {np.max(mine_corrs):.6f})")
            
            # Show which classes the mine.py epochs matched
            mine_classes = {}
            for m in mine_matches:
                class_name = m['class']
                if class_name not in mine_classes:
                    mine_classes[class_name] = 0
                mine_classes[class_name] += 1
            
            print(f"  Mine.py matches by class:")
            for class_name, count in mine_classes.items():
                print(f"    {class_name}: {count} matches")
        
        if var_matches:
            var_corrs = [m['correlation'] for m in var_matches]
            print(f"  Variable avg correlation: {np.mean(var_corrs):.6f} (range: {np.min(var_corrs):.6f} - {np.max(var_corrs):.6f})")
            
            # Show which classes the variable epochs matched
            var_classes = {}
            for m in var_matches:
                class_name = m['class']
                if class_name not in var_classes:
                    var_classes[class_name] = 0
                var_classes[class_name] += 1
            
            print(f"  Variable matches by class:")
            for class_name, count in var_classes.items():
                print(f"    {class_name}: {count} matches")
        
        # Check if we can recreate the training data
        print(f"\nTraining Data Recreation Check:")
        total_mine_epochs = len(mine_epochs)
        total_var_epochs = len(variable_epochs)
        
        if len(mine_matches) == total_mine_epochs:
            print(f"  ✅ All {total_mine_epochs} mine.py epochs matched training data!")
        else:
            print(f"  ⚠️  Only {len(mine_matches)}/{total_mine_epochs} mine.py epochs matched training data")
        
        if len(var_matches) >= total_mine_epochs:
            print(f"  ✅ Variable epochs contain all necessary training data!")
        else:
            print(f"  ⚠️  Variable epochs missing some training data")
    
    else:
        print("❌ No matches found between generated and training data!")
        print("   This suggests a fundamental difference in preprocessing")
    
    return all_matches

def detailed_match_analysis(matches):
    """Provide detailed analysis of the matches found"""
    
    if not matches:
        return
    
    print(f"\n{'='*60}")
    print("DETAILED MATCH ANALYSIS")
    print(f"{'='*60}")
    
    # Analyze correlation distribution
    correlations = [m['correlation'] for m in matches]
    mses = [m['mse'] for m in matches]
    
    print(f"Correlation statistics:")
    print(f"  Mean: {np.mean(correlations):.6f}")
    print(f"  Median: {np.median(correlations):.6f}")
    print(f"  Std: {np.std(correlations):.6f}")
    print(f"  Min: {np.min(correlations):.6f}")
    print(f"  Max: {np.max(correlations):.6f}")
    
    print(f"\nMSE statistics:")
    print(f"  Mean: {np.mean(mses):.2e}")
    print(f"  Median: {np.median(mses):.2e}")
    print(f"  Min: {np.min(mses):.2e}")
    print(f"  Max: {np.max(mses):.2e}")
    
    # Perfect matches (correlation > 0.999)
    perfect_matches = [m for m in matches if m['correlation'] > 0.999]
    if perfect_matches:
        print(f"\nPerfect matches (corr > 0.999): {len(perfect_matches)}")
        for m in perfect_matches[:5]:  # Show first 5
            print(f"  Gen epoch {m['gen_idx']} -> {m['class']} epoch {m['train_idx']} (corr: {m['correlation']:.8f})")

def main():
    """Run the complete comparison"""
    
    subject_id = "P006"  # Change this to test other subjects
    
    print("Comparing Generated Epochs with Actual Training Data")
    print("=" * 80)
    
    matches = compare_all_data(subject_id)
    detailed_match_analysis(matches)
    
    return matches

if __name__ == "__main__":
    main()