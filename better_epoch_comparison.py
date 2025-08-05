import numpy as np
from pathlib import Path

def find_matching_epochs(mine_epochs, variable_epochs, tolerance=1e-10):
    """
    Find which variable epochs match mine.py epochs.
    Returns mapping of mine_epoch_idx -> variable_epoch_idx
    """
    
    print(f"Searching for matches between {len(mine_epochs)} mine.py epochs and {len(variable_epochs)} variable epochs...")
    
    matches = {}
    
    for i, mine_epoch in enumerate(mine_epochs):
        mine_flat = mine_epoch.flatten()
        best_match_idx = -1
        best_correlation = -1
        
        for j, var_epoch in enumerate(variable_epochs):
            var_flat = var_epoch.flatten()
            
            # Check if shapes match
            if mine_flat.shape != var_flat.shape:
                continue
                
            # Calculate correlation
            try:
                corr = np.corrcoef(mine_flat, var_flat)[0, 1]
                if corr > best_correlation:
                    best_correlation = corr
                    best_match_idx = j
            except:
                continue
        
        if best_correlation > 0.95:  # High correlation threshold
            matches[i] = {
                'variable_idx': best_match_idx,
                'correlation': best_correlation
            }
            print(f"  Mine epoch {i} matches Variable epoch {best_match_idx} (corr: {best_correlation:.6f})")
        else:
            print(f"  Mine epoch {i} has no good match (best corr: {best_correlation:.6f})")
    
    return matches

def compare_epoch_statistics(mine_epochs, variable_epochs):
    """Compare statistical properties of the two epoch sets"""
    
    print(f"\nStatistical Comparison:")
    print("=" * 50)
    
    # Flatten all epochs for global statistics
    mine_all = np.concatenate([epoch.flatten() for epoch in mine_epochs])
    var_all = np.concatenate([epoch.flatten() for epoch in variable_epochs])
    
    print(f"Mine.py epochs:")
    print(f"  Mean: {np.mean(mine_all):.8f}")
    print(f"  Std:  {np.std(mine_all):.8f}")
    print(f"  Min:  {np.min(mine_all):.8f}")
    print(f"  Max:  {np.max(mine_all):.8f}")
    
    print(f"\nVariable epochs:")
    print(f"  Mean: {np.mean(var_all):.8f}")
    print(f"  Std:  {np.std(var_all):.8f}")
    print(f"  Min:  {np.min(var_all):.8f}")
    print(f"  Max:  {np.max(var_all):.8f}")
    
    # Per-epoch statistics
    mine_epoch_means = [np.mean(epoch) for epoch in mine_epochs]
    var_epoch_means = [np.mean(epoch) for epoch in variable_epochs]
    
    print(f"\nPer-epoch means:")
    print(f"  Mine.py: {np.mean(mine_epoch_means):.8f} ± {np.std(mine_epoch_means):.8f}")
    print(f"  Variable: {np.mean(var_epoch_means):.8f} ± {np.std(var_epoch_means):.8f}")

def analyze_epoch_timing(mine_epochs, variable_epochs):
    """Try to understand the timing differences"""
    
    print(f"\nTiming Analysis:")
    print("=" * 50)
    
    # Look at first few samples of each epoch to see timing patterns
    print("First 10 samples of first channel for first 5 epochs:")
    print("\nMine.py epochs:")
    for i in range(min(5, len(mine_epochs))):
        first_samples = mine_epochs[i][0, :10]  # First channel, first 10 samples
        print(f"  Epoch {i}: {first_samples}")
    
    print("\nVariable epochs:")
    for i in range(min(5, len(variable_epochs))):
        first_samples = variable_epochs[i][0, :10]  # First channel, first 10 samples
        print(f"  Epoch {i}: {first_samples}")

def main():
    """Load and compare the saved epoch data"""
    
    subject_id = "P006"
    comparison_dir = Path("preprocessing_comparison")
    
    # Load the saved arrays
    mine_file = comparison_dir / f"{subject_id}_mine_inner_epochs.npy"
    var_file = comparison_dir / f"{subject_id}_variable_last3s_epochs.npy"
    
    if not mine_file.exists() or not var_file.exists():
        print("Please run mimic_mine_preprocessing.py first to generate comparison data")
        return
    
    print("Loading comparison data...")
    mine_epochs = np.load(mine_file)
    variable_epochs = np.load(var_file)
    
    print(f"Loaded:")
    print(f"  Mine.py epochs: {mine_epochs.shape}")
    print(f"  Variable epochs: {variable_epochs.shape}")
    
    # Find matching epochs
    matches = find_matching_epochs(mine_epochs, variable_epochs)
    
    print(f"\nSummary:")
    print(f"  Found {len(matches)} good matches out of {len(mine_epochs)} mine.py epochs")
    print(f"  Match rate: {len(matches)/len(mine_epochs)*100:.1f}%")
    
    if len(matches) > 0:
        correlations = [match['correlation'] for match in matches.values()]
        print(f"  Average correlation of matches: {np.mean(correlations):.6f}")
        print(f"  Min correlation: {np.min(correlations):.6f}")
        print(f"  Max correlation: {np.max(correlations):.6f}")
        
        # If we have good matches, the preprocessing pipelines are equivalent
        if np.mean(correlations) > 0.99:
            print(f"\n✅ CONCLUSION: Preprocessing methods are equivalent!")
            print(f"   The epochs are just in different order.")
        elif np.mean(correlations) > 0.8:
            print(f"\n⚠️  CONCLUSION: Preprocessing methods are similar but not identical.")
        else:
            print(f"\n❌ CONCLUSION: Preprocessing methods produce different results.")
    else:
        print(f"\n❌ CONCLUSION: No matching epochs found - methods are fundamentally different.")
    
    # Additional analysis
    compare_epoch_statistics(mine_epochs, variable_epochs)
    analyze_epoch_timing(mine_epochs, variable_epochs)

if __name__ == "__main__":
    main()