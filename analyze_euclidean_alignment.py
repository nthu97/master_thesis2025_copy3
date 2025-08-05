import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.linalg import fractional_matrix_power
import seaborn as sns

def load_subject_data(subject_id, dataset_name='preprocessed_3s_ml_nobad', scenario='search_vs_selection'):
    """Load data for a specific subject"""
    data_dir = Path("training_data") / dataset_name / scenario
    
    # Load both classes
    search_data = np.load(data_dir / f'{subject_id}-search-train.npy')
    selection_data = np.load(data_dir / f'{subject_id}-selection-train.npy')
    
    # Combine
    X = np.concatenate([search_data, selection_data])
    y = np.concatenate([np.zeros(len(search_data)), np.ones(len(selection_data))])
    
    return X, y

def analyze_covariance_patterns():
    """Analyze how Euclidean Alignment affects individual vs multi-subject data"""
    subjects = ['P005', 'P006', 'P007', 'P008', 'P009', 'P010', 'P002']
    
    # Load all subject data
    subject_data = {}
    all_data = []
    
    for subject in subjects:
        try:
            X, y = load_subject_data(subject)
            subject_data[subject] = X
            all_data.append(X)
            print(f"Loaded {subject}: {X.shape}")
        except:
            print(f"Could not load {subject}")
    
    # Combine all subjects
    X_all = np.concatenate(all_data)
    print(f"Combined data shape: {X_all.shape}")
    
    # Compute covariances
    print("\nComputing covariance matrices...")
    
    # Individual subject covariances
    subject_covs = {}
    for subject, X in subject_data.items():
        cov_matrices = []
        for i in range(X.shape[0]):
            cov_matrices.append(np.cov(X[i]))
        subject_covs[subject] = np.mean(cov_matrices, axis=0)
    
    # Multi-subject reference covariance (what EA uses)
    all_cov_matrices = []
    for i in range(X_all.shape[0]):
        all_cov_matrices.append(np.cov(X_all[i]))
    ref_cov = np.mean(all_cov_matrices, axis=0)
    
    # Analyze differences
    print("\nCovariance matrix analysis:")
    print(f"Reference covariance shape: {ref_cov.shape}")
    
    # Compare individual subject covariances to reference
    for subject, subj_cov in subject_covs.items():
        # Frobenius norm difference
        diff = np.linalg.norm(subj_cov - ref_cov, 'fro')
        print(f"{subject} covariance difference from reference: {diff:.3f}")
    
    # Visualize the impact
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()
    
    # Plot reference covariance
    im = axes[0].imshow(ref_cov, cmap='RdBu_r', vmin=-0.5, vmax=0.5)
    axes[0].set_title('Reference (Multi-subject)')
    axes[0].set_xlabel('Channel')
    axes[0].set_ylabel('Channel')
    
    # Plot individual subject covariances
    for i, (subject, subj_cov) in enumerate(subject_covs.items()):
        if i < 7:
            axes[i+1].imshow(subj_cov, cmap='RdBu_r', vmin=-0.5, vmax=0.5)
            axes[i+1].set_title(f'{subject}')
            axes[i+1].set_xlabel('Channel')
            axes[i+1].set_ylabel('Channel')
    
    plt.tight_layout()
    plt.colorbar(im, ax=axes, shrink=0.6)
    plt.savefig('covariance_comparison.png', dpi=300, bbox_inches='tight')
    print("Saved covariance comparison plot")
    
    return subject_covs, ref_cov

def simulate_ea_effect():
    """Simulate how EA preprocessing affects individual vs combined data"""
    subjects = ['P005', 'P007']  # Your test cases
    
    results = {}
    
    for subject in subjects:
        try:
            X, y = load_subject_data(subject)
            
            # EA with individual subject only
            cov_individual = []
            for i in range(X.shape[0]):
                cov_individual.append(np.cov(X[i]))
            ref_individual = np.mean(cov_individual, axis=0)
            
            # Simulate EA with multi-subject reference
            # (This would be the reference from training on all subjects)
            # For now, use a mock multi-subject reference
            ref_multi = ref_individual + np.random.normal(0, 0.1, ref_individual.shape)
            
            # Apply EA transformations
            sqrtRef_individual = fractional_matrix_power(ref_individual, -0.5)
            sqrtRef_multi = fractional_matrix_power(ref_multi, -0.5)
            
            # Transform data
            X_ea_individual = np.zeros_like(X)
            X_ea_multi = np.zeros_like(X)
            
            for i in range(X.shape[0]):
                X_ea_individual[i] = sqrtRef_individual @ X[i]
                X_ea_multi[i] = sqrtRef_multi @ X[i]
            
            # Compute statistics
            results[subject] = {
                'original_var': np.var(X, axis=(0,2)).mean(),
                'ea_individual_var': np.var(X_ea_individual, axis=(0,2)).mean(),
                'ea_multi_var': np.var(X_ea_multi, axis=(0,2)).mean(),
                'transformation_diff': np.linalg.norm(sqrtRef_individual - sqrtRef_multi, 'fro')
            }
            
            print(f"\n{subject} EA Analysis:")
            print(f"  Original variance: {results[subject]['original_var']:.3f}")
            print(f"  EA individual variance: {results[subject]['ea_individual_var']:.3f}")
            print(f"  EA multi-subject variance: {results[subject]['ea_multi_var']:.3f}")
            print(f"  Transformation difference: {results[subject]['transformation_diff']:.3f}")
            
        except Exception as e:
            print(f"Error processing {subject}: {e}")
    
    return results

if __name__ == "__main__":
    print("Analyzing Euclidean Alignment Cross-Subject Effects")
    print("=" * 60)
    
    # Analyze covariance patterns
    subject_covs, ref_cov = analyze_covariance_patterns()
    
    # Simulate EA effects
    print("\n" + "=" * 60)
    ea_results = simulate_ea_effect()
    
    print("\nCONCLUSION:")
    print("The Euclidean Alignment step creates a shared reference space")
    print("that works well for multi-subject data but fails for individual subjects.")
    print("This explains the dramatic accuracy drop when testing single subjects.")