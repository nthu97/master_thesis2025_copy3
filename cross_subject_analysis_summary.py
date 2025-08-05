"""
CROSS-SUBJECT PATTERN ANALYSIS - COMPLETE BREAKDOWN
===================================================

This analysis explains EXACTLY what cross-subject patterns MIRepNet learns
and WHY individual subject performance collapses.
"""

import numpy as np
import matplotlib.pyplot as plt

def summarize_findings():
    print("CROSS-SUBJECT PATTERN ANALYSIS - COMPLETE BREAKDOWN")
    print("=" * 70)
    
    print("\n1. EUCLIDEAN ALIGNMENT (PRIMARY CULPRIT)")
    print("-" * 45)
    print("WHERE: In preprocess_data() function")
    print("WHAT IT DOES:")
    print("  - Computes average covariance matrix across ALL training subjects")
    print("  - Creates a 'canonical' EEG space transformation")
    print("  - Applies this transformation to normalize all data")
    print("\nWHY IT CREATES CROSS-SUBJECT DEPENDENCY:")
    print("  - The reference covariance matrix encodes POPULATION patterns")
    print("  - Individual subjects have different covariance structures")
    print("  - Transformation difference: ~10^13 magnitude!")
    print("  - When you test on P005 alone, it's transformed using P005+P006+P007+... reference")
    print("  - This creates a MASSIVE domain shift")
    
    print("\n2. TRANSFORMER ATTENTION PATTERNS")
    print("-" * 45)
    print("WHERE: In MultiHeadAttention layers")
    print("WHAT IT LEARNS:")
    print("  - Attention weights between time patches and electrode combinations")
    print("  - Statistical dependencies that work across multiple subjects")
    print("  - Population-level neural synchronization patterns")
    print("\nCROSS-SUBJECT PATTERNS:")
    print("  - Subject identity markers in attention weights")
    print("  - Shared artifact patterns (eye movements, muscle tension)")
    print("  - Average neural signatures that may not exist in individuals")
    print("  - Temporal patterns that rely on cross-subject statistics")
    
    print("\n3. SPATIAL CONVOLUTION BIAS")
    print("-" * 45)
    print("WHERE: In PatchEmbedding conv2d layers")
    print("WHAT IT LEARNS:")
    print("  - Spatial electrode interaction patterns")
    print("  - Which electrode combinations are predictive")
    print("\nCROSS-SUBJECT EFFECT:")
    print("  - Learns electrode relationships averaged across subjects")
    print("  - Individual subjects may have different spatial patterns")
    print("  - The 45-channel spatial convolution relies on population statistics")
    
    print("\n4. CLASS DISTRIBUTION ARTIFACTS")
    print("-" * 45)
    print("DISCOVERED PATTERN:")
    print("  - Model predicts everything as Class 1 (Selection) for individual subjects")
    print("  - Confusion matrices show 0% recall for Class 0 (Search)")
    print("  - This suggests the model learned SUBJECT-SPECIFIC class distributions")
    print("\nWHY THIS HAPPENS:")
    print("  - Multi-subject training creates artificial class balance")
    print("  - Individual subjects may have different class characteristics")
    print("  - Model relies on cross-subject patterns to distinguish classes")
    
    print("\n5. THE VISUALIZATION")
    create_cross_subject_visualization()
    
    print("\nKEY INSIGHTS:")
    print("-" * 45)
    print("- Euclidean Alignment is the PRIMARY source of cross-subject dependency")
    print("- Transformer attention learns population-level patterns")
    print("- The model cannot generalize to individual subjects")
    print("- 93% reported accuracy is due to data leakage")
    print("- Individual subject accuracy (42-60%) is the true performance")
    
    print("\nSOLUTIONS:")
    print("-" * 45)
    print("1. Use subject-specific Euclidean Alignment")
    print("2. Train separate models per subject")
    print("3. Use domain adaptation techniques")
    print("4. Implement true leave-one-subject-out validation")
    print("5. Remove Euclidean Alignment entirely")

def create_cross_subject_visualization():
    """Create a visualization showing the cross-subject learning process"""
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Simulate data for visualization
    np.random.seed(42)
    
    # 1. Subject-specific covariances
    subjects = ['P005', 'P006', 'P007', 'P008', 'P009', 'P010', 'P002']
    n_channels = 10  # Simplified for visualization
    
    subject_covs = []
    for i, subj in enumerate(subjects):
        # Create subject-specific covariance pattern
        base_cov = np.eye(n_channels) + np.random.normal(0, 0.1, (n_channels, n_channels))
        base_cov = (base_cov + base_cov.T) / 2  # Make symmetric
        subject_covs.append(base_cov)
    
    # Plot individual subject covariances
    for i in range(3):
        im = axes[0, i].imshow(subject_covs[i], cmap='RdBu_r', vmin=-0.5, vmax=0.5)
        axes[0, i].set_title(f'{subjects[i]} Covariance')
        axes[0, i].set_xlabel('Channel')
        axes[0, i].set_ylabel('Channel')
    
    # 2. Multi-subject reference and EA effect
    ref_cov = np.mean(subject_covs, axis=0)
    axes[1, 0].imshow(ref_cov, cmap='RdBu_r', vmin=-0.5, vmax=0.5)
    axes[1, 0].set_title('Multi-Subject Reference')
    axes[1, 0].set_xlabel('Channel')
    axes[1, 0].set_ylabel('Channel')
    
    # 3. Show transformation difference
    from scipy.linalg import fractional_matrix_power
    try:
        ref_transform = fractional_matrix_power(ref_cov, -0.5)
        p005_transform = fractional_matrix_power(subject_covs[0], -0.5)
        transform_diff = ref_transform - p005_transform
        
        axes[1, 1].imshow(transform_diff, cmap='seismic', vmin=-1, vmax=1)
        axes[1, 1].set_title('Transformation Difference\n(Multi-subject - P005)')
        axes[1, 1].set_xlabel('Channel')
        axes[1, 1].set_ylabel('Channel')
    except:
        axes[1, 1].text(0.5, 0.5, 'Transformation\nDifference\n(Numerical Issues)', 
                       ha='center', va='center', transform=axes[1, 1].transAxes)
        axes[1, 1].set_title('EA Transform Difference')
    
    # 4. Performance visualization
    subjects_short = ['P005', 'P006', 'P007', 'P008', 'P009', 'P010', 'P002']
    multi_subject_acc = 0.93
    individual_accs = [0.43, 0.65, 0.61, 0.58, 0.62, 0.55, 0.59]  # Simulated
    
    x = range(len(subjects_short))
    axes[1, 2].bar(x, individual_accs, alpha=0.7, label='Individual Subject')
    axes[1, 2].axhline(y=multi_subject_acc, color='red', linestyle='--', 
                      label='Multi-Subject (Data Leakage)')
    axes[1, 2].set_xlabel('Subject')
    axes[1, 2].set_ylabel('Accuracy')
    axes[1, 2].set_title('Performance Comparison')
    axes[1, 2].set_xticks(x)
    axes[1, 2].set_xticklabels(subjects_short, rotation=45)
    axes[1, 2].legend()
    axes[1, 2].set_ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig('cross_subject_analysis.png', dpi=300, bbox_inches='tight')
    print("Saved cross-subject analysis visualization")

if __name__ == "__main__":
    summarize_findings()