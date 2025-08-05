import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def create_threshold_comparison():
    """Create line plot comparing key thresholds using existing CSV files"""
    
    # Key thresholds to compare
    thresholds = [0.2, 0.5, 0.8]
    
    # Try to load existing CSV files
    threshold_data = {}
    
    for thresh in thresholds:
        csv_file = f'bucket_predictions_top50_features_thresh{thresh:.2f}.csv'
        
        if Path(csv_file).exists():
            df = pd.read_csv(csv_file)
            threshold_data[thresh] = df
            print(f"Loaded data for threshold {thresh}")
        else:
            print(f"CSV file not found: {csv_file}")
    
    if not threshold_data:
        print("No threshold data found! Run the prediction script first.")
        return
    
    # Create line plot
    plt.figure(figsize=(14, 8))
    
    colors = ['red', 'blue', 'green']
    
    for i, thresh in enumerate(thresholds):
        if thresh in threshold_data:
            df = threshold_data[thresh]
            
            # Sort by bucket number
            df['bucket_int'] = df['bucket'].astype(int)
            df_sorted = df.sort_values('bucket_int')
            
            plt.plot(df_sorted['bucket_int'], df_sorted['class_1_share'], 'o-', 
                    color=colors[i], linewidth=3, markersize=8, 
                    label=f'Threshold {thresh:.1f}')
    
    # Customize the plot
    plt.title('Class 1 (Search) Share vs Bucket Number - Key Thresholds', 
             fontsize=16, fontweight='bold')
    plt.xlabel('Bucket Number', fontsize=14, fontweight='bold')
    plt.ylabel('Class 1 Share', fontsize=14, fontweight='bold')
    
    # Add legend
    plt.legend(fontsize=14)
    
    # Add grid
    plt.grid(True, alpha=0.3)
    
    # Set y-axis limits
    plt.ylim(-0.05, 1.05)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save the plot
    plot_filename = 'bucket_class1_vs_threshold_comparison.png'
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    print(f"\nLine plot saved as: {plot_filename}")
    
    # Show some statistics
    print("\nSummary by threshold:")
    for thresh in thresholds:
        if thresh in threshold_data:
            df = threshold_data[thresh]
            bucket_1001_rows = df[df['bucket'] == '1001']
            if not bucket_1001_rows.empty:
                bucket_1001_share = bucket_1001_rows['class_1_share'].iloc[0]
                other_buckets_mean = df[df['bucket'] != '1001']['class_1_share'].mean()
                print(f"Threshold {thresh:.1f}: Bucket 1001 = {bucket_1001_share:.3f}, Others mean = {other_buckets_mean:.3f}")
            else:
                print(f"Threshold {thresh:.1f}: No bucket 1001 found")
    
    plt.close()

if __name__ == "__main__":
    create_threshold_comparison()