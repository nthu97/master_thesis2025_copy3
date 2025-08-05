import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

def plot_selection_share(csv_file='bucket_predictions_top50_features_thresh0.20.csv'):
    """
    Plot the share of examples detected as selection (1 - class_1_share) for each bucket.
    
    Args:
        csv_file: Path to the CSV file with bucket predictions
    """
    
    # Check if file exists
    if not Path(csv_file).exists():
        print(f"Error: File {csv_file} not found!")
        print("Available CSV files:")
        for f in Path('.').glob('bucket_predictions_*.csv'):
            print(f"  {f}")
        return
    
    # Read the CSV file
    df = pd.read_csv(csv_file)
    print(f"Loaded data from: {csv_file}")
    print(f"Found {len(df)} buckets")
    
    # Calculate selection share (1 - class_1_share)
    df['selection_share'] = 1 - df['class_1_share']
    
    # Extract bucket numbers and sort in DESCENDING order (1018, 1017, ..., 1002, 1001)
    df['bucket_int'] = df['bucket'].astype(int)
    df_sorted = df.sort_values('bucket_int', ascending=False)
    
    # Calculate time axis (each bucket represents 3 seconds)
    # Last bucket (1001) spans 0-3s, so centered at 1.5s
    # Second to last (1002) spans -3 to 0s, so centered at -1.5s
    # Third to last (1003) spans -6 to -3s, so centered at -4.5s, etc.
    nr_buckets = len(df_sorted)
    time_points = [-(nr_buckets - 1 - i) * 3 + 1.5 for i in range(nr_buckets)]
    
    # Create colors: red for bucket 1001, light blue for others
    colors = ['red' if bucket == 1001 else 'lightblue' for bucket in df_sorted['bucket_int']]
    
    # Create the bar plot
    plt.figure(figsize=(14, 8))
    
    bars = plt.bar(time_points, df_sorted['selection_share'], 
                   color=colors, alpha=0.7, edgecolor='black', linewidth=1, width=2.5)
    
    # Customize the plot
    plt.title('Selection Share vs Time', 
             fontsize=16, fontweight='bold')
    plt.xlabel('Time (seconds)', fontsize=14, fontweight='bold')
    plt.ylabel('Selection Share', fontsize=14, fontweight='bold')
    
    # Add value labels on top of bars
    for i, (bar, value) in enumerate(zip(bars, df_sorted['selection_share'])):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    # Create custom legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='red', alpha=0.7, label='Selection'),
                      Patch(facecolor='lightblue', alpha=0.7, label='Search')]
    plt.legend(handles=legend_elements, fontsize=12, loc='upper right')
    
    # Add vertical dashed line at x=0
    plt.axvline(x=0, color='black', linestyle='--', alpha=0.7, linewidth=2)
    
    # Add grid for better readability
    plt.grid(True, alpha=0.3, axis='y')
    
    # Set y-axis limits from 0 to 1
    plt.ylim(0, 1)
    
    # Set x-axis limits and ticks
    plt.xlim(min(time_points) - 1, max(time_points) + 1)
    
    # Set custom x-axis ticks: 0, -3, -9, -15, -21, -27, etc.
    # Start with 0, then go in steps of -6 starting from -3
    x_ticks = [3, 0]
    current_tick = -3
    x_min = int(min(time_points))
    while current_tick >= x_min:
        x_ticks.append(current_tick)
        current_tick -= 3
    x_ticks.sort()
    plt.xticks(x_ticks)
    
    # Adjust layout
    plt.tight_layout()
    
    # Extract threshold from filename for saving
    threshold_str = 'unknown'
    if 'thresh' in csv_file:
        try:
            threshold_str = csv_file.split('thresh')[1].split('.csv')[0]
        except:
            pass
    
    # Save the plot
    plot_filename = f'selection_share_barplot_thresh{threshold_str}.png'
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    print(f"\nPlot saved as: {plot_filename}")
    
    # Print summary statistics
    print(f"\nSummary Statistics:")
    print(f"Threshold used: {df['threshold'].iloc[0] if 'threshold' in df.columns else 'Unknown'}")
    
    bucket_1001_share = df_sorted[df_sorted['bucket_int'] == 1001]['selection_share'].iloc[0]
    other_buckets_mean = df_sorted[df_sorted['bucket_int'] != 1001]['selection_share'].mean()
    other_buckets_std = df_sorted[df_sorted['bucket_int'] != 1001]['selection_share'].std()
    
    print(f"Bucket 1001 (Selection): {bucket_1001_share:.3f}")
    print(f"Other buckets (Search) - Mean: {other_buckets_mean:.3f} ± {other_buckets_std:.3f}")
    
    # Show time range
    print(f"Time range: {min(time_points)}s to {max(time_points)}s")
    print(f"Total duration: {max(time_points) - min(time_points)} seconds ({(max(time_points) - min(time_points))/60:.1f} minutes)")
    
    # Show the plot
    plt.close()  # Close to avoid hanging
    
    return df_sorted

def main():
    """Main function to create plots for different thresholds"""
    
    # List of available CSV files
    csv_files = list(Path('.').glob('bucket_predictions_*.csv'))
    
    if not csv_files:
        print("No bucket prediction CSV files found!")
        return
    
    print("Available CSV files:")
    for i, f in enumerate(csv_files):
        print(f"{i+1}. {f}")
    
    # Create plots for key threshold files
    key_files = [
        'bucket_predictions_top50_features_thresh0.20.csv',
        'bucket_predictions_top50_features_thresh0.50.csv', 
        'bucket_predictions_top50_features_thresh0.80.csv'
    ]
    
    for csv_file in key_files:
        if Path(csv_file).exists():
            print(f"\n{'='*50}")
            print(f"Processing: {csv_file}")
            print('='*50)
            plot_selection_share(csv_file)
        else:
            print(f"File not found: {csv_file}")

if __name__ == "__main__":
    main()