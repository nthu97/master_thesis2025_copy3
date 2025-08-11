#!/usr/bin/env python3
"""
Feature Importance Visualization for Master's Thesis
====================================================

This script generates publication-quality visualizations of feature importance 
from machine learning classification of EEG data for inner speech vs. visual 
selection task discrimination.

Author: Bartek
Date: 2025-01-11
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import re
from matplotlib.patches import Rectangle
import matplotlib.patches as mpatches

# Set the style for scientific publication
try:
    plt.style.use('seaborn-v0_8-paper')
except:
    try:
        plt.style.use('seaborn-paper')
    except:
        plt.style.use('default')
plt.rcParams.update({
    'font.size': 12,
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 12,
    'figure.titlesize': 18,
    'axes.linewidth': 1.2,
    'grid.alpha': 0.3,
    'figure.dpi': 300
})

def parse_feature_name(feature_name):
    """
    Parse feature names to extract channel, feature type, and category.
    
    Parameters
    ----------
    feature_name : str
        Feature name in format like 'FC5_Hjorth_Activity' or 'MGFP_Beta_RelPower'
        
    Returns
    -------
    dict
        Dictionary with 'channel', 'feature_type', and 'category'
    """
    parts = feature_name.split('_')
    
    # Extract channel (first part)
    channel = parts[0]
    
    # Extract feature type (remaining parts joined)
    feature_type = '_'.join(parts[1:])
    
    # Categorize features
    if 'Hjorth' in feature_type:
        category = 'Hjorth Parameters'
    elif any(band in feature_type for band in ['Alpha', 'Beta', 'Gamma', 'Delta', 'Theta']):
        category = 'Spectral Power'
    elif any(stat in feature_type for stat in ['Std', 'RMS', 'Var', 'PtP', 'Skew']):
        category = 'Statistical Features'
    elif 'AR_Coeff' in feature_type:
        category = 'Autoregressive'
    elif 'PSD' in feature_type:
        category = 'Power Spectral Density'
    elif 'Entropy' in feature_type:
        category = 'Complexity'
    elif 'Total_Power' in feature_type:
        category = 'Spectral Power'
    else:
        category = 'Other'
    
    # Determine brain region based on channel
    if channel == 'MGFP':
        region = 'Global'
    elif channel.startswith(('F', 'FC')):
        region = 'Frontal'
    elif channel.startswith(('C', 'CP')):
        region = 'Central'
    elif channel.startswith(('P', 'PO')):
        region = 'Parietal'
    elif channel.startswith(('O',)):
        region = 'Occipital'
    elif channel.startswith(('T', 'FT', 'TP')):
        region = 'Temporal'
    else:
        region = 'Other'
    
    return {
        'channel': channel,
        'feature_type': feature_type,
        'category': category,
        'region': region
    }

def create_horizontal_bar_plot(df, top_n=10):
    """
    Create a horizontal bar plot of top N most important features.
    """
    # Sort by absolute coefficient and take top N
    df_top = df.nlargest(top_n, 'abs_coefficient')
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Create colors based on coefficient sign
    colors = ['#d62728' if coef < 0 else '#2ca02c' for coef in df_top['coefficient']]
    
    # Create horizontal bar plot
    bars = ax.barh(range(len(df_top)), df_top['coefficient'], color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
    
    # Customize the plot
    ax.set_yticks(range(len(df_top)))
    ax.set_yticklabels([f"{feat.replace('_', ' ')}" for feat in df_top['feature']], fontsize=10)
    ax.set_xlabel('Feature Coefficient', fontsize=14, fontweight='bold')
    ax.set_title(f'Top {top_n} Most Important Features\nInner Speech vs. Visual Selection Classification', 
                fontsize=16, fontweight='bold', pad=20)
    
    # Add vertical line at x=0
    ax.axvline(x=0, color='black', linestyle='-', linewidth=1.0, alpha=0.8)
    
    # Add grid
    ax.grid(True, axis='x', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)
    
    # Add legend
    neg_patch = mpatches.Patch(color='#d62728', alpha=0.8, label='Visual Selection > Inner Speech')
    pos_patch = mpatches.Patch(color='#2ca02c', alpha=0.8, label='Inner Speech > Visual Selection')
    ax.legend(handles=[pos_patch, neg_patch], loc='lower right', fontsize=11)
    
    # Invert y-axis to show highest importance at top
    ax.invert_yaxis()
    
    # Adjust layout
    plt.tight_layout()
    
    return fig

def create_category_summary_plot(df):
    """
    Create a summary plot grouped by feature categories.
    """
    # Parse all feature names
    df['parsed'] = df['feature'].apply(parse_feature_name)
    df['category'] = df['parsed'].apply(lambda x: x['category'])
    df['region'] = df['parsed'].apply(lambda x: x['region'])
    
    # Calculate mean absolute importance by category
    category_importance = df.groupby('category')['abs_coefficient'].agg(['mean', 'count', 'std']).reset_index()
    category_importance = category_importance.sort_values('mean', ascending=True)
    
    # Create figure with subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
    
    # Plot 1: Category importance
    bars1 = ax1.barh(category_importance['category'], category_importance['mean'], 
                     color='steelblue', alpha=0.8, edgecolor='black', linewidth=0.5)
    ax1.set_xlabel('Mean Absolute Coefficient', fontsize=14, fontweight='bold')
    ax1.set_title('Feature Importance by Category', fontsize=16, fontweight='bold')
    ax1.grid(True, axis='x', alpha=0.3, linestyle='--')
    ax1.set_axisbelow(True)
    
    # Add count annotations
    for i, (bar, count) in enumerate(zip(bars1, category_importance['count'])):
        ax1.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2, 
                f'n={count}', va='center', fontsize=10, alpha=0.8)
    
    # Plot 2: Brain region importance
    region_importance = df.groupby('region')['abs_coefficient'].agg(['mean', 'count', 'std']).reset_index()
    region_importance = region_importance.sort_values('mean', ascending=True)
    
    # Define colors for brain regions
    region_colors = {
        'Global': '#ff7f0e',
        'Frontal': '#2ca02c', 
        'Central': '#d62728',
        'Parietal': '#9467bd',
        'Occipital': '#8c564b',
        'Temporal': '#e377c2',
        'Other': '#7f7f7f'
    }
    colors2 = [region_colors.get(region, '#7f7f7f') for region in region_importance['region']]
    
    bars2 = ax2.barh(region_importance['region'], region_importance['mean'], 
                     color=colors2, alpha=0.8, edgecolor='black', linewidth=0.5)
    ax2.set_xlabel('Mean Absolute Coefficient', fontsize=14, fontweight='bold')
    ax2.set_title('Feature Importance by Brain Region', fontsize=16, fontweight='bold')
    ax2.grid(True, axis='x', alpha=0.3, linestyle='--')
    ax2.set_axisbelow(True)
    
    # Add count annotations
    for i, (bar, count) in enumerate(zip(bars2, region_importance['count'])):
        ax2.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2, 
                f'n={count}', va='center', fontsize=10, alpha=0.8)
    
    plt.tight_layout()
    return fig, category_importance, region_importance

def create_detailed_heatmap(df, top_n=30):
    """
    Create a detailed heatmap showing feature importance by channel and feature type.
    """
    # Parse all feature names
    df['parsed'] = df['feature'].apply(parse_feature_name)
    df['channel'] = df['parsed'].apply(lambda x: x['channel'])
    df['feature_type'] = df['parsed'].apply(lambda x: x['feature_type'])
    df['category'] = df['parsed'].apply(lambda x: x['category'])
    
    # Take top N features
    df_top = df.nlargest(top_n, 'abs_coefficient')
    
    # Create pivot table for heatmap
    pivot_data = df_top.pivot_table(values='coefficient', index='feature_type', 
                                   columns='channel', fill_value=0)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(14, 10))
    
    # Create heatmap
    im = ax.imshow(pivot_data.values, cmap='RdBu_r', aspect='auto', vmin=-1.5, vmax=1.5)
    
    # Set ticks and labels
    ax.set_xticks(range(len(pivot_data.columns)))
    ax.set_yticks(range(len(pivot_data.index)))
    ax.set_xticklabels(pivot_data.columns, rotation=45, ha='right', fontsize=10)
    ax.set_yticklabels([label.replace('_', ' ') for label in pivot_data.index], fontsize=10)
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Feature Coefficient', rotation=270, labelpad=20, fontweight='bold')
    
    # Add title and labels
    ax.set_title(f'Feature Importance Heatmap (Top {top_n} Features)\nInner Speech vs. Visual Selection', 
                fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('EEG Channel', fontsize=14, fontweight='bold')
    ax.set_ylabel('Feature Type', fontsize=14, fontweight='bold')
    
    # Add grid
    ax.set_xticks(np.arange(len(pivot_data.columns)) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(pivot_data.index)) - 0.5, minor=True)
    ax.grid(True, which='minor', color='white', linestyle='-', linewidth=1)
    
    plt.tight_layout()
    return fig, pivot_data

def create_coefficient_distribution_plot(df):
    """
    Create a distribution plot of feature coefficients.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot 1: Histogram of coefficients
    ax1.hist(df['coefficient'], bins=30, alpha=0.8, color='steelblue', edgecolor='black', linewidth=0.5)
    ax1.axvline(x=0, color='red', linestyle='--', linewidth=2, alpha=0.8, label='Zero coefficient')
    ax1.set_xlabel('Feature Coefficient', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Frequency', fontsize=14, fontweight='bold')
    ax1.set_title('Distribution of Feature Coefficients', fontsize=16, fontweight='bold')
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.legend()
    
    # Add statistics text
    mean_coef = df['coefficient'].mean()
    std_coef = df['coefficient'].std()
    ax1.text(0.05, 0.95, f'Mean: {mean_coef:.3f}\nStd: {std_coef:.3f}', 
             transform=ax1.transAxes, verticalalignment='top', fontsize=12,
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # Plot 2: Cumulative importance
    df_sorted = df.sort_values('abs_coefficient', ascending=False).reset_index(drop=True)
    cumulative_importance = np.cumsum(df_sorted['abs_coefficient']) / df_sorted['abs_coefficient'].sum()
    
    ax2.plot(range(1, len(cumulative_importance) + 1), cumulative_importance, 
             linewidth=3, color='darkgreen', alpha=0.8)
    ax2.axhline(y=0.8, color='red', linestyle='--', linewidth=2, alpha=0.8, 
                label='80% of total importance')
    ax2.axhline(y=0.9, color='orange', linestyle='--', linewidth=2, alpha=0.8, 
                label='90% of total importance')
    
    ax2.set_xlabel('Number of Features', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Cumulative Relative Importance', fontsize=14, fontweight='bold')
    ax2.set_title('Cumulative Feature Importance', fontsize=16, fontweight='bold')
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.legend()
    ax2.set_ylim(0, 1)
    
    # Find features needed for 80% and 90% importance
    idx_80 = np.where(cumulative_importance >= 0.8)[0][0] + 1
    idx_90 = np.where(cumulative_importance >= 0.9)[0][0] + 1
    
    ax2.text(0.05, 0.95, f'Features for 80%: {idx_80}\nFeatures for 90%: {idx_90}', 
             transform=ax2.transAxes, verticalalignment='top', fontsize=12,
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    return fig

def main():
    """
    Main function to generate all feature importance visualizations.
    """
    # Load the data
    data_file = 'feature_importance_preprocessed_3s_ml_nobad_search_vs_selection.csv'
    
    if not Path(data_file).exists():
        print(f"Error: {data_file} not found!")
        return
    
    print("Loading feature importance data...")
    df = pd.read_csv(data_file)
    
    print(f"Loaded {len(df)} features")
    print(f"Coefficient range: {df['coefficient'].min():.3f} to {df['coefficient'].max():.3f}")
    
    # Create output directory
    output_dir = Path('feature_importance_plots')
    output_dir.mkdir(exist_ok=True)
    
    print("\nGenerating visualizations...")
    
    # 1. Horizontal bar plot of top features
    print("1. Creating top features bar plot...")
    fig1 = create_horizontal_bar_plot(df, top_n=10)
    fig1.savefig(output_dir / 'top_features_bar_plot.png', dpi=300, bbox_inches='tight')
    fig1.savefig(output_dir / 'top_features_bar_plot.pdf', bbox_inches='tight')
    plt.close(fig1)
    
    # 2. Category and region summary
    print("2. Creating category and region summary...")
    fig2, cat_df, reg_df = create_category_summary_plot(df)
    fig2.savefig(output_dir / 'category_region_summary.png', dpi=300, bbox_inches='tight')
    fig2.savefig(output_dir / 'category_region_summary.pdf', bbox_inches='tight')
    plt.close(fig2)
    
    # 3. Detailed heatmap
    print("3. Creating detailed heatmap...")
    fig3, pivot_data = create_detailed_heatmap(df, top_n=30)
    fig3.savefig(output_dir / 'feature_heatmap.png', dpi=300, bbox_inches='tight')
    fig3.savefig(output_dir / 'feature_heatmap.pdf', bbox_inches='tight')
    plt.close(fig3)
    
    # 4. Coefficient distribution
    print("4. Creating coefficient distribution plots...")
    fig4 = create_coefficient_distribution_plot(df)
    fig4.savefig(output_dir / 'coefficient_distribution.png', dpi=300, bbox_inches='tight')
    fig4.savefig(output_dir / 'coefficient_distribution.pdf', bbox_inches='tight')
    plt.close(fig4)
    
    # Save summary statistics
    print("5. Saving summary statistics...")
    
    # Parse features for summary
    df['parsed'] = df['feature'].apply(parse_feature_name)
    df['category'] = df['parsed'].apply(lambda x: x['category'])
    df['region'] = df['parsed'].apply(lambda x: x['region'])
    
    summary_stats = {
        'total_features': len(df),
        'positive_coefficients': len(df[df['coefficient'] > 0]),
        'negative_coefficients': len(df[df['coefficient'] < 0]),
        'mean_coefficient': df['coefficient'].mean(),
        'std_coefficient': df['coefficient'].std(),
        'max_coefficient': df['coefficient'].max(),
        'min_coefficient': df['coefficient'].min(),
        'top_feature': df.loc[df['abs_coefficient'].idxmax(), 'feature'],
        'top_coefficient': df.loc[df['abs_coefficient'].idxmax(), 'coefficient']
    }
    
    # Save summary
    with open(output_dir / 'summary_statistics.txt', 'w') as f:
        f.write("Feature Importance Summary Statistics\n")
        f.write("====================================\n\n")
        for key, value in summary_stats.items():
            f.write(f"{key.replace('_', ' ').title()}: {value}\n")
        
        f.write("\n\nTop 10 Most Important Features:\n")
        f.write("-" * 40 + "\n")
        top_10 = df.nlargest(10, 'abs_coefficient')
        for i, row in top_10.iterrows():
            f.write(f"{row['feature']:<30} {row['coefficient']:>8.4f}\n")
        
        f.write(f"\n\nFeature Categories (n={len(cat_df)}):\n")
        f.write("-" * 40 + "\n")
        for _, row in cat_df.iterrows():
            f.write(f"{row['category']:<25} Mean: {row['mean']:>6.4f} (n={row['count']:>2})\n")
        
        f.write(f"\n\nBrain Regions (n={len(reg_df)}):\n")
        f.write("-" * 40 + "\n")
        for _, row in reg_df.iterrows():
            f.write(f"{row['region']:<15} Mean: {row['mean']:>6.4f} (n={row['count']:>2})\n")
    
    print(f"\n[SUCCESS] All visualizations saved to '{output_dir}' directory")
    print(f"[SUCCESS] Generated {len(list(output_dir.glob('*.png')))} PNG files")
    print(f"[SUCCESS] Generated {len(list(output_dir.glob('*.pdf')))} PDF files")
    print("[SUCCESS] Summary statistics saved to summary_statistics.txt")
    
    print(f"\nKey findings:")
    print(f"- Most important feature: {summary_stats['top_feature']} (coefficient: {summary_stats['top_coefficient']:.4f})")
    print(f"- {summary_stats['positive_coefficients']} features favor Inner Speech")
    print(f"- {summary_stats['negative_coefficients']} features favor Visual Selection")

if __name__ == "__main__":
    main()