import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from pathlib import Path

def create_dataset_visualization():
    """
    Create a visualization showing different dataset generation approaches from a single trial.
    
    The trial has arbitrary length with the last 3 seconds always being the "selection paradigm".
    """
    
    # Create figure and axis
    fig, ax = plt.subplots(figsize=(16, 10))
    
    # Define trial parameters (example: 8 second trial)
    trial_duration = 8.0  # seconds
    selection_start = trial_duration - 3.0  # Last 3 seconds are selection paradigm
    selection_end = trial_duration
    
    # Y positions for different datasets
    y_positions = {
        'timeline': 0,
        'default': 1,
        'short': 2,
        'visual_cue': 3,
        'big_context': 4,
        'search_vs_selection': 5
    }
    
    dataset_height = 0.6
    
    # Draw main timeline
    timeline_y = y_positions['timeline']
    ax.plot([0, trial_duration], [timeline_y, timeline_y], 'k-', linewidth=3, label='Trial Timeline')
    
    # Mark selection paradigm on timeline
    selection_rect = patches.Rectangle((selection_start, timeline_y - 0.1), 3.0, 0.2, 
                                     linewidth=2, edgecolor='red', facecolor='lightcoral', alpha=0.7)
    ax.add_patch(selection_rect)
    ax.text(selection_start + 1.5, timeline_y + 0.3, 'Selection Paradigm\n(Last 3s)', 
            ha='center', va='bottom', fontsize=10, fontweight='bold', color='red')
    
    # Add time markers
    for t in range(int(trial_duration) + 1):
        ax.axvline(x=t, color='gray', linestyle=':', alpha=0.5)
        ax.text(t, timeline_y - 0.3, f'{t}s', ha='center', va='top', fontsize=9)
    
    # 1. Default Dataset - just last 3 seconds as one segment
    default_y = y_positions['default']
    default_rect = patches.Rectangle((selection_start, default_y - dataset_height/2), 3.0, dataset_height,
                                   linewidth=2, edgecolor='blue', facecolor='lightblue', alpha=0.7)
    ax.add_patch(default_rect)
    ax.text(-0.5, default_y, 'Default\nDataset', ha='right', va='center', fontsize=12, fontweight='bold')
    ax.text(selection_start + 1.5, default_y, '3s segment', ha='center', va='center', fontsize=10)
    
    # 2. Short Dataset - last 3 seconds split into 3 x 1s segments
    short_y = y_positions['short']
    colors = ['lightgreen', 'lightblue', 'lightyellow']
    for i in range(3):
        segment_start = selection_start + i
        segment_rect = patches.Rectangle((segment_start, short_y - dataset_height/2), 1.0, dataset_height,
                                       linewidth=2, edgecolor='green', facecolor=colors[i], alpha=0.8)
        ax.add_patch(segment_rect)
        ax.text(segment_start + 0.5, short_y, f'1s\n#{i+1}', ha='center', va='center', fontsize=9)
    
    ax.text(-0.5, short_y, 'Short\nDataset', ha='right', va='center', fontsize=12, fontweight='bold')
    
    # 3. Visual Cue Dataset - every 0.5s segments in last 3 seconds only
    visual_cue_y = y_positions['visual_cue']
    visual_cue_start = selection_start  # Start at selection paradigm
    visual_cue_duration = 3.0  # Only last 3 seconds
    num_segments = int(visual_cue_duration / 0.5)
    cmap = plt.cm.viridis
    for i in range(num_segments):
        segment_start = visual_cue_start + i * 0.5
        color = cmap(i / num_segments)
        segment_rect = patches.Rectangle((segment_start, visual_cue_y - dataset_height/2), 0.5, dataset_height,
                                       linewidth=1, edgecolor='purple', facecolor=color, alpha=0.8)
        ax.add_patch(segment_rect)
        if i % 2 == 0:  # Only label every other segment to avoid clutter
            ax.text(segment_start + 0.25, visual_cue_y, '0.5s', ha='center', va='center', fontsize=8)
    
    ax.text(-0.5, visual_cue_y, 'Visual Cue\nDataset', ha='right', va='center', fontsize=12, fontweight='bold')
    
    # 4. Big Context Dataset - selection + extensions (-5 to -3) and (0 to +2)
    big_context_y = y_positions['big_context']
    selection_end_time = trial_duration  # End of selection paradigm
    
    # Pre-extension: -5 to -3 seconds relative to selection end
    pre_extension_start = max(0, selection_end_time - 5.0)
    pre_extension_end = max(0, selection_end_time - 3.0)
    pre_extension_rect = patches.Rectangle((pre_extension_start, big_context_y - dataset_height/2), 
                                         pre_extension_end - pre_extension_start, dataset_height,
                                         linewidth=2, edgecolor='orange', facecolor='lightcyan', alpha=0.6,
                                         linestyle='--')
    ax.add_patch(pre_extension_rect)
    
    # Main selection segment (-3 to 0)
    main_selection_rect = patches.Rectangle((selection_start, big_context_y - dataset_height/2), 3.0, dataset_height,
                                          linewidth=2, edgecolor='orange', facecolor='lightsalmon', alpha=0.8)
    ax.add_patch(main_selection_rect)
    
    # Post-extension: 0 to +2 seconds relative to selection end (after trial)
    post_extension_start = selection_end_time
    post_extension_rect = patches.Rectangle((post_extension_start, big_context_y - dataset_height/2), 2.0, dataset_height,
                                          linewidth=2, edgecolor='orange', facecolor='lightcyan', alpha=0.6,
                                          linestyle='--')
    ax.add_patch(post_extension_rect)
    
    ax.text(-0.5, big_context_y, 'Big Context\nDataset', ha='right', va='center', fontsize=12, fontweight='bold')
    ax.text(pre_extension_start + 1.0, big_context_y - 0.1, 'Pre-ext\n(-5 to -3s)', ha='center', va='center', fontsize=8)
    ax.text(selection_start + 1.5, big_context_y - 0.1, 'Selection\n(3s)', ha='center', va='center', fontsize=9)
    ax.text(post_extension_start + 1.0, big_context_y - 0.1, 'Post-ext\n(0 to +2s)', ha='center', va='center', fontsize=8)
    
    # 5. Search vs Selection Dataset - 2 segments at beginning + selection
    search_sel_y = y_positions['search_vs_selection']
    
    # Single search segment (early in trial) - 3 seconds long
    search1_start = 1.0
    search1_duration = 3.0
    search1_rect = patches.Rectangle((search1_start, search_sel_y - dataset_height/2), search1_duration, dataset_height,
                                   linewidth=2, edgecolor='darkred', facecolor='lightcyan', alpha=0.8)
    ax.add_patch(search1_rect)
    ax.text(search1_start + 1.5, search_sel_y, 'Search\n(3s)', ha='center', va='center', fontsize=10)
    
    # Selection segment (last 3s)
    selection_rect = patches.Rectangle((selection_start, search_sel_y - dataset_height/2), 3.0, dataset_height,
                                     linewidth=2, edgecolor='darkred', facecolor='mistyrose', alpha=0.8)
    ax.add_patch(selection_rect)
    ax.text(selection_start + 1.5, search_sel_y, 'Selection', ha='center', va='center', fontsize=10)
    
    ax.text(-0.5, search_sel_y, 'Search vs\nSelection', ha='right', va='center', fontsize=12, fontweight='bold')
    
    # Formatting
    ax.set_xlim(-2, trial_duration + 3)
    ax.set_ylim(-0.5, 6)
    ax.set_xlabel('Time (seconds)', fontsize=14, fontweight='bold')
    ax.set_title('Dataset Generation Approaches from Single Trial', fontsize=16, fontweight='bold', pad=20)
    
    # Remove y-axis ticks and labels
    ax.set_yticks([])
    ax.grid(True, axis='x', alpha=0.3)
    
    # Add legend for trial phases
    legend_elements = [
        patches.Patch(color='lightcoral', alpha=0.7, label='Selection Paradigm'),
        patches.Patch(color='lightsalmon', alpha=0.5, label='Extended Context'),
    ]
    ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1, 1))
    
    # Add vertical line to mark trial end
    ax.axvline(x=trial_duration, color='black', linestyle='-', linewidth=2, alpha=0.8)
    ax.text(trial_duration + 0.1, 3, 'Trial End', rotation=90, ha='left', va='center', 
            fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    
    # Save the figure
    output_dir = Path("figures")
    output_dir.mkdir(exist_ok=True)
    plt.savefig(output_dir / "dataset_generation_visualization.png", dpi=300, bbox_inches='tight')
    plt.savefig(output_dir / "dataset_generation_visualization.pdf", bbox_inches='tight')
    
    print(f"Dataset visualization saved to {output_dir}")
    plt.show()
    
    return fig

if __name__ == "__main__":
    create_dataset_visualization()