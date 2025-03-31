import mne
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import glob
from typing import Dict, List, Tuple, Optional, Union
import pandas as pd
from collections import defaultdict
import os

# Import your existing visualization functions
from erp_plot import (plot_erp_comparison, plot_channel_erps, 
                    plot_erp_topomaps, plot_erp_difference, 
                    plot_ersp, plot_band_psd)

# Main output directories
GROUP_FIGURES_DIR = Path("figures") / "group"
GROUP_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Directory specifically for PSD band analyses
PSD_BAND_DIR = GROUP_FIGURES_DIR / "psd_bands"
PSD_BAND_DIR.mkdir(parents=True, exist_ok=True)

def find_preprocessed_files():
    """Find all preprocessed epoch files in the preprocessed directory."""
    preprocessed_dir = Path("preprocessed")
    return sorted(preprocessed_dir.glob("P00[2-9]-S001-inner-001-epochs.fif"))

def load_class_files(subject_id, session_id, task_id, run_id):
    """Load class epoch files for a specific subject/session/task/run."""
    classes_dir = Path("preprocessed") / "classes"
    class_epochs = {}
    
    # Look for class-specific files
    pattern = f"{subject_id}-{session_id}-{task_id}-{run_id}-*.fif"
    class_files = list(classes_dir.glob(pattern))
    
    if not class_files:
        print(f"No class files found for {subject_id}-{session_id}-{task_id}-{run_id}. Checking speech log.")
        # Parse speech log to get classes
        from split_epochs import split_epochs_into_classes
        from annotation import mark_bad_epochs
        from load_data import parse_speech_log
        
        # Load the preprocessed epochs
        main_epoch_file = Path("preprocessed") / f"{subject_id}-{session_id}-{task_id}-{run_id}-epochs.fif"
        if main_epoch_file.exists():
            epochs = mne.read_epochs(main_epoch_file, preload=True)
            
            # Get bad epochs
            bad_epoch_indices = mark_bad_epochs(epochs, subject_id, session_id, task_id, run_id)
            
            # Parse speech log to get class indices
            classes_indices = parse_speech_log(subject_id, session_id, task_id, run_id)
            
            # Prepare class selections
            class_selections = dict()
            for class_name, indices in classes_indices.items():
                bad_indices = []
                selection = []
                for idx in indices:
                    if idx in bad_epoch_indices:
                        bad_indices.append(idx)
                    else:
                        selection.append(idx)
                class_selections[class_name] = selection
            
            # Add bad epochs as a separate class
            class_selections["bad"] = bad_epoch_indices
            
            # Split epochs into classes
            class_epochs, _ = split_epochs_into_classes(epochs, class_selections)
            
            return class_epochs
    
    # If class files were found directly, load them
    for file_path in class_files:
        # Extract class name from filename
        class_name = file_path.stem.split('-')[-1]
        # Load the epochs
        epochs = mne.read_epochs(file_path, preload=True)
        class_epochs[class_name] = epochs
    
    return class_epochs

def organize_by_subject_task():
    """Organize all preprocessed files by subject and task."""
    all_files = find_preprocessed_files()
    subjects_data = defaultdict(lambda: defaultdict(list))
    
    print(f"Found {len(all_files)} preprocessed files to analyze")
    
    for file_path in all_files:
        # Parse the filename to extract subject, session, task, run
        parts = file_path.stem.split('-')
        if len(parts) >= 4:  # Ensure we have enough parts
            subject_id = parts[0]
            session_id = parts[1]
            task_id = parts[2]
            run_id = parts[3].replace('epochs', '').strip('-')
            
            print(f"Processing {subject_id}-{session_id}-{task_id}-{run_id}")
            
            # Get the class files for this subject/session/task/run
            class_epochs = load_class_files(subject_id, session_id, task_id, run_id)
            
            if class_epochs:  # Only add if we found class files
                print(f"  Found {len(class_epochs)} classes: {', '.join(class_epochs.keys())}")
                # Store as tuple: (session_id, run_id, class_epochs)
                subjects_data[subject_id][task_id].append((session_id, run_id, class_epochs))
            else:
                print(f"  No class epochs found for {subject_id}-{session_id}-{task_id}-{run_id}")
    
    return subjects_data

def create_grand_average(all_subjects_data, class_name):
    """
    Create grand average epochs across all subjects for a specific class.
    
    Parameters
    ----------
    all_subjects_data : dict
        Dictionary organized by subject and task
    class_name : str
        Class name to create grand average for ('inner', 'performed', 'rest', etc.)
        
    Returns
    -------
    dict
        Dictionary of grand average epochs by task
    """
    grand_averages = {}
    
    # Collect all evoked responses by task
    task_evokeds = defaultdict(list)
    
    for subject_id, tasks in all_subjects_data.items():
        for task_id, sessions in tasks.items():
            for session_id, run_id, class_epochs in sessions:
                if class_name in class_epochs and len(class_epochs[class_name]) > 0:
                    # Get the evoked response (average across epochs)
                    evoked = class_epochs[class_name].average()
                    task_evokeds[task_id].append(evoked)
    
    # Create grand average for each task
    for task_id, evokeds in task_evokeds.items():
        if evokeds:
            grand_averages[task_id] = mne.grand_average(evokeds)
    
    return grand_averages

def plot_grand_average_comparison(grand_averages, class_names, task_id, 
                                  channels=None, title=None):
    """
    Plot grand average comparison across multiple classes for a specific task.
    
    Parameters
    ----------
    grand_averages : dict
        Dictionary of grand averages by class
    class_names : list
        List of class names to include in the comparison
    task_id : str
        Task ID for the title
    channels : list, optional
        List of channels to include
    title : str, optional
        Plot title
        
    Returns
    -------
    plt.Figure
        The figure object
    """
    if title is None:
        title = f"Grand Average ERP Comparison - {task_id.capitalize()} Task"
        
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Colors for different classes
    colors = {
        'performed': 'blue',
        'inner': 'red',
        'rest': 'green',
        'bad': 'gray'
    }
    
    # Get the first available grand average to determine time points
    first_ga = next(iter(grand_averages.values()))
    times = first_ga.times
    
    # Set default channels if not provided
    if channels is None:
        channels = first_ga.ch_names
    
    # Plot each class
    for class_name in class_names:
        if class_name in grand_averages:
            ga = grand_averages[class_name]
            
            # Get indices for the requested channels
            ch_indices = [ga.ch_names.index(ch) for ch in channels if ch in ga.ch_names]
            
            if ch_indices:
                # Average data across the specified channels
                data = ga.data[ch_indices].mean(axis=0)
                
                # Plot the data
                ax.plot(times, data, label=class_name, 
                       color=colors.get(class_name, 'black'), linewidth=2)
    
    # Add vertical line at time=0 (event onset)
    ax.axvline(x=0, color='black', linestyle='--', alpha=0.7)
    
    # Add horizontal line at amplitude=0
    ax.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    
    # Set labels and title
    ax.set_xlabel('Time (s)', fontsize=12)
    ax.set_ylabel('Amplitude (µV)', fontsize=12)
    ax.set_title(title, fontsize=14)
    
    # Add legend
    ax.legend(fontsize=10)
    
    # Add grid
    ax.grid(True, alpha=0.3)
    
    return fig

def create_cross_subject_report(all_subjects_data):
    """
    Create a comprehensive report of analyses across all subjects.
    
    Parameters
    ----------
    all_subjects_data : dict
        Dictionary organized by subject and task
    """
    # Print summary information
    print("\n" + "="*60)
    print("CROSS-SUBJECT ANALYSIS SUMMARY")
    print("="*60)
    
    # Count subjects, tasks, sessions
    subjects = list(all_subjects_data.keys())
    n_subjects = len(subjects)
    
    tasks = set()
    total_sessions = 0
    class_counts = defaultdict(int)
    
    for subject_id, subject_tasks in all_subjects_data.items():
        for task_id, sessions in subject_tasks.items():
            tasks.add(task_id)
            total_sessions += len(sessions)
            
            # Count epochs by class
            for _, _, class_epochs in sessions:
                for class_name, epochs in class_epochs.items():
                    class_counts[class_name] += len(epochs)
    
    print(f"Total Subjects: {n_subjects}")
    print(f"Subject IDs: {', '.join(subjects)}")
    print(f"Tasks: {', '.join(tasks)}")
    print(f"Total Sessions: {total_sessions}")
    print("\nEpoch counts by class:")
    for class_name, count in sorted(class_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"  {class_name}: {count} epochs")
    
    # Define channels of interest for analysis
    # Motor and Pre-motor Areas
    motor_areas = ['C3', 'Cz', 'C4']
    # Language-related Areas
    language_areas = ['T7', 'CP5', 'CP6', 'T8']
    # Frontal Executive Areas
    executive_areas = ['F3', 'Fz', 'F4', 'FC1', 'FC2']
    
    # Create grand averages for each class
    print("\nCreating grand averages...")
    all_classes = list(class_counts.keys())
    grand_averages = {
        class_name: create_grand_average(all_subjects_data, class_name)
        for class_name in all_classes if class_name != 'bad'
    }
    
    # Plot grand average comparisons for each task
    tasks = set()
    for subject_tasks in all_subjects_data.values():
        tasks.update(subject_tasks.keys())
    
    print(f"\nGenerating grand average ERP plots for tasks: {', '.join(tasks)}")
    for task_id in tasks:
        # Collect all grand averages for this task
        task_grand_averages = {
            class_name: ga[task_id] 
            for class_name, ga in grand_averages.items() 
            if task_id in ga
        }
        
        if task_grand_averages:
            # Plot motor areas
            fig = plot_grand_average_comparison(
                task_grand_averages,
                [c for c in all_classes if c != 'bad'],
                task_id,
                channels=motor_areas,
                title=f"Grand Average ERP - Motor Areas - {task_id.capitalize()} Task"
            )
            fig.savefig(GROUP_FIGURES_DIR / f"grand_avg_erp_motor_{task_id}.png", 
                      dpi=300, bbox_inches='tight')
            
            # Plot language areas
            fig = plot_grand_average_comparison(
                task_grand_averages,
                [c for c in all_classes if c != 'bad'],
                task_id,
                channels=language_areas,
                title=f"Grand Average ERP - Language Areas - {task_id.capitalize()} Task"
            )
            fig.savefig(GROUP_FIGURES_DIR / f"grand_avg_erp_language_{task_id}.png", 
                      dpi=300, bbox_inches='tight')
            
            # Plot frontal areas
            fig = plot_grand_average_comparison(
                task_grand_averages,
                [c for c in all_classes if c != 'bad'],
                task_id,
                channels=executive_areas,
                title=f"Grand Average ERP - Executive Areas - {task_id.capitalize()} Task"
            )
            fig.savefig(GROUP_FIGURES_DIR / f"grand_avg_erp_frontal_{task_id}.png", 
                      dpi=300, bbox_inches='tight')
    
    # Create topographic maps of differences between conditions
    print("\nGenerating ERP difference topomaps...")
    for task_id in tasks:
        task_averages = {
            class_name: ga[task_id] 
            for class_name, ga in grand_averages.items() 
            if task_id in ga
        }
        
        if 'inner' in task_averages and 'performed' in task_averages:
            # Create difference between inner and performed
            diff_evoked = mne.combine_evoked(
                [task_averages['inner'], task_averages['performed']], 
                weights=[1, -1]
            )
            
            # Plot topographic maps at specific time points
            time_points = np.arange(0.0, 0.5, 0.1)
            fig, axes = plt.subplots(1, len(time_points), figsize=(4*len(time_points), 4))
            
            for i, t in enumerate(time_points):
                # Find nearest time point
                t_idx = np.abs(diff_evoked.times - t).argmin()
                # Plot topomap
                mne.viz.plot_topomap(
                    diff_evoked.data[:, t_idx], 
                    diff_evoked.info, 
                    axes=axes[i], 
                    show=False,
                    cmap='RdBu_r'
                )
                axes[i].set_title(f"{t:.1f}s")
            
            plt.suptitle(f"Inner vs. Performed Speech - {task_id.capitalize()} Task", fontsize=16)
            plt.tight_layout()
            fig.savefig(GROUP_FIGURES_DIR / f"diff_topo_inner_vs_performed_{task_id}.png", 
                      dpi=300, bbox_inches='tight')
    
    print(f"\nAll group analysis figures saved to {GROUP_FIGURES_DIR}")
def generate_all_psd_bands(all_subjects_data):
    """Generate PSD band visualizations for all subjects."""
    print("\n" + "="*60)
    print("GENERATING PSD BAND VISUALIZATIONS FOR ALL SUBJECTS")
    print("="*60)
    
    # Define frequency bands
    bands = {
        'Delta (0-4 Hz)': (0, 4), 
        'Theta (4-8 Hz)': (4, 8),
        'Alpha (8-12 Hz)': (8, 12), 
        'Beta (12-30 Hz)': (12, 30),
        'Gamma (30-45 Hz)': (30, 45)
    }
    
    # 1. Generate per-subject PSD band visualizations
    for subject_id, tasks in all_subjects_data.items():
        print(f"\nProcessing subject: {subject_id}")
        
        # Create subject-specific figures directory
        subject_psd_dir = PSD_BAND_DIR / subject_id
        subject_psd_dir.mkdir(exist_ok=True)
        
        for task_id, sessions in tasks.items():
            print(f"  Task: {task_id}")
            
            for session_id, run_id, class_epochs in sessions:
                print(f"    Session: {session_id}, Run: {run_id}")
                
                # Skip if no useful classes
                useful_classes = [c for c in class_epochs.keys() if c != 'bad']
                if not useful_classes:
                    print("    No useful classes found, skipping...")
                    continue
                
                # Create individual PSD band visualizations
                filename_prefix = f"psd_band_{subject_id}_{task_id}_{session_id}_{run_id}"
                title = f"PSD Band Analysis - Subject {subject_id} - {task_id.capitalize()} Task"
                
                print("    Generating PSD band visualizations...")
                plot_band_psd(
                    class_epochs,
                    bands=bands,
                    normalize=True,
                    title=title,
                    output_dir=str(subject_psd_dir),
                    filename_prefix=filename_prefix,
                    show=False
                )
    
    # 2. Generate group-level PSD band visualizations by combining data across subjects
    print("\nGenerating group-level PSD band visualizations...")
    
    # Group PSDs by task and class
    task_class_psds = defaultdict(lambda: defaultdict(list))
    
    # First, compute and collect all PSDs
    for subject_id, tasks in all_subjects_data.items():
        for task_id, sessions in tasks.items():
            for session_id, run_id, class_epochs in sessions:
                # Skip if no useful classes
                useful_classes = [c for c in class_epochs.keys() if c != 'bad']
                if not useful_classes:
                    continue
                
                # Compute PSD for each class and add to collection
                for class_name, epochs in class_epochs.items():
                    if class_name != 'bad' and len(epochs) > 0:
                        try:
                            # Compute the PSD using the Welch method
                            epochs_spectrum = epochs.compute_psd(method='welch', fmin=0, fmax=50)
                            # Get the average PSD for this class
                            psd_avg = epochs_spectrum.average()
                            # Add to the collection for this task and class
                            task_class_psds[task_id][class_name].append(psd_avg)
                        except Exception as e:
                            print(f"Error computing PSD for {subject_id} {task_id} {class_name}: {e}")
    
    # Now create group-level visualizations
    for task_id, class_psds in task_class_psds.items():
        print(f"  Creating group PSD visualizations for task: {task_id}")
        
        # For each frequency band, create a comparison visualization across classes
        for band_name, (fmin, fmax) in bands.items():
            # Create a figure for this band with subplots for each class
            n_classes = len(class_psds)
            if n_classes == 0:
                continue
                
            fig, axes = plt.subplots(1, n_classes, figsize=(5 * n_classes, 5), squeeze=False)
            
            # Plot each class's topomap for this band
            for i, (class_name, psd_list) in enumerate(class_psds.items()):
                if not psd_list:
                    continue
                    
                ax = axes[0, i]
                
                print(f"    Generating group PSD for {task_id} - {class_name} - {band_name} with {len(psd_list)} subjects")
                # Create a grand average PSD
                try:
                    # Directly average the PSDs for each subject in the frequency band
                    # This is more accurate than creating fake evoked objects
                    
                    # First, extract data for this frequency band from each PSD
                    band_data = []
                    for psd in psd_list:
                        # Make sure all PSDs have the same channels in the same order
                        if psd.ch_names != psd_list[0].ch_names:
                            print(f"Warning: Channel mismatch for {class_name}, skipping this subject")
                            continue
                            
                        # Extract the band data - average power within the frequency band
                        freqs = psd.freqs
                        freq_mask = (freqs >= fmin) & (freqs <= fmax)
                        # Average across the selected frequencies
                        data = psd.get_data()[:, freq_mask].mean(axis=1)
                        band_data.append(data)
                    
                    if band_data:
                        # Average across subjects
                        avg_band_data = np.mean(band_data, axis=0)
                        
                        # Get channel positions from the first PSD object
                        info = psd_list[0].info
                        
                        # Plot the topomap directly with the averaged data
                        try:
                            # Try modern API (MNE 1.7+)
                            mne.viz.plot_topomap(
                                avg_band_data,
                                info,  # Pass complete info object
                                axes=ax,
                                show=False,
                                cmap='viridis',
                                vlim=(None, None),  # Auto-scale
                                outlines='head'
                            )
                        except TypeError:
                            # Fall back to older API
                            mne.viz.plot_topomap(
                                avg_band_data,
                                info,  # Pass complete info object
                                axes=ax,
                                show=False,
                                cmap='viridis', 
                                outlines='head'
                            )
                        
                        ax.set_title(f"{class_name} - {band_name}\n(n={len(band_data)} subjects)", fontsize=10)
                    else:
                        ax.text(0.5, 0.5, "No data", ha='center', va='center')
                        ax.set_title(f"{class_name} - {band_name}", fontsize=10)
                except Exception as e:
                    print(f"Error plotting group topo for {task_id} {class_name} {band_name}: {e}")
                    ax.text(0.5, 0.5, "Error plotting", ha='center', va='center')
                    ax.set_title(f"{class_name} - {band_name}", fontsize=10)
            
            # Add overall title
            plt.suptitle(f"Group PSD Analysis - {task_id.capitalize()} Task\nFrequency Band: {band_name}", fontsize=14)
            
            # Adjust layout
            plt.tight_layout(rect=[0, 0, 1, 0.95])  # Leave room for title
            
            # Save figure
            filename = f"group_psd_band_{task_id}_{band_name.replace(' ', '_').replace('(', '').replace(')', '')}.png"
            fig.savefig(str(PSD_BAND_DIR / filename), dpi=300, bbox_inches='tight')
            
            # Close the figure to free memory
            plt.close(fig)
    
    print(f"\nAll PSD band visualizations saved to {PSD_BAND_DIR}")

    
def run_individual_analyses(all_subjects_data):
    """
    Run the same analyses on each individual subject and save results.
    
    Parameters
    ----------
    all_subjects_data : dict
        Dictionary organized by subject and task
    """
    print("\n" + "="*60)
    print("RUNNING INDIVIDUAL SUBJECT ANALYSES")
    print("="*60)
    
    # Define channels of interest for analysis
    motor_areas = ['C3', 'Cz', 'C4']
    language_areas = ['T7', 'CP5', 'CP6', 'T8']
    executive_areas = ['F3', 'Fz', 'F4', 'FC1', 'FC2']
    
    # Process each subject
    for subject_id, tasks in all_subjects_data.items():
        print(f"\nProcessing subject: {subject_id}")
        
        # Create subject-specific figures directory
        subject_fig_dir = GROUP_FIGURES_DIR / subject_id
        subject_fig_dir.mkdir(exist_ok=True)
        
        for task_id, sessions in tasks.items():
            print(f"  Task: {task_id}")
            
            for session_id, run_id, class_epochs in sessions:
                print(f"    Session: {session_id}, Run: {run_id}")
                
                # Skip if no useful classes
                useful_classes = [c for c in class_epochs.keys() if c != 'bad']
                if not useful_classes:
                    print("    No useful classes found, skipping...")
                    continue
                
                # Create ERP comparison
                print("    Creating ERP comparison...")
                plot_erp_comparison(
                    class_epochs, 
                    channels=motor_areas,
                    rest_as_baseline=False,
                    title=f"ERP Comparison - Subject {subject_id} - {task_id.capitalize()} Task",
                    output_dir=str(subject_fig_dir),
                    filename=f"erp_comparison_{subject_id}_{task_id}.png",
                    show=False
                )
                
                # Create channel ERPs
                print("    Creating channel ERPs...")
                plot_channel_erps(
                    class_epochs,
                    channels=motor_areas,
                    rest_as_baseline=False,
                    title=f"Channel ERPs - Subject {subject_id} - {task_id.capitalize()} Task",
                    output_dir=str(subject_fig_dir),
                    filename=f"channel_erps_{subject_id}_{task_id}.png",
                    show=False
                )
                
                # Create topographic maps
                print("    Creating ERP topomaps...")
                time_points = np.arange(0.0, 0.5, 0.1)
                plot_erp_topomaps(
                    class_epochs,
                    time_points=time_points,
                    rest_as_baseline=False,
                    title=f"ERP Topomaps - Subject {subject_id} - {task_id.capitalize()} Task",
                    output_dir=str(subject_fig_dir),
                    filename=f"erp_topomaps_{subject_id}_{task_id}.png",
                    show=False
                )
                
                # Create difference plots if relevant classes exist
                if "inner" in class_epochs and "performed" in class_epochs:
                    print("    Creating inner vs. performed difference plot...")
                    plot_erp_difference(
                        class_epochs,
                        class1="inner",
                        class2="performed",
                        channels=motor_areas,
                        title=f"Inner vs. Performed Speech - Subject {subject_id}",
                        output_dir=str(subject_fig_dir),
                        filename=f"diff_erp_inner_vs_performed_{subject_id}.png",
                        show=False
                    )
                
                # Create ERSP visualization
                print("    Creating ERSP visualization...")
                plot_ersp(
                    class_epochs=class_epochs,
                    channels=motor_areas,
                    rest_as_baseline=False,
                    freqs=np.logspace(np.log10(4), np.log10(40), 20),
                    decibel=True,
                    title=f"ERSP Analysis - Subject {subject_id} - {task_id.capitalize()} Task",
                    output_dir=str(subject_fig_dir),
                    filename=f"ersp_analysis_{subject_id}_{task_id}.png",
                    show=False
                )
    
    print(f"\nAll individual analyses completed and saved to subject folders in {GROUP_FIGURES_DIR}")

def create_subject_comparison_table(all_subjects_data):
    """
    Create a summary table of all subjects and their data.
    
    Parameters
    ----------
    all_subjects_data : dict
        Dictionary organized by subject and task
        
    Returns
    -------
    pd.DataFrame
        Summary dataframe
    """
    # Create a list to store rows
    rows = []
    
    for subject_id, tasks in all_subjects_data.items():
        for task_id, sessions in tasks.items():
            for session_id, run_id, class_epochs in sessions:
                # Get epoch counts by class
                class_counts = {
                    class_name: len(epochs) 
                    for class_name, epochs in class_epochs.items()
                }
                
                # Add row for this subject/session/task/run
                row = {
                    'subject_id': subject_id,
                    'session_id': session_id,
                    'task_id': task_id,
                    'run_id': run_id,
                    'total_epochs': sum(class_counts.values())
                }
                
                # Add class counts
                for class_name, count in class_counts.items():
                    row[f'{class_name}_epochs'] = count
                
                rows.append(row)
    
    # Create dataframe
    df = pd.DataFrame(rows)
    
    # Save to CSV
    csv_path = GROUP_FIGURES_DIR / "subject_summary.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nSummary table saved to {csv_path}")
    
    return df

def main():
    """Main function to generate PSD band visualizations."""
    print("\n" + "="*60)
    print("STARTING PSD BAND ANALYSIS")
    print("="*60)
    
    # Import required modules if they're not already imported
    try:
        # Check if required modules are available
        from split_epochs import split_epochs_into_classes
        from annotation import mark_bad_epochs
        from load_data import parse_speech_log
    except ImportError as e:
        print(f"Error: Required module not found: {e}")
        print("Make sure split_epochs.py, annotation.py, and load_data.py are in the current directory.")
        return
    
    # Organize data by subject and task
    print("\nOrganizing preprocessed data...")
    all_subjects_data = organize_by_subject_task()
    
    # Check if we found any data
    if not all_subjects_data:
        print("No preprocessed data found. Please run preprocessing first.")
        return
    
    # Generate PSD band visualizations
    generate_all_psd_bands(all_subjects_data)
    
    print("\n" + "="*60)
    print("PSD BAND ANALYSIS COMPLETE")
    print("="*60)
    print(f"All results saved to {PSD_BAND_DIR}")

if __name__ == "__main__":
    main()