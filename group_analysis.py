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

# Directory specifically for time-frequency analyses
TF_TOPOMAP_DIR = GROUP_FIGURES_DIR / "tf_topomaps"
TF_TOPOMAP_DIR.mkdir(parents=True, exist_ok=True)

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
def generate_tf_topomaps(all_subjects_data):
    """Generate time-frequency topographic maps showing evolution of frequency bands over time."""
    print("\n" + "="*60)
    print("GENERATING TIME-FREQUENCY TOPOGRAPHIC MAPS")
    print("="*60)
    
    # Define frequency bands
    bands = {
        'Delta': (1, 4),
        'Theta': (4, 8),
        'Alpha': (8, 12), 
        'Beta': (12, 30),
        'Gamma': (30, 45)
    }
    
    # Define time points of interest (in seconds)
    times = np.arange(0.0, 0.6, 0.1)  # 0 to 0.5 seconds in steps of 0.1s
    
    # Process each subject
    for subject_id, tasks in all_subjects_data.items():
        print(f"\nProcessing subject: {subject_id}")
        
        # Create subject-specific figures directory
        subject_tf_dir = TF_TOPOMAP_DIR / subject_id
        subject_tf_dir.mkdir(exist_ok=True)
        
        for task_id, sessions in tasks.items():
            print(f"  Task: {task_id}")
            
            for session_id, run_id, class_epochs in sessions:
                print(f"    Session: {session_id}, Run: {run_id}")
                
                # Skip if no useful classes
                useful_classes = [c for c in class_epochs.keys() if c != 'bad']
                if not useful_classes:
                    print("    No useful classes found, skipping...")
                    continue
                
                # Process each class
                for class_name, epochs in class_epochs.items():
                    if class_name == 'bad' or len(epochs) == 0:
                        continue
                        
                    print(f"      Processing {class_name} class...")
                    
                    # Calculate the epoch duration
                    epoch_duration = epochs.times[-1] - epochs.times[0]
                    print(f"        Epoch duration: {epoch_duration:.2f}s")
                    
                    # Calculate the minimum safe frequency based on epoch duration
                    # For n_cycles cycles, wavelet duration ≈ n_cycles/freq
                    # To ensure wavelet fits in epoch: n_cycles/min_freq <= epoch_duration
                    # Therefore: min_freq >= n_cycles/epoch_duration
                    n_cycles = 2  # Using 2 cycles for all frequencies
                    min_safe_freq = n_cycles / epoch_duration
                    
                    # Add safety margin (80% of theoretical limit)
                    min_safe_freq = min_safe_freq / 0.8
                    
                    # Round up to nearest integer for clarity
                    min_safe_freq = np.ceil(min_safe_freq)
                    
                    print(f"        Minimum safe frequency: {min_safe_freq:.1f} Hz")
                    
                    # Set the frequency range based on the minimum safe frequency
                    # If min_safe_freq is too high, we'll just use higher frequencies
                    fmin = max(min_safe_freq, 8)  # At least 8 Hz to ensure reasonable TF resolution
                    fmax = 40  # Upper limit
                    
                    # Create log-spaced frequencies in the safe range
                    freqs = np.logspace(np.log10(fmin), np.log10(fmax), 10)
                    
                    print(f"        Using frequency range: {freqs[0]:.1f}-{freqs[-1]:.1f} Hz")
                    print(f"        Number of frequencies: {len(freqs)}")
                    
                    try:
                        # Compute time-frequency representation
                        print(f"        Computing time-frequency decomposition...")
                        power = epochs.compute_tfr(
                            method='morlet',
                            freqs=freqs, 
                            n_cycles=n_cycles,
                            use_fft=True,
                            return_itc=False,
                            decim=3,  # Decimate to save memory and computation
                            average=True,
                            picks='eeg'  # Only use EEG channels
                        )
                        
                        # Create a figure for each frequency band showing topomaps over time
                        for band_name, (fmin_band, fmax_band) in bands.items():
                            # Skip bands that are below our minimum frequency
                            if fmax_band < freqs[0]:
                                print(f"        Skipping {band_name} band (below minimum frequency)")
                                continue
                                
                            # Skip bands that are entirely above our maximum frequency
                            if fmin_band > freqs[-1]:
                                print(f"        Skipping {band_name} band (above maximum frequency)")
                                continue
                                
                            # Adjust the band limits to our available frequency range if needed
                            fmin_band = max(fmin_band, freqs[0])
                            fmax_band = min(fmax_band, freqs[-1])
                                
                            print(f"        Creating topomaps for {band_name} band ({fmin_band:.1f}-{fmax_band:.1f} Hz)...")
                            
                            # Create a figure with subplots for each time point
                            fig, axes = plt.subplots(1, len(times), figsize=(len(times) * 3, 4))
                            if len(times) == 1:
                                axes = [axes]  # Make sure axes is iterable
                            
                            # Plot topomaps at each time point for this frequency band
                            for t_idx, t in enumerate(times):
                                ax = axes[t_idx]
                                
                                # Find closest time point in the TFR data
                                t_idx_tfr = np.abs(power.times - t).argmin()
                                t_actual = power.times[t_idx_tfr]
                                
                                # Extract the data for this band at this time point
                                # Average across frequencies in the band
                                freq_mask = (power.freqs >= fmin_band) & (power.freqs <= fmax_band)
                                if not np.any(freq_mask):
                                    print(f"        Warning: No frequencies in range {fmin_band}-{fmax_band} Hz")
                                    ax.text(0.5, 0.5, "No data", ha='center', va='center')
                                    continue
                                
                                # Average power across frequencies in this band
                                data = power.data[:, freq_mask, t_idx_tfr].mean(axis=1)
                                
                                # Plot the topomap
                                try:
                                    # Try modern API (MNE 1.7+)
                                    mne.viz.plot_topomap(
                                        data,
                                        power.info,
                                        axes=ax,
                                        show=False,
                                        cmap='RdBu_r',
                                        vlim=(None, None),  # Auto-scale
                                        outlines='head'
                                    )
                                except TypeError:
                                    # Fall back to older API
                                    mne.viz.plot_topomap(
                                        data,
                                        power.info,
                                        axes=ax,
                                        show=False,
                                        cmap='RdBu_r',
                                        outlines='head'
                                    )
                                
                                # Set title for this time point
                                ax.set_title(f"{t:.1f}s", fontsize=10)
                            
                            # Set overall title
                            plt.suptitle(
                                f"{band_name} Band ({fmin_band:.1f}-{fmax_band:.1f} Hz) - {class_name}\n"
                                f"Subject {subject_id} - {task_id.capitalize()} Task",
                                fontsize=14
                            )
                            
                            # Adjust layout
                            plt.tight_layout(rect=[0, 0, 1, 0.9])  # Leave room for suptitle
                            
                            # Save figure
                            filename = f"tf_topomap_{subject_id}_{task_id}_{class_name}_{band_name.lower()}.png"
                            fig.savefig(str(subject_tf_dir / filename), dpi=300, bbox_inches='tight')
                            plt.close(fig)
                            
                    except Exception as e:
                        print(f"        Error computing time-frequency for {subject_id} {task_id} {class_name}: {str(e)}")
                        
    # Generate group-level time-frequency topomaps
    print("\nGenerating group-level time-frequency topomaps...")
    
    # Organize data by task and class
    task_class_tf = defaultdict(lambda: defaultdict(list))
    
    # Collect TFR data for group averaging
    for subject_id, tasks in all_subjects_data.items():
        for task_id, sessions in tasks.items():
            for session_id, run_id, class_epochs in sessions:
                # Skip if no useful classes
                useful_classes = [c for c in class_epochs.keys() if c != 'bad']
                if not useful_classes:
                    continue
                
                # Process each class
                for class_name, epochs in class_epochs.items():
                    if class_name == 'bad' or len(epochs) == 0:
                        continue
                    
                    try:
                        # Calculate the epoch duration
                        epoch_duration = epochs.times[-1] - epochs.times[0]
                        
                        # Calculate the minimum safe frequency
                        n_cycles = 2
                        min_safe_freq = n_cycles / (epoch_duration * 0.8)
                        
                        # Set minimum to at least 8 Hz
                        fmin = max(min_safe_freq, 8)
                        fmax = 40
                        
                        # Create log-spaced frequencies in the safe range
                        freqs = np.logspace(np.log10(fmin), np.log10(fmax), 10)
                        
                        # Compute time-frequency using modern method
                        power = epochs.compute_tfr(
                            method='morlet',
                            freqs=freqs, 
                            n_cycles=n_cycles,
                            use_fft=True,
                            return_itc=False,
                            decim=3,
                            average=True,
                            picks='eeg'
                        )
                        
                        # Store for group averaging - save just the power object, not as a tuple
                        task_class_tf[task_id][class_name].append(power)
                        
                    except Exception as e:
                        print(f"Error computing group TFR for {subject_id} {task_id} {class_name}: {str(e)}")
    
    # Now create group-level time-frequency topomaps
    for task_id, class_tfrs in task_class_tf.items():
        print(f"  Creating group time-frequency topomaps for task: {task_id}")
        
        for class_name, subject_tfrs in class_tfrs.items():
            if not subject_tfrs:
                continue
                
            print(f"    Processing {class_name} class with {len(subject_tfrs)} subjects...")
            
            # Find the frequency range available across all subjects
            min_freqs = [tfr.freqs.min() for tfr in subject_tfrs]
            max_freqs = [tfr.freqs.max() for tfr in subject_tfrs]
            
            # Use the maximum of minimum frequencies and minimum of maximum frequencies
            # to ensure we only include frequency bands available in all subjects
            group_min_freq = max(min_freqs)
            group_max_freq = min(max_freqs)
            
            print(f"    Common frequency range across subjects: {group_min_freq:.1f}-{group_max_freq:.1f} Hz")
            
            # For each frequency band and time point, create averaged topomaps
            for band_name, (fmin_band, fmax_band) in bands.items():
                # Skip bands that don't overlap with our common frequency range
                if fmax_band < group_min_freq or fmin_band > group_max_freq:
                    print(f"      Skipping {band_name} band (outside common frequency range)")
                    continue
                    
                # Adjust the band limits to our available frequency range
                fmin_band = max(fmin_band, group_min_freq)
                fmax_band = min(fmax_band, group_max_freq)
                    
                print(f"      Creating group topomaps for {band_name} band ({fmin_band:.1f}-{fmax_band:.1f} Hz)...")
                
                # Create a figure with subplots for each time point
                fig, axes = plt.subplots(1, len(times), figsize=(len(times) * 3, 4))
                if len(times) == 1:
                    axes = [axes]  # Make sure axes is iterable
                
                # For each time point
                for t_idx, t in enumerate(times):
                    ax = axes[t_idx]
                    
                    # Collect data from all subjects for this time and frequency band
                    all_subject_data = []
                    
                    for tfr in subject_tfrs:
                        # Find closest time point in the TFR data
                        t_idx_tfr = np.abs(tfr.times - t).argmin()
                        
                        # Extract the data for this band at this time point
                        freq_mask = (tfr.freqs >= fmin_band) & (tfr.freqs <= fmax_band)
                        if not np.any(freq_mask):
                            continue
                            
                        # Average power across frequencies in this band
                        data = tfr.data[:, freq_mask, t_idx_tfr].mean(axis=1)
                        all_subject_data.append(data)
                    
                    # If we have data from at least one subject
                    if all_subject_data:
                        # Average across subjects
                        group_data = np.mean(all_subject_data, axis=0)
                        
                        # Get info from the first subject (assuming all have same channel layout)
                        info = subject_tfrs[0].info
                        
                        # Plot the group topomap
                        try:
                            # Try modern API (MNE 1.7+)
                            mne.viz.plot_topomap(
                                group_data,
                                info,
                                axes=ax,
                                show=False,
                                cmap='RdBu_r',
                                vlim=(None, None),  # Auto-scale
                                outlines='head'
                            )
                        except TypeError:
                            # Fall back to older API
                            mne.viz.plot_topomap(
                                group_data,
                                info,
                                axes=ax,
                                show=False,
                                cmap='RdBu_r',
                                outlines='head'
                            )
                        
                        # Set title for this time point
                        ax.set_title(f"{t:.1f}s", fontsize=10)
                    else:
                        ax.text(0.5, 0.5, "No data", ha='center', va='center')
                
                # Set overall title
                plt.suptitle(
                    f"Group {band_name} Band ({fmin_band:.1f}-{fmax_band:.1f} Hz) - {class_name}\n"
                    f"{task_id.capitalize()} Task (n={len(subject_tfrs)} subjects)",
                    fontsize=14
                )
                
                # Adjust layout
                plt.tight_layout(rect=[0, 0, 1, 0.9])  # Leave room for suptitle
                
                # Save figure
                filename = f"group_tf_topomap_{task_id}_{class_name}_{band_name.lower()}.png"
                fig.savefig(str(TF_TOPOMAP_DIR / filename), dpi=300, bbox_inches='tight')
                plt.close(fig)
    
    print(f"\nAll time-frequency topographic maps saved to {TF_TOPOMAP_DIR}")

    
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
    """Main function to generate time-frequency topographic maps."""
    print("\n" + "="*60)
    print("STARTING TIME-FREQUENCY ANALYSIS")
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
    
    # Generate time-frequency topographic maps
    generate_tf_topomaps(all_subjects_data)
    
    print("\n" + "="*60)
    print("TIME-FREQUENCY ANALYSIS COMPLETE")
    print("="*60)
    print(f"All results saved to {TF_TOPOMAP_DIR}")

if __name__ == "__main__":
    main()