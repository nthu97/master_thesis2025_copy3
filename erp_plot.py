import mne
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
from load_data import CHANNEL_NAMES
def plot_erp_comparison(class_epochs: Dict[str, mne.Epochs], 
                       channels: List[str] = None,
                       rest_as_baseline: bool = True,
                       title: str = "ERP Comparison",
                       output_dir: str = "figures",
                       filename: str = "erp_comparison.png",
                       show: bool = False,
                       time_shift: float = 4.0) -> plt.Figure:  # Add time_shift parameter
    """
    Plot ERPs for different speech conditions (performed, inner, rest) on the same figure.
    
    Parameters
    ----------
    class_epochs : Dict[str, mne.Epochs]
        Dictionary of epochs for different classes (performed, inner, rest, etc.)
    channels : List[str], optional
        List of channels to average, if None uses all channels
    rest_as_baseline : bool, optional
        If True, subtracts the 'rest' class ERP from other classes
    title : str, optional
        Title for the plot
    output_dir : str, optional
        Directory to save figure
    filename : str, optional
        Filename for saving figure
    show : bool, optional
        Whether to display the figure
    time_shift : float, optional
        Time offset to add to the x-axis (default: 4.0 to shift -4 to 0)
        
    Returns
    -------
    plt.Figure
        The matplotlib figure
    """
    # Create output directory if it doesn't exist
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Colors for different classes
    colors = {
        'performed': 'blue',
        'inner': 'red',
        'rest': 'green',
        'bad': 'gray'
    }
    
    # Get evoked responses (average across epochs for each class)
    evokeds = {}
    for class_name, epochs in class_epochs.items():
        if len(epochs) > 0:  # Skip empty epoch sets
            evokeds[class_name] = epochs.average()
    
    # If using rest as baseline and 'rest' is available
    baseline_data = None
    if rest_as_baseline and 'rest' in evokeds:
        baseline_data = evokeds['rest'].data
    
    # Get the first available evoked to determine time points
    times = next(iter(evokeds.values())).times
    
    # Apply time shift to the times array
    times_shifted = times + time_shift
    
    # Set default channels if not provided
    if channels is None:
        # Use the first evoked object to get channel names
        first_evoked = next(iter(evokeds.values()))
        channels = first_evoked.ch_names
    
    # Plot ERPs for each class
    for class_name, evoked in evokeds.items():
        # Skip 'bad' epochs
        if class_name == 'bad':
            continue
            
        # Get indices for the requested channels
        ch_indices = [evoked.ch_names.index(ch) for ch in channels if ch in evoked.ch_names]
        
        if not ch_indices:
            print(f"Warning: None of the specified channels found in {class_name}.")
            continue
        
        # Average data across the specified channels
        data = evoked.data[ch_indices].mean(axis=0)
        
        # Apply baseline correction if needed
        if rest_as_baseline and baseline_data is not None and class_name != 'rest':
            baseline_channels = [evoked.ch_names.index(ch) for ch in channels 
                               if ch in evoked.ch_names]
            if baseline_channels:
                baseline_avg = baseline_data[baseline_channels].mean(axis=0)
                data = data - baseline_avg
        
        # Plot the data using shifted times
        ax.plot(times_shifted, data, label=class_name, color=colors.get(class_name, 'black'), linewidth=2)
    
    # Add vertical line at the new event onset (originally 0, now at time_shift)
    ax.axvline(x=time_shift, color='black', linestyle='--', alpha=0.7)
    
    # Add horizontal line at amplitude=0
    ax.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    
    # Set labels and title
    ax.set_xlabel('Time (s)', fontsize=12)
    ax.set_ylabel('Amplitude (µV)', fontsize=12)
    
    if rest_as_baseline:
        ax.set_title(f"{title}\n(Rest condition subtracted as baseline)", fontsize=14)
    else:
        ax.set_title(title, fontsize=14)
    
    # Add legend
    ax.legend(fontsize=10)
    
    # Add grid
    ax.grid(True, alpha=0.3)
    
    # Save figure
    fig.savefig(f"{output_dir}/{filename}", dpi=300, bbox_inches='tight')
    
    # Show if requested
    if show:
        plt.show()
    
    return fig
def plot_channel_erps(class_epochs: Dict[str, mne.Epochs],
                     channels: List[str],
                     rest_as_baseline: bool = False,
                     title: str = "Channel ERPs",
                     output_dir: str = "figures",
                     filename: str = "channel_erps.png",
                     show: bool = False,
                     time_shift: float = 4.0) -> plt.Figure:  # Add time_shift parameter
    """
    Plot ERPs for specific channels with different classes overlaid.
    
    Parameters
    ----------
    class_epochs : Dict[str, mne.Epochs]
        Dictionary of epochs for different classes (performed, inner, rest, etc.)
    channels : List[str]
        List of channels to plot individually
    rest_as_baseline : bool, optional
        If True, subtracts the 'rest' class ERP from other classes
    title : str, optional
        Title for the plot
    output_dir : str, optional
        Directory to save figure
    filename : str, optional
        Filename for saving figure
    show : bool, optional
        Whether to display the figure
    time_shift : float, optional
        Time offset to add to the x-axis (default: 4.0 to shift -4 to 0)
        
    Returns
    -------
    plt.Figure
        The matplotlib figure
    """
    # Create output directory if it doesn't exist
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Colors for different classes
    colors = {
        'performed': 'blue',
        'inner': 'red',
        'rest': 'green',
        'bad': 'gray'
    }
    
    # Get evoked responses (average across epochs for each class)
    evokeds = {}
    for class_name, epochs in class_epochs.items():
        if len(epochs) > 0 and class_name not in ('bad', 'performed', 'random'):  # Skip empty epoch sets and 'bad' class
            evokeds[class_name] = epochs.average()
    
    # If using rest as baseline and 'rest' is available
    baseline_data = None
    if rest_as_baseline and 'rest' in evokeds:
        baseline_data = evokeds['rest'].data
    
    # Determine subplot layout
    n_channels = len(channels)
    n_cols = min(3, n_channels)
    n_rows = int(np.ceil(n_channels / n_cols))
    
    # Create figure
    fig = plt.figure(figsize=(5 * n_cols, 4 * n_rows))
    
    # Plot individual channel ERPs
    for i, channel in enumerate(channels):
        ax = plt.subplot(n_rows, n_cols, i + 1)
        
        for class_name, evoked in evokeds.items():
            if channel in evoked.ch_names:
                ch_idx = evoked.ch_names.index(channel)
                times = evoked.times
                
                # Apply time shift to the times array
                times_shifted = times + time_shift
                
                data = evoked.data[ch_idx]
                
                # Apply baseline correction if needed
                if rest_as_baseline and baseline_data is not None and class_name != 'rest':
                    if channel in evokeds['rest'].ch_names:
                        rest_ch_idx = evokeds['rest'].ch_names.index(channel)
                        data = data - baseline_data[rest_ch_idx]
                
                # Plot the ERP for this channel using shifted times
                ax.plot(times_shifted, data, label=class_name, color=colors.get(class_name, 'black'), linewidth=2)
            else:
                print(f"Warning: Channel {channel} not found in {class_name} evoked data.")
        
        # Add vertical line at the new event onset (originally 0, now at time_shift)
        ax.axvline(x=time_shift, color='black', linestyle='--', alpha=0.7)
        
        # Add horizontal line at amplitude=0
        ax.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        
        # Set plot attributes
        ax.set_xlabel('Time (s)', fontsize=10)
        if i % n_cols == 0:  # Only for leftmost plots
            ax.set_ylabel('Amplitude (µV)', fontsize=10)
        ax.set_title(channel, fontsize=12)
        
        # Add grid
        ax.grid(True, alpha=0.3)
        
        # Add legend only to the first subplot
        if i == 0:
            ax.legend(fontsize=8)
    
    # Add overall title
    if rest_as_baseline:
        plt.suptitle(f"{title}\n(Rest condition subtracted as baseline)", fontsize=16)
    else:
        plt.suptitle(title, fontsize=16)
    
    # Adjust layout
    plt.tight_layout(rect=[0, 0, 1, 0.95])  # Leave room for suptitle
    
    # Save figure
    fig.savefig(f"{output_dir}/{filename}", dpi=300, bbox_inches='tight')
    
    # Show if requested
    if show:
        plt.show()
    
    return fig

# def plot_erp_topomaps(class_epochs: Dict[str, mne.Epochs],
#                      time_points: List[float],
#                      rest_as_baseline: bool = True,
#                      title: str = "ERP Topomaps",
#                      output_dir: str = "figures",
#                      filename: str = "erp_topomaps.png",
#                      show: bool = True) -> plt.Figure:
#     """
#     Plot ERP topographic maps at specific time points for each class.
    
#     Parameters
#     ----------
#     class_epochs : Dict[str, mne.Epochs]
#         Dictionary of epochs for different classes (performed, inner, rest, etc.)
#     time_points : List[float]
#         List of time points (in seconds) at which to plot topomaps
#     rest_as_baseline : bool, optional
#         If True, subtracts the 'rest' class ERP from other classes
#     title : str, optional
#         Title for the plot
#     output_dir : str, optional
#         Directory to save figure
#     filename : str, optional
#         Filename for saving figure
#     show : bool, optional
#         Whether to display the figure
        
#     Returns
#     -------
#     plt.Figure
#         The matplotlib figure
#     """
#     # Create output directory if it doesn't exist
#     Path(output_dir).mkdir(parents=True, exist_ok=True)
    
#     # Get evoked responses (average across epochs for each class)
#     evokeds = {}
#     for class_name, epochs in class_epochs.items():
#         if len(epochs) > 0 and class_name != 'bad':  # Skip empty epoch sets and 'bad' class
#             evokeds[class_name] = epochs.average()
    
#     # If using rest as baseline and 'rest' is available
#     if rest_as_baseline and 'rest' in evokeds:
#         baseline_evoked = evokeds['rest']
#         # Create baseline-corrected evokeds
#         for class_name in list(evokeds.keys()):
#             if class_name != 'rest':
#                 # Create a copy of the evoked data
#                 corrected_evoked = evokeds[class_name].copy()
#                 # Subtract the baseline data
#                 corrected_evoked.data -= baseline_evoked.data
#                 # Replace the original evoked with the corrected one
#                 evokeds[class_name] = corrected_evoked
    
#     # Number of classes and time points
#     n_classes = len(evokeds)
#     n_times = len(time_points)
    
#     # Determine figure size and layout
#     fig = plt.figure(figsize=(3 * n_times, 3 * n_classes))
    
#     # Determine global vmin and vmax for consistent color scaling
#     try:
#         all_data = []
#         for evoked in evokeds.values():
#             for t in time_points:
#                 # Find nearest time point
#                 t_idx = np.abs(evoked.times - t).argmin()
#                 all_data.append(evoked.data[:, t_idx])
        
#         if all_data:
#             all_data_array = np.concatenate(all_data)
#             vmin = np.percentile(all_data_array, 5)
#             vmax = np.percentile(all_data_array, 95)
#         else:
#             vmin, vmax = None, None
#     except Exception as e:
#         print(f"Warning: Could not determine global vmin/vmax: {e}")
#         vmin, vmax = None, None
    
#     # Plot topomaps
#     plot_idx = 1
#     for class_name, evoked in evokeds.items():
#         for t in time_points:
#             # Create subplot
#             ax = plt.subplot(n_classes, n_times, plot_idx)
            
#             # Find nearest time point
#             t_idx = np.abs(evoked.times - t).argmin()
#             actual_t = evoked.times[t_idx]
            
#             # Plot topomap
#             try:
#                 # Note: in MNE 1.7+, vmin/vmax should be passed through vlim
#                 mne.viz.plot_topomap(
#                     evoked.data[:, t_idx], 
#                     pos=evoked.info,  # Pass info object directly as pos
#                     vlim=(vmin, vmax),  # Use vlim instead of vmin/vmax
#                     axes=ax, 
#                     show=False, 
#                     cmap='RdBu_r',
#                     contours=6
#                 )
#             except Exception as e:
#                 print(f"Warning when plotting topomap: {e}")
#                 # Fall back to simpler call with fewer parameters
#                 mne.viz.plot_topomap(
#                     evoked.data[:, t_idx], 
#                     pos=evoked.info,
#                     axes=ax, 
#                     show=False, 
#                     cmap='RdBu_r'
#                 )
            
#             # Set title for the first row only
#             if plot_idx <= n_times:
#                 ax.set_title(f"t = {actual_t:.2f}s", fontsize=10)
            
#             # Set class label for the first column only
#             if (plot_idx - 1) % n_times == 0:
#                 ax.set_ylabel(class_name, fontsize=12, rotation=90, labelpad=15)
            
#             plot_idx += 1
    
#     # Add a colorbar
#     cax = plt.axes([0.92, 0.1, 0.02, 0.8])  # [left, bottom, width, height]
#     cbar = plt.colorbar(ax.images[0], cax=cax)
#     cbar.set_label('Amplitude (µV)')
    
#     # Add overall title
#     if rest_as_baseline:
#         plt.suptitle(f"{title}\n(Rest condition subtracted as baseline)", fontsize=16)
#     else:
#         plt.suptitle(title, fontsize=16)
    
#     # Adjust layout
#     plt.tight_layout(rect=[0, 0, 0.9, 0.95])  # Leave room for colorbar and title
    
#     # Save figure
#     fig.savefig(f"{output_dir}/{filename}", dpi=300, bbox_inches='tight')
    
#     # Show if requested
#     if show:
#         plt.show()
    
#     return fig

def plot_erp_difference(class_epochs: Dict[str, mne.Epochs],
                       class1: str,
                       class2: str,
                       channels: List[str] = None,
                       title: str = None,
                       output_dir: str = "figures",
                       filename: str = None,
                       show: bool = False,
                       time_shift: float = 4.0) -> plt.Figure:  # Add time_shift parameter
    """
    Plot the difference ERP between two conditions.
    
    Parameters
    ----------
    class_epochs : Dict[str, mne.Epochs]
        Dictionary of epochs for different classes
    class1 : str
        First class name
    class2 : str
        Second class name
    channels : List[str], optional
        List of channels to average, if None uses all channels
    title : str, optional
        Title for the plot
    output_dir : str, optional
        Directory to save figure
    filename : str, optional
        Filename for saving figure
    show : bool, optional
        Whether to display the figure
    time_shift : float, optional
        Time offset to add to the x-axis (default: 4.0 to shift -4 to 0)
        
    Returns
    -------
    plt.Figure
        The matplotlib figure
    """
    # Create output directory if it doesn't exist
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Check if both classes exist
    if class1 not in class_epochs or class2 not in class_epochs:
        missing = []
        if class1 not in class_epochs:
            missing.append(class1)
        if class2 not in class_epochs:
            missing.append(class2)
        raise ValueError(f"Classes not found: {', '.join(missing)}")
    
    # Generate default title and filename if not provided
    if title is None:
        title = f"Difference ERP: {class1} - {class2}"
    if filename is None:
        filename = f"difference_erp_{class1}_minus_{class2}.png"
    
    # Get evoked responses
    evoked1 = class_epochs[class1].average()
    evoked2 = class_epochs[class2].average()
    
    # Calculate difference
    diff_evoked = mne.combine_evoked([evoked1, evoked2], weights=[1, -1])
    
    # Set default channels if not provided
    if channels is None:
        channels = diff_evoked.ch_names
    
    # Get channel indices
    ch_indices = [diff_evoked.ch_names.index(ch) for ch in channels if ch in diff_evoked.ch_names]
    
    if not ch_indices:
        raise ValueError(f"None of the specified channels found in the data.")
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Calculate averaged data across channels
    diff_data = diff_evoked.data[ch_indices].mean(axis=0)
    times = diff_evoked.times
    
    # Apply time shift to the times array
    times_shifted = times + time_shift
    
    # Plot the difference using shifted times
    ax.plot(times_shifted, diff_data, color='purple', linewidth=2)
    
    # Add confidence intervals if enough epochs are available
    if len(class_epochs[class1]) >= 10 and len(class_epochs[class2]) >= 10:
        # Calculate standard error for each class
        sem1 = class_epochs[class1].get_data()[:, ch_indices, :].mean(axis=1).std(axis=0) / np.sqrt(len(class_epochs[class1]))
        sem2 = class_epochs[class2].get_data()[:, ch_indices, :].mean(axis=1).std(axis=0) / np.sqrt(len(class_epochs[class2]))
        
        # Combined standard error for the difference
        sem_diff = np.sqrt(sem1**2 + sem2**2)
        
        # 95% confidence interval
        ci_lower = diff_data - 1.96 * sem_diff
        ci_upper = diff_data + 1.96 * sem_diff
        
        # Shade the confidence interval using shifted times
        ax.fill_between(times_shifted, ci_lower, ci_upper, color='purple', alpha=0.2)
    
    # Add vertical line at the new event onset (originally 0, now at time_shift)
    ax.axvline(x=time_shift, color='black', linestyle='--', alpha=0.7)
    
    # Add horizontal line at amplitude=0
    ax.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    
    # Set labels and title
    ax.set_xlabel('Time (s)', fontsize=12)
    ax.set_ylabel('Amplitude Difference (µV)', fontsize=12)
    ax.set_title(f"{title}\nAverage across {len(ch_indices)} channels", fontsize=14)
    
    # Add grid
    ax.grid(True, alpha=0.3)
    
    # Save figure
    fig.savefig(f"{output_dir}/{filename}", dpi=300, bbox_inches='tight')
    
    # Show if requested
    if show:
        plt.show()
    
    return fig

def plot_band_psd(class_epochs: Dict[str, mne.Epochs],
                 bands: Dict[str, Tuple[float, float]] = None,
                 normalize: bool = True,
                 title: str = "PSD Band Analysis",
                 output_dir: str = "figures",
                 filename_prefix: str = "psd_band",
                 show: bool = True) -> List[plt.Figure]:
    """
    Plot Power Spectral Density (PSD) in different frequency bands for each class.
    
    Parameters
    ----------
    class_epochs : Dict[str, mne.Epochs]
        Dictionary of epochs for different classes (performed, inner, rest, etc.)
    bands : Dict[str, Tuple[float, float]], optional
        Dictionary of frequency bands with (min, max) values in Hz
    normalize : bool, optional
        Whether to normalize the data for better contrast
    title : str, optional
        Base title for the plots
    output_dir : str, optional
        Directory to save figures
    filename_prefix : str, optional
        Prefix for the saved figure filenames
    show : bool, optional
        Whether to display the figures
        
    Returns
    -------
    List[plt.Figure]
        List of matplotlib figures generated
    """
    # Create output directory if it doesn't exist
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Define default frequency bands if not provided
    if bands is None:
        bands = {
            'Delta (0-4 Hz)': (0, 4), 
            'Theta (4-8 Hz)': (4, 8),
            'Alpha (8-12 Hz)': (8, 12), 
            'Beta (12-30 Hz)': (12, 30),
            'Gamma (30-45 Hz)': (30, 45)
        }
    
    # List to store figure objects
    figures = []
    
    # Compute PSD for each class
    psd_data = {}
    for class_name, epochs in class_epochs.items():
        if len(epochs) > 0 and class_name != 'bad':  # Skip empty epoch sets and 'bad' class
            print(f"Computing PSD for {class_name}...")
            # Compute the PSD using the Welch method
            epochs_spectrum = epochs.compute_psd(method='welch', fmin=0, fmax=50)
            # Average the PSD across all epochs for this class
            psd_data[class_name] = epochs_spectrum.average()
    
    # First approach: Compare classes for each frequency band
    # Create a figure for each frequency band
    for band_name, (fmin, fmax) in bands.items():
        # Create figure with subplots for each class
        n_classes = len(psd_data)
        fig, axes = plt.subplots(1, n_classes, figsize=(5 * n_classes, 5), squeeze=False)
        
        # Plot each class's topomap for this band
        for i, (class_name, psd_avg) in enumerate(psd_data.items()):
            ax = axes[0, i]
            
            # Plot the topomap for this frequency band and class
            psd_avg.plot_topomap(
                bands={band_name: (fmin, fmax)},
                ch_type='eeg',
                normalize=normalize,
                axes=ax,
                show=False,
                cmap='viridis',
                vlim=(None, None)  # Auto-scale for each class
            )
            
            ax.set_title(f"{class_name} - {band_name}", fontsize=10)
        
        # Add overall title
        plt.suptitle(f"{title}\nFrequency Band: {band_name}", fontsize=14)
        
        # Adjust layout
        plt.tight_layout(rect=[0, 0, 1, 0.95])  # Leave room for title
        
        # Save figure
        filename = f"{filename_prefix}_band_{band_name.replace(' ', '_').replace('(', '').replace(')', '')}.png"
        fig.savefig(f"{output_dir}/{filename}", dpi=300, bbox_inches='tight')
        figures.append(fig)
    
    # Second approach: Compare bands for each class
    # Create a figure for each class
    for class_name, psd_avg in psd_data.items():
        # Calculate number of rows and columns for subplots
        n_bands = len(bands)
        n_cols = min(3, n_bands)
        n_rows = int(np.ceil(n_bands / n_cols))
        
        # Create figure
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows), squeeze=False)
        
        # Plot each frequency band for this class
        for i, (band_name, (fmin, fmax)) in enumerate(bands.items()):
            row = i // n_cols
            col = i % n_cols
            ax = axes[row, col]
            
            # Plot the topomap for this frequency band
            psd_avg.plot_topomap(
                bands={band_name: (fmin, fmax)},
                ch_type='eeg',
                normalize=normalize,
                axes=ax,
                show=False,
                cmap='viridis'
            )
            
            ax.set_title(band_name, fontsize=10)
        
        # Remove empty subplots
        for i in range(len(bands), n_rows * n_cols):
            fig.delaxes(axes.flatten()[i])
        
        # Add overall title
        plt.suptitle(f"{title}\nClass: {class_name}", fontsize=14)
        
        # Adjust layout
        plt.tight_layout(rect=[0, 0, 1, 0.95])  # Leave room for title
        
        # Save figure
        filename = f"{filename_prefix}_class_{class_name}.png"
        fig.savefig(f"{output_dir}/{filename}", dpi=300, bbox_inches='tight')
        figures.append(fig)
    
    # Return all figures
    if show:
        plt.show()
    
    return figures

def plot_topo_erps(class_epochs, out_dir):
    """
    Create topographical plots showing amplitude ERPs for each channel.
    
    Parameters
    ----------
    class_epochs : dict
        Dictionary of epoch objects for different classes.
    out_dir : str or Path
        Base directory to save output figures.
    """
    import mne
    from pathlib import Path
    import matplotlib.pyplot as plt
    
    # Create output directory if it doesn't exist
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Plot for each class separately (excluding 'bad' class)
    for class_name, epochs in class_epochs.items():
        if class_name == 'bad':
            continue
            
        # Get evoked data (average across epochs)
        evoked = epochs.average()
        
        # Use plot_evoked_topo to show amplitude at each channel
        fig = mne.viz.plot_evoked_topo(
            evoked,
            title=class_name,
            show=False
        )
        
        # Save figure
        filename = f"amplitude_topomap_{class_name}.png"
        fig_path = out_dir / filename
        fig.savefig(fig_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved {class_name} amplitude topomap to {fig_path}")

def plot_psd_differences(class_epochs, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Compute PSDs for each class
    psds = {}
    for class_name in ['inner', 'performed', 'rest', "random"]:
        psds[class_name] = class_epochs[class_name].compute_psd(method='multitaper', fmin=0, fmax=90, 
                                                n_jobs=1, verbose=False)
    
    # Hardcoded frequency bands
    bands = {
        'Delta': (0, 4), 
        'Theta': (4, 8),
        'Alpha': (8, 12), 
        'Beta': (12, 30),
        'Gamma': (30, 45)
    }
    
    # Get frequency axis for finding band indices
    freqs = psds['inner'].freqs
    
    # Plot for each band
    for band_name, (fmin, fmax) in bands.items():
        print(f"Processing {band_name} ({fmin}-{fmax} Hz)...")
        
        # Create a figure with two subplots side by side
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Get the frequency band indices
        freq_idx = np.logical_and(freqs >= fmin, freqs <= fmax)
        
        # Calculate the mean power in the band for each condition
        power_rest = np.mean(psds['rest'].get_data()[:, :, freq_idx], axis=2)
        power_inner = np.mean(psds['inner'].get_data()[:, :, freq_idx], axis=2)
        power_performed = np.mean(psds['performed'].get_data()[:, :, freq_idx], axis=2)
        
        # Average across epochs
        power_rest_avg = np.mean(power_rest, axis=0)
        power_inner_avg = np.mean(power_inner, axis=0)
        power_performed_avg = np.mean(power_performed, axis=0)
        
        # Calculate differences in dB
        diff_inner_rest = 10 * np.log10(power_inner_avg) - 10 * np.log10(power_rest_avg)
        diff_performed_rest = 10 * np.log10(power_performed_avg) - 10 * np.log10(power_rest_avg)
        
        # Create topomap for INNER - REST
        im, _ = mne.viz.plot_topomap(diff_inner_rest, psds['inner'].info, axes=axes[0], 
                                     vlim=(-3, 3), cmap='RdBu_r', show=False)
        axes[0].set_title(f'INNER - REST: {band_name}')
        cbar = plt.colorbar(im, ax=axes[0])
        cbar.set_label('dB')
        
        # Create topomap for PERFORMED - REST
        im, _ = mne.viz.plot_topomap(diff_performed_rest, psds['performed'].info, axes=axes[1],
                                     vlim=(-3, 3), cmap='RdBu_r', show=False)
        axes[1].set_title(f'PERFORMED - REST: {band_name}')
        cbar = plt.colorbar(im, ax=axes[1])
        cbar.set_label('dB')
        
        # Add overall title
        fig.suptitle(f'PSD Differences: {band_name}', fontsize=16)
        fig.tight_layout()
        
        # Save the figure with hardcoded filename
        fig.savefig(output_dir / f"psd_diff_{band_name}.png", dpi=300)
        plt.close(fig)
        
    print(f"All PSD difference plots saved to {output_dir}")

from mne.time_frequency import tfr_morlet
# Version A: Time-specific baseline subtraction
# Version A: Time-specific baseline subtraction


# Version A: Time-specific baseline subtraction
def plot_time_specific_spectrogram_differences(class_epochs, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Define frequencies of interest - start from 8Hz to avoid wavelet length issues
    freqs = np.logspace(np.log10(8), np.log10(100), 30)
    
    # Use fewer cycles for lower frequencies to have shorter wavelets
    n_cycles = freqs / 4  
    
    # Compute time-frequency representations for each class using the new API
    tfrs = {}
    for class_name in ['inner', 'performed', 'rest']:
        power = class_epochs[class_name].compute_tfr(
            method="morlet",
            freqs=freqs, 
            n_cycles=n_cycles,
            use_fft=True, 
            return_itc=False, 
            decim=2,
            verbose=False
        )
        # Average over epochs immediately
        power = power.average()
        tfrs[class_name] = power
    
    # Get data for each class (already averaged over epochs)
    power_rest = tfrs['rest'].data  # shape: (channels, freqs, times)
    power_inner = tfrs['inner'].data
    power_performed = tfrs['performed'].data
    
    # Convert to dB (10*log10) before subtraction
    power_rest_db = 10 * np.log10(power_rest)
    power_inner_db = 10 * np.log10(power_inner)
    power_performed_db = 10 * np.log10(power_performed)
    
    # Calculate differences (time-specific subtraction)
    diff_inner_rest = power_inner_db - power_rest_db
    diff_performed_rest = power_performed_db - power_rest_db
    
    # Create a copy of the TFR object for visualization
    diff_inner_tfr = tfrs['inner'].copy()
    diff_performed_tfr = tfrs['performed'].copy()
    
    # Replace the data with the difference
    diff_inner_tfr.data = diff_inner_rest
    diff_performed_tfr.data = diff_performed_rest
    
    # Plot spectrograms for selected channels
    channels = CHANNEL_NAMES[:-1]  
    for ch in channels:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Inner - Rest (time-specific)
        diff_inner_tfr.plot([ch], baseline=None, mode='mean', title=f'INNER - REST: {ch}',
                          vmin=-3, vmax=3, cmap='RdBu_r', axes=axes[0], show=False)
        
        # Performed - Rest (time-specific)
        diff_performed_tfr.plot([ch], baseline=None, mode='mean', title=f'PERFORMED - REST: {ch}',
                              vmin=-3, vmax=3, cmap='RdBu_r', axes=axes[1], show=False)
        
        # Add descriptive text under each spectrogram
        axes[0].text(0.5, -0.1, "INNER - REST (time-specific)", 
                    ha='center', va='center', transform=axes[0].transAxes, 
                    fontsize=12, fontweight='bold')
        
        axes[1].text(0.5, -0.1, "PERFORMED - REST (time-specific)", 
                    ha='center', va='center', transform=axes[1].transAxes, 
                    fontsize=12, fontweight='bold')
        
        fig.suptitle(f'Time-Specific Spectrogram Differences: {ch}', fontsize=16)
        fig.tight_layout()
        fig.subplots_adjust(bottom=0.15)  # Add extra space at the bottom for the text
        
        # Save figure
        fig.savefig(output_dir / f"time_specific_spectrogram_diff_{ch}.png", dpi=300)
        plt.close(fig)
    
    print(f"Time-specific spectrogram difference plots saved to {output_dir}")
    
    # Return the difference TFRs
    return {
        'inner_rest': diff_inner_tfr,
        'performed_rest': diff_performed_tfr,
        'original': tfrs  # Also return the original TFRs in case they're needed
    }


# Version B: Time-averaged baseline subtraction
def plot_time_averaged_spectrogram_differences(class_epochs, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Define frequencies of interest - start from 8Hz to avoid wavelet length issues
    freqs = np.logspace(np.log10(8), np.log10(100), 20)
    
    # Use fewer cycles for lower frequencies to have shorter wavelets
    n_cycles = freqs / 4
    
    # Compute time-frequency representations for each class using the new API
    tfrs = {}
    for class_name in ['inner', 'performed', 'rest', 'random']:
        class_epochs[class_name].resample(200, npad="auto")
        power = class_epochs[class_name].compute_tfr(
            method="morlet",
            freqs=freqs, 
            n_cycles=n_cycles,
            use_fft=True, 
            return_itc=False, 
            decim=5,
            verbose=False
        )
        power = power.average() 
        # power = class_epochs[class_name].compute_tfr(
        #     method="stockwell",
        #     freqs=[4,40],
        #     decim=2,
        # )
        # Average over epochs immediately
        tfrs[class_name] = power
    
    # Get data for each class (already averaged over epochs)
    power_rest = tfrs['rest'].data  # shape: (epochs, channels, freqs, times)
    power_inner = tfrs['inner'].data
    power_performed = tfrs['performed'].data
    power_random = tfrs['random'].data
    
    # Get time indices for -3 to 0 seconds range for baseline
    times = tfrs['rest'].times
    baseline_mask = (times >= -3.0) & (times <= 0.0)

    power_rest_time_avg = np.mean(power_rest[..., baseline_mask], axis=-1, keepdims=True)
    
    # Convert to dB (10*log10) before subtraction
    power_rest_db = 10 * np.log10(power_rest_time_avg)
    power_inner_db = 10 * np.log10(power_inner)
    power_performed_db = 10 * np.log10(power_performed)
    power_rest_time_db = 10 * np.log10(power_rest)  # Added for rest-rest subtraction
    power_random_db = 10 * np.log10(power_random)

    # Calculate differences (time-averaged subtraction)
    diff_inner_rest = power_inner_db - power_rest_db
    diff_performed_rest = power_performed_db - power_rest_db
    diff_random_rest = power_random_db - power_rest_db
    diff_rest_rest = power_rest_time_db - power_rest_db  # Rest minus average rest
    
    # Create a copy of the TFR object for visualization
    diff_inner_tfr = tfrs['inner'].copy()
    diff_performed_tfr = tfrs['performed'].copy()
    diff_random_tfr = tfrs['random'].copy()
    diff_rest_tfr = tfrs['rest'].copy()
    
    # Replace the data with the difference
    diff_inner_tfr.data = diff_inner_rest
    diff_performed_tfr.data = diff_performed_rest
    diff_random_tfr.data = diff_random_rest
    diff_rest_tfr.data = diff_rest_rest  # Added for rest-rest subtraction
    
    # Plot spectrograms for selected channels
    channels = CHANNEL_NAMES[:-1]  
    for ch in channels:
        fig, axes = plt.subplots(1, 4, figsize=(28, 6))  # 4 columns
        
        # Inner - Rest (time-averaged)
        diff_inner_tfr.plot([ch], baseline=None, mode='mean', title=f'INNER - REST (avg): {ch}',
                          vlim=(-3, 3), cmap='RdBu_r', axes=axes[0], show=False)
        
        # Performed - Rest (time-averaged)
        diff_performed_tfr.plot([ch], baseline=None, mode='mean', title=f'PERFORMED - REST (avg): {ch}',
                              vlim=(-3, 3), cmap='RdBu_r', axes=axes[1], show=False)
        
        # Random - Rest (time-averaged)
        diff_random_tfr.plot([ch], baseline=None, mode='mean', title=f'RANDOM - REST (avg): {ch}',
                           vlim=(-3, 3), cmap='RdBu_r', axes=axes[2], show=False)
        
        # Rest - Rest (time-averaged)
        diff_rest_tfr.plot([ch], baseline=None, mode='mean', title=f'REST - REST (avg): {ch}',
                         vlim=(-3, 3), cmap='RdBu_r', axes=axes[3], show=False)
        
        # Add descriptive text under each spectrogram
        axes[0].text(0.5, -0.1, "INNER - REST (time-averaged)", 
                    ha='center', va='center', transform=axes[0].transAxes, 
                    fontsize=12, fontweight='bold')
        
        axes[1].text(0.5, -0.1, "PERFORMED - REST (time-averaged)", 
                    ha='center', va='center', transform=axes[1].transAxes, 
                    fontsize=12, fontweight='bold')
        
        axes[2].text(0.5, -0.1, "RANDOM - REST (time-averaged)", 
                    ha='center', va='center', transform=axes[2].transAxes, 
                    fontsize=12, fontweight='bold')
        
        axes[3].text(0.5, -0.1, "REST - REST (time-averaged)", 
                    ha='center', va='center', transform=axes[3].transAxes, 
                    fontsize=12, fontweight='bold')
        
        fig.suptitle(f'Time-Averaged Spectrogram Differences: {ch} (subtracted {power_rest_db}dB = {power_rest_time_avg})', fontsize=16)
        fig.tight_layout()
        fig.subplots_adjust(bottom=0.15)  # Add extra space at the bottom for the text
        
        # Save figure
        fig.savefig(output_dir / f"time_averaged_spectrogram_diff_{ch}.png", dpi=300)
        plt.close(fig)
    
    print(f"Time-averaged spectrogram difference plots saved to {output_dir}")


# Version C: Individual class spectrograms (raw power)
def plot_individual_spectrograms(class_epochs, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Define frequencies of interest - start from 8Hz to avoid wavelet length issues
    freqs = np.logspace(np.log10(8), np.log10(100), 30)
    
    # Use fewer cycles for lower frequencies to have shorter wavelets
    n_cycles = freqs / 4
    
    # Compute time-frequency representations for each class
    tfrs = {}
    for class_name in ['inner', 'performed', 'rest']:
        # Compute the TFR
        power = class_epochs[class_name].compute_tfr(
            method="morlet",
            freqs=freqs, 
            n_cycles=n_cycles,
            use_fft=True, 
            return_itc=False, 
            decim=2,
            verbose=False
        )
        
        # Average epochs
        power_avg = power.average()
        
        # Store the TFR without any additional processing
        tfrs[class_name] = power_avg
        
        # Print stats for the averaged data
        final_min = np.min(power_avg.data)
        final_max = np.max(power_avg.data)
        final_mean = np.mean(power_avg.data)
        print(f"{class_name.capitalize()} spectrogram: min={final_min:.2e}, mean={final_mean:.2e}, max={final_max:.2e}")
    
    # Plot spectrograms for selected channels
    channels = CHANNEL_NAMES[:-1]
    for ch in channels:
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # Plot each class
        for i, class_name in enumerate(['rest', 'inner', 'performed']):
            # Find a good vmin/vmax for this individual plot
            data = tfrs[class_name].data
            vmax = np.percentile(data, 95)  # Use 95th percentile to avoid outliers
            
            # Plot the spectrogram
            tfrs[class_name].plot([ch], baseline=None, mode='mean', 
                                title=f'{class_name.upper()}: {ch}',
                                vmin=0, vmax=vmax, cmap='viridis', 
                                axes=axes[i], show=False)
            
            # Add descriptive text under each spectrogram
            axes[i].text(0.5, -0.1, f"{class_name.upper()}", 
                        ha='center', va='center', transform=axes[i].transAxes, 
                        fontsize=12, fontweight='bold')
        
        fig.suptitle(f'Individual Spectrograms: {ch}', fontsize=16)
        fig.tight_layout()
        fig.subplots_adjust(bottom=0.15)  # Add extra space at the bottom for the text
        
        # Save figure
        fig.savefig(output_dir / f"individual_spectrograms_{ch}.png", dpi=300)
        plt.close(fig)
    
    print(f"Individual spectrogram plots saved to {output_dir}")

def plot_average_spectrogram_differences(all_subject_tfrs, output_dir):
    """
    Plot the average of time-specific spectrogram differences across subjects.
    All classes (inner, performed, and rest) have the average of rest subtracted from them.
    
    Parameters
    ----------
    all_subject_tfrs : list
        List of dictionaries containing TFR objects for each subject.
    output_dir : str or Path
        Directory to save the output plots.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if not all_subject_tfrs:
        print("No subjects to average.")
        return
    
    # Initialize with the first subject's data
    avg_inner = all_subject_tfrs[0]['inner'].copy()
    avg_performed = all_subject_tfrs[0]['performed'].copy()
    avg_rest = all_subject_tfrs[0]['rest'].copy()
    
    # Set data to zero for accumulation
    avg_inner.data = np.zeros_like(avg_inner.data)
    avg_performed.data = np.zeros_like(avg_performed.data)
    avg_rest.data = np.zeros_like(avg_rest.data)
    
    # Accumulate data from all subjects
    for subject_tfrs in all_subject_tfrs:
        avg_inner.data += subject_tfrs['inner'].data
        avg_performed.data += subject_tfrs['performed'].data
        avg_rest.data += subject_tfrs['rest'].data
    
    # Divide by number of subjects to get average
    n_subjects = len(all_subject_tfrs)
    avg_inner.data /= n_subjects
    avg_performed.data /= n_subjects
    avg_rest.data /= n_subjects
    
    # Create difference TFRs by subtracting rest from all conditions
    avg_inner_rest = avg_inner.copy()
    avg_performed_rest = avg_performed.copy()
    avg_rest_rest = avg_rest.copy()  # Rest minus rest (should be zero theoretically)
    
    # Subtract rest from all conditions
    avg_inner_rest.data = avg_inner.data - avg_rest.data
    avg_performed_rest.data = avg_performed.data - avg_rest.data
    avg_rest_rest.data = avg_rest.data - avg_rest.data  # This will be zero
    
    # Plot average spectrograms for selected channels
    channels = avg_inner_rest.ch_names[:-1]  # Using same channel selection
    for ch in channels:
        fig, axes = plt.subplots(1, 3, figsize=(21, 6))
        
        # Average Inner - Rest
        avg_inner_rest.plot([ch], baseline=None, mode='mean', 
                           title=f'AVG INNER - REST: {ch}',
                           vmin=-3, vmax=3, cmap='RdBu_r', axes=axes[0], show=False)
        
        # Average Performed - Rest
        avg_performed_rest.plot([ch], baseline=None, mode='mean', 
                               title=f'AVG PERFORMED - REST: {ch}',
                               vmin=-3, vmax=3, cmap='RdBu_r', axes=axes[1], show=False)
        
        # Average Rest - Rest (should be zero)
        avg_rest_rest.plot([ch], baseline=None, mode='mean', 
                          title=f'AVG REST - REST: {ch}',
                          vmin=-3, vmax=3, cmap='RdBu_r', axes=axes[2], show=False)
        
        # Add descriptive text
        axes[0].text(0.5, -0.1, f"INNER - REST (avg across {n_subjects} subjects)", 
                    ha='center', va='center', transform=axes[0].transAxes, 
                    fontsize=12, fontweight='bold')
        
        axes[1].text(0.5, -0.1, f"PERFORMED - REST (avg across {n_subjects} subjects)", 
                    ha='center', va='center', transform=axes[1].transAxes, 
                    fontsize=12, fontweight='bold')
        
        axes[2].text(0.5, -0.1, f"REST - REST (avg across {n_subjects} subjects)", 
                    ha='center', va='center', transform=axes[2].transAxes, 
                    fontsize=12, fontweight='bold')
        
        fig.suptitle(f'Average Spectrogram Differences: {ch}', fontsize=16)
        fig.tight_layout()
        fig.subplots_adjust(bottom=0.15)
        
        # Save figure
        fig.savefig(output_dir / f"average_spectrogram_diff_{ch}.png", dpi=300)
        plt.close(fig)
    
    print(f"Average spectrogram difference plots saved to {output_dir}")
    
    return {
        'avg_inner_rest': avg_inner_rest, 
        'avg_performed_rest': avg_performed_rest,
        'avg_rest_rest': avg_rest_rest
    }

def compute_band_psd_at_timepoints(class_epochs, bands, time_points):
    """
    Compute power spectral density (PSD) in specified frequency bands at specific time points.
    
    Parameters
    ----------
    class_epochs : Dict[str, mne.Epochs]
        Dictionary of epochs for different classes (performed, inner, rest, etc.)
    bands : Dict[str, Tuple[float, float]]
        Dictionary of frequency bands with (min, max) values in Hz
    time_points : List[float]
        List of time points (in seconds) to compute PSD at
        
    Returns
    -------
    Dict
        Dictionary with band names as keys and arrays of power values at each time point as values
    """
    import numpy as np
    import mne
    from mne.time_frequency import tfr_morlet
    
    # Define frequencies for TFR
    freqs = np.logspace(np.log10(4), np.log10(100), 10)  # Include alpha, beta, gamma
    n_cycles = freqs / 4
    
    # Initialize results dictionary
    results = {}
    for class_name in ['inner', 'performed', 'rest']:
        if class_name not in class_epochs or len(class_epochs[class_name]) == 0:
            print(f"Skipping {class_name} - no epochs found")
            continue
            
        # Compute time-frequency representation
        power = class_epochs[class_name].compute_tfr(
            method="morlet",
            freqs=freqs, 
            n_cycles=n_cycles,
            use_fft=True, 
            return_itc=False, 
            decim=2,
            verbose=False
        )
        
        # Average over epochs
        power = power.average()
        
        # Extract band power at specific time points
        times = power.times
        time_indices = [np.abs(times - t).argmin() for t in time_points]
        
        # Initialize class results
        if class_name not in results:
            results[class_name] = {}
        
        # For each frequency band
        for band_name, (fmin, fmax) in bands.items():
            # Get frequency indices for this band
            freq_indices = np.where((freqs >= fmin) & (freqs <= fmax))[0]
            
            # Initialize band results for this class
            if band_name not in results[class_name]:
                results[class_name][band_name] = {}
            
            # For each time point
            for t_idx, time_point in zip(time_indices, time_points):
                # Average across frequencies in band for each channel
                # This preserves the channel dimension for topographic plotting
                band_power = np.mean(power.data[:, freq_indices, t_idx], axis=1)
                
                # Store channel-wise power data for this time point
                time_key = f"{time_point:.2f}"
                results[class_name][band_name][time_key] = band_power
                
            # Also store the channel names and info for later use
            results[class_name]['ch_names'] = power.ch_names
            results[class_name]['info'] = power.info
    
    return results

def plot_band_power_topomaps(subject_band_psds, bands, time_points, output_dir, class_name):
    """
    Plot topographical maps of band power for a single subject at specific time points.
    
    Parameters
    ----------
    subject_band_psds : Dict
        Dictionary containing band PSDs for a subject
    bands : Dict[str, Tuple[float, float]]
        Dictionary of frequency bands with (min, max) values in Hz
    time_points : List[float]
        List of time points (in seconds) at which PSDs were computed
    output_dir : str or Path
        Directory to save the output plots
    class_name : str
        The class name to plot (e.g., 'inner', 'performed', 'rest')
    """
    import numpy as np
    import matplotlib.pyplot as plt
    import mne
    from pathlib import Path
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if class_name not in subject_band_psds:
        print(f"Class {class_name} not found in subject data.")
        return
    
    # Get channel info for plotting
    if 'info' not in subject_band_psds[class_name]:
        print(f"Channel info not found for {class_name}.")
        return
    
    info = subject_band_psds[class_name]['info']
    
    # For each frequency band
    for band_name in bands.keys():
        if band_name not in subject_band_psds[class_name]:
            print(f"Band {band_name} not found for {class_name}.")
            continue
        
        # Determine the number of time points to plot
        n_times = len(time_points)
        
        # Calculate figure dimensions
        fig, axes = plt.subplots(1, n_times, figsize=(4 * n_times, 4))
        
        # Ensure axes is always a list
        if n_times == 1:
            axes = [axes]
        
        # Find min/max values for consistent color scaling across time points
        vmin = float('inf')
        vmax = float('-inf')
        
        for t_str in [f"{t:.2f}" for t in time_points]:
            if t_str in subject_band_psds[class_name][band_name]:
                power_data = subject_band_psds[class_name][band_name][t_str]
                vmin = min(vmin, np.percentile(power_data, 5))
                vmax = max(vmax, np.percentile(power_data, 95))
        
        # Plot each time point
        for ax_idx, time_point in enumerate(time_points):
            t_str = f"{time_point:.2f}"
            
            if t_str not in subject_band_psds[class_name][band_name]:
                axes[ax_idx].text(0.5, 0.5, "No data", ha='center', va='center')
                axes[ax_idx].set_title(f"t = {time_point:.2f}s")
                continue
            
            # Get power data for this time point
            power_data = subject_band_psds[class_name][band_name][t_str]
            
            # Plot topomap
            im, _ = mne.viz.plot_topomap(
                power_data, info, axes=axes[ax_idx],
                vlim=(vmin, vmax), cmap='viridis',
                show=False
            )
            
            # Set title for this time point
            axes[ax_idx].set_title(f"t = {time_point:.2f}s")
        
        # Add a colorbar
        cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
        cbar = plt.colorbar(im, cax=cbar_ax)
        cbar.set_label('Power')
        
        # Set overall title
        plt.suptitle(f"{class_name.capitalize()} - {band_name} Band Power", fontsize=14)
        
        # Adjust layout
        plt.tight_layout(rect=[0, 0, 0.9, 0.95])
        
        # Save figure
        fig.savefig(output_dir / f"{class_name}_{band_name.lower()}_topomaps.png", dpi=300, bbox_inches='tight')
        plt.close(fig)

def compute_average_band_psd_across_subjects(all_subject_band_psds, bands, time_points):
    """
    Compute average band PSDs across multiple subjects.
    First converts each subject's power data to dB, then averages dB values.
    
    Parameters
    ----------
    all_subject_band_psds : List[Dict]
        List of dictionaries containing band PSDs for each subject
    bands : Dict[str, Tuple[float, float]]
        Dictionary of frequency bands with (min, max) values in Hz
    time_points : List[float]
        List of time points (in seconds) at which PSDs were computed
        
    Returns
    -------
    Dict
        Dictionary containing the averaged band PSDs (in dB)
    """
    import numpy as np
    
    if not all_subject_band_psds:
        print("No subjects to average.")
        return {}
    
    # Initialize results
    avg_results = {}
    count = {}
    
    # Determine time point strings
    time_strs = [f"{t:.2f}" for t in time_points]
    
    # First, collect data for all subjects (converting to dB first)
    for subject_idx, subject_data in enumerate(all_subject_band_psds):
        for class_name in ['inner', 'performed', 'rest']:
            if class_name not in subject_data:
                continue
                
            if class_name not in avg_results:
                avg_results[class_name] = {}
                count[class_name] = {}
                
                # Store channel info from first subject for plotting
                if 'info' in subject_data[class_name]:
                    avg_results[class_name]['info'] = subject_data[class_name]['info']
                if 'ch_names' in subject_data[class_name]:
                    avg_results[class_name]['ch_names'] = subject_data[class_name]['ch_names']
            
            for band_name in bands.keys():
                if band_name not in subject_data[class_name]:
                    continue
                    
                if band_name not in avg_results[class_name]:
                    avg_results[class_name][band_name] = {}
                    count[class_name][band_name] = {}
                
                # For each time point
                for t_str in time_strs:
                    if t_str not in subject_data[class_name][band_name]:
                        continue
                        
                    if t_str not in avg_results[class_name][band_name]:
                        # Initialize with zeros
                        avg_results[class_name][band_name][t_str] = np.zeros_like(
                            subject_data[class_name][band_name][t_str]
                        )
                        count[class_name][band_name][t_str] = 0
                    
                    # Convert to dB before adding
                    power_db = 10 * np.log10(subject_data[class_name][band_name][t_str])
                    
                    # Add data in dB
                    avg_results[class_name][band_name][t_str] += power_db
                    count[class_name][band_name][t_str] += 1
    
    # Divide by count to get averages (already in dB)
    for class_name in avg_results.keys():
        for band_name in bands.keys():
            if band_name in avg_results[class_name]:
                for t_str in time_strs:
                    if t_str in avg_results[class_name][band_name]:
                        if count[class_name][band_name][t_str] > 0:
                            avg_results[class_name][band_name][t_str] /= count[class_name][band_name][t_str]
    
    return avg_results

def plot_average_band_power_topomaps(avg_band_psds, bands, time_points, output_dir):
    """
    Plot topographical maps of average band power across subjects.
    
    Parameters
    ----------
    avg_band_psds : Dict
        Dictionary containing averaged band PSDs across subjects (already in dB)
    bands : Dict[str, Tuple[float, float]]
        Dictionary of frequency bands with (min, max) values in Hz
    time_points : List[float]
        List of time points (in seconds) at which PSDs were computed
    output_dir : str or Path
        Directory to save the output plots
    """
    import numpy as np
    import matplotlib.pyplot as plt
    import mne
    from pathlib import Path
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Time point strings for dictionary lookups
    time_strs = [f"{t:.2f}" for t in time_points]
    
    # For each frequency band
    for band_name in bands.keys():
        # Plot each class separately
        for class_name in ['inner', 'performed', 'rest']:
            if class_name not in avg_band_psds or band_name not in avg_band_psds[class_name]:
                print(f"No data for {class_name} - {band_name}")
                continue
                
            # Get channel info for plotting
            if 'info' not in avg_band_psds[class_name]:
                print(f"Channel info not found for {class_name}.")
                continue
                
            info = avg_band_psds[class_name]['info']
            
            # Calculate figure dimensions
            n_times = len(time_points)
            fig, axes = plt.subplots(1, n_times, figsize=(4 * n_times, 4))
            
            # Ensure axes is always a list
            if n_times == 1:
                axes = [axes]
            
            # Find min/max values for consistent color scaling across time points
            vmin = float('inf')
            vmax = float('-inf')
            
            for t_str in time_strs:
                if t_str in avg_band_psds[class_name][band_name]:
                    power_data = avg_band_psds[class_name][band_name][t_str]  # Already in dB
                    vmin = min(vmin, np.percentile(power_data, 5))
                    vmax = max(vmax, np.percentile(power_data, 95))
            
            # Plot each time point
            for ax_idx, (time_point, t_str) in enumerate(zip(time_points, time_strs)):
                if t_str not in avg_band_psds[class_name][band_name]:
                    axes[ax_idx].text(0.5, 0.5, "No data", ha='center', va='center')
                    axes[ax_idx].set_title(f"t = {time_point:.2f}s")
                    continue
                
                # Get power data for this time point (already in dB)
                power_data = avg_band_psds[class_name][band_name][t_str]
                
                # Plot topomap
                im, _ = mne.viz.plot_topomap(
                    power_data, info, axes=axes[ax_idx],
                    vlim=(vmin, vmax), cmap='viridis',  # Use consistent scaling
                    show=False
                )
                
                # Set title for this time point
                axes[ax_idx].set_title(f"t = {time_point:.2f}s")
            
            # Add a colorbar
            cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
            cbar = plt.colorbar(im, cax=cbar_ax)
            cbar.set_label('Power (dB)')
            
            # Set overall title
            plt.suptitle(f"Average {class_name.capitalize()} - {band_name} Band Power", fontsize=14)
            
            # Adjust layout
            plt.tight_layout(rect=[0, 0, 0.9, 0.95])
            
            # Save figure
            fig.savefig(output_dir / f"avg_{class_name}_{band_name.lower()}_topomaps.png", dpi=300, bbox_inches='tight')
            plt.close(fig)
            
    print(f"Average band power topomap plots saved to {output_dir}")

def plot_band_power_difference_topomaps(avg_band_psds, bands, time_points, output_dir):
    """
    Plot topographical maps of differences between conditions (inner - rest, performed - rest) 
    in band power averaged across subjects.
    
    Parameters
    ----------
    avg_band_psds : Dict
        Dictionary containing averaged band PSDs across subjects
    bands : Dict[str, Tuple[float, float]]
        Dictionary of frequency bands with (min, max) values in Hz
    time_points : List[float]
        List of time points (in seconds) at which PSDs were computed
    output_dir : str or Path
        Directory to save the output plots
    """
    import numpy as np
    import matplotlib.pyplot as plt
    import mne
    from pathlib import Path
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Time point strings for dictionary lookups
    time_strs = [f"{t:.2f}" for t in time_points]
    
    # Check if we have the necessary data
    if 'inner' not in avg_band_psds or 'rest' not in avg_band_psds or 'performed' not in avg_band_psds:
        print("Missing one or more conditions (inner, performed, rest)")
        return
    
    # Get channel info for plotting (use inner condition)
    if 'info' not in avg_band_psds['inner']:
        print("Channel info not found.")
        return
        
    info = avg_band_psds['inner']['info']
    
    # For each frequency band
    for band_name in bands.keys():
        if (band_name not in avg_band_psds['inner'] or 
            band_name not in avg_band_psds['performed'] or 
            band_name not in avg_band_psds['rest']):
            print(f"Band {band_name} not found in one or more conditions")
            continue
        
        # Create a figure with two rows (inner - rest, performed - rest)
        n_times = len(time_points)
        fig, axes = plt.subplots(2, n_times, figsize=(4 * n_times, 8))
        
        # Find min/max values for consistent color scaling
        vmin = float('inf')
        vmax = float('-inf')
        
        # Calculate differences for each time point
        diff_data = {
            'inner_minus_rest': {},
            'performed_minus_rest': {}
        }
        
        for t_str in time_strs:
            if (t_str in avg_band_psds['inner'][band_name] and 
                t_str in avg_band_psds['rest'][band_name] and
                t_str in avg_band_psds['performed'][band_name]):
                
                # Calculate differences in dB
                inner_db = 10 * np.log10(avg_band_psds['inner'][band_name][t_str])
                rest_db = 10 * np.log10(avg_band_psds['rest'][band_name][t_str])
                performed_db = 10 * np.log10(avg_band_psds['performed'][band_name][t_str])
                
                diff_data['inner_minus_rest'][t_str] = inner_db - rest_db
                diff_data['performed_minus_rest'][t_str] = performed_db - rest_db
                
                # Update global min/max
                vmin = min(vmin, 
                          np.percentile(diff_data['inner_minus_rest'][t_str], 5),
                          np.percentile(diff_data['performed_minus_rest'][t_str], 5))
                vmax = max(vmax, 
                          np.percentile(diff_data['inner_minus_rest'][t_str], 95),
                          np.percentile(diff_data['performed_minus_rest'][t_str], 95))
        
        # Make the colormap symmetric around zero
        v_abs = max(abs(vmin), abs(vmax))
        vmin, vmax = -v_abs, v_abs
        
        # Plot each time point
        for col_idx, (time_point, t_str) in enumerate(zip(time_points, time_strs)):
            if t_str not in diff_data['inner_minus_rest'] or t_str not in diff_data['performed_minus_rest']:
                # No data for this time point
                axes[0, col_idx].text(0.5, 0.5, "No data", ha='center', va='center')
                axes[1, col_idx].text(0.5, 0.5, "No data", ha='center', va='center')
                continue
            
            # Plot Inner - Rest
            im1, _ = mne.viz.plot_topomap(
                diff_data['inner_minus_rest'][t_str], info, axes=axes[0, col_idx],
                vlim=(vmin, vmax), cmap='RdBu_r',
                show=False
            )
            
            # Plot Performed - Rest
            im2, _ = mne.viz.plot_topomap(
                diff_data['performed_minus_rest'][t_str], info, axes=axes[1, col_idx],
                vlim=(vmin, vmax), cmap='RdBu_r',
                show=False
            )
            
            # Set titles
            axes[0, col_idx].set_title(f"t = {time_point:.2f}s")
            if col_idx == 0:
                axes[0, 0].set_ylabel("Inner - Rest", fontsize=12)
                axes[1, 0].set_ylabel("Performed - Rest", fontsize=12)
        
        # Add a colorbar
        cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
        cbar = plt.colorbar(im1, cax=cbar_ax)
        cbar.set_label('Power Difference (dB)')
        
        # Set overall title
        plt.suptitle(f"{band_name} Band Power Differences", fontsize=14)
        
        # Adjust layout
        plt.tight_layout(rect=[0, 0, 0.9, 0.95])
        
        # Save figure
        fig.savefig(output_dir / f"{band_name.lower()}_diff_topomaps.png", dpi=300, bbox_inches='tight')
        plt.close(fig)
        
    print(f"Band power difference topomap plots saved to {output_dir}")

def plot_inner_rest_psd_differences(all_subject_epochs, subject_ids=None, output_dir="figures"):
    """
    Plot PSD differences (INNER - REST) for multiple frequency bands.
    Creates a single figure with bands as columns.
    
    Parameters
    ----------
    all_subject_epochs : List[Dict[str, mne.Epochs]]
        List of dictionaries containing epochs for each subject
    output_dir : str or Path
        Directory to save the output plots
    """
    import numpy as np
    import matplotlib.pyplot as plt
    import mne
    from pathlib import Path
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Computing INNER-REST PSD differences for {len(all_subject_epochs)} subjects...")
    
    # Define frequency bands
    bands = {
        'Delta': (0, 4), 
        'Theta': (4, 8),
        'Alpha': (8, 12), 
        'Beta': (12, 30),
        'Gamma': (30, 45)
    }
    
    # Initialize storage for differences
    band_differences = {band: [] for band in bands.keys()}
    
    # Get channel info from first subject
    first_subject = all_subject_epochs[0]
    first_epochs = next(iter(first_subject.values()))
    info = first_epochs.info
    
    # Store subject IDs for later use
    processed_subject_ids = []
    
    # Process each subject
    for subject_idx, subject_epochs in enumerate(all_subject_epochs):
        print(f"Processing subject {subject_idx + 1}/{len(all_subject_epochs)}...")
        
        # Check if both required conditions exist
        if 'inner' not in subject_epochs or 'rest' not in subject_epochs:
            print(f"Skipping subject {subject_idx + 1} - missing inner or rest condition")
            continue
            
        if len(subject_epochs['inner']) == 0 or len(subject_epochs['rest']) == 0:
            print(f"Skipping subject {subject_idx + 1} - no epochs for inner or rest")
            continue
        
        # Store the subject ID (get from subjects list in mine.py)
        # We'll use the index to map back to the original subject ID
        processed_subject_ids.append(subject_idx)
        
        # Compute PSDs for each condition
        inner_psd = subject_epochs['inner'].compute_psd(method='multitaper', fmin=0, fmax=50, verbose=False)
        rest_psd = subject_epochs['rest'].compute_psd(method='multitaper', fmin=0, fmax=50, verbose=False)
        
        # Average across epochs
        inner_psd_avg = inner_psd.average()
        rest_psd_avg = rest_psd.average()
        
        # Get frequency axis
        freqs = inner_psd_avg.freqs
        
        # Calculate band power differences for each band
        for band_name, (fmin, fmax) in bands.items():
            # Get frequency indices for this band
            freq_mask = (freqs >= fmin) & (freqs <= fmax)
            
            # Calculate mean power in band for each condition
            inner_power = np.mean(inner_psd_avg.get_data()[:, freq_mask], axis=1)
            rest_power = np.mean(rest_psd_avg.get_data()[:, freq_mask], axis=1)
            
            # Convert to dB and calculate difference
            inner_db = 10 * np.log10(inner_power + 1e-12)
            rest_db = 10 * np.log10(rest_power + 1e-12)
            diff_db = inner_db - rest_db
            
            # Store difference for this subject
            band_differences[band_name].append(diff_db)
    
    # Organize data by subject for plotting - keep individual subjects
    valid_subjects = []
    
    # Use actual subject IDs from the processing
    for i, subject_idx in enumerate(processed_subject_ids):
        if subject_ids is not None and subject_idx < len(subject_ids):
            # Use the actual subject ID from mine.py
            valid_subjects.append(subject_ids[subject_idx])
        else:
            # Fallback to generic naming
            valid_subjects.append(f"Subject {subject_idx + 1}")
    
    # Create the plot - subjects as rows, bands as columns
    n_subjects = len(valid_subjects)
    n_bands = len(bands)
    
    if n_subjects == 0:
        print("No valid subjects found with both inner and rest conditions")
        return {'subject_data': {}, 'n_subjects': 0, 'bands': bands}
    
    fig, axes = plt.subplots(n_subjects, n_bands, figsize=(4 * n_bands, 3 * n_subjects))
    
    # Handle single subject or single band cases
    if n_subjects == 1 and n_bands == 1:
        axes = [[axes]]
    elif n_subjects == 1:
        axes = [axes]
    elif n_bands == 1:
        axes = [[ax] for ax in axes]
    
    # Use fixed color scale from -3 to 3 dB
    vmin, vmax = -3, 3
    
    # Plot each subject and band combination
    for row_idx, subject_name in enumerate(valid_subjects):
        for col_idx, (band_name, (fmin, fmax)) in enumerate(bands.items()):
            ax = axes[row_idx][col_idx]
            
            # Get data for this subject and band
            if band_name in band_differences and len(band_differences[band_name]) > row_idx:
                data = band_differences[band_name][row_idx]
                
                # Plot topomap for this subject and band
                im, _ = mne.viz.plot_topomap(
                    data, info, axes=ax,
                    vlim=(vmin, vmax), cmap='RdBu_r', show=False,
                    contours=6
                )
                
                # Add titles
                if row_idx == 0:  # First row - add band titles
                    ax.set_title(f'{band_name}\n({fmin}-{fmax} Hz)', fontsize=10)
                if col_idx == 0:  # First column - add subject labels
                    ax.set_ylabel(subject_name, fontsize=10, rotation=90, labelpad=20)
            else:
                # No data for this combination
                ax.text(0.5, 0.5, 'No data', ha='center', va='center')
                if row_idx == 0:
                    ax.set_title(f'{band_name}\n({fmin}-{fmax} Hz)', fontsize=10)
                if col_idx == 0:
                    ax.set_ylabel(subject_name, fontsize=10, rotation=90, labelpad=20)
    
    # Add colorbar
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    if 'im' in locals():
        cbar = plt.colorbar(im, cax=cbar_ax)
        cbar.set_label('Power Difference (dB)')
    
    # Set overall title
    plt.suptitle(f'Inner Speech - Rest: PSD Differences by Subject\nN = {n_subjects} subjects', fontsize=16)
    
    # Adjust layout and save
    plt.tight_layout(rect=[0, 0, 0.9, 0.95])
    fig.savefig(output_dir / 'inner_rest_psd_differences_by_subject.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    print(f"INNER-REST PSD difference plot (by subject) saved to {output_dir}")
    
    return {
        'n_subjects': n_subjects,
        'bands': bands,
        'valid_subjects': valid_subjects
    }

def plot_time_resolved_psd_topomaps(class_epochs: Dict[str, mne.Epochs],
                                   window_size: float = 0.1,
                                   step_size: float = 0.1,
                                   output_dir: str = "figures",
                                   filename_prefix: str = "time_resolved_psd",
                                   show: bool = False) -> List[plt.Figure]:
    """
    Calculate PSDs over time using sliding windows and plot topomaps for each time point.
    Uses the average power of "rest" condition as baseline and subtracts it in dB space.
    """
    from pathlib import Path
    import numpy as np
    import matplotlib.pyplot as plt
    import mne
    from mne.time_frequency import psd_array_welch
    
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    bands = {
        'Delta': (0, 4), 
        'Theta': (4, 8),
        'Alpha': (8, 12), 
        'Beta': (12, 30),
        'Gamma': (30, 100)
    }
    
    # Get parameters from first epochs
    first_epochs = next(iter(class_epochs.values()))
    sfreq = first_epochs.info['sfreq']
    times = first_epochs.times
    
    # Pick only EEG channels (exclude reference channels like M1/M2)
    picks = mne.pick_types(first_epochs.info, meg=False, eeg=True, exclude='bads')
    info = mne.pick_info(first_epochs.info, picks)
    
    # Window parameters
    n_per_window = int(window_size * sfreq)
    n_per_step = int(step_size * sfreq)
    window_starts = np.arange(0, len(times) - n_per_window + 1, n_per_step)
    time_centers = times[window_starts + n_per_window // 2]
    n_windows = len(time_centers)
    
    print(f"Processing {n_windows} time windows of {window_size}s each...")
    
    # Compute PSDs for each class
    psd_data = {}
    for class_name in ['rest', 'inner', 'performed', 'random']:
        epochs = class_epochs[class_name]
        data = epochs.get_data(picks=picks)  # Only EEG channels
        n_epochs, n_channels, _ = data.shape
        
        psd_data[class_name] = []
        
        # Process each time window
        for start_idx in window_starts:
            windowed_data = data[:, :, start_idx:start_idx + n_per_window]
            
            # Compute PSD using Welch's method
            nperseg = min(n_per_window, int(sfreq * 0.3))
            psds_window = []
            
            for epoch_idx in range(n_epochs):
                psd, freqs = psd_array_welch(
                    windowed_data[epoch_idx],
                    sfreq=sfreq,
                    fmin=0,
                    fmax=50,
                    n_fft=nperseg,
                    n_overlap=nperseg // 2,
                    n_per_seg=nperseg
                )
                psds_window.append(psd)
            
            psd_data[class_name].append(np.mean(psds_window, axis=0))
        
        psd_data[class_name] = np.array(psd_data[class_name])
    
    # Calculate rest baseline (average across all time windows)
    rest_avg_db = 10 * np.log10(np.mean(psd_data['rest'], axis=0) + 1e-12)
    
    figures = []
    
    # Create one figure per frequency band
    for band_name, (fmin, fmax) in bands.items():
        print(f"Creating figure for {band_name} band...")
        
        freq_mask = (freqs >= fmin) & (freqs <= fmax)
        
        # Create figure with all time windows (now 4 columns for 4 classes)
        fig = plt.figure(figsize=(16, 2 * min(n_windows, 40)))
        
        for window_idx in range(min(n_windows, 40)):
            for col_idx, class_name in enumerate(['inner', 'performed', 'random', 'rest']):
                ax = plt.subplot(min(n_windows, 40), 4, window_idx * 4 + col_idx + 1)
                
                # Get band power for this window
                psd_window = psd_data[class_name][window_idx]
                band_power_db = 10 * np.log10(np.mean(psd_window[:, freq_mask], axis=1) + 1e-12)
                
                # Subtract baseline
                rest_baseline_band_db = np.mean(rest_avg_db[:, freq_mask], axis=1)
                band_power_diff = band_power_db - rest_baseline_band_db
                
                # Plot topomap
                im, _ = mne.viz.plot_topomap(
                    band_power_diff,
                    info,
                    axes=ax,
                    vlim=(-3, 3),
                    cmap='RdBu_r',
                    show=False,
                    contours=0
                )
                
                # Labels
                if window_idx == 0:
                    ax.set_title(class_name.upper(), fontsize=10)
                if col_idx == 0:
                    ax.text(-0.15, 0.5, f't={time_centers[window_idx]:.2f}s',
                           transform=ax.transAxes, rotation=90,
                           va='center', ha='center', fontsize=8)
        
        # Colorbar
        cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
        plt.colorbar(im, cax=cbar_ax).set_label('Power diff from rest (dB)', fontsize=10)
        
        # Title and save
        fig.suptitle(f'{band_name} Band ({fmin}-{fmax} Hz)', fontsize=14)
        plt.tight_layout(rect=[0, 0, 0.91, 0.96])
        
        fig.savefig(f"{output_dir}/{filename_prefix}_{band_name}.png", dpi=150, bbox_inches='tight')
        figures.append(fig)
        
        if not show:
            plt.close(fig)
    
    return figures

def compute_grand_average_psd_differences(all_subject_epochs, bands, output_dir="figures"):
    """
    Compute grand average PSDs for specific frequency bands comparing inner-rest and performed-rest.
    First subtract conditions in decibel space, then average across subjects.
    
    Parameters
    ----------
    all_subject_epochs : List[Dict[str, mne.Epochs]]
        List of dictionaries containing epochs for each subject, with keys 'inner', 'performed', 'rest'
    bands : Dict[str, Tuple[float, float]]
        Dictionary of frequency bands with (fmin, fmax) values in Hz
    output_dir : str or Path
        Directory to save the output plots
        
    Returns
    -------
    Dict
        Dictionary containing the grand average difference data and plots
    """
    import numpy as np
    import matplotlib.pyplot as plt
    import mne
    from pathlib import Path
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Computing grand average PSD differences for {len(all_subject_epochs)} subjects...")
    
    # Initialize storage for differences in dB space
    all_inner_rest_diffs = {band: [] for band in bands.keys()}
    all_performed_rest_diffs = {band: [] for band in bands.keys()}
    
    # Get channel info from first subject
    first_subject = all_subject_epochs[0]
    first_epochs = next(iter(first_subject.values()))
    info = first_epochs.info
    
    # Process each subject
    for subject_idx, subject_epochs in enumerate(all_subject_epochs):
        print(f"Processing subject {subject_idx + 1}/{len(all_subject_epochs)}...")
        
        # Check if all required conditions exist
        required_conditions = ['inner', 'performed', 'rest']
        if not all(cond in subject_epochs for cond in required_conditions):
            print(f"Skipping subject {subject_idx + 1} - missing conditions")
            continue
            
        # Compute PSDs for each condition
        condition_psds = {}
        for condition in required_conditions:
            epochs = subject_epochs[condition]
            if len(epochs) == 0:
                print(f"Skipping subject {subject_idx + 1} - no epochs for {condition}")
                continue
                
            # Compute PSD using multitaper method for better frequency resolution
            psd = epochs.compute_psd(method='multitaper', fmin=0, fmax=50, verbose=False)
            condition_psds[condition] = psd.average()  # Average across epochs
        
        # Skip if any condition is missing
        if len(condition_psds) < 3:
            continue
            
        # Calculate band power for each condition
        freqs = condition_psds['rest'].freqs
        
        for band_name, (fmin, fmax) in bands.items():
            # Get frequency indices for this band
            freq_mask = (freqs >= fmin) & (freqs <= fmax)
            
            # Calculate mean power in band for each condition and convert to dB
            rest_power = np.mean(condition_psds['rest'].get_data()[:, freq_mask], axis=1)
            inner_power = np.mean(condition_psds['inner'].get_data()[:, freq_mask], axis=1)
            performed_power = np.mean(condition_psds['performed'].get_data()[:, freq_mask], axis=1)
            
            # Convert to dB
            rest_db = 10 * np.log10(rest_power + 1e-12)  # Add small epsilon to avoid log(0)
            inner_db = 10 * np.log10(inner_power + 1e-12)
            performed_db = 10 * np.log10(performed_power + 1e-12)
            
            # Calculate differences in dB space
            inner_rest_diff = inner_db - rest_db
            performed_rest_diff = performed_db - rest_db
            
            # Store differences for this subject
            all_inner_rest_diffs[band_name].append(inner_rest_diff)
            all_performed_rest_diffs[band_name].append(performed_rest_diff)
    
    # Calculate grand averages across subjects
    grand_avg_inner_rest = {}
    grand_avg_performed_rest = {}
    
    for band_name in bands.keys():
        if all_inner_rest_diffs[band_name]:  # Check if we have data
            # Stack data from all subjects and average
            inner_stack = np.stack(all_inner_rest_diffs[band_name], axis=0)  # (n_subjects, n_channels)
            performed_stack = np.stack(all_performed_rest_diffs[band_name], axis=0)
            
            grand_avg_inner_rest[band_name] = np.mean(inner_stack, axis=0)
            grand_avg_performed_rest[band_name] = np.mean(performed_stack, axis=0)
    
    # Plot grand average topomaps
    n_bands = len(bands)
    fig, axes = plt.subplots(2, n_bands, figsize=(4 * n_bands, 8))
    
    if n_bands == 1:
        axes = axes.reshape(2, 1)
    
    # Find global min/max for consistent scaling
    all_values = []
    for band_data in grand_avg_inner_rest.values():
        all_values.extend(band_data)
    for band_data in grand_avg_performed_rest.values():
        all_values.extend(band_data)
    
    vmin = np.percentile(all_values, 5)
    vmax = np.percentile(all_values, 95)
    v_abs = max(abs(vmin), abs(vmax))
    vmin, vmax = -v_abs, v_abs
    
    # Plot each band
    for col_idx, (band_name, (fmin, fmax)) in enumerate(bands.items()):
        if band_name in grand_avg_inner_rest:
            # Inner - Rest
            im1, _ = mne.viz.plot_topomap(
                grand_avg_inner_rest[band_name], info, axes=axes[0, col_idx],
                vlim=(vmin, vmax), cmap='RdBu_r', show=False,
                contours=6
            )
            axes[0, col_idx].set_title(f'Inner - Rest\n{band_name} ({fmin}-{fmax} Hz)')
            
            # Performed - Rest
            im2, _ = mne.viz.plot_topomap(
                grand_avg_performed_rest[band_name], info, axes=axes[1, col_idx],
                vlim=(vmin, vmax), cmap='RdBu_r', show=False,
                contours=6
            )
            axes[1, col_idx].set_title(f'Performed - Rest\n{band_name} ({fmin}-{fmax} Hz)')
        else:
            # No data for this band
            axes[0, col_idx].text(0.5, 0.5, 'No data', ha='center', va='center')
            axes[1, col_idx].text(0.5, 0.5, 'No data', ha='center', va='center')
            axes[0, col_idx].set_title(f'{band_name} ({fmin}-{fmax} Hz)')
            axes[1, col_idx].set_title(f'{band_name} ({fmin}-{fmax} Hz)')
    
    # Add colorbar
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    cbar = plt.colorbar(im1, cax=cbar_ax)
    cbar.set_label('Power Difference (dB)')
    
    # Set overall title
    n_subjects = len([s for s in all_subject_epochs if all(cond in s for cond in ['inner', 'performed', 'rest'])])
    plt.suptitle(f'Grand Average PSD Differences\n(N = {n_subjects} subjects)', fontsize=16)
    
    # Adjust layout and save
    plt.tight_layout(rect=[0, 0, 0.9, 0.95])
    fig.savefig(output_dir / 'grand_average_psd_differences.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    print(f"Grand average PSD difference plots saved to {output_dir}")
    
    return {
        'grand_avg_inner_rest': grand_avg_inner_rest,
        'grand_avg_performed_rest': grand_avg_performed_rest,
        'n_subjects': n_subjects,
        'info': info
    }

def plot_time_resolved_band_power(all_subject_epochs, bands, output_dir="figures", duration=3.0, time_resolution=0.05):
    """
    Plot time-resolved band power (Alpha, Beta, Gamma) over time with individual subject lines
    and group average in color.
    
    Parameters
    ----------
    all_subject_epochs : List[Dict[str, mne.Epochs]]
        List of dictionaries containing epochs for each subject
    bands : Dict[str, Tuple[float, float]]
        Dictionary of frequency bands with (fmin, fmax) values in Hz
    output_dir : str or Path
        Directory to save the output plots
    duration : float
        Duration in seconds to plot (default: 3.0)
    time_resolution : float
        Time resolution for sliding window analysis (default: 0.05s = 50ms)
        
    Returns
    -------
    Dict
        Dictionary containing the time-resolved band power data
    """
    import numpy as np
    import matplotlib.pyplot as plt
    import mne
    from pathlib import Path
    from mne.time_frequency import tfr_morlet
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Computing time-resolved band power for {len(all_subject_epochs)} subjects...")
    
    # Filter bands to only include Alpha, Beta, and Gamma
    target_bands = {
        'Alpha': bands.get('Alpha', (8, 12)),
        'Beta': bands.get('Beta', (13, 30)), 
        'Low Gamma': bands.get('Low Gamma', (30, 60))
    }
    
    # Get time parameters from first subject
    first_subject = all_subject_epochs[0]
    first_epochs = next(iter(first_subject.values()))
    original_times = first_epochs.times
    
    # Create time windows for analysis
    time_start = -3.0  # Start from -3s (3s pre-stimulus baseline)
    time_end = time_start + duration  # End at duration after start
    n_time_points = int(duration / time_resolution)
    time_centers = np.linspace(time_start, time_end, n_time_points)
    
    # Create display time axis (shift by +3 so -3s becomes 0s, 0s becomes 3s)
    time_display = time_centers + 3.0
    
    # Storage for all subjects' data
    all_subjects_data = {}
    for condition in ['inner', 'performed', 'rest']:
        all_subjects_data[condition] = {}
        for band_name in target_bands.keys():
            all_subjects_data[condition][band_name] = []  # Will store (n_subjects, n_time_points)
    
    # Process each subject
    for subject_idx, subject_epochs in enumerate(all_subject_epochs):
        print(f"Processing subject {subject_idx + 1}/{len(all_subject_epochs)}...")
        
        # Check if all required conditions exist
        required_conditions = ['inner', 'performed', 'rest']
        if not all(cond in subject_epochs for cond in required_conditions):
            print(f"Skipping subject {subject_idx + 1} - missing conditions")
            continue
        
        # Compute TFR for each condition
        subject_band_power = {}
        for condition in required_conditions:
            epochs = subject_epochs[condition]
            if len(epochs) == 0:
                print(f"Skipping subject {subject_idx + 1} - no epochs for {condition}")
                continue
            
            # Define frequencies for TFR
            freqs = np.logspace(np.log10(4), np.log10(100), 50)
            n_cycles = freqs / 4
            
            # Compute time-frequency representation
            power = epochs.compute_tfr(
                method="morlet",
                freqs=freqs, 
                n_cycles=n_cycles,
                use_fft=True, 
                return_itc=False, 
                decim=2,
                verbose=False
            )
            
            # Average over epochs
            power_avg = power.average()
            subject_band_power[condition] = power_avg
        
        # Skip if any condition is missing
        if len(subject_band_power) < 3:
            continue
        
        # Extract band power over time for each condition
        tfr_times = subject_band_power['rest'].times
        
        for condition in required_conditions:
            for band_name, (fmin, fmax) in target_bands.items():
                # Get frequency indices for this band
                tfr_freqs = subject_band_power[condition].freqs
                freq_mask = (tfr_freqs >= fmin) & (tfr_freqs <= fmax)
                
                # Extract band power (average across channels and frequencies)
                band_data = subject_band_power[condition].data  # (n_channels, n_freqs, n_times)
                band_power = np.mean(band_data[:, freq_mask, :], axis=(0, 1))  # Average across channels and freqs
                
                # Convert to dB
                band_power_db = 10 * np.log10(band_power + 1e-12)
                
                # Interpolate to our target time points
                power_interp = np.interp(time_centers, tfr_times, band_power_db)
                
                # Store for this subject
                all_subjects_data[condition][band_name].append(power_interp)
    
    # Convert lists to arrays and compute statistics
    group_stats = {}
    for condition in required_conditions:
        group_stats[condition] = {}
        for band_name in target_bands.keys():
            if all_subjects_data[condition][band_name]:
                # Stack all subjects
                data_array = np.array(all_subjects_data[condition][band_name])  # (n_subjects, n_time_points)
                
                group_stats[condition][band_name] = {
                    'individual': data_array,
                    'mean': np.mean(data_array, axis=0),
                    'std': np.std(data_array, axis=0),
                    'sem': np.std(data_array, axis=0) / np.sqrt(data_array.shape[0])
                }
    
    # Create plots for each band
    colors = {
        'inner': 'red',
        'performed': 'blue', 
        'rest': 'green'
    }
    
    # Condition labels for display
    condition_labels = {
        'inner': 'Inner speech',
        'performed': 'Performed speech',
        'rest': 'Observation'
    }
    
    for band_name in target_bands.keys():
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        for ax_idx, condition in enumerate(required_conditions):
            ax = axes[ax_idx]
            
            if condition in group_stats and band_name in group_stats[condition]:
                stats = group_stats[condition][band_name]
                
                # Plot individual subject lines (semi-transparent)
                for subject_data in stats['individual']:
                    ax.plot(time_display, subject_data, color=colors[condition], 
                           alpha=0.3, linewidth=0.8)
                
                # Plot group average (bold, colored line)
                ax.plot(time_display, stats['mean'], color=colors[condition], 
                       linewidth=3, label=f'{condition_labels[condition]} (avg)')
                
                # Add confidence interval (SEM)
                ax.fill_between(time_display, 
                               stats['mean'] - stats['sem'],
                               stats['mean'] + stats['sem'],
                               color=colors[condition], alpha=0.2)
                
                # Add event onset line (at beginning of plot)
                ax.axvline(x=0.0, color='black', linestyle='--', alpha=0.7, label='Event Onset')
                
                # Add invisible line for legend entry describing individual subjects
                ax.plot([], [], color=colors[condition], alpha=0.3, linewidth=0.8, 
                       label='Individual subjects')
                
                # Formatting
                ax.set_xlabel('Time (s)')
                ax.set_ylabel('Power (dB)')
                ax.set_title(f'{condition_labels[condition]} - {band_name}')
                ax.grid(True, alpha=0.3)
                ax.legend()
                
                # Set consistent y-axis limits across conditions
                if ax_idx == 0:
                    y_min = stats['mean'].min() - 2 * stats['std'].max()
                    y_max = stats['mean'].max() + 2 * stats['std'].max()
                else:
                    current_min = stats['mean'].min() - 2 * stats['std'].max() 
                    current_max = stats['mean'].max() + 2 * stats['std'].max()
                    y_min = min(y_min, current_min)
                    y_max = max(y_max, current_max)
        
        # Set consistent y-axis for all subplots
        for ax in axes:
            ax.set_ylim(y_min, y_max)
        
        # Overall title
        n_subjects = len([s for s in all_subject_epochs 
                         if all(cond in s for cond in required_conditions)])
        plt.suptitle(f'{band_name} Band Power Over Time (N = {n_subjects} subjects)', fontsize=16)
        
        # Save figure
        plt.tight_layout()
        fig.savefig(output_dir / f'time_resolved_{band_name.lower().replace(" ", "_")}_power.png', 
                   dpi=300, bbox_inches='tight')
        plt.close(fig)
    
    # Also create a comparison plot showing all three bands for inner condition
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    for band_idx, band_name in enumerate(target_bands.keys()):
        ax = axes[band_idx]
        
        for condition in required_conditions:
            if condition in group_stats and band_name in group_stats[condition]:
                stats = group_stats[condition][band_name]
                
                # Plot group average only for comparison
                ax.plot(time_display, stats['mean'], color=colors[condition], 
                       linewidth=3, label=f'{condition_labels[condition]}')
                
                # Add confidence interval
                ax.fill_between(time_display, 
                               stats['mean'] - stats['sem'],
                               stats['mean'] + stats['sem'],
                               color=colors[condition], alpha=0.2)
        
        # Add event onset line (at beginning of plot)
        ax.axvline(x=0.0, color='black', linestyle='--', alpha=0.7)
        
        # Formatting
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Power (dB)')
        ax.set_title(f'{band_name} Band')
        ax.grid(True, alpha=0.3)
        ax.legend()
    
    # Overall title for comparison plot
    plt.suptitle(f'Band Power Comparison Across Conditions (N = {n_subjects} subjects)', fontsize=16)
    
    # Save comparison figure
    plt.tight_layout()
    fig.savefig(output_dir / 'band_power_comparison.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    print(f"Time-resolved band power plots saved to {output_dir}")
    
    return {
        'group_stats': group_stats,
        'time_centers': time_centers,
        'n_subjects': n_subjects
    }