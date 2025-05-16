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
                       show: bool = True) -> plt.Figure:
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
        
        # Plot the data
        ax.plot(times, data, label=class_name, color=colors.get(class_name, 'black'), linewidth=2)
    
    # Add vertical line at time=0 (event onset)
    ax.axvline(x=0, color='black', linestyle='--', alpha=0.7)
    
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
                     rest_as_baseline: bool = True,
                     title: str = "Channel ERPs",
                     output_dir: str = "figures",
                     filename: str = "channel_erps.png",
                     show: bool = True) -> plt.Figure:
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
        if len(epochs) > 0 and class_name != 'bad':  # Skip empty epoch sets and 'bad' class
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
                data = evoked.data[ch_idx]
                
                # Apply baseline correction if needed
                if rest_as_baseline and baseline_data is not None and class_name != 'rest':
                    if channel in evokeds['rest'].ch_names:
                        rest_ch_idx = evokeds['rest'].ch_names.index(channel)
                        data = data - baseline_data[rest_ch_idx]
                
                # Plot the ERP for this channel
                ax.plot(times, data, label=class_name, color=colors.get(class_name, 'black'), linewidth=2)
            else:
                print(f"Warning: Channel {channel} not found in {class_name} evoked data.")
        
        # Add vertical line at time=0 (event onset)
        ax.axvline(x=0, color='black', linestyle='--', alpha=0.7)
        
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

def plot_erp_topomaps(class_epochs: Dict[str, mne.Epochs],
                     time_points: List[float],
                     rest_as_baseline: bool = True,
                     title: str = "ERP Topomaps",
                     output_dir: str = "figures",
                     filename: str = "erp_topomaps.png",
                     show: bool = True) -> plt.Figure:
    """
    Plot ERP topographic maps at specific time points for each class.
    
    Parameters
    ----------
    class_epochs : Dict[str, mne.Epochs]
        Dictionary of epochs for different classes (performed, inner, rest, etc.)
    time_points : List[float]
        List of time points (in seconds) at which to plot topomaps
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
        
    Returns
    -------
    plt.Figure
        The matplotlib figure
    """
    # Create output directory if it doesn't exist
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Get evoked responses (average across epochs for each class)
    evokeds = {}
    for class_name, epochs in class_epochs.items():
        if len(epochs) > 0 and class_name != 'bad':  # Skip empty epoch sets and 'bad' class
            evokeds[class_name] = epochs.average()
    
    # If using rest as baseline and 'rest' is available
    if rest_as_baseline and 'rest' in evokeds:
        baseline_evoked = evokeds['rest']
        # Create baseline-corrected evokeds
        for class_name in list(evokeds.keys()):
            if class_name != 'rest':
                # Create a copy of the evoked data
                corrected_evoked = evokeds[class_name].copy()
                # Subtract the baseline data
                corrected_evoked.data -= baseline_evoked.data
                # Replace the original evoked with the corrected one
                evokeds[class_name] = corrected_evoked
    
    # Number of classes and time points
    n_classes = len(evokeds)
    n_times = len(time_points)
    
    # Determine figure size and layout
    fig = plt.figure(figsize=(3 * n_times, 3 * n_classes))
    
    # Determine global vmin and vmax for consistent color scaling
    try:
        all_data = []
        for evoked in evokeds.values():
            for t in time_points:
                # Find nearest time point
                t_idx = np.abs(evoked.times - t).argmin()
                all_data.append(evoked.data[:, t_idx])
        
        if all_data:
            all_data_array = np.concatenate(all_data)
            vmin = np.percentile(all_data_array, 5)
            vmax = np.percentile(all_data_array, 95)
        else:
            vmin, vmax = None, None
    except Exception as e:
        print(f"Warning: Could not determine global vmin/vmax: {e}")
        vmin, vmax = None, None
    
    # Plot topomaps
    plot_idx = 1
    for class_name, evoked in evokeds.items():
        for t in time_points:
            # Create subplot
            ax = plt.subplot(n_classes, n_times, plot_idx)
            
            # Find nearest time point
            t_idx = np.abs(evoked.times - t).argmin()
            actual_t = evoked.times[t_idx]
            
            # Plot topomap
            try:
                # Note: in MNE 1.7+, vmin/vmax should be passed through vlim
                mne.viz.plot_topomap(
                    evoked.data[:, t_idx], 
                    pos=evoked.info,  # Pass info object directly as pos
                    vlim=(vmin, vmax),  # Use vlim instead of vmin/vmax
                    axes=ax, 
                    show=False, 
                    cmap='RdBu_r',
                    contours=6
                )
            except Exception as e:
                print(f"Warning when plotting topomap: {e}")
                # Fall back to simpler call with fewer parameters
                mne.viz.plot_topomap(
                    evoked.data[:, t_idx], 
                    pos=evoked.info,
                    axes=ax, 
                    show=False, 
                    cmap='RdBu_r'
                )
            
            # Set title for the first row only
            if plot_idx <= n_times:
                ax.set_title(f"t = {actual_t:.2f}s", fontsize=10)
            
            # Set class label for the first column only
            if (plot_idx - 1) % n_times == 0:
                ax.set_ylabel(class_name, fontsize=12, rotation=90, labelpad=15)
            
            plot_idx += 1
    
    # Add a colorbar
    cax = plt.axes([0.92, 0.1, 0.02, 0.8])  # [left, bottom, width, height]
    cbar = plt.colorbar(ax.images[0], cax=cax)
    cbar.set_label('Amplitude (µV)')
    
    # Add overall title
    if rest_as_baseline:
        plt.suptitle(f"{title}\n(Rest condition subtracted as baseline)", fontsize=16)
    else:
        plt.suptitle(title, fontsize=16)
    
    # Adjust layout
    plt.tight_layout(rect=[0, 0, 0.9, 0.95])  # Leave room for colorbar and title
    
    # Save figure
    fig.savefig(f"{output_dir}/{filename}", dpi=300, bbox_inches='tight')
    
    # Show if requested
    if show:
        plt.show()
    
    return fig

def plot_erp_difference(class_epochs: Dict[str, mne.Epochs],
                       class1: str,
                       class2: str,
                       channels: List[str] = None,
                       title: str = None,
                       output_dir: str = "figures",
                       filename: str = None,
                       show: bool = True) -> plt.Figure:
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
    
    # Plot the difference
    ax.plot(times, diff_data, color='purple', linewidth=2)
    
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
        
        # Shade the confidence interval
        ax.fill_between(times, ci_lower, ci_upper, color='purple', alpha=0.2)
    
    # Add vertical line at time=0 (event onset)
    ax.axvline(x=0, color='black', linestyle='--', alpha=0.7)
    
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

def plot_time_frequency(class_epochs: Dict[str, mne.Epochs],
                       freqs: np.ndarray = None,
                       n_cycles: Union[int, List[int]] = None,
                       decibel: bool = True,
                       rest_as_baseline: bool = True,
                       channels: List[str] = None,
                       title: str = "Time-Frequency Analysis",
                       output_dir: str = "figures",
                       filename: str = "time_frequency_analysis.png",
                       show: bool = True) -> plt.Figure:
    """
    Plot time-frequency analysis for different speech conditions.
    
    Parameters
    ----------
    class_epochs : Dict[str, mne.Epochs]
        Dictionary of epochs for different classes
    freqs : np.ndarray, optional
        Frequencies of interest, if None uses default range
    n_cycles : Union[int, List[int]], optional
        Number of cycles for Morlet wavelet transform
    decibel : bool, optional
        Whether to convert power to decibels
    rest_as_baseline : bool, optional
        If True, divides by the power in the 'rest' condition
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
        
    Returns
    -------
    plt.Figure
        The matplotlib figure
    """
    # Create output directory if it doesn't exist
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Get a sample epoch to determine time points
    sample_epoch = next(iter(class_epochs.values()))
    
    # Set default frequencies if not provided
    if freqs is None:
        freqs = np.arange(4, 40, 2)  # 4-40 Hz in steps of 2 Hz
    
    # Set default n_cycles if not provided
    if n_cycles is None:
        n_cycles = freqs / 2.  # Higher frequencies get more cycles
    
    # Set default channels if not provided
    if channels is None:
        channels = sample_epoch.ch_names
    
    # Compute time-frequency representations
    tfrs = {}
    for class_name, epochs in class_epochs.items():
        if len(epochs) > 0 and class_name != 'bad':  # Skip empty epoch sets and 'bad' class
            # Get channel indices
            ch_indices = [epochs.ch_names.index(ch) for ch in channels if ch in epochs.ch_names]
            
            if not ch_indices:
                print(f"Warning: None of the specified channels found in {class_name}.")
                continue
            
            # Calculate power with Morlet wavelets
            power = mne.time_frequency.tfr_morlet(
                epochs, freqs=freqs, n_cycles=n_cycles, 
                return_itc=False, average=True, decim=2
            )
            
            # Store the result
            tfrs[class_name] = power
    
    # Apply rest baseline if needed
    if rest_as_baseline and 'rest' in tfrs:
        # Get the rest condition power
        rest_power = tfrs['rest'].copy()
        
        # Divide other classes by rest power
        for class_name in list(tfrs.keys()):
            if class_name != 'rest':
                # Make a copy of the data
                tfr_corrected = tfrs[class_name].copy()
                
                # Apply division or subtraction based on decibel setting
                if decibel:
                    # For log scale, subtraction is equivalent to division
                    tfr_corrected.data -= rest_power.data
                else:
                    # For linear scale, use direct division
                    tfr_corrected.data /= rest_power.data
                
                # Replace the original with the corrected version
                tfrs[class_name] = tfr_corrected
    
    # Number of classes to plot
    n_classes = len(tfrs)
    if rest_as_baseline:
        # Don't plot rest if it's used as a baseline
        n_classes = len([c for c in tfrs.keys() if c != 'rest'])
    
    # Create figure
    fig, axes = plt.subplots(n_classes, 1, figsize=(10, 4 * n_classes), sharex=True)
    
    # Convert to list if only one subplot
    if n_classes == 1:
        axes = [axes]
    
    # Plot each class
    plot_idx = 0
    for class_name, tfr in tfrs.items():
        # Skip rest class if used as baseline
        if rest_as_baseline and class_name == 'rest':
            continue
        
        ax = axes[plot_idx]
        
        # Calculate channel mean
        ch_indices = [tfr.ch_names.index(ch) for ch in channels if ch in tfr.ch_names]
        tfr_data = tfr.data[ch_indices].mean(axis=0)
        
        # Plot the time-frequency representation
        im = ax.pcolormesh(tfr.times, freqs, tfr_data, 
                         cmap='RdBu_r', shading='auto')
        
        # Add a colorbar
        cbar = fig.colorbar(im, ax=ax)
        if decibel:
            if rest_as_baseline:
                cbar.set_label('dB (relative to rest)')
            else:
                cbar.set_label('dB')
        else:
            if rest_as_baseline:
                cbar.set_label('Power ratio (relative to rest)')
            else:
                cbar.set_label('Power')
        
        # Add vertical line at time=0 (event onset)
        ax.axvline(x=0, color='black', linestyle='--', alpha=0.7)
        
        # Set labels
        ax.set_ylabel('Frequency (Hz)')
        ax.set_title(f"{class_name}", fontsize=12)
        
        # Only add x-label to the bottom subplot
        if plot_idx == n_classes - 1:
            ax.set_xlabel('Time (s)')
        
        plot_idx += 1
    
    # Add overall title
    plt.suptitle(title, fontsize=16)
    
    # Adjust layout
    plt.tight_layout(rect=[0, 0, 1, 0.95])  # Leave room for title
    
    # Save figure
    fig.savefig(f"{output_dir}/{filename}", dpi=300, bbox_inches='tight')
    
    # Show if requested
    if show:
        plt.show()
    
    return fig
def plot_ersp(class_epochs: Dict[str, mne.Epochs],
             freqs: np.ndarray = None,
             n_cycles: Union[int, List[int], np.ndarray] = None,
             baseline: Tuple[Optional[float], Optional[float]] = (-0.5, 0),
             rest_as_baseline: bool = False,
             decibel: bool = True,
             channels: List[str] = None,
             time_window: Tuple[float, float] = None,
             title: str = "Event-Related Spectral Perturbation",
             output_dir: str = "figures",
             filename: str = "ersp_analysis.png",
             show: bool = True) -> plt.Figure:
    """
    Plot Event-Related Spectral Perturbation (ERSP) for different speech conditions.
    
    Parameters
    ----------
    class_epochs : Dict[str, mne.Epochs]
        Dictionary of epochs for different classes
    freqs : np.ndarray, optional
        Frequencies of interest, if None uses default range (8-100 Hz)
    n_cycles : Union[int, List[int], np.ndarray], optional
        Number of cycles for Morlet wavelet transform
    baseline : Tuple[Optional[float], Optional[float]], optional
        Baseline period to use for normalization (start, end) in seconds
    rest_as_baseline : bool, optional
        Whether to use rest condition as baseline instead of time-based baseline
    decibel : bool, optional
        Whether to convert power to decibels
    channels : List[str], optional
        List of channels to average, if None uses all channels
    time_window : Tuple[float, float], optional
        Time window to plot (start, end) in seconds, if None uses all times
    title : str, optional
        Title for the plot
    output_dir : str, optional
        Directory to save figure
    filename : str, optional
        Filename for saving figure
    show : bool, optional
        Whether to display the figure
        
    Returns
    -------
    plt.Figure
        The matplotlib figure
    """
    # Create output directory if it doesn't exist
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Get a sample epoch to determine time points and length
    sample_epoch = next(iter(class_epochs.values()))
    
    # Calculate the length of epochs in seconds
    epoch_length = len(sample_epoch.times) / sample_epoch.info['sfreq']
    
    # Set default frequencies if not provided - adjusted for better TF resolution
    if freqs is None:
        # Use logarithmically spaced frequencies from 8 to 100 Hz
        # Starting from 8Hz to avoid wavelet length issues with low frequencies
        freqs = np.logspace(np.log10(8), np.log10(100), 30)
    
    # Set default n_cycles if not provided - using frequency-dependent approach
    if n_cycles is None:
        # Use fewer cycles for lower frequencies (freqs/4) for better time-frequency tradeoff
        n_cycles = freqs / 4
        
        # Make sure we don't exceed what can fit in our epoch
        max_allowed_cycles = freqs * epoch_length * 0.5  # Using 50% of epoch length to be safe
        n_cycles = np.minimum(n_cycles, max_allowed_cycles)
        
        # Ensure we have at least 2 cycles for all frequencies
        n_cycles = np.maximum(n_cycles, 2)
    
    # Set default channels if not provided
    if channels is None:
        channels = sample_epoch.ch_names
    
    # Set time window if provided
    times_mask = slice(None)
    if time_window is not None:
        # Find closest time indices
        times = sample_epoch.times
        start_idx = np.abs(times - time_window[0]).argmin()
        end_idx = np.abs(times - time_window[1]).argmin() + 1  # Include the end
        times_mask = slice(start_idx, end_idx)
        
    # Check if rest condition is available for baseline
    if rest_as_baseline and 'rest' not in class_epochs:
        print("Warning: rest_as_baseline=True but 'rest' condition not found. Using time-based baseline instead.")
        rest_as_baseline = False
    
    # Compute time-frequency representations
    tfrs = {}
    for class_name, epochs in class_epochs.items():
        if len(epochs) > 0 and class_name != 'bad':  # Skip empty epoch sets and 'bad' class
            print(f"Computing ERSP for {class_name}...")
            
            # Get channel indices
            ch_indices = [epochs.ch_names.index(ch) for ch in channels if ch in epochs.ch_names]
            
            if not ch_indices:
                print(f"Warning: None of the specified channels found in {class_name}.")
                continue
            
            try:
                # Use newer compute_tfr API when available
                try:
                    # Try the newer API first (MNE 1.0+)
                    power = epochs.compute_tfr(
                        method="morlet",
                        freqs=freqs, 
                        n_cycles=n_cycles,
                        use_fft=True, 
                        return_itc=False, 
                        decim=3,
                        average=True,
                        picks=[epochs.ch_names.index(ch) for ch in channels if ch in epochs.ch_names]
                    )
                except AttributeError:
                    # Fall back to older API
                    power = mne.time_frequency.tfr_morlet(
                        epochs, freqs=freqs, n_cycles=n_cycles, 
                        return_itc=False, average=True, decim=3,
                        picks=[epochs.ch_names.index(ch) for ch in channels if ch in epochs.ch_names]
                    )
                
                # Apply time-based baseline correction if not using rest as baseline
                if not rest_as_baseline:
                    power.apply_baseline(baseline=baseline, mode='percent' if not decibel else 'logratio')
                
                # Store the result
                tfrs[class_name] = power
                
            except ValueError as e:
                print(f"Error computing TFR for {class_name}: {str(e)}")
                print(f"Epoch length: {epoch_length}s, Lowest frequency: {min(freqs)}Hz")
                print(f"Cycles for lowest frequency: {n_cycles[0] if isinstance(n_cycles, np.ndarray) else n_cycles}")
                print("Try using higher minimum frequency or fewer cycles.")
                continue
    
    # If no TFRs were successfully computed, return empty figure
    if not tfrs:
        print("No time-frequency representations could be computed. Returning empty figure.")
        fig = plt.figure()
        plt.suptitle(f"Failed to compute ERSP - wavelets too long for epoch length")
        plt.figtext(0.5, 0.5, "Try increasing minimum frequency or reducing n_cycles", 
                    ha='center', va='center')
        fig.savefig(f"{output_dir}/{filename}", dpi=300, bbox_inches='tight')
        if show:
            plt.show()
        return fig
    
    # Create figure layout based on number of classes
    n_classes = len(tfrs)
    n_rows = max(1, int(np.ceil(n_classes / 2)))
    n_cols = min(2, n_classes)
    
    fig = plt.figure(figsize=(7 * n_cols, 5 * n_rows))
    
    # Apply rest baseline if needed
    if rest_as_baseline and 'rest' in tfrs:
        # Get the rest condition power
        rest_power = tfrs['rest'].copy()
        
        # Process rest data for each channel to use as baseline
        rest_ch_indices = [rest_power.ch_names.index(ch) for ch in channels if ch in rest_power.ch_names]
        rest_data = rest_power.data[rest_ch_indices].mean(axis=0) if rest_ch_indices else None
        
        # Apply to each class
        for class_name in list(tfrs.keys()):
            if class_name != 'rest':
                # Make a copy of the data
                tfr_corrected = tfrs[class_name].copy()
                ch_indices = [tfr_corrected.ch_names.index(ch) for ch in channels if ch in tfr_corrected.ch_names]
                
                if len(ch_indices) > 0 and rest_data is not None:
                    # For each channel, apply the rest baseline
                    for i, ch_idx in enumerate(ch_indices):
                        if decibel:
                            # For log scale, subtraction is equivalent to division (in log space)
                            tfr_corrected.data[ch_idx] = 10 * np.log10(tfr_corrected.data[ch_idx] / rest_data)
                        else:
                            # For linear scale, use direct division - 1 (to show % change)
                            tfr_corrected.data[ch_idx] = (tfr_corrected.data[ch_idx] / rest_data) - 1
                
                # Replace the original with the corrected version
                tfrs[class_name] = tfr_corrected
        
        # Remove rest from plots if it's only used as baseline
        if 'rest' in tfrs:
            del tfrs['rest']
    
    # Find global min/max values for consistent color scale
    all_data = []
    for tfr in tfrs.values():
        ch_indices = [tfr.ch_names.index(ch) for ch in channels if ch in tfr.ch_names]
        if ch_indices:
            all_data.append(tfr.data[ch_indices].mean(axis=0)[:, times_mask])
    
    if all_data:
        all_data_array = np.concatenate([d.flatten() for d in all_data])
        # Use percentiles for better color contrast
        vmin = np.percentile(all_data_array, 5)
        vmax = np.percentile(all_data_array, 95)
        # Make symmetric if using decibel scale
        if decibel:
            v_abs = max(abs(vmin), abs(vmax))
            vmin, vmax = -v_abs, v_abs
    else:
        vmin, vmax = None, None
    
    # Plot each class
    for i, (class_name, tfr) in enumerate(tfrs.items()):
        ax = plt.subplot(n_rows, n_cols, i + 1)
        
        # Get relevant time window
        plot_times = tfr.times[times_mask]
        
        # Calculate channel mean
        ch_indices = [tfr.ch_names.index(ch) for ch in channels if ch in tfr.ch_names]
        tfr_data = tfr.data[ch_indices].mean(axis=0)[:, times_mask]
        
        # Plot the ERSP
        im = ax.pcolormesh(plot_times, freqs, tfr_data, 
                          cmap='RdBu_r', shading='gouraud',
                          vmin=vmin, vmax=vmax)
        
        # Add a colorbar
        cbar = plt.colorbar(im, ax=ax)
        if decibel:
            if rest_as_baseline:
                cbar.set_label('ERSP (dB relative to rest)')
            else:
                cbar.set_label('ERSP (dB)')
        else:
            if rest_as_baseline:
                cbar.set_label('ERSP (ratio to rest)')
            else:
                cbar.set_label('ERSP (% change)')
        
        # Add vertical line at time=0 (event onset)
        ax.axvline(x=0, color='black', linestyle='--', alpha=0.7)
        
        # Mark baseline period if using time-based baseline
        if not rest_as_baseline and baseline[0] is not None and baseline[1] is not None:
            ax.axvspan(baseline[0], baseline[1], color='gray', alpha=0.2)
        
        # Set log scale for frequency axis
        ax.set_yscale('log')
        ax.set_yticks(np.round(freqs[::max(1, len(freqs)//5)]).astype(int))
        ax.get_yaxis().set_major_formatter(plt.ScalarFormatter())
        
        # Set labels
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Frequency (Hz)')
        ax.set_title(f"{class_name}", fontsize=12)
        
    # Add overall title
    baseline_info = "(Rest condition used as baseline)" if rest_as_baseline else ""
    plt.suptitle(f"{title}\nChannels: {', '.join(channels[:3])}{' + more' if len(channels) > 3 else ''} {baseline_info}", 
                fontsize=14)
    
    # Adjust layout
    try:
        plt.tight_layout(rect=[0, 0, 1, 0.95])  # Leave room for title
    except ValueError:
        print("Warning: tight_layout failed, plot may look suboptimal")
    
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
    for class_name in ['inner', 'performed', 'rest']:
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
    freqs = np.logspace(np.log10(8), np.log10(100), 30)
    
    # Use fewer cycles for lower frequencies to have shorter wavelets
    n_cycles = freqs / 4
    
    # Compute time-frequency representations for each class using the new API
    tfrs = {}
    for class_name in ['inner', 'performed', 'rest']:
        # Get the original TFR data
        power = class_epochs[class_name].compute_tfr(
            method="morlet",
            freqs=freqs, 
            n_cycles=n_cycles,
            use_fft=True, 
            return_itc=False, 
            decim=2,
            verbose=False
        )
        
        # Create a copy to work with
        power_copy = power.copy()
        
        # Max filter parameters
        window_size = 50  # Time window size for max filter (in samples)
        
        # Process each epoch with more careful handling
        for epoch_idx in range(len(power_copy)):
            # Get original stats for debugging
            orig_min = np.min(power_copy.data[epoch_idx])
            orig_max = np.max(power_copy.data[epoch_idx])
            orig_mean = np.mean(power_copy.data[epoch_idx])
            print(f"Original {class_name} epoch {epoch_idx}: min={orig_min:.2e}, mean={orig_mean:.2e}, max={orig_max:.2e}")
            
            # Create a temporary array to hold the filtered data
            temp_data = np.zeros_like(power_copy.data[epoch_idx])
            
            # Apply max filter carefully with explicit loops to avoid any issues
            from scipy.ndimage import maximum_filter1d
            for ch_idx in range(power_copy.data[epoch_idx].shape[0]):
                for freq_idx in range(power_copy.data[epoch_idx].shape[1]):
                    # Extract the time series for this channel and frequency
                    time_series = power_copy.data[epoch_idx][ch_idx, freq_idx, :]
                    # Apply max filter
                    filtered_series = maximum_filter1d(time_series, size=window_size, mode='reflect')
                    # Store the result
                    temp_data[ch_idx, freq_idx, :] = filtered_series
            
            # Update the data with the filtered version
            power_copy.data[epoch_idx] = temp_data
            
            # Get stats after filtering for debugging
            filt_min = np.min(power_copy.data[epoch_idx])
            filt_max = np.max(power_copy.data[epoch_idx])
            filt_mean = np.mean(power_copy.data[epoch_idx])
            print(f"After max filter {class_name} epoch {epoch_idx}: min={filt_min:.2e}, mean={filt_mean:.2e}, max={filt_max:.2e}")
            
            # Convert to dB scale (10*log10)
            power_copy.data[epoch_idx] = 10 * np.log10(np.abs(power_copy.data[epoch_idx]) + 1e-10)
            
            # Get stats after dB conversion
            db_min = np.min(power_copy.data[epoch_idx])
            db_max = np.max(power_copy.data[epoch_idx])
            db_mean = np.mean(power_copy.data[epoch_idx])
            print(f"After dB conversion {class_name} epoch {epoch_idx}: min={db_min:.2f}, mean={db_mean:.2f}, max={db_max:.2f}")
        
        # Average epochs after processing
        power_avg = power_copy.average()
        tfrs[class_name] = power_avg
        
        # Print final stats
        final_min = np.min(power_avg.data)
        final_max = np.max(power_avg.data)
        final_mean = np.mean(power_avg.data)
        print(f"Final averaged {class_name}: min={final_min:.2f}, mean={final_mean:.2f}, max={final_max:.2f}")
    
    # Get data for each class (already in dB and averaged over epochs)
    power_rest = tfrs['rest'].data  # shape: (channels, freqs, times)
    power_inner = tfrs['inner'].data
    power_performed = tfrs['performed'].data
    
    # Average across time for rest condition - this creates a constant baseline
    # Shape: (channels, frequencies, 1)
    power_rest_time_avg = np.mean(power_rest, axis=-1, keepdims=True)
    
    # Calculate differences (time-averaged subtraction)
    diff_inner_rest = power_inner - power_rest_time_avg
    diff_performed_rest = power_performed - power_rest_time_avg
    
    # Create a copy of the TFR object for visualization
    diff_inner_tfr = tfrs['inner'].copy()
    diff_performed_tfr = tfrs['performed'].copy()
    
    # Replace the data with the difference
    diff_inner_tfr.data = diff_inner_rest
    diff_performed_tfr.data = diff_performed_rest
    
    # Print the range of the difference values to help with visualization settings
    print(f"Inner-Rest difference range: {np.min(diff_inner_rest):.2f} to {np.max(diff_inner_rest):.2f} dB")
    print(f"Performed-Rest difference range: {np.min(diff_performed_rest):.2f} to {np.max(diff_performed_rest):.2f} dB")
    
    # Plot spectrograms for selected channels
    channels = CHANNEL_NAMES[:-1]
    for ch in channels:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Dynamic vmin/vmax based on data
        # Get the min and max values across both differences
        combined_min = min(np.min(diff_inner_rest), np.min(diff_performed_rest))
        combined_max = max(np.max(diff_inner_rest), np.max(diff_performed_rest))
        
        # Make a symmetric range around zero, but not too large
        abs_max = max(abs(combined_min), abs(combined_max))
        vmin, vmax = -abs_max, abs_max
        
        # Clip to reasonable values
        vmin = max(vmin, -10)
        vmax = min(vmax, 10)
        
        print(f"Visualization range: vmin={vmin:.2f}, vmax={vmax:.2f}")
        
        # Inner - Rest (time-averaged)
        diff_inner_tfr.plot([ch], baseline=None, mode='mean', title=f'INNER - REST (avg): {ch}',
                          vmin=vmin, vmax=vmax, cmap='RdBu_r', axes=axes[0], show=False)
        
        # Performed - Rest (time-averaged)
        diff_performed_tfr.plot([ch], baseline=None, mode='mean', title=f'PERFORMED - REST (avg): {ch}',
                              vmin=vmin, vmax=vmax, cmap='RdBu_r', axes=axes[1], show=False)
        
        # Add descriptive text under each spectrogram
        axes[0].text(0.5, -0.1, "INNER - REST (time-averaged)", 
                    ha='center', va='center', transform=axes[0].transAxes, 
                    fontsize=12, fontweight='bold')
        
        axes[1].text(0.5, -0.1, "PERFORMED - REST (time-averaged)", 
                    ha='center', va='center', transform=axes[1].transAxes, 
                    fontsize=12, fontweight='bold')
        
        fig.suptitle(f'Time-Averaged Spectrogram Differences: {ch}', fontsize=16)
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
    avg_inner_rest = all_subject_tfrs[0]['inner_rest'].copy()
    avg_performed_rest = all_subject_tfrs[0]['performed_rest'].copy()
    
    # Set data to zero for accumulation
    avg_inner_rest.data = np.zeros_like(avg_inner_rest.data)
    avg_performed_rest.data = np.zeros_like(avg_performed_rest.data)
    
    # Accumulate data from all subjects
    for subject_tfrs in all_subject_tfrs:
        avg_inner_rest.data += subject_tfrs['inner_rest'].data
        avg_performed_rest.data += subject_tfrs['performed_rest'].data
    
    # Divide by number of subjects to get average
    n_subjects = len(all_subject_tfrs)
    avg_inner_rest.data /= n_subjects
    avg_performed_rest.data /= n_subjects
    
    # Plot average spectrograms for selected channels
    channels = avg_inner_rest.ch_names[:-1]  # Using same channel selection
    for ch in channels:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Average Inner - Rest
        avg_inner_rest.plot([ch], baseline=None, mode='mean', 
                           title=f'AVG INNER - REST: {ch}',
                           vmin=-3, vmax=3, cmap='RdBu_r', axes=axes[0], show=False)
        
        # Average Performed - Rest
        avg_performed_rest.plot([ch], baseline=None, mode='mean', 
                               title=f'AVG PERFORMED - REST: {ch}',
                               vmin=-3, vmax=3, cmap='RdBu_r', axes=axes[1], show=False)
        
        # Add descriptive text
        axes[0].text(0.5, -0.1, f"INNER - REST (avg across {n_subjects} subjects)", 
                    ha='center', va='center', transform=axes[0].transAxes, 
                    fontsize=12, fontweight='bold')
        
        axes[1].text(0.5, -0.1, f"PERFORMED - REST (avg across {n_subjects} subjects)", 
                    ha='center', va='center', transform=axes[1].transAxes, 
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
        'avg_performed_rest': avg_performed_rest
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
    freqs = np.logspace(np.log10(4), np.log10(100), 50)  # Include alpha, beta, gamma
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

def permutation_cluster_test_psd(class_epochs, output_dir, n_permutations=1000, threshold=None):
    """
    Perform cluster-based permutation tests to identify significant differences 
    between REST and INNER conditions across frequency bands.
    
    Parameters
    ----------
    class_epochs : dict
        Dictionary containing the epochs for each class ('inner', 'performed', 'rest').
    output_dir : str or Path
        Directory to save the results.
    n_permutations : int, optional
        Number of permutations for the test. Default is 1000.
    threshold : float or None, optional
        Threshold for clustering. If None, a threshold will be determined 
        automatically based on the t-statistic. Default is None.
        
    Returns
    -------
    results : dict
        Dictionary containing results for each frequency band.
    """
    import mne
    from mne.stats import permutation_cluster_test
    import numpy as np
    import matplotlib.pyplot as plt
    from pathlib import Path
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Compute PSDs for each class if not already done
    psds = {}
    for class_name in ['inner', 'rest']:
        psds[class_name] = class_epochs[class_name].compute_psd(
            method='multitaper', 
            fmin=0, 
            fmax=90, 
            n_jobs=1, 
            verbose=False
        )
    
    # Get channel names for later use
    ch_names = psds['inner'].ch_names
    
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
    
    # Store results
    results = {}
    
    # Analyze each band
    for band_name, (fmin, fmax) in bands.items():
        print(f"Performing cluster permutation test for {band_name} ({fmin}-{fmax} Hz)...")
        
        # Get the frequency band indices
        freq_idx = np.logical_and(freqs >= fmin, freqs <= fmax)
        
        # Calculate the mean power in the band for each condition and each epoch
        power_rest = np.mean(psds['rest'].get_data()[:, :, freq_idx], axis=2)
        power_inner = np.mean(psds['inner'].get_data()[:, :, freq_idx], axis=2)
        
        # Convert to dB scale (10*log10)
        power_rest_db = 10 * np.log10(power_rest)
        power_inner_db = 10 * np.log10(power_inner)
        
        # Prepare data for permutation test
        # Each row should be an observation (epoch), each column a channel
        X = [power_inner_db, power_rest_db]
        
        # Perform the cluster-based permutation test
        t_obs, clusters, cluster_pv, H0 = permutation_cluster_test(
            X,
            n_permutations=n_permutations,
            threshold=threshold,
            tail=0,  # two-sided test
            n_jobs=1,
            verbose=True
        )
        
        # Store results
        results[band_name] = {
            't_obs': t_obs,
            'clusters': clusters,
            'cluster_pv': cluster_pv,
            'H0': H0
        }
        
        # Create mask for significant clusters
        mask = np.zeros(len(t_obs), dtype=bool)
        significant_clusters = [i for i, p in enumerate(cluster_pv) if p < 0.05]
        
        if significant_clusters:
            for i in significant_clusters:
                # Extract indices from the tuple format
                # The format appears to be (array([indices]),)
                if isinstance(clusters[i], tuple) and len(clusters[i]) > 0:
                    indices = clusters[i][0]  # Get the array from the tuple
                    mask[indices] = True
        
        # Plot the results
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Plot 1: T-values topography
        im = mne.viz.plot_topomap(
            t_obs, 
            psds['inner'].info, 
            axes=axes[0],
            vlim=(-5, 5),  # Adjusted for t-values range
            cmap='RdBu_r', 
            show=False
        )[0]
        axes[0].set_title(f'T-values: {band_name}')
        cbar = plt.colorbar(im, ax=axes[0])
        cbar.set_label('T-statistic')
        
        # Plot 2: Significant clusters
        significant_t = np.zeros_like(t_obs)
        if np.any(mask):  # Only if we have significant clusters
            significant_t[mask] = t_obs[mask]
            
            im = mne.viz.plot_topomap(
                significant_t, 
                psds['inner'].info, 
                axes=axes[1],
                vlim=(-5, 5),
                cmap='RdBu_r', 
                mask=mask,
                mask_params=dict(markersize=10),
                show=False
            )[0]
            axes[1].set_title(f'Significant Clusters (p<0.05): {band_name}')
            cbar = plt.colorbar(im, ax=axes[1])
            cbar.set_label('T-statistic')
        else:
            axes[1].text(0.5, 0.5, 'No significant clusters found', 
                         horizontalalignment='center', verticalalignment='center',
                         transform=axes[1].transAxes)
            axes[1].set_title('Significant Clusters')
            axes[1].axis('off')
        
        # Add overall title
        fig.suptitle(f'Cluster Permutation Test: INNER vs REST - {band_name}', fontsize=16)
        fig.tight_layout()
        
        # Save the figure
        fig.savefig(output_dir / f"cluster_test_{band_name}.png", dpi=300)
        plt.close(fig)
        
        # Print results of significant clusters
        if significant_clusters:
            print(f"Found {len(significant_clusters)} significant clusters for {band_name}:")
            for i in significant_clusters:
                # Extract indices from the tuple format
                if isinstance(clusters[i], tuple) and len(clusters[i]) > 0:
                    channel_indices = clusters[i][0]  # Get the array from the tuple
                    
                    print(f"  Cluster {i+1}: p-value = {cluster_pv[i]:.4f}, "
                          f"size = {len(channel_indices)} electrodes")
                    
                    # Get electrode names for these indices
                    cluster_ch_names = [ch_names[idx] for idx in channel_indices]
                    print(f"  Electrodes: {', '.join(cluster_ch_names)}")
        else:
            print(f"No significant clusters found for {band_name}")
        
        print("--------------------------------------")
    
    print(f"All cluster permutation test results saved to {output_dir}")
    return results

def permutation_cluster_test_psd_time(class_epochs, output_dir, 
    freq=[('Alpha', 8, 13), ('Beta', 13, 30), ('Gamma', 30, 45)],
    tmin=-3.5, tmax=0, n_permutations=1000, threshold=None):
    """
    Perform cluster-based permutation tests to identify significant differences 
    between 'inner' and 'rest' conditions in time-frequency data.
    
    This function implements a between-trials design for cluster-based permutation testing
    on time-frequency representations, similar to the approach described in the FieldTrip tutorial.
    
    Parameters
    ----------
    class_epochs : dict
        Dictionary containing the epochs for each class. Must contain 'inner' and 'rest' keys.
    output_dir : str or Path
        Directory to save the results.
    freq : float or tuple or list, optional
        Frequency or frequency range of interest in Hz. If float, a single frequency.
        If tuple, (fmin, fmax) for a frequency band. If list, analyze multiple frequency bands.
        Default is 20 Hz.
    tmin : float or None, optional
        Start time for analysis window in seconds. If None, uses the entire epoch. Default is None.
    tmax : float or None, optional
        End time for analysis window in seconds. If None, uses the entire epoch. Default is None.
    n_permutations : int, optional
        Number of permutations for the test. Default is 1000.
    threshold : float or None, optional
        Threshold for clustering. If None, a threshold will be determined 
        automatically based on the t-statistic. Default is None.
        
    Returns
    -------
    results : dict
        Dictionary containing test results.
    """
    import mne
    from mne.stats import permutation_cluster_test
    import numpy as np
    from pathlib import Path
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Check if required conditions exist in the epochs dictionary
    if 'inner' not in class_epochs or 'rest' not in class_epochs:
        raise ValueError("The class_epochs dictionary must contain 'inner' and 'rest' keys.")
    
    # Define frequency bands if a list is provided, otherwise use a single frequency/band
    if isinstance(freq, list) and all(isinstance(item, tuple) for item in freq):
        # List of (name, fmin, fmax) tuples or (fmin, fmax) tuples - multiple frequency bands
        bands = {}
        for band_tuple in freq:
            if len(band_tuple) == 3:  # (name, fmin, fmax)
                band_name, fmin, fmax = band_tuple
            else:  # (fmin, fmax)
                fmin, fmax = band_tuple
                band_name = f"{fmin}-{fmax}Hz"
            bands[band_name] = (fmin, fmax)
    elif isinstance(freq, (tuple, list)) and len(freq) == 2 and all(isinstance(item, (int, float)) for item in freq):
        # Single (fmin, fmax) tuple
        fmin, fmax = freq
        bands = {f"{fmin}-{fmax}Hz": (fmin, fmax)}
    else:
        # Single frequency
        bands = {f"{freq}Hz": (freq, freq)}
    
    # Create a txt file for the results
    result_file = output_dir / "cluster_results.txt"
    
    # Store all results
    all_results = {}
    
    with open(result_file, 'w') as f:
        f.write("Cluster-based Permutation Test Results: 'inner' vs 'rest'\n")
        f.write(f"Time window: {tmin if tmin is not None else 'start'} to {tmax if tmax is not None else 'end'} seconds\n")
        f.write(f"Number of permutations: {n_permutations}\n\n")
        
        for band_name, (fmin, fmax) in bands.items():
            f.write(f"=== Frequency Band: {band_name} ===\n")
            
            # Define frequencies for analysis
            if fmin == fmax:
                freqs = [fmin]  # Single frequency
            else:
                # Create a frequency range with reasonable number of points
                num_freqs = min(10, max(2, int((fmax - fmin) * 2)))  # At least 2 points but max 10 points
                freqs = np.linspace(fmin, fmax, num_freqs)
            
            # Number of cycles (7 cycles as used in the tutorial)
            n_cycles = 7 * np.ones(len(freqs))
            
            # Compute TFR using morlet wavelets for each condition
            tfrs = {}
            for condition_name in ['inner', 'performed']:
                epochs = class_epochs[condition_name]
                
                # Apply time window if specified
                if tmin is not None or tmax is not None:
                    epochs = epochs.copy().crop(tmin=tmin, tmax=tmax)
                
                # Compute TFR using morlet wavelets
                power = mne.time_frequency.tfr_morlet(
                    epochs, 
                    freqs=freqs, 
                    n_cycles=n_cycles,
                    use_fft=True,
                    return_itc=False, 
                    average=False,  # Keep individual trials
                    decim=1,        # No decimation
                    n_jobs=1,
                    verbose=False
                )
                
                tfrs[condition_name] = power
            
            # Get channel names for later use
            ch_names = tfrs['inner'].ch_names
            
            # Extract power values for permutation test
            # If we're analyzing a single frequency, take that; otherwise average over the band
            if len(freqs) == 1:
                # Single frequency - we have (n_epochs, n_channels, 1, n_times)
                # We'll squeeze out the singleton frequency dimension
                power_inner = np.squeeze(tfrs['inner'].data, axis=2)
                power_rest = np.squeeze(tfrs['performed'].data, axis=2)
            else:
                # Frequency band - average over frequencies
                power_inner = np.mean(tfrs['inner'].data, axis=2)
                power_rest = np.mean(tfrs['performed'].data, axis=2)
            
            # Get time values
            times = tfrs['inner'].times
            
            # Reshape for permutation test
            # Each row should be an observation (epoch), each column a channel-time point
            X1 = power_inner.reshape(power_inner.shape[0], -1)
            X2 = power_rest.reshape(power_rest.shape[0], -1)
            
            # Prepare data for permutation test
            X = [X1, X2]
            
            # Perform the cluster-based permutation test
            t_obs, clusters, cluster_pv, H0 = permutation_cluster_test(
                X,
                n_permutations=n_permutations,
                threshold=threshold,
                tail=0,  # two-sided test
                n_jobs=1,
                verbose=False
            )
            
            # Reshape t-values back to channel x time
            t_obs_reshaped = t_obs.reshape(len(ch_names), len(times))
            
            # Store results
            results = {
                't_obs': t_obs_reshaped,
                'clusters': clusters,
                'cluster_pv': cluster_pv,
                'H0': H0,
                'times': times,
                'ch_names': ch_names
            }
            
            all_results[band_name] = results
            
            # Find significant clusters
            significant_clusters = [i for i, p in enumerate(cluster_pv) if p < 0.05]
            
            # Write results to file
            if significant_clusters:
                f.write(f"\nFound {len(significant_clusters)} significant clusters:\n")
                
                for i in significant_clusters:
                    f.write(f"\n  Cluster {i+1}:\n")
                    f.write(f"    p-value: {cluster_pv[i]:.4f}\n")
                    
                    # Get the cluster indices
                    cluster_indices = clusters[i]
                    
                    # Convert linear indices to channel-time pairs
                    ch_time_pairs = np.unravel_index(cluster_indices, (len(ch_names), len(times)))
                    
                    # Get unique channels involved in this cluster
                    unique_channels = np.unique(ch_time_pairs[0])
                    
                    # Get time range for this cluster
                    time_indices = ch_time_pairs[1]
                    time_min, time_max = times[min(time_indices)], times[max(time_indices)]
                    
                    # f.write(f"    Time range: {time_min:.3f}s to {time_max:.3f}s\n")
                    f.write(f"    Number of involved channel-time points: {len(cluster_indices)}\n")
                    f.write(f"    Number of involved channels: {len(unique_channels)}\n")
                    
                    # List channels involved
                    f.write("    Channels:\n")
                    for ch_idx in unique_channels:
                        # Count time points where this channel is part of the cluster
                        n_timepoints = np.sum(ch_time_pairs[0] == ch_idx)
                        ch_time_percent = (n_timepoints / len(times)) * 100
                        
                        f.write(f"      - {ch_names[ch_idx]} ({n_timepoints} time points, {ch_time_percent:.1f}% of time window)\n")
            else:
                f.write("\nNo significant clusters found.\n")
            
            f.write("\n" + "-" * 50 + "\n")
    
    return all_results