from pyprep.find_noisy_channels import NoisyChannels
import pyxdf
import numpy as np
import mne
from scipy import stats
from mne.channels import make_standard_montage
from load_data import read_streams, create_raw_eeg, create_events
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

def ica_removal(raw_eeg):
    """Apply ICA to remove artifacts from the raw EEG data"""
    ica = mne.preprocessing.ICA(n_components=20, random_state=97, max_iter=800)
    ica.fit(raw_eeg)
    
    # Create and save the components plot to file
    fig = ica.plot_components(inst=raw_eeg, picks=range(20), show=False)
    
    # Save the figure to a file (png, pdf, svg, etc.)
    fig_path = f"figures/ica_components.png"
    fig.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close(fig)  # Close the figure to free memory
    
    print(f"ICA components plot saved to {fig_path}")
    
    # Ask the user which components to exclude
    print("\nPlease view the ICA components plot and decide which components to exclude.")
    print("Components are numbered from 0-19.")
    user_input = input("Enter the component numbers to exclude (comma-separated, e.g., '3,6'): ")
    
    # Parse user input
    try:
        # Split by comma and convert to integers
        ica.exclude = [int(comp.strip()) for comp in user_input.split(',') if comp.strip()]
        print(f"Excluding ICA components: {ica.exclude}")
    except ValueError:
        print("Invalid input format. Using no components for exclusion.")
        ica.exclude = []
    
    # Apply the ICA correction
    raw_eeg = ica.apply(raw_eeg)
    
    return raw_eeg

def detect_bad_channels_per_epoch(epochs):
    """
    Detect bad channels for each epoch separately using PyPrep's NoisyChannels
    
    Args:
        epochs (mne.Epochs): MNE Epochs object
        
    Returns:
        dict: Dictionary with epoch indices as keys and lists of bad channels as values
        pandas.DataFrame: Summary of bad channels per epoch
    """
    # Dictionary to store bad channels for each epoch
    epoch_bad_channels = {}
    n_epochs = len(epochs)
    
    # Initialize DataFrame to count bad channels per method
    bad_ch_counts = pd.DataFrame(
        0, 
        index=epochs.ch_names,
        columns=['by_correlation', 'by_deviation', 'by_ransac', 'total']
    )
    
    # Process each epoch
    for i in range(n_epochs):
        # Create a temporary Raw object for this epoch
        epoch_data = epochs[i].get_data()[0]
        temp_raw = mne.io.RawArray(epoch_data, epochs.info.copy())
        
        # Run NoisyChannels detection
        nc = NoisyChannels(temp_raw, random_state=42)
        nc.find_bad_by_correlation()
        nc.find_bad_by_deviation()
        nc.find_bad_by_ransac()
        
        # Update counts for each detection method
        for ch in nc.bad_by_correlation:
            bad_ch_counts.loc[ch, 'by_correlation'] += 1
            
        for ch in nc.bad_by_deviation:
            bad_ch_counts.loc[ch, 'by_deviation'] += 1
            
        for ch in nc.bad_by_ransac:
            bad_ch_counts.loc[ch, 'by_ransac'] += 1
            
        # Store the combined bad channels for this epoch
        bad_channels = nc.get_bads()
        epoch_bad_channels[i] = bad_channels
        
        # Update total count
        for ch in bad_channels:
            bad_ch_counts.loc[ch, 'total'] += 1
    
    # Add percentage column
    bad_ch_counts['percentage'] = (bad_ch_counts['total'] / n_epochs * 100).round(1)
    
    # Sort by total detections (descending)
    bad_ch_counts = bad_ch_counts.sort_values('total', ascending=False)
    
    # Save to CSV
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    bad_ch_counts.to_csv(log_dir / "bad_channel_counts.csv")
    
    # Only keep rows where total > 0 for a cleaner view
    print(f"Bad channels summary (showing only channels marked bad at least once):")
    print(bad_ch_counts[bad_ch_counts['total'] > 0])
    
    return epoch_bad_channels, bad_ch_counts

def interpolate_bad_channels_per_epoch(epochs, epoch_bad_channels):
    """
    Interpolate bad channels for each epoch separately
    
    Args:
        epochs (mne.Epochs): MNE Epochs object
        epoch_bad_channels (dict): Dictionary with epoch indices as keys and lists of bad channels as values
        
    Returns:
        mne.Epochs: Epochs with interpolated bad channels
    """
    # Make a deep copy of the epochs to avoid modifying the original
    epochs_interpolated = epochs.copy()
    
    # Get the data as a numpy array (n_epochs, n_channels, n_times)
    data = epochs_interpolated.get_data()
    
    # For each epoch, interpolate its specific bad channels
    for epoch_idx, bad_chs in epoch_bad_channels.items():
        if not bad_chs:  # Skip if no bad channels for this epoch
            continue
            
        # Create a temporary Epochs object with just this epoch
        temp_epoch = epochs_interpolated[epoch_idx].copy()
        temp_epoch.info['bads'] = bad_chs
        
        # Interpolate bad channels
        temp_epoch.interpolate_bads()
        
        # Replace the data for this epoch with the interpolated data
        data[epoch_idx] = temp_epoch.get_data()[0]
    
    # Put the modified data back into the epochs object
    epochs_interpolated._data = data
    
    return epochs_interpolated




def filter_events(events_array):
    """Filter the events array to only keep the 6 events before each termination event (99)
    and mark them as event type 200.
    
    Args:
        events_array (numpy.ndarray): NumPy array containing event data
                                     Format should be: each row is an event
                                     Column 0: timestamp
                                     Column 2: event_type
    
    Returns:
        numpy.ndarray: Filtered events array with modified event types
    """
    return events_array[events_array[:, 2] == 99]

    # Make a copy to avoid modifying the original array
    events_copy = events_array.copy()
    
    # Sort events by timestamp (first column)
    sorted_indices = np.argsort(events_copy[:, 0])
    events_copy = events_copy[sorted_indices]
    
    # Find indices of termination events (type 99)
    termination_indices = np.where(events_copy[:, 2] == 99)[0]
    # Initialize array to store indices of events to keep
    keep_indices = []
    
    # For each termination event, get the 6 events before it
    for term_idx in termination_indices:
        # Check if there are at least 6 events before this termination
        if term_idx >= 6:
            # Get indices of 6 events before termination
            preceding_indices = np.arange(term_idx - 6, term_idx)
            keep_indices.extend(preceding_indices)
    
    # If no events to keep, return empty array with same structure
    if not keep_indices:
        return np.empty((0, events_copy.shape[1]), dtype=events_copy.dtype)
    
    # Get the events to keep
    filtered_events = events_copy[keep_indices]
    
    # Change event type to 200 for all kept events
    filtered_events[:, 2] = 200
    
    return filtered_events

def preprocess_data(raw_eeg, events_filtered):
    """
    Preprocess the raw EEG data.
    The function now applies ICA before creating epochs and detecting bad channels.
    
    Args:
        raw_eeg (mne.io.Raw): Raw EEG data
        
    Returns:
        tuple: (preprocessed raw data, epoched data with interpolated bad channels)
    """
    # Basic preprocessing
    raw_eeg.filter(l_freq=0.5, h_freq=100, n_jobs=8)
    raw_eeg.notch_filter(freqs=[50], n_jobs=8)  # power line noise
    
    # Apply ICA before epoching (moved from after bad channel detection)
    raw_eeg = ica_removal(raw_eeg)

    
    epochs = mne.Epochs(raw_eeg, events_filtered, event_id=99, tmin=-3.5, tmax=0.0, 
                        baseline=None, preload=True)
    
    # Detect bad channels per epoch
    epoch_bad_channels, bad_channel_stats = detect_bad_channels_per_epoch(epochs)
    
    # Interpolate bad channels per epoch
    epochs_interpolated = interpolate_bad_channels_per_epoch(epochs, epoch_bad_channels)
    
    return raw_eeg, epochs_interpolated