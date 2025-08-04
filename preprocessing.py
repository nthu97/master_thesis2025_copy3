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

def ica_removal(raw_eeg, subject_id=None, ica_dir="ica_cache"):
    """
    Apply ICA to remove artifacts from the raw EEG data.
    Saves ICA results to file and loads from file if it exists.
    
    Parameters:
    -----------
    raw_eeg : mne.io.Raw
        Raw EEG data
    subject_id : str, optional
        Subject identifier for caching ICA results
    ica_dir : str, optional
        Directory to store ICA cache files
        
    Returns:
    --------
    mne.io.Raw
        Raw EEG data with ICA artifacts removed
    """
    # Create ICA cache directory
    ica_cache_path = Path(ica_dir)
    ica_cache_path.mkdir(exist_ok=True)
    
    # Generate cache filename based on subject_id or use generic name
    if subject_id:
        ica_file = ica_cache_path / f"{subject_id}_ica.fif"
        exclude_file = ica_cache_path / f"{subject_id}_ica_exclude.txt"
        components_plot = f"figures/ica_components_{subject_id}.png"
    else:
        ica_file = ica_cache_path / "ica.fif"
        exclude_file = ica_cache_path / "ica_exclude.txt"
        components_plot = "figures/ica_components.png"
    
    # Check if ICA results already exist
    if ica_file.exists() and exclude_file.exists():
        print(f"Loading existing ICA results from {ica_file}")
        
        # Load the ICA object
        ica = mne.preprocessing.read_ica(ica_file)
        
        # Load the exclude list
        try:
            with open(exclude_file, 'r') as f:
                exclude_list = f.read().strip()
                if exclude_list:
                    ica.exclude = [int(comp.strip()) for comp in exclude_list.split(',') if comp.strip()]
                else:
                    ica.exclude = []
            print(f"Loaded excluded components: {ica.exclude}")
        except (FileNotFoundError, ValueError) as e:
            print(f"Error loading exclude list: {e}")
            ica.exclude = []
        
        # Apply the ICA correction
        raw_eeg = ica.apply(raw_eeg)
        
        return raw_eeg
    
    else:
        print("Computing new ICA...")
        # Perform ICA computation
        ica = mne.preprocessing.ICA(n_components=20, random_state=97, max_iter=800)
        ica.fit(raw_eeg)
        
        # Save the ICA object
        ica.save(ica_file, overwrite=True)
        print(f"ICA object saved to {ica_file}")
        
        # Create and save the components plot to file
        fig = ica.plot_components(inst=raw_eeg, picks=range(20), show=False)
        
        # Ensure figures directory exists
        Path("figures").mkdir(exist_ok=True)
        fig.savefig(components_plot, dpi=300, bbox_inches='tight')
        plt.close(fig)  # Close the figure to free memory
        
        print(f"ICA components plot saved to {components_plot}")
        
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
        
        # Save the exclude list to file
        with open(exclude_file, 'w') as f:
            f.write(','.join(map(str, ica.exclude)))
        print(f"Excluded components saved to {exclude_file}")
        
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


def find_clean_windows_and_add_markers(events, window_duration_ms=4000, min_gap_ms=4000, exclude_end_ms=4000):
    """
    Find clean windows WITHIN trials and add markers (code 800) at the end of each window.
    Avoids placing windows in the last 4 seconds of each trial.
    Returns the combined array with original events and new markers, sorted by timestamp.
    
    Parameters:
    -----------
    events : numpy.ndarray
        Array with shape (n_events, 3) where first column is timestamps in milliseconds
    window_duration_ms : int, default 4000
        Duration of the window to search for (in milliseconds)
    min_gap_ms : int, default 4000
        Minimum gap between returned windows to avoid overlap (in milliseconds)
    exclude_end_ms : int, default 4000
        Exclude this many milliseconds from the end of each trial (in milliseconds)
    
    Returns:
    --------
    numpy.ndarray
        Combined array with original events and new markers (code 800), sorted by timestamp
    """
    
    # Extract timestamps and sort events by timestamp
    sorted_indices = np.argsort(events[:, 0])
    sorted_events = events[sorted_indices]
    timestamps = sorted_events[:, 0]
    event_codes = sorted_events[:, 2]
    
    # Find trial boundaries
    trial_starts = timestamps[event_codes == 98]  # START events
    trial_ends = timestamps[event_codes == 99]    # END events
    
    print(f"Found {len(trial_starts)} trial starts and {len(trial_ends)} trial ends")
    
    clean_windows = []
    
    # For each trial, look for clean windows within that trial
    for i in range(len(trial_starts)):
        if i < len(trial_ends):  # Make sure we have a corresponding end
            trial_start = trial_starts[i]
            trial_end = trial_ends[i]
            
            # Calculate the effective end time (excluding last 3.5 seconds)
            effective_trial_end = trial_end - exclude_end_ms
            
            # Skip if trial is too short for our window + exclusion period
            if effective_trial_end - trial_start < window_duration_ms:
                print(f"Trial {i+1}: Too short for clean window (duration: {trial_end - trial_start}ms)")
                continue
            
            # Get all events within this trial
            trial_events_mask = (timestamps >= trial_start) & (timestamps <= trial_end)
            trial_timestamps = timestamps[trial_events_mask]
            
            print(f"\nTrial {i+1}: {trial_start} to {trial_end} (effective end: {effective_trial_end})")
            print(f"  Events in trial: {len(trial_timestamps)}")
            
            # Look for gaps within this trial
            for j in range(len(trial_timestamps) - 1):
                gap_start = trial_timestamps[j]
                gap_end = trial_timestamps[j + 1]
                gap_duration = gap_end - gap_start
                
                # Check if gap is long enough for our window
                if gap_duration >= window_duration_ms:
                    # Calculate potential window
                    window_start = gap_start
                    window_end = gap_start + window_duration_ms
                    
                    # Make sure window doesn't extend beyond effective trial end
                    if window_end <= effective_trial_end:
                        clean_windows.append((window_start, window_end))
                        print(f"    Found clean window: {window_start} to {window_end} (gap: {gap_duration}ms)")
                    else:
                        print(f"    Rejected window (would extend past effective trial end): {window_start} to {window_end}")
            
            # Also check for window at the very beginning of the trial
            if len(trial_timestamps) > 0:
                first_event_in_trial = trial_timestamps[0]
                if first_event_in_trial == trial_start:
                    # Skip the trial start event and look at the next event
                    if len(trial_timestamps) > 1:
                        next_event = trial_timestamps[1]
                        gap_duration = next_event - trial_start
                        if gap_duration >= window_duration_ms:
                            window_start = trial_start
                            window_end = trial_start + window_duration_ms
                            if window_end <= effective_trial_end:
                                clean_windows.append((window_start, window_end))
                                print(f"    Found clean window at trial start: {window_start} to {window_end}")
    
    # Remove overlapping windows (keep windows that are at least min_gap_ms apart)
    if len(clean_windows) > 1:
        clean_windows.sort(key=lambda x: x[0])
        filtered_windows = [clean_windows[0]]
        
        for current_window in clean_windows[1:]:
            last_added = filtered_windows[-1]
            
            # Check if current window starts at least min_gap_ms after the last added window ends
            if current_window[0] >= last_added[1] + min_gap_ms:
                filtered_windows.append(current_window)
            else:
                print(f"    Removed overlapping window: {current_window[0]} to {current_window[1]}")
        
        clean_windows = filtered_windows
    
    # Create new event markers for the end of each clean window
    new_markers = []
    for window_start, window_end in clean_windows:
        # Add marker with code 800 at the end of the window
        new_markers.append([window_end, 0, 800])
    return new_markers
    # Combine original events with new markers
    if new_markers:
        new_markers_array = np.array(new_markers)
        combined_events = np.vstack([events, new_markers_array])
    else:
        combined_events = events.copy()
    
    print(f"\n=== SUMMARY ===")
    print(f"Added {len(new_markers)} clean window markers (code 800) WITHIN trials")
    print(f"All markers are at least {exclude_end_ms}ms before trial end")
    
    # Sort the combined array by timestamp
    sorted_indices = np.argsort(combined_events[:, 0])
    final_events = combined_events[sorted_indices]
    
    return final_events


def add_pre_events(events_array, sampling_rate=1000):
    """
    For each event 99, add two additional events with code 99 at 1s and 2s before it.
    This creates a sequence of 3 consecutive event 99s: [2s before, 1s before, original event 99]
    
    Args:
        events_array (numpy.ndarray): NumPy array containing event data
                                     Format: each row is an event
                                     Column 0: timestamp (in samples)
                                     Column 1: duration (usually 0)
                                     Column 2: event_type
        sampling_rate (int): Sampling rate in Hz (default: 1000)
        
    Returns:
        numpy.ndarray: Events array with additional pre-events added
    """
    # Make a copy to avoid modifying the original array
    events_copy = events_array.copy()
    
    # Find all event 99 occurrences
    event_99_mask = events_copy[:, 2] == 99
    event_99_timestamps = events_copy[event_99_mask, 0]
    
    print(f"Found {len(event_99_timestamps)} events with code 99")
    
    # Create new events for 1s and 2s before each event 99
    new_events = []
    
    for timestamp in event_99_timestamps:
        # Add event 2 seconds before (also event code 99)
        timestamp_2s_before = timestamp - (2 * sampling_rate)
        if timestamp_2s_before > 0:  # Ensure timestamp is positive
            new_events.append([timestamp_2s_before, 0, 99])
        
        # Add event 1 second before (also event code 99) 
        timestamp_1s_before = timestamp - (1 * sampling_rate)
        if timestamp_1s_before > 0:  # Ensure timestamp is positive
            new_events.append([timestamp_1s_before, 0, 99])
    
    print(f"Adding {len(new_events)} pre-events (all code 99)")
    
    # Combine original events with new events
    if new_events:
        new_events_array = np.array(new_events, dtype=events_copy.dtype)
        combined_events = np.vstack([events_copy, new_events_array])
    else:
        combined_events = events_copy
    
    # Sort by timestamp
    sorted_indices = np.argsort(combined_events[:, 0])
    final_events = combined_events[sorted_indices]
    
    print(f"Total events after adding pre-events: {len(final_events)}")
    
    return final_events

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
    # return events_array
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

def preprocess_data(raw_eeg, events_filtered, subject_id=None):
    """
    Preprocess the raw EEG data.
    The function now applies ICA before creating epochs and detecting bad channels.
    
    Args:
        raw_eeg (mne.io.Raw): Raw EEG data
        events_filtered: Events array (can include both 99 and 800 event codes)
        subject_id (str, optional): Subject identifier for caching ICA results
        
    Returns:
        tuple: (preprocessed raw data, epoched data with interpolated bad channels)
    """
    # Basic preprocessing
    # raw_eeg.resample(sfreq=250, npad="auto", n_jobs=8)  # Resample to 250 Hz
    raw_eeg.filter(l_freq=0.5, h_freq=100)
    raw_eeg.notch_filter(freqs=[50])  # power line noise
    
    # Apply ICA before epoching (moved from after bad channel detection)
    raw_eeg = ica_removal(raw_eeg, subject_id=subject_id)

    # Create epochs for both event types (99 and 800)
    event_id = {"task": 99, "random": 800}  # Support both original and clean window events
    epochs = mne.Epochs(raw_eeg, events_filtered, event_id=event_id, tmin=-0.5, tmax=-0, 
                        baseline=None, preload=True)
    
    # # Detect bad channels per epoch
    # epoch_bad_channels, bad_channel_stats = detect_bad_channels_per_epoch(epochs)
    
    # # Interpolate bad channels per epoch
    # epochs_interpolated = interpolate_bad_channels_per_epoch(epochs, epoch_bad_channels)
    
    return raw_eeg, epochs
