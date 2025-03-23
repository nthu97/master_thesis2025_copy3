
from pyprep.find_noisy_channels import NoisyChannels
import pyxdf
import numpy as np
import mne
from scipy import stats
from mne.channels import make_standard_montage
from load_data import read_streams, create_raw_eeg, create_events
import matplotlib.pyplot as plt
def detect_bad_channels_pyprep(raw, do_break_annotation=True):
    # Initialize NoisyChannels
    nc = NoisyChannels(raw, random_state=42)
    
    
    # Run detection methods in sequence
    nc.find_bad_by_correlation()
    nc.find_bad_by_deviation()
    nc.find_bad_by_ransac()
    
    # Get the combined bad channels
    bads = nc.get_bads()
    
    # You can also get specific types of bad channels if needed
    bads_correlation = nc.bad_by_correlation
    bads_deviation = nc.bad_by_deviation
    bads_ransac = nc.bad_by_ransac
    
    print(f"Bad by correlation: {bads_correlation}")
    print(f"Bad by deviation: {bads_deviation}")
    print(f"Bad by RANSAC: {bads_ransac}")
    print(f"Total bad channels: {bads}")
    
    return bads

def detect_bad_channels(raw, threshold_std=2):
    data = raw.get_data()
    channel_stds = np.std(data, axis=1)
    bad_channels = np.where(np.abs(stats.zscore(channel_stds)) > threshold_std)[0]
    print(bad_channels)
    return [raw.ch_names[i] for i in bad_channels]


def remove_bad_channels(raw_eeg, bad_channels):
    if len(bad_channels) == 0:
        return raw_eeg
    raw_eeg.info['bads'] = bad_channels
    raw_eeg_interpolated = raw_eeg.copy()
    raw_eeg_interpolated.interpolate_bads(reset_bads=False)
    return raw_eeg_interpolated


def ica_removal(raw_eeg):
    ica = mne.preprocessing.ICA(n_components=20, random_state=97, max_iter=800)
    ica.fit(raw_eeg)
    
    # Create and save the components plot to file
    fig = ica.plot_components(inst=raw_eeg, picks=range(20), show=False)
    
    # Save the figure to a file (png, pdf, svg, etc.)
    fig_path = f"figures/ica_components.png"
    fig.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close(fig)  # Close the figure to free memory
    
    print(f"ICA components plot saved to {fig_path}")
    
    # Apply the ICA correction
    ica.exclude = [2, 5]
    raw_eeg = ica.apply(raw_eeg)
    
    return raw_eeg


def preprocess_data(raw_eeg):
    # preprocessing
    raw_eeg.filter(l_freq=0.5, h_freq=100, n_jobs=8)
    raw_eeg.notch_filter(freqs=[50], n_jobs=8) # power line noise
    bad_channels = detect_bad_channels_pyprep(raw_eeg)
    raw_eeg = remove_bad_channels(raw_eeg, bad_channels)
    print("Bad channels (pyprep):", bad_channels)

    ica_removal(raw_eeg)
    return raw_eeg



def filter_events_numpy(events_array):
    """
    Filter the events array to only keep the 6 events before each termination event (99)
    and mark them as event type 200.
    
    Args:
        events_array (numpy.ndarray): NumPy array containing event data
                                     Format should be: each row is an event
                                     Column 0: timestamp
                                     Column 2: event_type
    
    Returns:
        numpy.ndarray: Filtered events array with modified event types
    """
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