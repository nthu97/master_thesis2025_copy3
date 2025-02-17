
from pyprep.find_noisy_channels import NoisyChannels
import pyxdf
import numpy as np
import mne
from scipy import stats
from mne.channels import make_standard_montage
from load_data import read_streams, create_raw_eeg, create_events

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
    ica = mne.preprocessing.ICA(n_components=20, random_state=97, max_iter=800, method='fastica')
    ica.fit(raw_eeg)
    ica.plot_components(inst=raw_eeg, picks=range(20), show=True)
    # last component is the most likely to be the eye blink component
    ica.exclude = [19]
    raw_eeg = ica.apply(raw_eeg)
    return raw_eeg


def preprocess_data(raw_eeg):
    # preprocessing
    raw_eeg.filter(l_freq=2, h_freq=100)  # High-pass at 0.1 Hz, low-pass at 40 Hz
    raw_eeg.notch_filter(freqs=[50])       # Remove line noise

    bad_channels = detect_bad_channels_pyprep(raw_eeg)
    raw_eeg = remove_bad_channels(raw_eeg, bad_channels)
    print("Bad channels (pyprep):", bad_channels)

    ica_removal(raw_eeg)
    return raw_eeg