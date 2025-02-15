import pyxdf
import numpy as np
import mne
from scipy import stats
from mne.channels import make_standard_montage
from mne.preprocessing import find_bad_channels_maxwell

# Path to your XDF file
xdf_path_inner = r"C:\Users\miś\Documents\GitHub\master_thesis\data\sub-P003_ses-S001_task-Default_run-002_eeg.xdf"
xdf_path_performed = r"C:\Users\miś\Documents\GitHub\master_thesis\data\sub-P003_ses-S001_task-Default_run-001_eeg.xdf"
# xdf_path_inner = r"C:\Users\miś\Documents\GitHub\master_thesis\data\sub-P001_ses-S001_task-inner_speech_run-002_eeg.xdf"
mode = "performed"  # Change to "performed" if you want to process performed speech

xdf_path = xdf_path_inner if mode == "inner" else xdf_path_performed

# Load the XDF file
data, header = pyxdf.load_xdf(xdf_path)

# Extract EEG stream and event stream
eeg_stream = data[0]  # Assuming the EEG stream is the first stream
event_stream = data[1]  # Assuming the events stream is the second stream
eye_stream = data[2]  # Assuming the eye stream is the third stream

# print heads of each stream
print("EEG stream head:", eeg_stream['time_series'][:5])
print("Event stream head:", event_stream['time_series'][:5])
print("Eye stream head:", eye_stream['time_series'][:5])
# Channel names and sampling rate
channel_names = [
    "O1", "Oz", "O2",
    "PO7", "PO3", "POz", "PO4", "PO8",
    "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
    "TP9", "TP7", 
    "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
    "TP8", "TP10",
    "T7",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "T8",
    "FT7",
    "FC5", "FC3", "FC1", "FC2", "FC4", "FC6",
    "FT8", "FT10",
    "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8",
    "AF7", "AF3", "AF4", "AF8",
    "Fp1", "Fpz", "Fp2", "MGFP"
]
sampling_rate = float(eeg_stream['info']['nominal_srate'][0])

# EEG data and timestamps
eeg_data = np.array(eeg_stream['time_series']) /1000**2 #/ 32 # Shape: (n_samples, n_channels)
eeg_timestamps = np.array(eeg_stream['time_stamps'])  # Timestamps


# Create MNE Info object and Raw object
info = mne.create_info(ch_names=channel_names, sfreq=sampling_rate, ch_types='eeg')
raw_eeg = mne.io.RawArray(eeg_data.T, info)  # Transpose data for MNE compatibility
raw_eeg.set_channel_types({"MGFP": "misc"})

# Set standard montage
montage = make_standard_montage("standard_1020")
raw_eeg.set_montage(montage)

# Extract event timestamps and codes
event_timestamps = np.array(event_stream['time_stamps'])
event_codes = np.array(event_stream['time_series']).flatten()
for event_code in event_codes:
    print(event_code)
counts = np.unique(event_codes, return_counts=True)
for code, count in zip(*counts):
    print(f"Event code {code}: {count} occurrences")
# exit()

# Align events to EEG samples
event_samples = np.searchsorted(eeg_timestamps, event_timestamps)

# Create the events array for MNE
events = np.column_stack((event_samples, np.zeros_like(event_samples, dtype=int), event_codes)).astype(int)
print(events)
# Create an event dictionary
event_dict_rev = {
    1: "Target1",
    2: "Target2",
    3: "Target3",
    4: "Target4",
    98: "Start",
    99: "End",
    100: "Blink"
}
event_dict = {v: k for k, v in event_dict_rev.items()}

# Plot events
# fig_events = mne.viz.plot_events(events, sfreq=raw_eeg.info["sfreq"], first_samp=raw_eeg.first_samp, event_id=event_dict)

events_filtered = events[events[:, 2] == 99]


# preprocessing
raw_eeg.filter(l_freq=2, h_freq=100)  # High-pass at 0.1 Hz, low-pass at 40 Hz
raw_eeg.notch_filter(freqs=[50])       # Remove line noise

def detect_bad_channels(raw, threshold_std=2):
    data = raw.get_data()
    channel_stds = np.std(data, axis=1)
    bad_channels = np.where(np.abs(stats.zscore(channel_stds)) > threshold_std)[0]
    print(bad_channels)
    return [raw.ch_names[i] for i in bad_channels]

print("Bad channels:", detect_bad_channels(raw_eeg))

from pyprep.find_noisy_channels import NoisyChannels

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

# Usage
bad_channels = detect_bad_channels_pyprep(raw_eeg)
print("Bad channels (pyprep):", bad_channels)

# Mark the bad channels in the raw object
raw_eeg.info['bads'] = bad_channels

# # Interpolate bad channels (optional but recommended)
# if len(bad_channels) > 0:
#     raw_eeg_interpolated = raw_eeg.copy()
#     raw_eeg_interpolated.interpolate_bads(reset_bads=False)
# else:
#     raw_eeg_interpolated = raw_eeg

# raw_eeg = raw_eeg_interpolated
# Create epochs for the event with code 1
epochs = mne.Epochs(raw_eeg, events_filtered, event_id=99, tmin=-5.0, tmax=0, baseline=(None, None))

# Plot events and epochs
# mne.viz.plot_events(events_filtered, sfreq=sampling_rate)

scalings = {'eeg': 'auto'}  # Adjust as needed

fig = epochs.plot(scalings=scalings, n_epochs=5, title="Epochs plot")
fig.savefig("figures/epochs_plot2.png", dpi=300)  # Save as PNG with high resolution

print("Epochs info:", epochs)
print("Number of epochs:", len(epochs))

# show single epoch = trial
trial_idx = 10
fig = epochs[trial_idx].plot(events=events, show=True, scalings=scalings)
fig.savefig("figures/single_epoch_plot2.png", dpi=300)  # Save as PNG with high resolution



# for i in range(len(epochs)):
#     bands = {
#         'Delta (0-4 Hz)': (0, 4), 'Theta (4-8 Hz)': (4, 8),
#         'Alpha (8-12 Hz)': (8, 12), 'Beta (12-30 Hz)': (12, 30),
#         'Gamma (30-45 Hz)': (30, 45)}
#     _ = epochs[i].plot_psd_topomap(bands, show=False)



# Compute the PSD for all epochs using the Welch method (supports n_fft)
epochs_spectrum = epochs.compute_psd(method='welch', fmin=2, fmax=50)  # Adjust frequency range as needed

# Average the PSD across all epochs (this gives a single PSD for all epochs combined)
epochs_spectrum_average = epochs_spectrum.average()  # Average across epochs

# Define the frequency bands for plotting
bands = {
    'Delta (0-4 Hz)': (0, 4), 'Theta (4-8 Hz)': (4, 8),
    'Alpha (8-12 Hz)': (8, 12), 'Beta (12-30 Hz)': (12, 30),
    'Gamma (30-45 Hz)': (30, 45), "High Gamma (over 45 Hz)": (45, 200)
}

# Plot the topomap for each frequency band
for band_name, (fmin, fmax) in bands.items():
    # Plot the topomap for this frequency band
    fig = epochs_spectrum_average.plot_topomap(
        bands={band_name: (fmin, fmax)},
        ch_type='eeg',                # Specify channel type (EEG)
        normalize=True,                # Normalize the data for better contrast
        show=False,
        )
    fig.suptitle(f'Average PSD Topomap ({band_name})', fontsize=16)
    fig.savefig(f"figures/average_psd_topomap_{band_name}.png", dpi=300)  # Save as PNG with high resolution
    fig.show()





















