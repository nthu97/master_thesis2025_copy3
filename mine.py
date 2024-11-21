import pyxdf
import numpy as np
import mne
from mne.channels import make_standard_montage

# Path to your XDF file
xdf_path = r"C:\Users\bartek\GitHub\magisterka\intention_decoding\KU Leuven\Liuyin Yang - intention_decoding\data\pilot_study\inner_speech\sub1\sub-P001_ses-S001_task-performed_speech_run-001_eeg.xdf"

# Load the XDF file
data, header = pyxdf.load_xdf(xdf_path)

# Extract EEG stream and event stream
eeg_stream = data[0]  # Assuming the EEG stream is the first stream
event_stream = data[1]  # Assuming the events stream is the second stream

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
eeg_data = np.array(eeg_stream['time_series'])  # Shape: (n_samples, n_channels)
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

# Align events to EEG samples
event_samples = np.searchsorted(eeg_timestamps, event_timestamps)

# Create the events array for MNE
events = np.column_stack((event_samples, np.zeros_like(event_samples, dtype=int), event_codes)).astype(int)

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

events_filtered = events[events[:, 2] == 98]

# Create epochs for the event with code 1
epochs = mne.Epochs(raw_eeg, events_filtered, event_id=98, tmin=-0.5, tmax=3, baseline=(None, 0))

# Plot events and epochs
# mne.viz.plot_events(events_filtered, sfreq=sampling_rate)

scalings = {'eeg': 2e1}  # Adjust as needed

fig = epochs.plot(scalings=scalings, n_epochs=5, title="Epochs plot")
fig.savefig("epochs_plot1.png", dpi=300)  # Save as PNG with high resolution

print("Epochs info:", epochs)
print("Number of epochs:", len(epochs))

# show single epoch = trial
trial_idx = 0
fig = epochs[trial_idx].plot(events=events, show=False, scalings=scalings)
fig.savefig("single_epoch_plot1.png", dpi=300)  # Save as PNG with high resolution