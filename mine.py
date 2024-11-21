# My code


import pyxdf
import numpy as np

# Path to your XDF file
xdf_path = r"C:\Users\bartek\GitHub\magisterka\intention_decoding\KU Leuven\Liuyin Yang - intention_decoding\data\pilot_study\inner_speech\sub1\sub-P001_ses-S001_task-performed_speech_run-001_eeg.xdf"

# Load the XDF file
data, header = pyxdf.load_xdf(xdf_path)

from mne.channels import make_standard_montage

montage = make_standard_montage("standard_1005")
eeg_stream = data[0]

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

import mne
# Extract EEG data
eeg_data = np.array(eeg_stream['time_series'])  # Shape: (n_samples, n_channels)
eeg_timestamps = np.array(eeg_stream['time_stamps'])  # Timestamps
sampling_rate = float(eeg_stream['info']['nominal_srate'][0])

# Get channel names (assuming the XDF header contains them)


# Create an MNE Info object (required for creating Raw object)
info = mne.create_info(ch_names=channel_names, sfreq=sampling_rate, ch_types='eeg')

# Create MNE Raw object
raw_eeg = mne.io.RawArray(eeg_data.T, info)  # Transpose the data to match MNE's format (channels x samples)
raw_eeg.set_channel_types({"MGFP": "misc"})
# Optionally, apply montage (you can choose a predefined montage like "standard_1020" or custom one)
# For this example, we'll use a basic montage like "standard_1005"
montage = make_standard_montage("standard_1020")
raw_eeg.set_montage(montage)

event_stream = data[1]
# Extract the event timestamps and event markers from the VRMarkerStream
event_timestamps = np.array(event_stream['time_stamps'])
event_markers = np.array(event_stream['time_series']).flatten()

# Create events array for MNE (format: [timestamp, 0, event_id])
# The event array will have shape (n_events, 3), where each row is [timestamp, 0, event_id]
events = np.column_stack((event_timestamps * sampling_rate, np.zeros_like(event_timestamps), event_markers))

# Now, you can add the events to the raw EEG object
raw_eeg.events = events

# Optionally, you can visualize the events
raw_eeg.plot(events=events)
#
# EEG shape: (63, 741411) = (no. channels x no. timepoints)
raw_eeg.plot_psd(show=False)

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

fig = mne.viz.plot_events(
    events, sfreq=raw_eeg.info["sfreq"], first_samp=eeg_timestamps[0] * 1000, event_id=event_dict
)