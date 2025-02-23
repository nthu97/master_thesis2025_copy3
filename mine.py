import mne
from load_data import read_streams, create_raw_eeg, create_events, parse_speech_log
from preprocessing import preprocess_data
from pathlib import Path
import numpy as np
# Import the new functions
from split_epochs import split_epochs_into_classes, save_class_epochs, print_class_distribution
from annotation import mark_bad_epochs

subject_id = "P006"
session_id = "S001"
task_id = "inner"
run_id = "001"
redo_preprocessing = False
preprocessing_path = Path("preprocessed") / f"{subject_id}-{session_id}-{task_id}-{run_id}.fif"
classes_dir = Path("preprocessed") / "classes"

if redo_preprocessing or not preprocessing_path.exists():
    eeg_stream, event_stream, eye_stream = read_streams(subject_id, session_id, task_id, run_id)

    raw_eeg = create_raw_eeg(eeg_stream)
    events = create_events(eeg_stream, event_stream)
    events_filtered = events[events[:, 2] == 99]
    # save events as csv
    np.savetxt("events.csv", events, delimiter=",", fmt='%d')
    raw_eeg = preprocess_data(raw_eeg)
    # save the preprocessed data
    raw_eeg.save(preprocessing_path, overwrite=True)
else:
    eeg_stream, event_stream, _ = read_streams(subject_id, session_id, task_id, run_id)
    events = create_events(eeg_stream, event_stream)
    events_filtered = events[events[:, 2] == 99]
    raw_eeg = mne.io.read_raw_fif(preprocessing_path, preload=True)



# Create epochs
epochs = mne.Epochs(raw_eeg, events_filtered, event_id=99, tmin=-5.0, tmax=0, baseline=(None, None))
epochs.drop_bad()
print(f"Total number of epochs: {len(epochs)}")

bad_epoch_indices = mark_bad_epochs(epochs, subject_id, session_id, task_id, run_id)

classes_indices = parse_speech_log(subject_id, session_id, task_id, run_id)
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
else:
    class_selections["bad"] = bad_epoch_indices

# Define classes according to the requirements
class_definitions = [
    {
        'name': 'performed',
        'selection': (0, 19)  # First 20 epochs (0-19)
    },
    {
        'name': 'inner',
        'selection': (20, 119)  # Next 100 epochs (20-119)
    },
    {
        'name': 'bad',
        'selection': bad_epoch_indices
    }

]

# Split epochs into classes
class_epochs, epoch_labels = split_epochs_into_classes(epochs, class_definitions)

# Print summary of the classes
for class_name, class_epoch in class_epochs.items():
    print(f"Class '{class_name}': {len(class_epoch)} epochs")

# Print the class distribution
print_class_distribution(epoch_labels, class_definitions)

# Save class epochs to separate files
file_paths = save_class_epochs(class_epochs, classes_dir, subject_id, session_id, task_id, run_id)

# Print information about channel and time dimensions
sample_epoch = next(iter(class_epochs.values()))
n_channels = len(sample_epoch.ch_names)
n_times = sample_epoch.get_data().shape[2]
print(f"\nEEG data information:")
print(f"  - Number of channels: {n_channels}")
print(f"  - Number of timepoints: {n_times}")
print(f"  - Expected array shape: (n_epochs, {n_channels}, {n_times})")
print(f"  - Actual array shape: {sample_epoch.get_data().shape}")



# Plot events and epochs
# mne.viz.plot_events(events_filtered, sfreq=sampling_rate)

scalings = {'eeg': 'auto'}  # Adjust as needed

# fig = epochs.plot(scalings=scalings, n_epochs=5, title="Epochs plot")
# fig.savefig("figures/epochs_plot2.png", dpi=300)  # Save as PNG with high resolution

# print("Epochs info:", epochs)
# print("Number of epochs:", len(epochs))

# # show single epoch = trial
trial_idx = 10
fig = sample_epoch[trial_idx].plot(events=events, show=True, scalings=scalings)
fig.savefig("figures/single_epoch_plot2.png", dpi=300)  # Save as PNG with high resolution



# # for i in range(len(epochs)):
# #     bands = {
# #         'Delta (0-4 Hz)': (0, 4), 'Theta (4-8 Hz)': (4, 8),
# #         'Alpha (8-12 Hz)': (8, 12), 'Beta (12-30 Hz)': (12, 30),
# #         'Gamma (30-45 Hz)': (30, 45)}
# #     _ = epochs[i].plot_psd_topomap(bands, show=False)



# # Compute the PSD for all epochs using the Welch method (supports n_fft)
# epochs_spectrum = epochs.compute_psd(method='welch', fmin=2, fmax=50)  # Adjust frequency range as needed

# # Average the PSD across all epochs (this gives a single PSD for all epochs combined)
# epochs_spectrum_average = epochs_spectrum.average()  # Average across epochs

# # Define the frequency bands for plotting
# bands = {
#     'Delta (0-4 Hz)': (0, 4), 'Theta (4-8 Hz)': (4, 8),
#     'Alpha (8-12 Hz)': (8, 12), 'Beta (12-30 Hz)': (12, 30),
#     'Gamma (30-45 Hz)': (30, 45), "High Gamma (over 45 Hz)": (45, 200)
# }

# # Plot the topomap for each frequency band
# for band_name, (fmin, fmax) in bands.items():
#     # Plot the topomap for this frequency band
#     fig = epochs_spectrum_average.plot_topomap(
#         bands={band_name: (fmin, fmax)},
#         ch_type='eeg',                # Specify channel type (EEG)
#         normalize=True,                # Normalize the data for better contrast
#         show=False,
#         )
#     fig.suptitle(f'Average PSD Topomap ({band_name})', fontsize=16)
#     fig.savefig(f"figures/average_psd_topomap_{band_name}.png", dpi=300)  # Save as PNG with high resolution
#     fig.show()





















