import mne
from load_data import read_streams, create_raw_eeg, create_events
from preprocessing import preprocess_data
from pathlib import Path
subject_id = "P002"
session_id = "S001"
task_id = "Default"
run_id = "002"
redo_preprocessing = False
preprocessing_path = Path("preprocessed") / f"{subject_id}-{session_id}-{task_id}-{run_id}.fif"
if redo_preprocessing or not preprocessing_path.exists():
    eeg_stream, event_stream, eye_stream = read_streams(subject_id, session_id, task_id, run_id)

    raw_eeg = create_raw_eeg(eeg_stream)
    events = create_events(eeg_stream, event_stream)
    events_filtered = events[events[:, 2] == 99]

    raw_eeg = preprocess_data(raw_eeg)
    # save the preprocessed data
    raw_eeg.save(preprocessing_path, overwrite=True)
else:
    raw_eeg = mne.io.read_raw_fif(preprocessing_path, preload=True)



exit()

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





















