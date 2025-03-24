import mne
from load_data import read_streams, create_raw_eeg, create_events, parse_speech_log
from preprocessing import preprocess_data, filter_events
from pathlib import Path
import numpy as np
# Import the new functions
from split_epochs import split_epochs_into_classes, save_class_epochs, print_class_distribution
from annotation import mark_bad_epochs
from erp_plot import plot_erp_comparison, plot_channel_erps, plot_erp_topomaps, plot_erp_difference, plot_ersp

mne.set_config('N_JOBS', '8')
mne.cuda.init_cuda(verbose=False)  # idk why, but its the only way that works


subject_id = "P006"
session_id = "S001"
task_id = "inner"
run_id = "001"
redo_preprocessing = True
preprocessing_path = Path("preprocessed") / f"{subject_id}-{session_id}-{task_id}-{run_id}-epochs.fif"  # Changed to epochs
classes_dir = Path("preprocessed") / "classes"
figures_dir = Path("figures") / "erp"
figures_dir.mkdir(parents=True, exist_ok=True)


if redo_preprocessing or not preprocessing_path.exists():
    eeg_stream, event_stream, eye_stream = read_streams(subject_id, session_id, task_id, run_id)

    raw_eeg = create_raw_eeg(eeg_stream)
    events = create_events(eeg_stream, event_stream)
    events_filtered = filter_events(events)
    
    # Save events as csv
    np.savetxt("events.csv", events, delimiter=",", fmt='%d')
    
    # Preprocessing now returns both the raw and epoched data
    raw_eeg, epochs = preprocess_data(raw_eeg, events_filtered)
    
    # Save the preprocessed epoched data instead of raw
    epochs.save(preprocessing_path, overwrite=True)
else:
    eeg_stream, event_stream, _ = read_streams(subject_id, session_id, task_id, run_id)
    events = create_events(eeg_stream, event_stream)
    events_filtered = filter_events(events)
    
    # Load the preprocessed epoched data
    epochs = mne.read_epochs(preprocessing_path, preload=True)

# No need to create epochs again since we already have them from preprocess_data
# epochs = mne.Epochs(raw_eeg, events_filtered, event_id=99, tmin=-3.5, tmax=0, baseline=(None, None))

# Drop bad epochs - this might be redundant now that we're handling bad channels per epoch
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

# Split epochs into classes
class_epochs, epoch_labels = split_epochs_into_classes(epochs, class_selections)

# Print summary of the classes
for class_name, class_epoch in class_epochs.items():
    print(f"Class '{class_name}': {len(class_epoch)} epochs")

# Print the class distribution
print_class_distribution(epoch_labels, class_selections)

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





# ====================
# ERP Analysis Section
# ====================
print("\n" + "="*50)
print("Starting ERP analysis...")
print("="*50)

# Define channels of interest (modify these based on your montage)
# Motor and Pre-motor Areas (C3, C4, Cz)
# These will show activity differences between overt speech (stronger motor activation) and inner speech (subtler activation patterns)
# Look for μ-rhythm (8-13 Hz) desynchronization during speech preparation
motor_areas = ['C3', 'Cz', 'C4']
# Language-related Areas (T7, T8, CP5, CP6)
# Left-lateralized activity (T7, CP5) should be prominent during both overt and inner speech
# Temporal electrodes capture language processing differences between silent looking and speech conditions
language_areas = ['T7', 'CP5', 'CP6', 'T8']
# Frontal Executive Areas (F3, F4, Fz, FC1, FC2)
# Critical for detecting inner speech, which involves more executive control
# Alpha and beta band suppression patterns differ between inner speech and passive viewing
executive_areas = ['F3', 'Fz', 'F4', 'FC1', 'FC2']

# 1. Plot general ERP comparison (average across selected channels)
print("\n1. Creating general ERP comparison plot...")
plot_erp_comparison(
    class_epochs, 
    channels=motor_areas,
    rest_as_baseline=False,
    title=f"ERP Comparison - Subject {subject_id} - {task_id.capitalize()} Task",
    output_dir=str(figures_dir),
    filename=f"erp_comparison_{subject_id}_{task_id}.png"
)

# 2. Plot individual channel ERPs
print("\n2. Creating individual channel ERP plots...")
plot_channel_erps(
    class_epochs,
    channels=motor_areas,
    rest_as_baseline=False,
    title=f"Channel ERPs - Subject {subject_id} - {task_id.capitalize()} Task",
    output_dir=str(figures_dir),
    filename=f"channel_erps_{subject_id}_{task_id}.png"
)

# 3. Plot topographic maps at specific time points
print("\n3. Creating ERP topographic maps...")
# Time points to plot (in seconds, negative since epochs are from -5s to 0s)
time_points = [-3.5, -2.0, -1.0, -0.5, -0.1]
# every 0.5 seconds from -5 to 0
time_points = np.arange(-3.5, 0.5, 0.5)
plot_erp_topomaps(
    class_epochs,
    time_points=time_points,
    rest_as_baseline=False,
    title=f"ERP Topomaps - Subject {subject_id} - {task_id.capitalize()} Task",
    output_dir=str(figures_dir),
    filename=f"erp_topomaps_{subject_id}_{task_id}.png"
)

# 4. Plot difference between conditions 
# (only if we have multiple non-baseline conditions)
if "inner" in class_epochs and "performed" in class_epochs:
    print("\n4. Creating difference ERP plot (inner vs. performed)...")
    plot_erp_difference(
        class_epochs,
        class1="inner",
        class2="performed",
        channels=motor_areas,  # Focus on central electrodes for speech tasks
        title=f"Inner vs. Performed Speech - Subject {subject_id}",
        output_dir=str(figures_dir),
        filename=f"diff_erp_inner_vs_performed_{subject_id}.png"
    )
# 5. Plot ERSP (Event-Related Spectral Perturbation)
print("\n5. Creating ERSP visualization...")
plot_ersp(
    class_epochs=class_epochs,
    channels=motor_areas,
    rest_as_baseline=False,  # Use rest condition as baseline instead of time-based baseline
    freqs=np.logspace(np.log10(4), np.log10(40), 20),  # Log-spaced frequencies from 4-40 Hz
    decibel=True,  # Use decibel scale
    title=f"ERSP Analysis - Subject {subject_id} - {task_id.capitalize()} Task",
    output_dir=str(figures_dir),
    filename=f"ersp_analysis_{subject_id}_{task_id}.png"
)

print(f"\nAll ERP and ERSP plots have been saved to {figures_dir}")
print("="*50)
print("EEG analysis complete!")
print("="*50)

# # Add this to your imports section at the top of your main script
# from erp_plot import plot_band_psd  # Import the new function

# # Add this section after your existing ERP analysis code
# # ====================
# # PSD Band Analysis Section
# # ====================
# print("\n" + "="*50)
# print("Starting PSD band analysis...")
# print("="*50)

# # Create a directory for PSD figures
# psd_figures_dir = Path("figures") / "psd"
# psd_figures_dir.mkdir(parents=True, exist_ok=True)

# # Define frequency bands of interest
# frequency_bands = {
#     'Delta (0-4 Hz)': (0, 4), 
#     'Theta (4-8 Hz)': (4, 8),
#     'Alpha (8-12 Hz)': (8, 12), 
#     'Beta (12-30 Hz)': (12, 30),
#     'Gamma (30-45 Hz)': (30, 45),
#     'High Gamma (45-90 Hz)': (45, 90)
# }

# # Plot PSD analysis for different bands and classes
# print("\nGenerating PSD band analysis plots...")
# psd_figures = plot_band_psd(
#     class_epochs=class_epochs,
#     bands=frequency_bands,
#     normalize=True,
#     title=f"PSD Band Analysis - Subject {subject_id} - {task_id.capitalize()} Task",
#     output_dir=str(psd_figures_dir),
#     filename_prefix=f"psd_band_{subject_id}_{task_id}",
#     show=False  # Set to True if you want to display figures during execution
# )


# # ====================
# # ML Classification Section
# # ====================
# print("\n" + "="*50)
# print("Starting ML Classification for Inner Speech vs. Rest...")
# print("="*50)

# # Create directories for classification results
# ml_results_dir = Path("results")
# ml_results_dir.mkdir(parents=True, exist_ok=True)

# # Import the ML classification module
# # Make sure eeg_ml_classifier.py is in the same directory as your script
# from eeg_ml_classifier import run_inner_speech_classification

# # Run the classification pipeline
# try:
#     # Only use the inner and rest classes for classification
#     if 'inner' in class_epochs and 'rest' in class_epochs:
#         classification_results = run_inner_speech_classification(
#             class_epochs=class_epochs, 
#             output_base_dir=str(ml_results_dir)
#         )
        
#         # Print summary of results
#         best_model = classification_results['best_model_name']
#         accuracy = classification_results[best_model]['accuracy']
#         roc_auc = classification_results[best_model]['roc_auc']
        
#         print(f"\nClassification Results Summary:")
#         print(f"Best Model: {best_model.upper()}")
#         print(f"Accuracy: {accuracy:.3f}")
#         print(f"ROC AUC: {roc_auc:.3f}")
#         print(f"\nDetailed results saved to: {ml_results_dir}")
#     else:
#         print("Error: Both 'inner' and 'rest' classes are required for classification.")
#         print("Missing classes:", [c for c in ['inner', 'rest'] if c not in class_epochs])
# except Exception as e:
#     print(f"Error in classification pipeline: {e}")
#     import traceback
#     traceback.print_exc()

# print("="*50)
# print("ML classification complete!")
# print("="*50)