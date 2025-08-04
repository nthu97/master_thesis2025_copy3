import mne
from load_data import read_streams, create_raw_eeg, create_events, parse_speech_log, CHANNEL_NAMES
from preprocessing import preprocess_data, filter_events, find_clean_windows_and_add_markers
from pathlib import Path
import numpy as np
# Import the new functions
from split_epochs import split_epochs_into_classes, save_class_epochs, print_class_distribution
from annotation import mark_bad_epochs
from erp_plot import plot_time_resolved_psd_topomaps, plot_erp_comparison, plot_channel_erps, plot_erp_difference, plot_topo_erps, plot_psd_differences, plot_time_specific_spectrogram_differences, plot_time_averaged_spectrogram_differences, plot_average_spectrogram_differences, compute_grand_average_psd_differences, plot_time_resolved_band_power
# Import the new band PSD functions
from erp_plot import compute_band_psd_at_timepoints, compute_average_band_psd_across_subjects, plot_average_band_power_topomaps, plot_band_power_difference_topomaps, plot_individual_spectrograms, plot_inner_rest_psd_differences
# mne.set_config('N_JOBS', '8')
mne.cuda.init_cuda(verbose=False)  # idk why, but its the only way that works
mne.set_config('MNE_PLOT_SHOW', 'false')

# Define a list of subjects to process
subjects = ["P006","P008", "P009","P010", "P002", "P007","P005" ]
session_id = "S001"
task_id = "inner"
run_id = "001"
redo_preprocessing = False

# Global variables to store data for each subject
all_subject_tfrs = []
all_subject_band_psds = []  # New list to store band PSD data
all_subject_epochs = []  # Store epochs for grand average PSD analysis

# Define frequency bands
bands = {
    'Alpha': (8, 12),
    'Beta': (13, 30),
    'Gamma': (30, 45)
}

# Define time points to analyze (in seconds)
time_points = [0.05, 0.15, 0.25, 0.35, 0.45]

# Main group figures directory
group_figures_dir = Path("figures") / "group_analysis"
group_figures_dir.mkdir(parents=True, exist_ok=True)

# Process each subject
for subject_id in subjects:
    print(f"\n{'='*50}")
    print(f"Processing subject: {subject_id}")
    print(f"{'='*50}")
    
    preprocessing_path = Path("preprocessed_3s") / f"{subject_id}-{session_id}-{task_id}-{run_id}-epo.fif"
    classes_dir = Path("preprocessed_3s") / "classes"
    figures_dir = Path("figures") / subject_id
    figures_dir.mkdir(parents=True, exist_ok=True)
    classes_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n{'='*50}")

    print(f"Preprocessing path: {preprocessing_path} exists: {preprocessing_path.exists()}")
    print(f"\n{'='*50}")

    if redo_preprocessing or not preprocessing_path.exists():
        eeg_stream, event_stream, eye_stream = read_streams(subject_id, session_id, task_id, run_id)

        raw_eeg = create_raw_eeg(eeg_stream)
        events = create_events(eeg_stream, event_stream)
        # save events to a CSV file for later analysis
        events_filtered = filter_events(events)
        events_new = find_clean_windows_and_add_markers(events, window_duration_ms=4000, min_gap_ms=500)
        
        # merge two numpy arrays into sorted one, sort by first column
        events_new = np.concatenate((events_filtered, events_new), axis=0)
        events_new = events_new[np.argsort(events_new[:, 0])]
        np.savetxt(f"events_{subject_id}_corrected.csv", events_new, delimiter=",", fmt="%s")
        # Preprocessing now returns both the raw and epoched data
        raw_eeg, epochs = preprocess_data(raw_eeg, events_new)
        
        # Save the preprocessed epoched data instead of raw
        epochs.save(preprocessing_path, overwrite=True)
    else:
        eeg_stream, event_stream, _ = read_streams(subject_id, session_id, task_id, run_id)
        events = create_events(eeg_stream, event_stream)
        events_filtered = filter_events(events)
        
        # Load the preprocessed epoched data
        epochs = mne.read_epochs(preprocessing_path, preload=True)
    
    # Drop bad epochs
    epochs.drop_bad()
    print(f"Total number of epochs: {len(epochs)}")
    
    # bad_epoch_indices = mark_bad_epochs(epochs, subject_id, session_id, task_id, run_id)
    bad_epoch_indices = []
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
    
    # Add epochs to global list for grand average PSD analysis
    all_subject_epochs.append(class_epochs)
    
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
    
    time_points = np.arange(-5.0, 2.0, 0.1)

    # psd in time
    # plot_time_resolved_psd_topomaps(
    #     class_epochs=class_epochs,
    #     window_size=0.1,  # 100 ms window
    #     step_size=0.1,    # 100 ms step
    #     output_dir=str(figures_dir / "time_resolved_psd"),
    #     filename_prefix=f"psd_time_resolved_{subject_id}_{task_id}_",
    #     show=False,
    # )
    # permutation cluster test for band power differences
    # permutation_cluster_test_psd(
    #     class_epochs=class_epochs,
    #     output_dir=str(figures_dir / "permutation_cluster_test")
    # )
    # time_results = permutation_cluster_test_psd_time(class_epochs, str(figures_dir / "permutation_cluster_test"))
    
    # plot_topo_erps(class_epochs, figures_dir)
    # plot_psd_differences(
    #     class_epochs=class_epochs,
    #     output_dir=str(figures_dir / "psd_diff")
    # )
    
    # print("\nGenerating time-specific spectrogram difference plots...")
    # # Store the TFRs for this subject
    # subject_tfrs = plot_time_specific_spectrogram_differences(
    #     class_epochs=class_epochs,
    #     output_dir=str(figures_dir / "spec_diff"),
    # )
    
    # # Add to our global list
    # all_subject_tfrs.append(subject_tfrs)
    
    # print("\nGenerating time-averaged spectrogram difference plots...")
    # plot_time_averaged_spectrogram_differences(
    #     class_epochs=class_epochs,
    #     output_dir=str(figures_dir / "spec_avg_diff"),
    # )

    # plot_individual_spectrograms(
    #     class_epochs=class_epochs,
    #     output_dir=str(figures_dir / "individual_spectrograms")
    # )
    
    # # NEW: Compute frequency band PSDs at specific time points
    # print("\nComputing frequency band PSDs at specific time points...")
    # subject_band_psds = compute_band_psd_at_timepoints(
    #     class_epochs=class_epochs,
    #     bands=bands,
    #     time_points=time_points
    # )
    
    # # Add to our global list
    # all_subject_band_psds.append(subject_band_psds)
    
    # Plot the subject's individual band PSDs (optional)
    # You could add an individual subject plotting function here if desired

    # # -============================================== psd =========================================-   
    # # Compute the PSD for all epochs using the Welch method (supports n_fft)
    # epochs_spectrum = epochs.compute_psd(method='welch', fmin=1, fmax=100)  # Adjust frequency range as needed

    # # Average the PSD across all epochs (this gives a single PSD for all epochs combined)
    # epochs_spectrum_average = epochs_spectrum.average()  # Average across epochs

    # # Define the frequency bands for plotting
    # bands = {
    #     'Delta (0-4 Hz)': (0, 4), 'Theta (4-8 Hz)': (4, 8),
    #     'Alpha (8-12 Hz)': (8, 12), 'Beta (12-30 Hz)': (12, 30),
    #     'Gamma (30-45 Hz)': (30, 45), "High Gamma (over 45 Hz)": (45, 100)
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




    # # -============================================== erp =========================================-   

    # # ====================
    # # ERP Analysis Section
    # # ====================
    # print("\n" + "="*50)
    # print("Starting ERP analysis...")
    # print("="*50)

    # # Define channels of interest (modify these based on your montage)
    # # Motor and Pre-motor Areas (C3, C4, Cz)
    # # These will show activity differences between overt speech (stronger motor activation) and inner speech (subtler activation patterns)
    # # Look for μ-rhythm (8-13 Hz) desynchronization during speech preparation
    # motor_areas = ['C3', 'Cz', 'C4', 'C1', 'C2']
    # # Language-related Areas (T7, T8, CP5, CP6)
    # # Left-lateralized activity (T7, CP5) should be prominent during both overt and inner speech
    # # Temporal electrodes capture language processing differences between silent looking and speech conditions
    # language_areas = ['T7', 'CP5', 'CP6', 'T8']
    # # Frontal Executive Areas (F3, F4, Fz, FC1, FC2)
    # # Critical for detecting inner speech, which involves more executive control
    # # Alpha and beta band suppression patterns differ between inner speech and passive viewing
    # executive_areas = ['F3', 'Fz', 'F4', 'FC1', 'FC2']

    # visual_areas = ['O1', 'O2', 'Oz'] 

    # p300_areas = ['Pz', "Cpz", "Cz"]  
    
    # channel_groups = {
    #     'motor': motor_areas,
    #     'language': language_areas,
    #     'executive': executive_areas,
    #     'visual': visual_areas,
    #     'p300': p300_areas

    # }

    # for group_name, group_channels in channel_groups.items():
    #     print(f"\nProcessing ERP analysis for channel group: {group_name}")
    #     # if group_name != "motor":
    #     #     continue
    #     # 1. Plot general ERP comparison (average across selected channels)
    #     print("\n1. Creating general ERP comparison plot...")
    #     plot_erp_comparison(
    #         class_epochs, 
    #         channels=group_channels,
    #         rest_as_baseline=False,
    #         title=f"ERP Comparison - Subject {subject_id} - {group_name}",
    #         output_dir=str(figures_dir),
    #         filename=f"erp_comparison_{subject_id}_{group_name}_{task_id}.png"
    #     )

    #     # 2. Plot individual channel ERPs
    #     print("\n2. Creating individual channel ERP plots...")
    #     plot_channel_erps(
    #         class_epochs,
    #         channels=group_channels,
    #         rest_as_baseline=False,
    #         title=f"Channel ERPs - Subject {subject_id} - {group_name}",
    #         output_dir=str(figures_dir),
    #         filename=f"channel_erps_{subject_id}_{group_name}_{task_id}.png"
    #     )
    #     # 4. Plot difference between conditions 
    #     # (only if we have multiple non-baseline conditions)
    #     if "inner" in class_epochs and "performed" in class_epochs:
    #         print("\n4. Creating difference ERP plot (inner vs. performed)...")
    #         plot_erp_difference(
    #             class_epochs,
    #             class1="inner",
    #             class2="performed",
    #             channels=group_channels,  # Focus on central electrodes for speech tasks
    #             title=f"Inner vs. Performed Speech - Subject {subject_id} - {group_name}",
    #             output_dir=str(figures_dir),
    #             filename=f"diff_erp_inner_vs_performed_{subject_id}_{group_name}.png"
    #         )



# # After processing all subjects, generate average plots
# if all_subject_tfrs:
#     print(f"\n{'='*50}")
#     print(f"Generating average spectrograms across {len(all_subject_tfrs)} subjects")
#     print(f"{'='*50}")
    
#     avg_tfrs = plot_average_spectrogram_differences(
#         all_subject_tfrs,
#         output_dir=str(group_figures_dir / "avg_spec_diff")
#     )

# NEW: Generate average band power topomaps across subjects
# if all_subject_band_psds:
#     print(f"\n{'='*50}")
#     print(f"Generating average band PSDs across {len(all_subject_band_psds)} subjects")
#     print(f"{'='*50}")
    
#     # Compute average band PSDs across subjects
#     avg_band_psds = compute_average_band_psd_across_subjects(
#         all_subject_band_psds=all_subject_band_psds,
#         bands=bands,
#         time_points=time_points
#     )
    
#     # Create directory for group-level band PSD plots
#     group_band_psd_dir = group_figures_dir / "avg_band_psd_topomaps"
#     group_band_psd_dir.mkdir(parents=True, exist_ok=True)
    
#     # Plot average band power topomaps for each condition
#     print("Plotting average band power topomaps...")
#     plot_average_band_power_topomaps(
#         avg_band_psds=avg_band_psds,
#         bands=bands,
#         time_points=time_points,
#         output_dir=str(group_band_psd_dir)
#     )
    
#     # Plot band power difference topomaps (inner - rest, performed - rest)
#     print("Plotting band power difference topomaps...")
#     plot_band_power_difference_topomaps(
#         avg_band_psds=avg_band_psds,
#         bands=bands,
#         time_points=time_points,
#         output_dir=str(group_band_psd_dir)
#     )

# NEW: Generate grand average PSD differences
if all_subject_epochs:
    print(f"\n{'='*50}")
    print(f"Computing grand average PSD differences across {len(all_subject_epochs)} subjects")
    print(f"{'='*50}")
    
    # Create directory for grand average PSD plots
    grand_avg_psd_dir = group_figures_dir / "grand_average_psd"
    grand_avg_psd_dir.mkdir(parents=True, exist_ok=True)
    
    # Compute grand average PSD differences
    # grand_avg_results = compute_grand_average_psd_differences(
    #     all_subject_epochs=all_subject_epochs,
    #     bands=bands,
    #     output_dir=str(grand_avg_psd_dir)
    # )
    
    # print(f"Grand average PSD analysis complete for {grand_avg_results['n_subjects']} subjects!")
    
    # NEW: Generate time-resolved band power plots
    print(f"\n{'='*50}")
    print(f"Computing time-resolved band power across {len(all_subject_epochs)} subjects")
    print(f"{'='*50}")
    
    # Create directory for time-resolved band power plots
    time_resolved_dir = group_figures_dir / "time_resolved_band_power"
    time_resolved_dir.mkdir(parents=True, exist_ok=True)
    
    # Compute time-resolved band power
    time_resolved_results = plot_time_resolved_band_power(
        all_subject_epochs=all_subject_epochs,
        bands=bands,
        output_dir=str(time_resolved_dir),
        duration=3.0,
        time_resolution=0.05
    )
    
    print(f"Time-resolved band power analysis complete for {time_resolved_results['n_subjects']} subjects!")
    
    # NEW: Generate INNER-REST PSD difference topoplots
    print(f"\n{'='*50}")
    print(f"Computing INNER-REST PSD differences across {len(all_subject_epochs)} subjects")
    print(f"{'='*50}")
    
    # Create directory for INNER-REST PSD difference plots
    inner_rest_dir = group_figures_dir / "inner_rest_psd_differences"
    inner_rest_dir.mkdir(parents=True, exist_ok=True)
    
    # Compute INNER-REST PSD differences
    inner_rest_results = plot_inner_rest_psd_differences(
        all_subject_epochs=all_subject_epochs,
        subject_ids=subjects,  # Pass the actual subject IDs
        output_dir=str(inner_rest_dir)
    )
    
    print(f"INNER-REST PSD difference analysis complete for {inner_rest_results['n_subjects']} subjects!")

print("\nAnalysis complete for all subjects!")
import sys
sys.exit(0)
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


