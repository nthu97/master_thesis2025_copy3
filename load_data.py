import pyxdf
import numpy as np
import mne
from scipy import stats
from mne.channels import make_standard_montage

CHANNEL_NAMES = [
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

def read_streams(subject_id, session_id, mode, run_id):
    xdf_path_inner = f"data\{subject_id}\sub-{subject_id}_ses-{session_id}_task-{mode}_run-{run_id}_eeg.xdf"
    xdf_path_performed = f"data\{subject_id}\sub-{subject_id}_ses-{session_id}_task-{mode}_run-{run_id}_eeg.xdf"
    xdf_path = xdf_path_inner if mode == "inner" else xdf_path_performed
    data, header = pyxdf.load_xdf(xdf_path)
    for stream in data:
        if stream['info']['name'][0] == 'EyeTrackerStream':
            eye_stream = stream
        elif stream['info']['name'][0] == 'CURRYStream':
            eeg_stream = stream
        elif stream['info']['name'][0] == 'VRMarkerStream':
            event_stream = stream

    print("EEG stream head:", eeg_stream['time_series'][:5])
    print("Event stream head:", event_stream['time_series'][:5])
    print("Eye stream head:", eye_stream['time_series'][:5])
    print("Length of EEG stream:", len(eeg_stream['time_series']))
    print("Length of Event stream:", len(event_stream['time_series']))
    print("Length of Eye stream:", len(eye_stream['time_series']))
    return eeg_stream, event_stream, eye_stream


def create_raw_eeg(eeg_stream):
    eeg_data = np.array(eeg_stream['time_series']) / 1000 ** 2  # / 32 # Shape: (n_samples, n_channels)
    sampling_rate = float(eeg_stream['info']['nominal_srate'][0])
    info = mne.create_info(ch_names=CHANNEL_NAMES, sfreq=sampling_rate, ch_types='eeg')
    raw_eeg = mne.io.RawArray(eeg_data.T, info)  # Transpose data for MNE compatibility
    raw_eeg.set_channel_types({"MGFP": "misc"})

    # Set standard montage
    montage = make_standard_montage("standard_1020")
    raw_eeg.set_montage(montage)
    return raw_eeg

def create_events(eeg_stream, event_stream):
        
    # Extract event timestamps and codes
    event_timestamps = np.array(event_stream['time_stamps'])
    event_codes = np.array(event_stream['time_series']).flatten()
    
    eeg_timestamps = np.array(eeg_stream['time_stamps'])
    # for event_code in event_codes:
    #     print(event_code)
    # counts = np.unique(event_codes, return_counts=True)
    # for code, count in zip(*counts):
    #     print(f"Event code {code}: {count} occurrences")
    # # exit()

    # Align events to EEG samples
    # event_samples = np.searchsorted(eeg_timestamps, event_timestamps)
    sample_numbers = np.searchsorted(eeg_timestamps, event_timestamps)
    # Create the events array for MNE 
    events = np.column_stack((sample_numbers, np.zeros_like(sample_numbers, dtype=int), event_codes)).astype(int)
    print(events)
    return events
    # exit()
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


def parse_speech_log(subj_id, sess_id, task_id, run_id):
    """
    Parse speech log content and extract indices for different speech types.
    For each session found, create 3 consecutive indices to match the tripled events.
    
    Args:
        subj_id: Subject ID
        sess_id: Session ID
        task_id: Task ID
        run_id: Run ID
    
    Returns:
        dict: Dictionary containing lists of indices for each speech type (tripled)
    """
    log_path = f"data/{subj_id}/sub-{subj_id}_ses-{sess_id}_task-{task_id}_run-{run_id}.log"
    with open(log_path, 'r') as f:
        log_content = f.read()
    
    # Initialize lists to store indices
    inner_speech_indices = []
    performed_speech_indices = []
    rest_indices = []
    
    # Split the log content into lines
    lines = log_content.split('\n')
    
    # Counter for epoch indices (will be tripled)
    current_epoch_index = 0
    
    # Process each line
    for line in lines:
        if 'session' not in line:
            continue
            
        # Create 3 consecutive indices for this session (to match tripled events)
        tripled_indices = [current_epoch_index, current_epoch_index + 1, current_epoch_index + 2]
            
        # Determine the type of speech and append the tripled indices
        if 'inner_speech_session' in line:
            inner_speech_indices.extend(tripled_indices)
        elif 'performed_speech_session' in line:
            performed_speech_indices.extend(tripled_indices)
        elif 'rest_session' in line:
            rest_indices.extend(tripled_indices)
            
        # Move to next set of 3 indices
        current_epoch_index += 3
    
    return {
        'inner': inner_speech_indices,
        'performed': performed_speech_indices,
        'rest': rest_indices
    }


