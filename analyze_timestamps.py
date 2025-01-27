import pyxdf
import numpy as np
import plotly.graph_objects as go
import os

# Paths to XDF files for inner and performed speech
xdf_path_inner = r"C:\Users\bartek\GitHub\magisterka\intention_decoding\KU Leuven\Liuyin Yang - intention_decoding\data\pilot_study\inner_speech\sub1\sub-P001_ses-S001_task-inner_speech_run-002_eeg.xdf"
xdf_path_performed = r"C:\Users\bartek\GitHub\magisterka\intention_decoding\KU Leuven\Liuyin Yang - intention_decoding\data\pilot_study\inner_speech\sub1\sub-P001_ses-S001_task-performed_speech_run-001_eeg.xdf"
xdf_path_inner = r"C:\Users\bartek\GitHub\master_thesis\data\sub-P003_ses-S001_task-speller_run-001_eeg.xdf"
xdf_path_performed = r"C:\Users\bartek\GitHub\master_thesis\data\nora\sub-P001_ses-S001_task-performed_speech_run-002_eeg.xdf"

mode = "performed"  # Change to "performed" if you want to process performed speech

xdf_path = xdf_path_inner if mode == "inner" else xdf_path_performed

# Load the XDF file
data, header = pyxdf.load_xdf(xdf_path)

# Extract EEG stream and event stream
eeg_stream = data[0]  # Assuming the EEG stream is the first stream
event_stream = data[1]  # Assuming the events stream is the second stream

def prepare_sessions(timestamps, events):
    events = [e[0] for e in events]  # Ensure events are in a usable format
    
    sessions = []
    current_session = None
    for ts, e in zip(timestamps, events):
        if e in [1, 2, 3, 4]:  # Start new session
            if current_session:
                sessions.append(current_session)  # Save previous session
            current_session = {"timestamps": [ts], "events": [e]}
        elif e == 99:  # End session
            current_session["timestamps"].append(ts)
            current_session["events"].append(e)
            sessions.append(current_session)
            current_session = None
        else:
            if current_session:  # Add event to the current session
                current_session["timestamps"].append(ts)
                current_session["events"].append(e)
            
    return sessions

sessions = prepare_sessions(event_stream['time_stamps'], event_stream['time_series'])

# Separate sessions into s6 and s9
s6 = [s for s in sessions if len(s["events"]) == 6]
s9 = [s for s in sessions if len(s["events"]) == 9]

# File path management
base_dir = 'figures'
sub_dir = 'sub2_inner' if mode == "inner" else 'sub2_performed'
save_dir_6 = os.path.join(base_dir, sub_dir, '6')
save_dir_9 = os.path.join(base_dir, sub_dir, '9')

# Create directories if they don't exist
for directory in [save_dir_6, save_dir_9]:
    os.makedirs(directory, exist_ok=True)

# Helper function to determine filename based on position index
def get_filename(position_index, total_positions):
    if position_index == 0:
        return 'cue'
    elif position_index == 1:
        return 'focus'
    elif position_index == total_positions - 1:
        return 'rest'
    else:
        blink_index = position_index - 2  # Since index 2 and onward are blinks
        return f'blink{blink_index + 1}'

# Process both s6 and s9
for data, save_dir in zip([s6, s9], [save_dir_6, save_dir_9]):
    num_timestamps = 6 if save_dir.endswith('6') else 9

    # Initialize a list to hold differences for each position
    position_differences = [[] for _ in range(num_timestamps - 1)]

    # Calculate differences for each position
    for entry in data:
        timestamps = entry['timestamps']
        for i in range(num_timestamps - 1):
            position_differences[i].append(timestamps[i + 1] - timestamps[i])

    # Plot and save histograms for each position difference
    for i, diffs in enumerate(position_differences):
        filename = get_filename(i, len(position_differences))
        
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=diffs, nbinsx=50, marker_color='blue', opacity=0.7))

        fig.update_layout(
            title=f'{filename.capitalize()} Length Distribution',
            xaxis_title='Length (seconds)',
            yaxis_title='Frequency',
            template='plotly_white',
            bargap=0.1
        )

        fig.write_image(os.path.join(save_dir, f"{filename}_histogram.png"))

    # Plot and save time differences for each position
    for i in range(len(position_differences)):
        diffs = position_differences[i]
        filename = get_filename(i, len(position_differences))
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=np.arange(len(diffs)), y=diffs, mode='markers+lines', marker=dict(size=5), name=filename.capitalize()))

        fig.update_layout(
            title=f'{filename.capitalize()} Time Differences',
            xaxis_title='Index',
            yaxis_title='Length (seconds)',
            template='plotly_white',
            showlegend=True
        )
        print(f"Saving {filename} time differences plot to {save_dir}")
        fig.write_image(os.path.join(save_dir, f"{filename}_time_differences.png"))
