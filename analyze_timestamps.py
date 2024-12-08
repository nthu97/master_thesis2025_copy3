import pyxdf
import numpy as np
import plotly.graph_objects as go
import os

# Path to your XDF file
xdf_path_inner = r"C:\Users\bartek\GitHub\magisterka\intention_decoding\KU Leuven\Liuyin Yang - intention_decoding\data\pilot_study\inner_speech\sub1\sub-P001_ses-S001_task-inner_speech_run-002_eeg.xdf"
xdf_path_performed = r"C:\Users\bartek\GitHub\magisterka\intention_decoding\KU Leuven\Liuyin Yang - intention_decoding\data\pilot_study\inner_speech\sub1\sub-P001_ses-S001_task-performed_speech_run-001_eeg.xdf"

mode = "inner"  # "inner" or "performed"

xdf_path = xdf_path_inner if mode == "performed" else xdf_path_performed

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
s6 = []
s9 = []
for s in sessions: 
    if len(s["events"]) == 6:
        s6.append(s)
    else:
        s9.append(s)

# Number of timestamps in each entry
num_timestamps = 6

data = s6 if num_timestamps == 6 else s9

# Initialize a list to hold differences for each position
position_differences = [[] for _ in range(num_timestamps - 1)]

# Calculate differences for each position
for entry in data:
    timestamps = entry['timestamps']
    for i in range(num_timestamps - 1):
        position_differences[i].append(timestamps[i + 1] - timestamps[i])

# Create the directory for saving images if it doesn't exist
save_dir = 'figures/'
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

# Plot and save histograms for each position difference
for i, diffs in enumerate(position_differences):
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=diffs, nbinsx=5, marker_color='blue', opacity=0.7))

    fig.update_layout(
        title=f'Differences for Position {i + 1} -> {i + 2}',
        xaxis_title='Difference (seconds)',
        yaxis_title='Frequency',
        template='plotly_white',
        bargap=0.1
    )

    # Save the figure as a PNG file
    fig.write_image(os.path.join(save_dir, f"histogram_position_{i + 1}_to_{i + 2}.png"))
    # fig.write_html(os.path.join(save_dir, f"histogram_position_{i + 1}_to_{i + 2}.html"))

# Plot and save time differences for each position
for i in range(5):
    diffs = position_differences[i]
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.arange(len(diffs)), y=diffs, mode='markers+lines', marker=dict(size=5), name='Values'))

    fig.update_layout(
        title=f'Time differences for Position {i + 1} -> {i + 2}',
        xaxis_title='Index',
        yaxis_title='Time Difference (seconds)',
        template='plotly_white',
        showlegend=True
    )

    # Save the figure as a PNG file
    fig.write_image(os.path.join(save_dir, f"time_differences_position_{i + 1}_to_{i + 2}.png"))
    # fig.write_html(os.path.join(save_dir, f"time_differences_position_{i + 1}_to_{i + 2}.html"))