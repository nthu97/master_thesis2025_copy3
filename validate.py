import pyxdf
import os

# Paths to XDF files for inner and performed speech
xdf_path_inner = r"C:\Users\bartek\GitHub\magisterka\intention_decoding\KU Leuven\Liuyin Yang - intention_decoding\data\pilot_study\inner_speech\sub1\sub-P001_ses-S001_task-inner_speech_run-002_eeg.xdf"
xdf_path_performed = r"C:\Users\bartek\GitHub\magisterka\intention_decoding\KU Leuven\Liuyin Yang - intention_decoding\data\pilot_study\inner_speech\sub1\sub-P001_ses-S001_task-performed_speech_run-001_eeg.xdf"

mode = "performed"  # Change to "performed" if you want to process performed speech

xdf_path = xdf_path_inner if mode == "inner" else xdf_path_performed

# Load the XDF file
data, header = pyxdf.load_xdf(xdf_path)

# Extract event stream
event_stream = data[1]  # Assuming the events stream is the second stream

# Function to check if a session has the correct event sequence
def check_event_sequence(events):
    # First event must be 1, 2, 3, or 4
    if events[0] not in [1, 2, 3, 4]:
        return False
    
    # Next event must be 98
    if events[1] != 98:
        return False
    
    # All subsequent events must be 100, except for the last one
    for i in range(2, len(events) - 1):
        if events[i] != 100:
            return False
    
    # The last event must be 99
    if events[-1] != 99:
        return False
    
    return True

# Prepare sessions from the event stream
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

# Check the event sequences for all sessions
sessions = prepare_sessions(event_stream['time_stamps'], event_stream['time_series'])
invalid_sessions = []

for session_idx, session in enumerate(sessions):
    events = session['events']
    if not check_event_sequence(events):
        invalid_sessions.append(session_idx)

if invalid_sessions:
    print(f"Invalid sessions found at indices: {invalid_sessions}")
else:
    print("All sessions have valid event sequences.")
