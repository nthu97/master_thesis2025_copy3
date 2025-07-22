import pandas as pd
import numpy as np

# Read the data
df = pd.read_csv('events_P007_corrected.csv', header=None, names=['timestamp', 'col2', 'event_code'])

# Sort by timestamp to ensure chronological order
df = df.sort_values('timestamp').reset_index(drop=True)

# Find all trial END (99) and START (98) events
trial_ends = df[df['event_code'] == 99]['timestamp'].tolist()
trial_starts = df[df['event_code'] == 98]['timestamp'].tolist()

# Find all 800 events
markers_800 = df[df['event_code'] == 800]['timestamp'].tolist()

print(f"Total trial END events (99): {len(trial_ends)}")
print(f"Total trial START events (98): {len(trial_starts)}")
print(f"Total 800 markers: {len(markers_800)}")

# Count 800 events that fall between trial END and next trial START
count_between_trials = 0
markers_between_trials = []

# For each trial END, find the next trial START and count 800s in between
for i, end_time in enumerate(trial_ends):
    # Find the next trial START after this END
    next_starts = [start for start in trial_starts if start > end_time]
    
    if next_starts:  # If there's a next trial
        next_start = min(next_starts)
        
        # Count 800 events between this END and next START
        between_markers = [marker for marker in markers_800 
                          if end_time < marker < next_start]
        
        count_between_trials += len(between_markers)
        
        if between_markers:
            markers_between_trials.extend(between_markers)
            print(f"Trial {i+1}: END at {end_time} -> START at {next_start}")
            print(f"  Found {len(between_markers)} markers (800) between trials")
            for marker in between_markers:
                print(f"    Marker at {marker}")

print(f"\n=== SUMMARY ===")
print(f"Total 800 events between trial END and next trial START: {count_between_trials}")
print(f"Percentage of 800 events that are inter-trial: {count_between_trials/len(markers_800)*100:.1f}%")

# Let's also check what happens with 800 events that are NOT between trials
markers_not_between = [marker for marker in markers_800 if marker not in markers_between_trials]
print(f"800 events NOT between trials: {len(markers_not_between)}")

# Analyze where these other 800s fall
print(f"\n=== 800 events NOT between trials ===")
for marker in markers_not_between:
    # Find the closest trial events before and after this marker
    before_ends = [end for end in trial_ends if end < marker]
    after_starts = [start for start in trial_starts if start > marker]
    before_starts = [start for start in trial_starts if start < marker]
    after_ends = [end for end in trial_ends if end > marker]
    
    closest_before_end = max(before_ends) if before_ends else None
    closest_after_start = min(after_starts) if after_starts else None
    closest_before_start = max(before_starts) if before_starts else None
    closest_after_end = min(after_ends) if after_ends else None
    
    print(f"Marker at {marker}:")
    if closest_before_start and closest_after_end:
        if closest_before_start < marker < closest_after_end:
            print(f"  -> WITHIN trial (between START {closest_before_start} and END {closest_after_end})")
    elif closest_before_end and not closest_after_start:
        print(f"  -> AFTER last trial (after END {closest_before_end})")
    elif not closest_before_end and closest_after_start:
        print(f"  -> BEFORE first trial (before START {closest_after_start})")