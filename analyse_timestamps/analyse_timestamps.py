import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from collections import defaultdict

def analyze_events(file_path):
    # Read the file
    with open(file_path, 'r') as f:
        lines = f.readlines()
    
    # Parse the events
    events = []
    for line in lines:
        parts = line.strip().split(',')
        if len(parts) >= 3:
            timestamp = int(parts[0])
            event_type = int(parts[2])
            events.append((timestamp, event_type))
    
    # Sort events by timestamp (just to be sure)
    events.sort(key=lambda x: x[0])
    
    # Process the events to find epochs
    epochs = []
    current_epoch = []
    
    for timestamp, event_type in events:
        current_epoch.append((timestamp, event_type))
        
        # When we find a termination event (99)
        if event_type == 99:
            # Make sure we have at least 7 events (6 regular + 1 termination)
            if len(current_epoch) >= 7:
                # Get the last 7 events (6 regular + 1 termination)
                relevant_events = current_epoch[-7:]
                
                # The timestamp of the 6th event from the end
                sixth_last_timestamp = relevant_events[0][0]
                
                # The timestamp of the termination event
                termination_timestamp = relevant_events[-1][0]
                print(f"Termination: {termination_timestamp}, 6th last: {sixth_last_timestamp}, diff: {termination_timestamp - sixth_last_timestamp}")
                # Calculate the time difference
                time_diff = termination_timestamp - sixth_last_timestamp
                
                # Store the event types and the time difference
                event_types = [e[1] for e in relevant_events[:-1]]  # The 6 events before termination
                epochs.append((event_types, time_diff))
            
            # Reset for the next epoch
            current_epoch = []
    
    return epochs

def create_visualizations(epochs):
    # Extract time differences
    time_diffs = [diff for _, diff in epochs]
    
    # Create a histogram of time differences
    fig1 = px.histogram(
        time_diffs, 
        nbins=50,
        title='Distribution of Epoch Lengths (Time between 6th event and termination)',
        labels={'value': 'Time Difference', 'count': 'Frequency'},
    )
    fig1.update_layout(xaxis_title="Time Difference (ms)", yaxis_title="Frequency")
    
    # Create a box plot
    fig2 = go.Figure()
    fig2.add_trace(go.Box(
        y=time_diffs,
        name='Epoch Lengths',
        boxpoints='all',
        jitter=0.3,
        pointpos=-1.8,
    ))
    fig2.update_layout(
        title='Box Plot of Epoch Lengths',
        yaxis_title='Time Difference (ms)'
    )
    
    # Calculate and display statistics
    stats = {
        'Mean': np.mean(time_diffs),
        'Median': np.median(time_diffs),
        'Std Dev': np.std(time_diffs),
        'Min': np.min(time_diffs),
        'Max': np.max(time_diffs),
        'Count': len(time_diffs)
    }
    
    print("Statistics of Epoch Lengths (Time Differences):")
    for stat, value in stats.items():
        print(f"{stat}: {value:.2f}")
    
    # Group by event types
    event_type_groups = defaultdict(list)
    for event_types, diff in epochs:
        # Convert the event types list to a tuple to use as a dictionary key
        event_types_tuple = tuple(event_types)
        event_type_groups[event_types_tuple].append(diff)
    
    # Prepare data for event type analysis
    event_type_data = []
    for event_types, diffs in event_type_groups.items():
        avg_diff = np.mean(diffs)
        count = len(diffs)
        event_type_data.append({
            'Event Types': '-'.join(map(str, event_types)),
            'Average Time Difference': avg_diff,
            'Count': count
        })
    
    # Create a DataFrame for event type analysis
    event_df = pd.DataFrame(event_type_data)
    event_df = event_df.sort_values('Count', ascending=False).head(10)  # Top 10 most common patterns
    
    # Create a bar chart for event type analysis
    fig3 = px.bar(
        event_df,
        x='Event Types',
        y='Average Time Difference',
        title='Average Epoch Length by Event Type Pattern (Top 10)',
        text='Count'
    )
    fig3.update_layout(
        xaxis_title="Event Type Pattern",
        yaxis_title="Average Time Difference (ms)"
    )
    
    return fig1, fig2, fig3, stats

def main(file_path):
    print(f"Analyzing file: {file_path}")
    epochs = analyze_events(file_path)
    print(f"Found {len(epochs)} epochs")
    
    histogram, boxplot, event_chart, stats = create_visualizations(epochs)
    
    # Save the visualizations
    histogram.write_html("epoch_length_histogram.html")
    boxplot.write_html("epoch_length_boxplot.html")
    event_chart.write_html("event_type_analysis.html")
    
    print("Analysis complete. Visualization files have been saved.")
    
    # Show the histogram inline if running in a notebook
    return histogram

if __name__ == "__main__":
    # Change this to the path of your file
    file_path = "events.csv"
    main(file_path)