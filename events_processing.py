import pandas as pd

def filter_events(input_file, output_file=None):
    """
    Filter the events file to only keep the 6 events before each termination event (99)
    and mark them as event type 200.
    
    Args:
        input_file (str): Path to the original events CSV file
        output_file (str, optional): Path to save the filtered events. 
                                    If None, will overwrite the input file.
    """
    # If no output file specified, overwrite the input file
    if output_file is None:
        output_file = input_file
    
    # Read the file
    with open(input_file, 'r') as f:
        lines = f.readlines()
    
    # Parse the events
    all_events = []
    for line in lines:
        parts = line.strip().split(',')
        if len(parts) >= 3:
            timestamp = int(parts[0])
            # Keep all parts of the event data
            event_data = parts.copy()
            event_type = int(parts[2])
            all_events.append((timestamp, event_type, event_data))
    
    # Sort events by timestamp (just to be sure)
    all_events.sort(key=lambda x: x[0])
    
    # Find the events to keep (6 events before each termination)
    events_to_keep = []
    current_epoch = []
    
    for timestamp, event_type, event_data in all_events:
        current_epoch.append((timestamp, event_type, event_data))
        
        # When we find a termination event (99)
        if event_type == 99:
            # Make sure we have at least 7 events (6 regular + 1 termination)
            if len(current_epoch) >= 7:
                # Get the 6 events before termination
                relevant_events = current_epoch[-7:-1]  # Exclude the termination event
                
                # Add these events to our keep list
                for _, _, event_data in relevant_events:
                    # Change the event type to 200
                    event_data[2] = "200"
                    events_to_keep.append(','.join(event_data))
            
            # Reset for the next epoch
            current_epoch = []
    
    # Write the filtered events to the output file
    with open(output_file, 'w') as f:
        for event_line in events_to_keep:
            f.write(event_line + '\n')
    
    print(f"Filtered events saved to {output_file}")
    print(f"Kept {len(events_to_keep)} events (6 events before each termination)")

if __name__ == "__main__":
    # Change this to the path of your file
    input_file = "events.csv"
    
    # To create a new file instead of overwriting, uncomment the line below
    # output_file = "filtered_events.csv"
    # filter_events(input_file, output_file)
    
    # This will overwrite the input file
    filter_events(input_file, output_file="filtered_events.csv")