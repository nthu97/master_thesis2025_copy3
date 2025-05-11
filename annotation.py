import mne
from pathlib import Path
import os

def mark_bad_epochs(epochs, subject_id=None, session_id=None, task_id=None, run_id=None, output_dir="preprocessed"):
    """
    Simple function to manually mark bad epochs using MNE's interactive plotter
    and save their indices to a CSV file.
    
    Parameters:
    -----------
    epochs : mne.Epochs
        The epochs to annotate
    subject_id, session_id, task_id, run_id : str, optional
        Subject and session identifiers to name the output file
    output_dir : str or Path
        Directory to save the output file
        
    Returns:
    --------
    bad_indices : list
        Indices of epochs marked as bad
    """
    # Build output file path
    if all([subject_id, session_id, task_id, run_id]):
        filename = f"{subject_id}-{session_id}-{task_id}-{run_id}_bad_epochs.csv"
    else:
        raise ValueError("Subject and session identifiers are required")
    
    output_file = Path(output_dir) / filename
    
    # Check if file already exists
    if output_file.exists():
        print(f"Found existing bad epochs file: {output_file}")
        with open(output_file, 'r') as f:
            try:
                bad_indices = [int(idx.strip()) for idx in f.readlines() if idx.strip()]
                print(f"Loaded {len(bad_indices)} bad epochs from file")
                return bad_indices
            except ValueError:
                print("Error reading existing file. Will create new annotation.")
    
    # Instructions
    print("\n=== EPOCH ANNOTATION INSTRUCTIONS ===")
    print("Left-click on epochs to mark/unmark as bad")
    print("Close the window when finished")
    print("=====================================\n")
    
    # Launch the interactive plot
    fig = epochs.plot(block=True)
    
    # Get indices of epochs marked as bad
    bad_indices = [i for i, e in enumerate(epochs.drop_log) if e]
    if not bad_indices:
        print("No epochs marked as bad.")
        return []
    # Ensure output directory exists
    output_file.parent.mkdir(exist_ok=True, parents=True)
    
    # Save as CSV with one index per line
    with open(output_file, 'w') as f:
        for idx in bad_indices:
            f.write(f"{idx}\n")
    
    print(f"Marked {len(bad_indices)} epochs as bad")
    print(f"Bad indices saved to {output_file}")
    
    return bad_indices