import mne
from pathlib import Path

def mark_bad_epochs(epochs, output_file='bad_epochs_indices.csv'):
    """
    Simple function to manually mark bad epochs using MNE's interactive plotter
    and save their indices to a CSV file.
    
    Parameters:
    -----------
    epochs : mne.Epochs
        The epochs to annotate
    output_file : str or Path
        Path to save the bad indices as CSV
        
    Returns:
    --------
    bad_indices : list
        Indices of epochs marked as bad
    """
    # Instructions
    print("\n=== EPOCH ANNOTATION INSTRUCTIONS ===")
    print("Left-click on epochs to mark/unmark as bad")
    print("Close the window when finished")
    print("=====================================\n")
    
    # Launch the interactive plot
    fig = epochs.plot(block=True)
    bad_indices = [i for i, e in enumerate(epochs.drop_log) if e]
    # Get indices of epochs marked as bad
    # bad_indices = list(epochs.drop_log.index(('USER',)))
    
    # Save the indices to CSV file
    output_file = Path(output_file)
    output_file.parent.mkdir(exist_ok=True, parents=True)
    
    # Save as CSV (comma-separated values)
    with open(output_file, 'w') as f:
        f.write(','.join(str(idx) for idx in bad_indices))    
    print(f"Marked {len(bad_indices)} epochs as bad")
    print(f"Bad indices saved to {output_file}")
    
    return bad_indices