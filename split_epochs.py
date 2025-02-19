"""
Module for splitting MNE Epochs objects into different classes for EEG analysis.
"""

def split_epochs_into_classes(epochs, class_definitions):
    """
    Split epochs into different classes based on index ranges or patterns.
    
    Parameters:
    -----------
    epochs : mne.Epochs
        The epochs object to split
    class_definitions : list of dict
        Each dictionary defines a class with the following keys:
        - 'name': str, the name of the class
        - 'selection': can be one of:
            * tuple (start, end): selects epochs from start to end (inclusive)
            * list [i1, i2, ...]: selects specific epoch indices
            * dict with 'start', 'end', 'step': selects every 'step' epoch from 'start' to 'end'
    
    Returns:
    --------
    dict
        A dictionary mapping class names to the corresponding epochs objects
    list
        A list of class labels for each epoch
    """
    if len(epochs) == 0:
        raise ValueError("No epochs to split")
    
    class_epochs = {}
    epoch_labels = [-1] * len(epochs)  # Initialize with -1 (unlabeled)
    
    for class_idx, class_def in enumerate(class_definitions):
        class_name = class_def['name']
        selection = class_def['selection']
        
        # Determine which epochs belong to this class
        if isinstance(selection, tuple) and len(selection) == 2:
            # Range selection: (start, end)
            start, end = selection
            indices = list(range(start, min(end + 1, len(epochs))))
        elif isinstance(selection, list):
            # Explicit list of indices
            indices = [i for i in selection if i < len(epochs)]
        elif isinstance(selection, dict) and all(k in selection for k in ['start', 'end', 'step']):
            # Every nth epoch in a range
            start = selection['start']
            end = min(selection['end'], len(epochs))
            step = selection['step']
            indices = list(range(start, end, step))
        else:
            raise ValueError(f"Invalid selection format for class '{class_name}'")
        
        # Create a new Epochs object for this class
        class_epochs[class_name] = epochs[indices]
        
        # Update epoch labels
        for idx in indices:
            if idx < len(epoch_labels):
                epoch_labels[idx] = class_idx
    
    return class_epochs, epoch_labels


def save_class_epochs(class_epochs, base_path, subject_id, session_id, task_id, run_id):
    """
    Save each class of epochs to a .npy file.
    
    Parameters:
    -----------
    class_epochs : dict
        Dictionary mapping class names to epochs objects
    base_path : str or Path
        Base directory to save the files
    subject_id, session_id, task_id, run_id : str
        Identifiers for the data
    
    Returns:
    --------
    dict
        Dictionary mapping class names to file paths
    """
    from pathlib import Path
    import numpy as np
    
    base_path = Path(base_path)
    base_path.mkdir(parents=True, exist_ok=True)
    
    file_paths = {}
    
    for class_name, epochs in class_epochs.items():
        # Get data as numpy array (epochs, channels, timepoints)
        data = epochs.get_data()
        
        # Create filename and save as .npy
        file_name = f"{subject_id}-{session_id}-{task_id}-{run_id}-{class_name}.npy"
        file_path = base_path / file_name
        np.save(file_path, data)
        
        file_paths[class_name] = file_path
        print(f"Saved {len(epochs)} epochs for class '{class_name}' to {file_path}")
        print(f"  - Data shape: {data.shape}")
    
    return file_paths


def print_class_distribution(epoch_labels, class_definitions):
    """
    Print the distribution of epochs across classes.
    
    Parameters:
    -----------
    epoch_labels : list
        List of class indices for each epoch
    class_definitions : list of dict
        The class definitions used to create the labels
    """
    import numpy as np
    
    class_names = [class_def['name'] for class_def in class_definitions]
    class_counts = np.bincount(np.array(epoch_labels) + 1)  # +1 to account for -1 labels
    
    print("\nEpoch distribution across classes:")
    print("-" * 35)
    
    # Print unlabeled epochs count if any
    if class_counts[0] > 0:
        print(f"Unlabeled: {class_counts[0]} epochs")
    
    # Print counts for each defined class
    for i, class_name in enumerate(class_names):
        idx = i + 1  # +1 because unlabeled is at index 0
        if idx < len(class_counts):
            print(f"{class_name}: {class_counts[idx]} epochs")
    
    # Print total
    print("-" * 35)
    print(f"Total: {sum(class_counts)} epochs")
    
    # Print overlap information if any
    total_assigned = sum(class_counts[1:])
    if total_assigned > len(epoch_labels):
        print(f"Note: {total_assigned - len(epoch_labels)} epochs are assigned to multiple classes")