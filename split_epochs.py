"""
Module for splitting MNE Epochs objects into different classes for EEG analysis.
"""

def split_epochs_into_classes(epochs, class_selections):
    """
    Split epochs into different classes based on provided selections.
    
    Parameters:
    -----------
    epochs : mne.Epochs
        The epochs object to split
    class_selections : dict
        Dictionary mapping class names to lists of epoch indices
    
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
    
    for class_idx, (class_name, indices) in enumerate(class_selections.items()):
        if not indices:  # Skip empty classes
            continue
        print(f"Setting class '{class_name}' with {len(indices)} epochs")
        print(f"  - Indices: {indices}")        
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


def print_class_distribution(epoch_labels, class_selections):
    """
    Print the distribution of epochs across classes.
    
    Parameters:
    -----------
    epoch_labels : list
        List of class indices for each epoch
    class_selections : dict
        Dictionary mapping class names to lists of epoch indices
    """
    import numpy as np
    
    # Get class names in order
    class_names = list(class_selections.keys())
    
    print("\nEpoch distribution across classes:")
    print("-" * 35)
    
    # Count epochs per class using the selections
    total_epochs = 0
    for class_idx, class_name in enumerate(class_names):
        indices = class_selections[class_name]
        count = len(indices)
        total_epochs += count
        print(f"{class_name}: {count} epochs")
    
    # Print total
    print("-" * 35)
    print(f"Total: {total_epochs} epochs")
    
    # Check for unlabeled epochs
    labeled_indices = set()
    for indices in class_selections.values():
        labeled_indices.update(indices)
    
    total_epochs_actual = len(epoch_labels)
    unlabeled = total_epochs_actual - len(labeled_indices)
    if unlabeled > 0:
        print(f"Warning: {unlabeled} epochs are unlabeled")
    
    # Check for overlaps
    all_indices = []
    for indices in class_selections.values():
        all_indices.extend(indices)
    
    if len(all_indices) > len(set(all_indices)):
        duplicates = len(all_indices) - len(set(all_indices))
        print(f"Note: {duplicates} epochs are assigned to multiple classes")