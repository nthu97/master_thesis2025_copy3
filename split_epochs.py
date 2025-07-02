"""
Module for splitting MNE Epochs objects into different classes for EEG analysis.
"""
import numpy as np

def split_epochs_into_classes(epochs, class_selections):
    """
    Split epochs into different classes based on provided selections.
    Now handles both event types (99 and 800) and creates a 'clean' class.
    
    Parameters:
    -----------
    epochs : mne.Epochs
        The epochs object to split (contains both 99 and 800 events)
    class_selections : dict
        Dictionary mapping class names to lists of epoch indices (for 99 events only)
    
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
    
    # First, handle random windows (from 800 events)
    # random_mask = epochs.events[:, 2] == 800
    # if np.any(random_mask):
    #     random_indices = np.where(random_mask)[0]
    #     class_epochs['random'] = epochs[random_indices]
    #     print(f"Setting class 'random' with {len(random_indices)} epochs")
    #     print(f"  - Indices: {random_indices.tolist()}")
        
    #     # Update epoch labels for random class
    #     for idx in random_indices:
    #         epoch_labels[idx] = len(class_selections)  # Use next available class index
    
    # Then handle task events (from 99 events) using class_selections
    task_mask = epochs.events[:, 2] == 200
    if np.any(task_mask):
        task_indices = np.where(task_mask)[0]
        
        for class_idx, (class_name, selection_indices) in enumerate(class_selections.items()):
            if not selection_indices:  # Skip empty classes
                continue
            
            # Map selection indices to actual epoch indices (only for task events)
            actual_indices = []
            for sel_idx in selection_indices:
                if sel_idx < len(task_indices):
                    actual_indices.append(task_indices[sel_idx])
            
            if actual_indices:
                print(f"Setting class '{class_name}' with {len(actual_indices)} epochs")
                print(f"  - Selection indices: {selection_indices}")
                print(f"  - Actual epoch indices: {actual_indices}")
                
                # Create a new Epochs object for this class
                class_epochs[class_name] = epochs[actual_indices]
                
                # Update epoch labels
                for idx in actual_indices:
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