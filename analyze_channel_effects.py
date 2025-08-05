import numpy as np
from pathlib import Path
from scipy.spatial.distance import cdist

# From your test file
CHANNEL_POSITIONS = {
    'Fp1': (-0.3, 0.9), 'Fpz': (0.0, 0.9), 'Fp2': (0.3, 0.9),
    'F7': (-0.7, 0.6), 'F3': (-0.4, 0.6), 'Fz': (0.0, 0.6), 'F4': (0.4, 0.6), 'F8': (0.7, 0.6),
    'FC5': (-0.5, 0.4), 'FC1': (-0.2, 0.4), 'FCz': (0.0, 0.4), 'FC2': (0.2, 0.4), 'FC6': (0.5, 0.4),
    'T7': (-0.8, 0.0), 'C3': (-0.4, 0.0), 'Cz': (0.0, 0.0), 'C4': (0.4, 0.0), 'T8': (0.8, 0.0),
    'CP5': (-0.5, -0.4), 'CP1': (-0.2, -0.4), 'CPz': (0.0, -0.4), 'CP2': (0.2, -0.4), 'CP6': (0.5, -0.4),
    'P7': (-0.7, -0.6), 'P3': (-0.4, -0.6), 'Pz': (0.0, -0.6), 'P4': (0.4, -0.6), 'P8': (0.7, -0.6),
    'PO7': (-0.5, -0.8), 'PO3': (-0.2, -0.8), 'POz': (0.0, -0.8), 'PO4': (0.2, -0.8), 'PO8': (0.5, -0.8),
    'O1': (-0.3, -0.9), 'Oz': (0.0, -0.9), 'O2': (0.3, -0.9),
    'AF7': (-0.5, 0.8), 'AF3': (-0.2, 0.8), 'AF4': (0.2, 0.8), 'AF8': (0.5, 0.8),
    'FT7': (-0.7, 0.3), 'FT8': (0.7, 0.3), 'FT10': (0.8, 0.3),
    'TP7': (-0.7, -0.3), 'TP8': (0.7, -0.3), 'TP9': (-0.8, -0.3), 'TP10': (0.8, -0.3),
    'F1': (-0.2, 0.6), 'F2': (0.2, 0.6), 'F5': (-0.6, 0.6), 'F6': (0.6, 0.6),
    'C1': (-0.2, 0.0), 'C2': (0.2, 0.0), 'C5': (-0.6, 0.0), 'C6': (0.6, 0.0),
    'P1': (-0.2, -0.6), 'P2': (0.2, -0.6), 'P5': (-0.6, -0.6), 'P6': (0.6, -0.6),
    'MGFP': (0.0, 0.0)
}

OUR_CHANNELS = [
    "O1", "Oz", "O2", "PO7", "PO3", "POz", "PO4", "PO8",
    "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
    "TP9", "TP7", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
    "TP8", "TP10", "T7", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "T8", "FT7", "FC5", "FC3", "FC1", "FC2", "FC4", "FC6",
    "FT8", "FT10", "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8",
    "AF7", "AF3", "AF4", "AF8", "Fp1", "Fpz", "Fp2", "MGFP"
]

MIREPNET_CHANNELS = [
    'Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'FC5', 'FC1', 'FC2', 'FC6',
    'T7', 'C3', 'Cz', 'C4', 'T8', 'CP5', 'CP1', 'CP2', 'CP6',
    'P7', 'P3', 'Pz', 'P4', 'P8', 'PO7', 'PO3', 'POz', 'PO4', 'PO8',
    'O1', 'Oz', 'O2', 'AF7', 'AF3', 'AF4', 'AF8', 'F1', 'F2', 'F5', 'F6',
    'FT7', 'FT8', 'C1', 'C2'
]

def analyze_channel_interpolation():
    """Analyze how channel mapping creates cross-subject dependencies"""
    
    print("Channel Mapping Analysis")
    print("=" * 40)
    print(f"Original channels: {len(OUR_CHANNELS)}")
    print(f"Target channels: {len(MIREPNET_CHANNELS)}")
    
    # Find missing channels that need interpolation
    missing_channels = [ch for ch in MIREPNET_CHANNELS if ch not in OUR_CHANNELS]
    print(f"Missing channels requiring interpolation: {len(missing_channels)}")
    print(f"Missing: {missing_channels}")
    
    # Analyze interpolation weights
    existing_pos = np.array([CHANNEL_POSITIONS.get(ch, (0, 0)) for ch in OUR_CHANNELS])
    target_pos = np.array([CHANNEL_POSITIONS.get(ch, (0, 0)) for ch in MIREPNET_CHANNELS])
    
    print(f"\nInterpolation Analysis:")
    
    # Create interpolation weight matrix
    W = np.zeros((len(MIREPNET_CHANNELS), len(OUR_CHANNELS)))
    interpolated_channels = []
    
    for i, (target_ch, pos) in enumerate(zip(MIREPNET_CHANNELS, target_pos)):
        if target_ch in OUR_CHANNELS:
            src_idx = OUR_CHANNELS.index(target_ch)
            W[i, src_idx] = 1.0
        else:
            # This channel needs interpolation
            interpolated_channels.append(target_ch)
            dist = cdist([pos], existing_pos)[0]
            weights = 1 / (dist + 1e-6)
            weights /= weights.sum()
            W[i] = weights
            
            # Show which channels contribute most
            top_contributors = np.argsort(weights)[-3:][::-1]
            print(f"  {target_ch}: {OUR_CHANNELS[top_contributors[0]]}({weights[top_contributors[0]]:.3f}), "
                  f"{OUR_CHANNELS[top_contributors[1]]}({weights[top_contributors[1]]:.3f}), "
                  f"{OUR_CHANNELS[top_contributors[2]]}({weights[top_contributors[2]]:.3f})")
    
    print(f"\nTotal interpolated channels: {len(interpolated_channels)}")
    
    # The critical insight: this interpolation is learned from multi-subject data
    print(f"\nCRITICAL INSIGHT:")
    print(f"The spatial interpolation weights are computed based on electrode positions,")
    print(f"but the EFFECTIVENESS of this interpolation depends on cross-subject patterns.")
    print(f"When trained on multiple subjects, the model learns that interpolated channels")
    print(f"contain meaningful signal. But for individual subjects, these interpolated")
    print(f"channels may contain different noise/signal characteristics.")
    
    return W, interpolated_channels

def simulate_interpolation_effect():
    """Simulate how interpolation affects individual vs multi-subject data"""
    
    # Load some real data
    try:
        data_dir = Path("training_data") / "preprocessed_3s_ml_nobad" / "search_vs_selection"
        p005_search = np.load(data_dir / "P005-search-train.npy")
        p007_search = np.load(data_dir / "P007-search-train.npy")
        
        print(f"\nInterpolation Effect Simulation:")
        print(f"P005 data shape: {p005_search.shape}")
        print(f"P007 data shape: {p007_search.shape}")
        
        # Take a few samples
        sample_p005 = p005_search[:5]  # 5 trials
        sample_p007 = p007_search[:5]  # 5 trials
        combined = np.concatenate([sample_p005, sample_p007])
        
        # Apply channel interpolation (simplified version)
        existing_pos = np.array([CHANNEL_POSITIONS.get(ch, (0, 0)) for ch in OUR_CHANNELS])
        target_pos = np.array([CHANNEL_POSITIONS.get(ch, (0, 0)) for ch in MIREPNET_CHANNELS])
        
        # Create interpolation matrix
        W = np.zeros((len(MIREPNET_CHANNELS), len(OUR_CHANNELS)))
        for i, (target_ch, pos) in enumerate(zip(MIREPNET_CHANNELS, target_pos)):
            if target_ch in OUR_CHANNELS:
                src_idx = OUR_CHANNELS.index(target_ch)
                W[i, src_idx] = 1.0
            else:
                dist = cdist([pos], existing_pos)[0]
                weights = 1 / (dist + 1e-6)
                weights /= weights.sum()
                W[i] = weights
        
        # Apply interpolation
        def interpolate_data(data):
            B, C, T = data.shape
            interpolated = np.zeros((B, len(MIREPNET_CHANNELS), T))
            for b in range(B):
                interpolated[b] = W @ data[b]
            return interpolated
        
        p005_interp = interpolate_data(sample_p005)
        p007_interp = interpolate_data(sample_p007)
        combined_interp = interpolate_data(combined)
        
        # Compare interpolation effects
        print(f"\nInterpolation variance analysis:")
        print(f"P005 original var: {np.var(sample_p005, axis=(0,2)).mean():.6f}")
        print(f"P005 interpolated var: {np.var(p005_interp, axis=(0,2)).mean():.6f}")
        print(f"P007 original var: {np.var(sample_p007, axis=(0,2)).mean():.6f}")
        print(f"P007 interpolated var: {np.var(p007_interp, axis=(0,2)).mean():.6f}")
        print(f"Combined original var: {np.var(combined, axis=(0,2)).mean():.6f}")
        print(f"Combined interpolated var: {np.var(combined_interp, axis=(0,2)).mean():.6f}")
        
        # Check correlation between subjects after interpolation
        p005_flat = p005_interp.reshape(-1)
        p007_flat = p007_interp.reshape(-1)
        correlation = np.corrcoef(p005_flat, p007_flat)[0, 1]
        
        print(f"Cross-subject correlation after interpolation: {correlation:.4f}")
        
    except Exception as e:
        print(f"Could not load data for simulation: {e}")

if __name__ == "__main__":
    W, interpolated_channels = analyze_channel_interpolation()
    simulate_interpolation_effect()