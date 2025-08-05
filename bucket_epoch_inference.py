import numpy as np
import mne
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
import pickle
from pathlib import Path
from scipy.linalg import fractional_matrix_power
from scipy.spatial.distance import cdist
from einops import rearrange
from einops.layers.torch import Rearrange
import warnings

# Import existing modules
from load_data import read_streams, create_raw_eeg, create_events
from preprocessing import ica_removal

warnings.filterwarnings('ignore')

# Standard 45 channels used by MIRepNet
MIREPNET_CHANNELS = [
    'Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'FC5', 'FC1', 'FC2', 'FC6',
    'T7', 'C3', 'Cz', 'C4', 'T8', 'CP5', 'CP1', 'CP2', 'CP6',
    'P7', 'P3', 'Pz', 'P4', 'P8', 'PO7', 'PO3', 'POz', 'PO4', 'PO8',
    'O1', 'Oz', 'O2', 'AF7', 'AF3', 'AF4', 'AF8', 'F1', 'F2', 'F5', 'F6',
    'FT7', 'FT8', 'C1', 'C2'
]

# Our channel names (63 channels)
OUR_CHANNELS = [
    "O1", "Oz", "O2", "PO7", "PO3", "POz", "PO4", "PO8",
    "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
    "TP9", "TP7", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
    "TP8", "TP10", "T7", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "T8", "FT7", "FC5", "FC3", "FC1", "FC2", "FC4", "FC6",
    "FT8", "FT10", "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8",
    "AF7", "AF3", "AF4", "AF8", "Fp1", "Fpz", "Fp2", "MGFP"
]

# Standard 10-20 electrode positions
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

# MIRepNet Model Components (exact copy from training script)
class PatchEmbedding(nn.Module):
    def __init__(self, embed_dim=128, num_channels=45):
        super().__init__()
        self.num_channels = num_channels
        self.embed_dim = embed_dim
        self.conv1 = nn.Conv2d(1, 64, kernel_size=(1, 25), stride=(1, 1))
        self.conv2 = nn.Conv2d(64, 128, kernel_size=(self.num_channels, 1), stride=(1, 1))
        self.bn = nn.BatchNorm2d(128)
        self.elu = nn.ELU()
        self.pool = nn.AvgPool2d(kernel_size=(1, 75), stride=(1, 15))
        self.dropout = nn.Dropout(0.5)
        self.projection = nn.Sequential(
            nn.Conv2d(128, embed_dim, (1, 1), stride=(1, 1)),
            Rearrange('b e (h) (w) -> b (h w) e'),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.bn(x)
        x = self.elu(x)
        x = self.pool(x)
        x = self.dropout(x)
        x = self.projection(x)
        return x

class MultiHeadAttention(nn.Module):
    def __init__(self, emb_size, num_heads, dropout):
        super().__init__()
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.keys = nn.Linear(emb_size, emb_size)
        self.queries = nn.Linear(emb_size, emb_size)
        self.values = nn.Linear(emb_size, emb_size)
        self.att_drop = nn.Dropout(dropout)
        self.projection = nn.Linear(emb_size, emb_size)

    def forward(self, x: Tensor, mask: Tensor = None) -> Tensor:
        queries = rearrange(self.queries(x), "b n (h d) -> b h n d", h=self.num_heads)
        keys = rearrange(self.keys(x), "b n (h d) -> b h n d", h=self.num_heads)
        values = rearrange(self.values(x), "b n (h d) -> b h n d", h=self.num_heads)
        energy = torch.einsum('bhqd, bhkd -> bhqk', queries, keys)
        if mask is not None:
            fill_value = torch.finfo(torch.float32).min
            energy.mask_fill(~mask, fill_value)
        scaling = self.emb_size ** (1 / 2)
        att = F.softmax(energy / scaling, dim=-1)
        att = self.att_drop(att)
        out = torch.einsum('bhal, bhlv -> bhav', att, values)
        out = rearrange(out, "b h n d -> b n (h d)")
        out = self.projection(out)
        return out

class ResidualAdd(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        res = x
        x = self.fn(x, **kwargs)
        x += res
        return x

class FeedForwardBlock(nn.Sequential):
    def __init__(self, emb_size, expansion, drop_p):
        super().__init__(
            nn.Linear(emb_size, expansion * emb_size),
            nn.GELU(),
            nn.Dropout(drop_p),
            nn.Linear(expansion * emb_size, emb_size),
        )

class TransformerEncoderBlock(nn.Sequential):
    def __init__(self, emb_size, num_heads=8, drop_p=0.5, forward_expansion=4, forward_drop_p=0.5):
        super().__init__(
            ResidualAdd(nn.Sequential(
                nn.LayerNorm(emb_size),
                MultiHeadAttention(emb_size, num_heads, drop_p),
                nn.Dropout(drop_p)
            )),
            ResidualAdd(nn.Sequential(
                nn.LayerNorm(emb_size),
                FeedForwardBlock(emb_size, expansion=forward_expansion, drop_p=forward_drop_p),
                nn.Dropout(drop_p)
            ))
        )

class TransformerEncoder(nn.Sequential):
    def __init__(self, depth, emb_size, dropout=0.6):
        super().__init__(*[TransformerEncoderBlock(emb_size, drop_p=dropout) for _ in range(depth)])

class MIRepNet(nn.Module):
    def __init__(self, emb_size=128, depth=6, n_classes=2, num_channels=45, pretrain_path=None):
        super().__init__()
        self.embedding = PatchEmbedding(embed_dim=emb_size, num_channels=num_channels)
        self.transformer = TransformerEncoder(depth, emb_size, dropout=0.5)
        self.clshead = nn.Linear(emb_size, n_classes)

    def forward(self, x):
        embedded = self.embedding(x)
        transformed = self.transformer(embedded)
        pooled = torch.mean(transformed, dim=1)
        cls_output = self.clshead(pooled)
        return pooled, cls_output

def add_bucket_events(events, sfreq=1000):
    """Add synthetic events for 3-second buckets working backwards from event 99"""
    
    print("Adding synthetic bucket events...")
    
    # Find events 98 (start) and 99 (end)
    start_events = events[events[:, 2] == 98]
    end_events = events[events[:, 2] == 99]
    
    print(f"Found {len(start_events)} start events (98) and {len(end_events)} end events (99)")
    
    new_events = []
    samples_per_bucket = int(3 * sfreq)  # 3000 samples for 3 seconds
    
    for i in range(min(len(start_events), len(end_events))):
        start_sample = start_events[i, 0]
        end_sample = end_events[i, 0]
        
        trial_duration_samples = end_sample - start_sample
        trial_duration_s = trial_duration_samples / sfreq
        
        print(f"\\nTrial {i+1}: Duration = {trial_duration_s:.2f}s ({trial_duration_samples} samples)")
        
        # Work backwards from end event (99) to create buckets
        bucket_id = 1001
        current_end = end_sample
        
        while True:
            current_start = current_end - samples_per_bucket
            
            # Stop if we would go past the start event (98)
            if current_start <= start_sample:
                print(f"  Bucket {bucket_id}: Would overlap with start event (98) - stopping")
                break
            
            # Add this bucket event at the end of the bucket (like event 99)
            new_events.append([current_end, 0, bucket_id])
            
            time_from_end = (end_sample - current_end) / sfreq
            print(f"  Bucket {bucket_id}: t={time_from_end:.1f}s to {time_from_end+3:.1f}s before trial end")
            
            # Move to next bucket
            current_end = current_start
            bucket_id += 1
    
    if new_events:
        new_events_array = np.array(new_events)
        all_events = np.concatenate([events, new_events_array])
        all_events = all_events[np.argsort(all_events[:, 0])]  # Sort by time
        
        print(f"\\nAdded {len(new_events)} bucket events")
        print(f"Bucket event codes: {sorted(set(new_events_array[:, 2]))}")
        
        return all_events
    else:
        print("No bucket events could be added")
        return events

def load_and_preprocess_with_buckets(subject_id, session_id="S001", task="inner", run_id="001"):
    """Load EEG data, add bucket events, and preprocess exactly like mine.py"""
    
    print(f"Loading and preprocessing EEG data for {subject_id} with bucket events...")
    print("=" * 70)
    
    # Step 1: Load streams
    eeg_stream, event_stream, eye_stream = read_streams(subject_id, session_id, task, run_id)
    raw_eeg = create_raw_eeg(eeg_stream)
    events = create_events(eeg_stream, event_stream)
    
    # Step 2: Add bucket events
    events_with_buckets = add_bucket_events(events, raw_eeg.info['sfreq'])
    
    # Step 3: Apply filters (exact same as mine.py)
    print("\\nApplying filters...")
    raw_eeg.filter(l_freq=0.5, h_freq=100, n_jobs=8)
    raw_eeg.notch_filter(freqs=[50], n_jobs=8)
    
    # Step 4: Apply ICA
    print("Applying ICA...")
    raw_eeg = ica_removal(raw_eeg, subject_id=subject_id)
    
    return raw_eeg, events_with_buckets

def extract_bucket_epochs(raw_eeg, events_with_buckets):
    """Extract epochs for each bucket event using standard MNE (exact mine.py style)"""
    
    print("\\nExtracting bucket epochs using standard MNE...")
    
    # Find all bucket events (1001, 1002, etc.)
    bucket_events = events_with_buckets[events_with_buckets[:, 2] >= 1001]
    unique_buckets = sorted(set(bucket_events[:, 2]))
    
    print(f"Found bucket events: {unique_buckets}")
    
    if len(bucket_events) == 0:
        print("No bucket events found!")
        return None, None
    
    # Create MNE epochs exactly like mine.py: tmin=-3, tmax=0 (3s before each bucket event)
    epochs = mne.Epochs(
        raw_eeg, 
        bucket_events,
        event_id={str(code): code for code in unique_buckets},
        tmin=-3.0,
        tmax=0.0,
        baseline=None,
        preload=True,
        reject=None  # No automatic rejection for now
    )
    
    print(f"Created epochs: {epochs}")
    print(f"Epoch shape: {epochs.get_data().shape}")
    
    return epochs, unique_buckets

def pad_missing_channels(x, target_channels, actual_channels):
    """Pad missing channels using spatial interpolation"""
    B, C, T = x.shape
    num_target = len(target_channels)
    
    existing_pos = np.array([CHANNEL_POSITIONS.get(ch, (0, 0)) for ch in actual_channels])
    target_pos = np.array([CHANNEL_POSITIONS.get(ch, (0, 0)) for ch in target_channels])
    
    W = np.zeros((num_target, C))
    for i, (target_ch, pos) in enumerate(zip(target_channels, target_pos)):
        if target_ch in actual_channels:
            src_idx = actual_channels.index(target_ch)
            W[i, src_idx] = 1.0
        else:
            dist = cdist([pos], existing_pos)[0]
            weights = 1 / (dist + 1e-6)
            weights /= weights.sum()
            W[i] = weights
    
    padded = np.zeros((B, num_target, T))
    for b in range(B):
        padded[b] = W @ x[b]
    
    return padded

def euclidean_alignment(x):
    """Apply Euclidean Alignment preprocessing"""
    cov = np.zeros((x.shape[0], x.shape[1], x.shape[1]))
    for i in range(x.shape[0]):
        cov[i] = np.cov(x[i])
    
    refEA = np.mean(cov, 0)
    sqrtRefEA = fractional_matrix_power(refEA, -0.5)
    
    XEA = np.zeros(x.shape)
    for i in range(x.shape[0]):
        XEA[i] = np.dot(sqrtRefEA, x[i])
    
    return XEA

def preprocess_data(X):
    """Preprocess data for MIRepNet - exact copy from training"""
    print(f"    Original data shape: {X.shape}")
    
    # Apply Euclidean Alignment
    X_processed = euclidean_alignment(X).astype(np.float32)
    
    # Map channels to MIRepNet standard
    X_mapped = pad_missing_channels(X_processed, MIREPNET_CHANNELS, OUR_CHANNELS)
    
    print(f"    Processed data shape: {X_mapped.shape}")
    return X_mapped

def load_model(model_path):
    """Load trained MiRepNet model"""
    print(f"Loading model from {model_path}...")
    
    try:
        with open(model_path, 'rb') as f:
            model_package = pickle.load(f)
        
        # Create model with correct architecture
        model = MIRepNet(
            emb_size=128,
            depth=4,
            n_classes=2,
            num_channels=45
        )
        
        model.load_state_dict(model_package['model_state_dict'])
        model.eval()
        
        print(f"Model loaded successfully!")
        print(f"  Reported Test Accuracy: {model_package.get('test_accuracy', 'N/A'):.3f}")
        print(f"  Scenario: {model_package.get('scenario', 'N/A')}")
        
        return model, model_package
        
    except Exception as e:
        print(f"Error loading model: {e}")
        return None, None

def predict_bucket_epochs(model, epochs, bucket_codes, device='cuda'):
    """Make predictions for each bucket and group by bucket code"""
    
    print(f"\\nMaking predictions for {len(epochs)} bucket epochs...")
    
    model = model.to(device)
    model.eval()
    
    # Get epoch data and events
    epoch_data = epochs.get_data()  # Shape: (n_epochs, n_channels, n_times)
    epoch_events = epochs.events
    
    # Preprocess all epochs
    epoch_data_processed = preprocess_data(epoch_data)
    epoch_tensor = torch.FloatTensor(epoch_data_processed).to(device)
    
    # Make predictions
    predictions = []
    probabilities = []
    
    with torch.no_grad():
        batch_size = 16
        n_batches = (len(epoch_tensor) + batch_size - 1) // batch_size
        
        for i in range(n_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, len(epoch_tensor))
            
            batch_data = epoch_tensor[start_idx:end_idx]
            _, outputs = model(batch_data)
            
            batch_probs = F.softmax(outputs, dim=1)
            batch_preds = torch.argmax(outputs, dim=1)
            
            predictions.extend(batch_preds.cpu().numpy())
            probabilities.extend(batch_probs.cpu().numpy())
    
    predictions = np.array(predictions)
    probabilities = np.array(probabilities)
    
    # Group results by bucket code
    bucket_results = {}
    
    for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
        bucket_code = epoch_events[i, 2]  # Event code
        
        if bucket_code not in bucket_results:
            bucket_results[bucket_code] = {
                'predictions': [],
                'probabilities': [],
                'selection_probs': []
            }
        
        bucket_results[bucket_code]['predictions'].append(pred)
        bucket_results[bucket_code]['probabilities'].append(prob)
        bucket_results[bucket_code]['selection_probs'].append(prob[1])  # Class 1 (selection) probability
    
    return bucket_results

def analyze_bucket_predictions(bucket_results):
    """Analyze and display bucket prediction statistics"""
    
    print(f"\\n{'='*70}")
    print("BUCKET PREDICTION ANALYSIS")
    print(f"{'='*70}")
    
    sorted_buckets = sorted(bucket_results.keys())
    
    for bucket_code in sorted_buckets:
        results = bucket_results[bucket_code]
        
        predictions = np.array(results['predictions'])
        selection_probs = np.array(results['selection_probs'])
        
        n_epochs = len(predictions)
        n_selection = np.sum(predictions == 1)
        n_search = np.sum(predictions == 0)
        selection_rate = n_selection / n_epochs * 100
        
        # Calculate time range for this bucket
        bucket_number = bucket_code - 1000  # 1001 -> 1, 1002 -> 2, etc.
        time_start = -(bucket_number * 3)  # -3, -6, -9, etc.
        time_end = time_start + 3
        
        print(f"\\nBucket {bucket_code} (t={time_start}s to {time_end}s before trial end):")
        print(f"  Epochs: {n_epochs}")
        print(f"  Predicted as Search (class 0): {n_search}")
        print(f"  Predicted as Selection (class 1): {n_selection}")
        print(f"  Selection rate: {selection_rate:.1f}%")
        print(f"  Mean selection probability: {np.mean(selection_probs):.3f} ± {np.std(selection_probs):.3f}")
        print(f"  Selection prob range: [{np.min(selection_probs):.3f}, {np.max(selection_probs):.3f}]")
    
    # Summary statistics
    print(f"\\n{'='*50}")
    print("TEMPORAL PATTERN SUMMARY")
    print(f"{'='*50}")
    
    for bucket_code in sorted_buckets:
        results = bucket_results[bucket_code]
        selection_probs = np.array(results['selection_probs'])
        bucket_number = bucket_code - 1000
        time_start = -(bucket_number * 3)
        time_end = time_start + 3
        
        print(f"t={time_start:2d}s to {time_end:2d}s: {np.mean(selection_probs):.3f} selection probability")

def main():
    """Run the complete bucket-based inference pipeline"""
    
    subject_id = "P003"
    
    print("MiRepNet Bucket-Based Inference Pipeline")
    print("=" * 70)
    print(f"Subject: {subject_id}")
    
    # Step 1: Load data and add bucket events
    raw_eeg, events_with_buckets = load_and_preprocess_with_buckets(subject_id)
    
    # Step 2: Extract epochs for each bucket
    epochs, bucket_codes = extract_bucket_epochs(raw_eeg, events_with_buckets)
    
    if epochs is None:
        print("Failed to extract bucket epochs")
        return
    
    # Step 3: Load trained model
    models_dir = Path("classification_models_mirepnet")
    model_candidates = list(models_dir.glob("*search_vs_selection*/mirepnet_model.pkl"))
    
    if not model_candidates:
        print("No search_vs_selection model found!")
        return
    
    model_path = model_candidates[0]
    model, model_package = load_model(model_path)
    
    if model is None:
        return
    
    # Step 4: Make predictions grouped by bucket
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    bucket_results = predict_bucket_epochs(model, epochs, bucket_codes, device)
    
    # Step 5: Analyze and display results
    analyze_bucket_predictions(bucket_results)
    
    print(f"\\n{'='*70}")
    print("BUCKET INFERENCE COMPLETED")
    print(f"{'='*70}")
    
    return bucket_results

if __name__ == "__main__":
    main()