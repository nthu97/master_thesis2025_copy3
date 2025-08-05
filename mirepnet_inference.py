import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
import pickle
from pathlib import Path
import matplotlib.pyplot as plt
from einops import rearrange
from einops.layers.torch import Rearrange
import warnings

warnings.filterwarnings('ignore')

# Standard 45 channels used by MIRepNet (must match training)
MIREPNET_CHANNELS = [
    'Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'FC5', 'FC1', 'FC2', 'FC6',
    'T7', 'C3', 'Cz', 'C4', 'T8', 'CP5', 'CP1', 'CP2', 'CP6',
    'P7', 'P3', 'Pz', 'P4', 'P8', 'PO7', 'PO3', 'POz', 'PO4', 'PO8',
    'O1', 'Oz', 'O2', 'AF7', 'AF3', 'AF4', 'AF8', 'F1', 'F2', 'F5', 'F6',
    'FT7', 'FT8', 'C1', 'C2'
]
OUR_CHANNELS = [
    "O1", "Oz", "O2", "PO7", "PO3", "POz", "PO4", "PO8",
    "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
    "TP9", "TP7", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
    "TP8", "TP10", "T7", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "T8", "FT7", "FC5", "FC3", "FC1", "FC2", "FC4", "FC6",
    "FT8", "FT10", "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8",
    "AF7", "AF3", "AF4", "AF8", "Fp1", "Fpz", "Fp2", "MGFP"
]
# MIRepNet Model Components (exact copy from classifier_mirepnet_comprehensive.py)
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
        x = x.unsqueeze(1)  # (B, 1, C, T)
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
        
        if pretrain_path and Path(pretrain_path).exists():
            self.init_from_pretrained(pretrain_path)

    def forward(self, x):
        embedded = self.embedding(x)
        transformed = self.transformer(embedded)
        pooled = torch.mean(transformed, dim=1)
        cls_output = self.clshead(pooled)
        return pooled, cls_output

    def init_from_pretrained(self, pretrained_path, freeze_encoder=False, strict=False):
        try:
            pretrained_dict = torch.load(pretrained_path, map_location='cpu')
            model_dict = self.state_dict()
            
            # Filter pretrained dict to match current model
            pretrained_dict = {k: v for k, v in pretrained_dict.items() 
                              if k in model_dict and v.shape == model_dict[k].shape}
            
            model_dict.update(pretrained_dict)
            self.load_state_dict(model_dict, strict=strict)
            
            if freeze_encoder:
                for name, param in self.named_parameters():
                    if 'embedding' in name or 'transformer' in name:
                        param.requires_grad = False
            
            print(f"    Loaded {len(pretrained_dict)}/{len(model_dict)} parameters from pretrained model")
        except Exception as e:
            print(f"    Warning: Could not load pretrained weights: {e}")

def load_mirepnet_model(model_path):
    """Load trained MiRepNet model from pickle file"""
    print(f"Loading MiRepNet model from {model_path}...")
    
    try:
        with open(model_path, 'rb') as f:
            model_package = pickle.load(f)
        
        # Extract model configuration
        model_config = model_package['model_config']
        model_state_dict = model_package['model_state_dict']
        
        # Create model with same configuration as training
        # Use the actual config from the trained model, not the stored config which may be incorrect
        model = MIRepNet(
            emb_size=128,  # From error: trained model has 128
            depth=4,       # From error: trained model has 4 layers
            n_classes=model_config.get('n_classes', 2),
            num_channels=model_config.get('num_channels', 45)
        )
        
        # Load trained weights
        model.load_state_dict(model_state_dict)
        model.eval()
        
        print(f"Model loaded successfully!")
        print(f"  Test Accuracy: {model_package.get('test_accuracy', 'N/A'):.3f}")
        print(f"  Balanced Accuracy: {model_package.get('balanced_accuracy', 'N/A'):.3f}")
        print(f"  Dataset: {model_package.get('dataset', 'N/A')}")
        print(f"  Scenario: {model_package.get('scenario', 'N/A')}")
        
        return model, model_package
        
    except Exception as e:
        print(f"Error loading model: {e}")
        return None, None

def load_raw_chunks(subject_id, data_dir="mirepnet_test_data"):
    """Load raw chunks and timing information"""
    data_path = Path(data_dir)
    
    chunks_file = data_path / f"{subject_id}_raw_chunks.npy"
    timing_file = data_path / f"{subject_id}_chunk_timing.npy"
    
    if not chunks_file.exists() or not timing_file.exists():
        print(f"Raw data files not found for {subject_id} in {data_dir}")
        print("Please run parse_variable_epochs.py first!")
        return None, None
    
    # Load raw chunks
    chunks = np.load(chunks_file)
    
    # Load timing information
    timing_info = np.load(timing_file, allow_pickle=True).item()
    
    print(f"Loaded {len(chunks)} raw chunks from {chunks_file}")
    print(f"Chunks shape: {chunks.shape}")
    print(f"Chunk duration: {timing_info['chunk_duration']}s")
    
    return chunks, timing_info

def preprocess_data(X, y=None):
    """Preprocess data for MIRepNet - EXACT COPY from classifier_mirepnet_comprehensive.py"""
    print(f"    Original data shape: {X.shape}")
    
    # Normalize labels if provided
    if y is not None:
        from sklearn import preprocessing
        le = preprocessing.LabelEncoder()
        y_processed = le.fit_transform(y)
    else:
        y_processed = None
    
    # Apply Euclidean Alignment
    X_processed = euclidean_alignment(X).astype(np.float32)
    
    # Map channels to MIRepNet standard
    X_mapped = pad_missing_channels(X_processed, MIREPNET_CHANNELS, OUR_CHANNELS)
    
    print(f"    Processed data shape: {X_mapped.shape}")
    return X_mapped, y_processed

def euclidean_alignment(x):
    """Apply Euclidean Alignment preprocessing - EXACT COPY from classifier_mirepnet_comprehensive.py"""
    from scipy.linalg import fractional_matrix_power
    
    cov = np.zeros((x.shape[0], x.shape[1], x.shape[1]))
    for i in range(x.shape[0]):
        cov[i] = np.cov(x[i])
    
    refEA = np.mean(cov, 0)
    sqrtRefEA = fractional_matrix_power(refEA, -0.5)
    
    XEA = np.zeros(x.shape)
    for i in range(x.shape[0]):
        XEA[i] = np.dot(sqrtRefEA, x[i])
    
    return XEA

def pad_missing_channels(x, target_channels, actual_channels):
    """Pad missing channels using spatial interpolation - EXACT COPY from classifier_mirepnet_comprehensive.py"""
    from scipy.spatial.distance import cdist
    
    B, C, T = x.shape
    num_target = len(target_channels)
    
    # Standard 10-20 electrode positions (approximate coordinates)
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
        'MGFP': (0.0, 0.0)  # Reference channel
    }
    
    # Our channel names (63 channels)
    OUR_CHANNELS_LOCAL = [
        "O1", "Oz", "O2", "PO7", "PO3", "POz", "PO4", "PO8",
        "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
        "TP9", "TP7", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
        "TP8", "TP10", "T7", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
        "T8", "FT7", "FC5", "FC3", "FC1", "FC2", "FC4", "FC6",
        "FT8", "FT10", "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8",
        "AF7", "AF3", "AF4", "AF8", "Fp1", "Fpz", "Fp2", "MGFP"
    ]
    
    # Get positions for existing channels
    existing_pos = np.array([CHANNEL_POSITIONS.get(ch, (0, 0)) for ch in OUR_CHANNELS_LOCAL])
    target_pos = np.array([CHANNEL_POSITIONS.get(ch, (0, 0)) for ch in target_channels])
    
    # Create interpolation weight matrix
    W = np.zeros((num_target, C))
    for i, (target_ch, pos) in enumerate(zip(target_channels, target_pos)):
        if target_ch in OUR_CHANNELS_LOCAL:
            src_idx = OUR_CHANNELS_LOCAL.index(target_ch)
            W[i, src_idx] = 1.0
        else:
            # Spatial interpolation based on distances
            dist = cdist([pos], existing_pos)[0]
            weights = 1 / (dist + 1e-6)
            weights /= weights.sum()
            W[i] = weights
    
    # Apply interpolation
    padded = np.zeros((B, num_target, T))
    for b in range(B):
        padded[b] = W @ x[b]
    
    return padded

def run_inference(model, chunks, device='cuda'):
    """Run MiRepNet inference on processed chunks"""
    print(f"Running inference on {len(chunks)} chunks...")
    
    model = model.to(device)
    model.eval()
    
    # Convert to torch tensor
    chunks_tensor = torch.FloatTensor(chunks).to(device)
    
    predictions = []
    probabilities = []
    
    # Process in batches to avoid memory issues
    batch_size = 16
    n_batches = (len(chunks) + batch_size - 1) // batch_size
    
    with torch.no_grad():
        for i in range(n_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, len(chunks))
            
            batch_chunks = chunks_tensor[start_idx:end_idx]
            
            # Forward pass
            _, outputs = model(batch_chunks)
            
            # Get predictions and probabilities
            batch_probs = F.softmax(outputs, dim=1)
            batch_preds = torch.argmax(outputs, dim=1)
            
            predictions.extend(batch_preds.cpu().numpy())
            probabilities.extend(batch_probs.cpu().numpy())
    
    predictions = np.array(predictions)
    probabilities = np.array(probabilities)
    
    print(f"Inference completed!")
    return predictions, probabilities

def display_results(predictions, probabilities, timing_info):
    """Display inference results in a readable format"""
    chunk_times = timing_info['chunk_times']
    chunk_mapping = timing_info['epochs_info']
    
    print("\nMiRepNet Inference Results:")
    print("=" * 80)
    print("Chunk | Epoch | Time (s)  | Prediction | Search Prob | Selection Prob | Confidence")
    print("-" * 80)
    
    for i in range(len(predictions)):
        pred_label = "Selection" if predictions[i] == 1 else "Search"
        search_prob = probabilities[i, 0]
        selection_prob = probabilities[i, 1]
        confidence = max(search_prob, selection_prob)
        
        # Get epoch information
        epoch_idx = chunk_mapping[i]['epoch_idx']
        start_time, end_time = chunk_times[i]
        
        indicator = " ***" if predictions[i] == 1 else ""
        print(f"{i:5d} | {epoch_idx+1:5d} | {start_time:4.1f}-{end_time:4.1f} | "
              f"{pred_label:10s} | {search_prob:11.3f} | {selection_prob:12.3f} | "
              f"{confidence:10.3f}{indicator}")
        
        # Add separator between epochs
        if i < len(predictions) - 1 and chunk_mapping[i]['epoch_idx'] != chunk_mapping[i+1]['epoch_idx']:
            print("-" * 80)
    
    # Summary statistics
    n_selection = np.sum(predictions)
    n_search = len(predictions) - n_selection
    print("-" * 80)
    print(f"Overall Summary: {n_search} Search, {n_selection} Selection")
    print(f"Percentage: {n_search/len(predictions)*100:.1f}% Search, {n_selection/len(predictions)*100:.1f}% Selection")
    
    # Per-epoch summary
    epoch_summaries = {}
    for i, mapping in enumerate(chunk_mapping):
        epoch_idx = mapping['epoch_idx']
        if epoch_idx not in epoch_summaries:
            epoch_summaries[epoch_idx] = {
                'chunks': [],
                'predictions': [],
                'epoch_info': mapping['epoch_info']
            }
        epoch_summaries[epoch_idx]['chunks'].append(i)
        epoch_summaries[epoch_idx]['predictions'].append(predictions[i])
    
    print("\nPer-Epoch Summary:")
    print("-" * 70)
    print("Epoch | Duration (s) | Chunks | Selection | Selection % | Expected")
    print("-" * 70)
    
    for epoch_idx in sorted(epoch_summaries.keys()):
        summary = epoch_summaries[epoch_idx]
        n_chunks = len(summary['chunks'])
        n_selection_epoch = np.sum(summary['predictions'])
        duration = summary['epoch_info']['duration_seconds']
        selection_pct = n_selection_epoch / n_chunks * 100 if n_chunks > 0 else 0
        
        # Assume last 2 epochs are "selection" trials (adjust as needed)
        n_epochs = len(epoch_summaries)
        expected = "SELECTION" if epoch_idx >= (n_epochs - 2) else "SEARCH"
        
        print(f"{epoch_idx+1:5d} | {duration:11.1f} | {n_chunks:6d} | "
              f"{n_selection_epoch:9d} | {selection_pct:11.1f} | {expected:8s}")

def visualize_results(predictions, probabilities, timing_info, subject_id):
    """Create visualization of continuous classification results"""
    chunk_times = timing_info['chunk_times']
    chunk_mapping = timing_info['epochs_info']
    
    if len(predictions) == 0:
        return
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10), sharex=True)
    
    # Time points for x-axis (center of each chunk)
    time_centers = [(start + end) / 2 for start, end in chunk_times]
    chunk_duration = timing_info['chunk_duration']
    
    # Colors based on epoch
    n_epochs = max(m['epoch_idx'] for m in chunk_mapping) + 1
    epoch_colors = plt.cm.Set3(np.linspace(0, 1, n_epochs))
    
    # Top plot: Binary predictions with epoch backgrounds
    colors = [epoch_colors[chunk_mapping[i]['epoch_idx']] for i in range(len(predictions))]
    pred_colors = ['blue' if p == 0 else 'red' for p in predictions]
    
    bars = ax1.bar(time_centers, predictions, width=chunk_duration*0.8, 
                   color=pred_colors, alpha=0.7, edgecolor='black')
    ax1.set_ylabel('Prediction')
    ax1.set_ylim(-0.1, 1.1)
    ax1.set_yticks([0, 1])
    ax1.set_yticklabels(['Search', 'Selection'])
    ax1.set_title(f'MiRepNet Continuous Classification - Subject {subject_id}')
    ax1.grid(True, alpha=0.3)
    
    # Add epoch boundaries
    epoch_boundaries = []
    for i in range(1, len(chunk_mapping)):
        if chunk_mapping[i]['epoch_idx'] != chunk_mapping[i-1]['epoch_idx']:
            epoch_boundaries.append(time_centers[i] - chunk_duration/2)
    
    for boundary in epoch_boundaries:
        ax1.axvline(x=boundary, color='gray', linestyle='--', alpha=0.7)
        ax2.axvline(x=boundary, color='gray', linestyle='--', alpha=0.7)
    
    # Bottom plot: Probabilities
    ax2.plot(time_centers, probabilities[:, 0], 'b-o', label='Search Probability', 
             linewidth=2, markersize=4)
    ax2.plot(time_centers, probabilities[:, 1], 'r-o', label='Selection Probability', 
             linewidth=2, markersize=4)
    ax2.axhline(y=0.5, color='k', linestyle='--', alpha=0.5)
    ax2.set_xlabel('Time (seconds)')
    ax2.set_ylabel('Probability')
    ax2.set_ylim(0, 1)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_title('Classification Probabilities')
    
    # Add epoch labels
    epoch_centers = {}
    for i, mapping in enumerate(chunk_mapping):
        epoch_idx = mapping['epoch_idx']
        if epoch_idx not in epoch_centers:
            epoch_centers[epoch_idx] = []
        epoch_centers[epoch_idx].append(time_centers[i])
    
    for epoch_idx, centers in epoch_centers.items():
        center_time = np.mean(centers)
        ax1.text(center_time, 0.5, f'E{epoch_idx+1}', ha='center', va='center',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor=epoch_colors[epoch_idx], alpha=0.8))
    
    plt.tight_layout()
    
    # Save plot
    plot_filename = f'mirepnet_inference_{subject_id}.png'
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    print(f"\nVisualization saved as: {plot_filename}")
    # plt.show()

def main(subject_id, model_path=None, data_dir="mirepnet_test_data"):
    """Main inference pipeline"""
    print(f"MiRepNet Inference Pipeline for Subject {subject_id}")
    print("=" * 70)
    
    # Determine model path if not provided
    if model_path is None:
        # Look for trained models in classification_models_mirepnet directory
        models_dir = Path("classification_models_mirepnet")
        if models_dir.exists():
            # Look for search_vs_selection scenario first as requested
            model_candidates = list(models_dir.glob("*search_vs_selection*/mirepnet_model.pkl"))
            if not model_candidates:
                # Fallback to any available model
                model_candidates = list(models_dir.glob("*/mirepnet_model.pkl"))
            
            if model_candidates:
                model_path = model_candidates[0]
                print(f"Using model: {model_path}")
            else:
                print("No trained MiRepNet model found!")
                print("Please run classifier_mirepnet_comprehensive.py first.")
                return
        else:
            print("No models directory found!")
            print("Please run classifier_mirepnet_comprehensive.py first.")
            return
    
    # Check device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Step 1: Load trained model
    model, model_package = load_mirepnet_model(model_path)
    if model is None:
        return
    
    # Step 2: Load raw chunks
    chunks, timing_info = load_raw_chunks(subject_id, data_dir)
    if chunks is None:
        return
    
    # Step 3: Preprocess chunks exactly as in training
    print("Preprocessing chunks with exact training pipeline...")
    chunks_processed, _ = preprocess_data(chunks)
    print(f"Final preprocessed shape: {chunks_processed.shape}")
    
    # Step 4: Run inference
    predictions, probabilities = run_inference(model, chunks_processed, device)
    
    # Step 5: Display results
    display_results(predictions, probabilities, timing_info)
    
    # Step 6: Create visualization
    visualize_results(predictions, probabilities, timing_info, subject_id)
    
    print(f"\n{'='*70}")
    print("MIREPNET INFERENCE COMPLETED")
    print(f"{'='*70}")
    
    return predictions, probabilities, timing_info

# Example usage
if __name__ == "__main__":
    # Run inference on preprocessed data
    subject_id = "P006"  # Change this to match the subject from parse_variable_epochs.py
    
    # Run inference
    results = main(subject_id)
    
    if results:
        predictions, probabilities, timing_info = results
        print(f"\nInference completed for {subject_id}")
        print(f"Processed {len(predictions)} chunks across {len(set(m['epoch_idx'] for m in timing_info['epochs_info']))} epochs")
    else:
        print(f"Inference failed for {subject_id}")