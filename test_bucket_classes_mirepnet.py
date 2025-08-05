"""
Test MiRepNet model on P003 bucket classes.
Modified version of test_mirepnet_model.py for bucket data.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
import pickle
from pathlib import Path
from scipy.linalg import fractional_matrix_power
from scipy.spatial.distance import cdist
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix
from einops import rearrange
from einops.layers.torch import Rearrange
import warnings

warnings.filterwarnings('ignore')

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

# MIRepNet Model Components (exact copy)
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
                FeedForwardBlock(emb_size, expansion=forward_expansion, drop_p=drop_p),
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

def preprocess_data(X, y):
    """Preprocess data for MIRepNet - exact copy from training"""
    print(f"    Original data shape: {X.shape}")
    
    from sklearn import preprocessing
    le = preprocessing.LabelEncoder()
    y_processed = le.fit_transform(y)
    
    X_processed = euclidean_alignment(X).astype(np.float32)
    X_mapped = pad_missing_channels(X_processed, MIREPNET_CHANNELS, OUR_CHANNELS)
    
    print(f"    Processed data shape: {X_mapped.shape}")
    return X_mapped, y_processed

def load_bucket_class_data(bucket_class):
    """Load data for a specific bucket class from training_data directory"""
    print(f"Loading bucket class: {bucket_class}")
    
    # Use the training_data directory structure created by bucket_training_split.py
    data_dir = Path("training_data/preprocessed_3s_bucket_P003/bucket_analysis")
    
    # Load test data (all data was put into test files)
    class_file = data_dir / f"P003-{bucket_class}-test.npy"
    
    if not class_file.exists():
        print(f"Class file not found: {class_file}")
        print(f"Available files: {list(data_dir.glob('*.npy'))}")
        return None
    
    class_data = np.load(class_file)
    print(f"  Loaded {bucket_class}: {class_data.shape}")
    
    return class_data

def load_model(model_path):
    """Load trained model"""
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

def test_bucket_class(model, bucket_class, device='cuda'):
    """Test model on a specific bucket class"""
    
    # Load bucket class data
    class_data = load_bucket_class_data(bucket_class)
    if class_data is None:
        return None, None, None
    
    # Create labels (all epochs are from inner speech trials)
    # Based on the model: Class 0 = Selection, Class 1 = Search
    # Inner speech should be predicted as Selection (class 0)
    y_labels = np.zeros(len(class_data))  # All should be Selection
    
    # Preprocess data
    X_processed, y_processed = preprocess_data(class_data, y_labels)
    
    model = model.to(device)
    model.eval()
    
    # Convert to tensors
    X_tensor = torch.FloatTensor(X_processed).to(device)
    
    predictions = []
    probabilities = []
    
    # Process in batches
    batch_size = 16
    n_batches = (len(X_tensor) + batch_size - 1) // batch_size
    
    with torch.no_grad():
        for i in range(n_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, len(X_tensor))
            
            batch_X = X_tensor[start_idx:end_idx]
            
            # Forward pass
            _, outputs = model(batch_X)
            
            # Get predictions and probabilities
            batch_probs = F.softmax(outputs, dim=1)
            batch_preds = torch.argmax(outputs, dim=1)
            
            predictions.extend(batch_preds.cpu().numpy())
            probabilities.extend(batch_probs.cpu().numpy())
    
    predictions = np.array(predictions)
    probabilities = np.array(probabilities)
    
    # Calculate results
    n_predicted_search = np.sum(predictions == 1)
    n_predicted_selection = np.sum(predictions == 0) 
    selection_rate = n_predicted_selection / len(predictions) * 100
    
    return predictions, probabilities, selection_rate

def main():
    print("Testing MiRepNet Model on P003 Bucket Classes")
    print("=" * 60)
    
    # Check device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load the trained search_vs_selection model
    models_dir = Path("classification_models_mirepnet")
    model_candidates = list(models_dir.glob("*search_vs_selection*/mirepnet_model.pkl"))
    
    if not model_candidates:
        print("No search_vs_selection model found!")
        return
    
    model_path = model_candidates[0]
    print(f"Using model: {model_path}")
    
    # Load model
    model, model_package = load_model(model_path)
    if model is None:
        return
    
    # Check what bucket classes are available from training_data directory
    data_dir = Path("training_data/preprocessed_3s_bucket_P003/bucket_analysis")
    if not data_dir.exists():
        print(f"Training data directory not found: {data_dir}")
        print("Run bucket_training_split.py first to create training data structure")
        return
    
    # Find bucket class files  
    bucket_files = list(data_dir.glob("*bucket_*-test.npy"))
    bucket_classes = []
    
    for file in bucket_files:
        # Extract bucket class name from filename
        # e.g., "P003-bucket_1001-test.npy" -> "bucket_1001"
        parts = file.stem.split('-')
        bucket_class = parts[1]  # Second part is bucket_XXXX
        bucket_classes.append(bucket_class)
    
    bucket_classes = sorted(bucket_classes)  # Sort to get chronological order
    
    if not bucket_classes:
        print("No bucket classes found!")
        print("Available files:", list(classes_dir.glob("*.npy")))
        return
    
    print(f"Found bucket classes: {bucket_classes}")
    
    # Test each bucket class
    print(f"\n{'='*60}")
    print("TESTING BUCKET CLASSES")
    print(f"{'='*60}")
    
    results = {}
    
    for bucket_class in bucket_classes:
        print(f"\n--- Testing {bucket_class} ---")
        
        predictions, probabilities, selection_rate = test_bucket_class(model, bucket_class, device)
        
        if predictions is not None:
            # Extract bucket number for time calculation
            bucket_num = int(bucket_class.split('_')[1]) - 1000  # 1001 -> 1, 1002 -> 2
            time_end = -(bucket_num - 1) * 3  # 1001: -0s, 1002: -3s, 1003: -6s
            time_start = time_end - 3
            
            print(f"  Time window: {time_start}s to {time_end}s before trial end")
            print(f"  Epochs tested: {len(predictions)}")
            print(f"  Predicted as Search (class 1): {np.sum(predictions == 1)}")
            print(f"  Predicted as Selection (class 0): {np.sum(predictions == 0)}")
            print(f"  Selection rate: {selection_rate:.1f}%")
            
            # Show probability statistics
            selection_probs = probabilities[:, 0]  # Class 0 probabilities
            print(f"  Selection probability: mean={np.mean(selection_probs):.3f} ± {np.std(selection_probs):.3f}")
            
            results[bucket_class] = {
                'selection_rate': selection_rate,
                'n_epochs': len(predictions),
                'time_start': time_start,
                'time_end': time_end,
                'mean_selection_prob': np.mean(selection_probs)
            }
        else:
            print(f"  Failed to load data for {bucket_class}")
    
    # Summary
    print(f"\n{'='*60}")
    print("TEMPORAL PATTERN SUMMARY")
    print(f"{'='*60}")
    
    if results:
        print("Time window -> Selection rate:")
        sorted_results = sorted(results.items(), key=lambda x: x[1]['time_start'])
        
        for bucket_class, data in sorted_results:
            print(f"  t={data['time_start']:2d}s to {data['time_end']:2d}s: {data['selection_rate']:5.1f}% selection")
        
        print(f"\nPattern analysis:")
        selection_rates = [data['selection_rate'] for _, data in sorted_results]
        
        if len(selection_rates) > 1:
            if selection_rates[0] > selection_rates[-1]:
                print("  ✓ Selection rate decreases going backward in time (expected pattern)")
            else:
                print("  ? Selection rate increases going backward in time (unexpected)")
        
        print(f"\nTotal bucket classes tested: {len(results)}")
    else:
        print("No results to display")

if __name__ == "__main__":
    main()