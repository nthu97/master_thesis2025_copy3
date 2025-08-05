import numpy as np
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

def load_training_data(subject_id, scenario="search_vs_selection"):
    """Load the actual training data from preprocessed_3s_ml_nobad"""
    
    print(f"Loading training data for {subject_id} ({scenario})...")
    
    data_dir = Path("training_data") / "preprocessed_3s_ml_nobad" / scenario
    
    if not data_dir.exists():
        print(f"Training data directory not found: {data_dir}")
        return None, None
    
    try:
        if scenario == "search_vs_selection":
            search_train = np.load(data_dir / f"{subject_id}-search-train.npy")
            search_test = np.load(data_dir / f"{subject_id}-search-test.npy")
            selection_train = np.load(data_dir / f"{subject_id}-selection-train.npy")
            selection_test = np.load(data_dir / f"{subject_id}-selection-test.npy")
            
            # Combine train and test for each class
            search_all = np.concatenate([search_train, search_test])
            selection_all = np.concatenate([selection_train, selection_test])
            
            print(f"Loaded training data:")
            print(f"  Search epochs: {search_all.shape}")
            print(f"  Selection epochs: {selection_all.shape}")
            
            return search_all, selection_all
            
    except Exception as e:
        print(f"Error loading training data: {e}")
        return None, None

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

def test_class_predictions(model, epochs, class_name, expected_class, device='cuda'):
    """Test model predictions on a specific class"""
    
    print(f"\nTesting {len(epochs)} {class_name} epochs...")
    print(f"Expected prediction: {expected_class} ({'Selection' if expected_class == 0 else 'Search'})")
    
    model = model.to(device)
    model.eval()
    
    # Preprocess epochs
    epochs_processed = preprocess_data(epochs)
    
    # Convert to tensor
    epochs_tensor = torch.FloatTensor(epochs_processed).to(device)
    
    predictions = []
    probabilities = []
    
    # Process in batches
    batch_size = 16
    n_batches = (len(epochs_tensor) + batch_size - 1) // batch_size
    
    with torch.no_grad():
        for i in range(n_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, len(epochs_tensor))
            
            batch_epochs = epochs_tensor[start_idx:end_idx]
            
            # Forward pass
            _, outputs = model(batch_epochs)
            
            # Get predictions and probabilities
            batch_probs = F.softmax(outputs, dim=1)
            batch_preds = torch.argmax(outputs, dim=1)
            
            predictions.extend(batch_preds.cpu().numpy())
            probabilities.extend(batch_probs.cpu().numpy())
    
    predictions = np.array(predictions)
    probabilities = np.array(probabilities)
    
    # Analyze results
    n_predicted_search = np.sum(predictions == 0)
    n_predicted_selection = np.sum(predictions == 1)
    
    # Calculate accuracy based on expected class
    if expected_class == 0:  # Selection
        correct_predictions = n_predicted_search  # Class 0 predictions
        accuracy = correct_predictions / len(predictions) * 100
    else:  # Search
        correct_predictions = n_predicted_selection  # Class 1 predictions
        accuracy = correct_predictions / len(predictions) * 100
    
    print(f"Results for {class_name} epochs:")
    print(f"  Predicted as Search (class 0): {n_predicted_search}")
    print(f"  Predicted as Selection (class 1): {n_predicted_selection}")
    print(f"  Accuracy: {accuracy:.1f}% ({correct_predictions}/{len(predictions)})")
    
    # Show probability distribution
    if expected_class == 0:  # Selection - look at class 0 probabilities
        target_probs = probabilities[:, 0]
        print(f"  Selection probability: mean={np.mean(target_probs):.3f}, std={np.std(target_probs):.3f}")
        print(f"  Selection probability: min={np.min(target_probs):.3f}, max={np.max(target_probs):.3f}")
    else:  # Search - look at class 1 probabilities
        target_probs = probabilities[:, 1]
        print(f"  Search probability: mean={np.mean(target_probs):.3f}, std={np.std(target_probs):.3f}")
        print(f"  Search probability: min={np.min(target_probs):.3f}, max={np.max(target_probs):.3f}")
    
    return predictions, probabilities, accuracy

def main():
    """Test model predictions on actual training data"""
    
    subject_id = "P006"
    
    print("Testing MiRepNet Model on P006 Training Data")
    print("=" * 60)
    print(f"Subject: {subject_id}")
    
    # Load training data
    search_epochs, selection_epochs = load_training_data(subject_id, "search_vs_selection")
    
    if search_epochs is None or selection_epochs is None:
        print("Failed to load training data")
        return
    
    # Load trained model
    models_dir = Path("classification_models_mirepnet")
    model_candidates = list(models_dir.glob("*search_vs_selection*/mirepnet_model.pkl"))
    
    if not model_candidates:
        print("No search_vs_selection model found!")
        return
    
    model_path = model_candidates[0]
    model, model_package = load_model(model_path)
    
    if model is None:
        return
    
    # Check device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    print(f"\n{'='*60}")
    print("TESTING MODEL ON ACTUAL TRAINING DATA")
    print(f"{'='*60}")
    
    # Test Search epochs (should be predicted as class 1)
    search_predictions, search_probs, search_accuracy = test_class_predictions(
        model, search_epochs, "Search", expected_class=1, device=device
    )
    
    # Test Selection epochs (should be predicted as class 0)
    selection_predictions, selection_probs, selection_accuracy = test_class_predictions(
        model, selection_epochs, "Selection", expected_class=0, device=device
    )
    
    # Overall analysis
    print(f"\n{'='*60}")
    print("OVERALL MODEL VERIFICATION")
    print(f"{'='*60}")
    
    overall_accuracy = (search_accuracy * len(search_epochs) + selection_accuracy * len(selection_epochs)) / (len(search_epochs) + len(selection_epochs))
    
    print(f"Search class accuracy: {search_accuracy:.1f}%")
    print(f"Selection class accuracy: {selection_accuracy:.1f}%")
    print(f"Overall accuracy: {overall_accuracy:.1f}%")
    
    if search_accuracy > 80 and selection_accuracy > 80:
        print("SUCCESS: Model can properly distinguish Search vs Selection classes")
        print("The bucket approach should work correctly - check bucket timing/preprocessing")
    elif search_accuracy < 50 or selection_accuracy < 50:
        print("WARNING: Model has fundamental issues distinguishing classes")
        print("This explains why all bucket epochs are predicted as Selection")
    else:
        print("PARTIAL: Model has some ability to distinguish classes but may be unreliable")
    
    return {
        'search_accuracy': search_accuracy,
        'selection_accuracy': selection_accuracy,
        'overall_accuracy': overall_accuracy
    }

if __name__ == "__main__":
    main()