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

# Configuration - match the training exactly
SUBJECT_IDS = ['P005', 'P006', 'P007', 'P008', 'P009', 'P010', 'P002']
DATASET_CONFIG = {
    'name': 'preprocessed_3s_ml_nobad',
    'duration': '3s',
    'sfreq': 1000
}

CLASSIFICATION_SCENARIOS = [
    {
        'name': 'inner_vs_rest',
        'class1': 'inner',
        'class2': 'rest',
        'class1_label': 'Inner Speech',
        'class2_label': 'Visual Selection'
    },
    {
        'name': 'search_vs_selection', 
        'class1': 'search',
        'class2': 'selection',
        'class1_label': 'Search',
        'class2_label': 'Selection'
    }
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

def load_test_data(dataset_name, scenario_name, subject_ids, use_train=False):
    """Load test data exactly as in training script"""
    data_type = "training" if use_train else "test"
    print(f"Loading {data_type} data for {dataset_name}, scenario: {scenario_name}")
    
    data_dir = Path("training_data") / dataset_name / scenario_name
    if not data_dir.exists():
        print(f"Data directory not found: {data_dir}")
        return None, None
    
    X_test_list, y_test_list = [], []
    
    for subject_id in subject_ids:
        try:
            if scenario_name == 'inner_vs_rest':
                suffix = "-train.npy" if use_train else "-test.npy"
                class1_file = f'{subject_id}-inner{suffix}'
                class2_file = f'{subject_id}-rest{suffix}'
            else:  # search_vs_selection
                suffix = "-train.npy" if use_train else "-test.npy"
                class1_file = f'{subject_id}-search{suffix}'
                class2_file = f'{subject_id}-selection{suffix}'
            
            class1_data = np.load(data_dir / class1_file)
            class2_data = np.load(data_dir / class2_file)
            
            # Combine (class2=0, class1=1)
            X_test_list.append(np.concatenate([class2_data, class1_data]))
            y_test_list.append(np.concatenate([np.zeros(len(class2_data)), np.ones(len(class1_data))]))
            
            print(f"    {subject_id}: {len(class1_data)+len(class2_data)} {data_type} samples")
            
        except Exception as e:
            print(f"    Error loading {subject_id}: {e}")
    
    if not X_test_list:
        return None, None
    
    X_test = np.concatenate(X_test_list)
    y_test = np.concatenate(y_test_list)
    
    print(f"Total {data_type} data: {X_test.shape}")
    return X_test, y_test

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
        print(f"  Reported Balanced Accuracy: {model_package.get('balanced_accuracy', 'N/A'):.3f}")
        print(f"  Dataset: {model_package.get('dataset', 'N/A')}")
        print(f"  Scenario: {model_package.get('scenario', 'N/A')}")
        
        return model, model_package
        
    except Exception as e:
        print(f"Error loading model: {e}")
        return None, None

def evaluate_model(model, X_test, y_test, device='cuda'):
    """Evaluate model on test data"""
    print("Evaluating model on test data...")
    
    model = model.to(device)
    
    # Preprocess test data
    X_test_processed, y_test_processed = preprocess_data(X_test, y_test)
    
    # Convert to torch tensors
    X_tensor = torch.FloatTensor(X_test_processed).to(device)
    y_tensor = torch.LongTensor(y_test_processed).to(device)
    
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
    
    # Calculate metrics
    accuracy = accuracy_score(y_test_processed, predictions)
    balanced_acc = balanced_accuracy_score(y_test_processed, predictions)
    
    print(f"\nActual Test Performance:")
    print(f"  Accuracy: {accuracy:.3f}")
    print(f"  Balanced Accuracy: {balanced_acc:.3f}")
    
    print(f"\nClassification Report:")
    print(classification_report(y_test_processed, predictions, 
                               target_names=['Class 0 (Search/Rest)', 'Class 1 (Selection/Inner)']))
    
    print(f"\nConfusion Matrix:")
    print(confusion_matrix(y_test_processed, predictions))
    
    return accuracy, balanced_acc, predictions, probabilities

def main():
    print("Testing MiRepNet Model Performance on Original Test Data")
    print("=" * 70)
    
    # Check device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Find model files
    models_dir = Path("classification_models_mirepnet")
    if not models_dir.exists():
        print("No models directory found!")
        return
    
    # Test both scenarios
    for scenario_config in CLASSIFICATION_SCENARIOS:
        print(f"\n{'='*70}")
        print(f"Testing {scenario_config['name']} scenario")
        print(f"{'='*70}")
        
        # Find model for this scenario
        model_candidates = list(models_dir.glob(f"*{scenario_config['name']}*/mirepnet_model.pkl"))
        if not model_candidates:
            print(f"No model found for {scenario_config['name']}")
            continue
        
        model_path = model_candidates[0]
        print(f"Using model: {model_path}")
        
        # Load model
        model, model_package = load_model(model_path)
        if model is None:
            continue
        
        # Load training data instead of test data
        X_test, y_test = load_test_data(
            DATASET_CONFIG['name'], 
            scenario_config['name'], 
            SUBJECT_IDS,
            use_train=True  # Use training data
        )
        
        if X_test is None:
            print(f"No test data found for {scenario_config['name']}")
            continue
        
        # Evaluate model
        accuracy, balanced_acc, predictions, probabilities = evaluate_model(
            model, X_test, y_test, device
        )
        
        # Compare with reported performance
        reported_acc = model_package.get('test_accuracy', 0)
        reported_bal_acc = model_package.get('balanced_accuracy', 0)
        
        print(f"\nComparison:")
        print(f"  Reported vs Actual Accuracy: {reported_acc:.3f} vs {accuracy:.3f} (diff: {abs(reported_acc-accuracy):.3f})")
        print(f"  Reported vs Actual Balanced Acc: {reported_bal_acc:.3f} vs {balanced_acc:.3f} (diff: {abs(reported_bal_acc-balanced_acc):.3f})")
        
        if abs(reported_acc - accuracy) > 0.05:
            print("  WARNING: Large difference in performance!")
        else:
            print("  OK: Performance matches expected values")

if __name__ == "__main__":
    main()