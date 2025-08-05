import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix
from sklearn import preprocessing
from scipy.linalg import fractional_matrix_power
from scipy.spatial.distance import cdist
import warnings
import os
import pickle
import json
from datetime import datetime
from pathlib import Path
from huggingface_hub import hf_hub_download
from einops import rearrange, reduce, repeat
from einops.layers.torch import Rearrange, Reduce
import torch.nn.functional as F
from torch import Tensor

warnings.filterwarnings('ignore')

# Configuration
SUBJECT_IDS = ['P005', 'P006', 'P007', 'P008', 'P009', 'P010', 'P002']

# Only process 3s dataset as requested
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
OUR_CHANNELS = [
    "O1", "Oz", "O2", "PO7", "PO3", "POz", "PO4", "PO8",
    "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
    "TP9", "TP7", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
    "TP8", "TP10", "T7", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "T8", "FT7", "FC5", "FC3", "FC1", "FC2", "FC4", "FC6",
    "FT8", "FT10", "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8",
    "AF7", "AF3", "AF4", "AF8", "Fp1", "Fpz", "Fp2", "MGFP"
]

# Standard 45 channels used by MIRepNet (common motor imagery setup)
MIREPNET_CHANNELS = [
    'Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'FC5', 'FC1', 'FC2', 'FC6',
    'T7', 'C3', 'Cz', 'C4', 'T8', 'CP5', 'CP1', 'CP2', 'CP6',
    'P7', 'P3', 'Pz', 'P4', 'P8', 'PO7', 'PO3', 'POz', 'PO4', 'PO8',
    'O1', 'Oz', 'O2', 'AF7', 'AF3', 'AF4', 'AF8', 'F1', 'F2', 'F5', 'F6',
    'FT7', 'FT8', 'C1', 'C2'
]

class EEGDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)
        
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# MIRepNet Model Components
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
    def __init__(self, depth, emb_size, dropout=0.6):  # Increased dropout
        super().__init__(*[TransformerEncoderBlock(emb_size, drop_p=dropout) for _ in range(depth)])

class MIRepNet(nn.Module):
    def __init__(self, emb_size=128, depth=6, n_classes=2, num_channels=45, pretrain_path=None):
        super().__init__()
        self.embedding = PatchEmbedding(embed_dim=emb_size, num_channels=num_channels)
        self.transformer = TransformerEncoder(depth, emb_size, dropout=0.5)
        self.clshead = nn.Linear(emb_size, n_classes)
        
        if pretrain_path and os.path.exists(pretrain_path):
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

def pad_missing_channels(x, target_channels, actual_channels):
    """Pad missing channels using spatial interpolation"""
    B, C, T = x.shape
    num_target = len(target_channels)
    
    # Get positions for existing channels
    existing_pos = np.array([CHANNEL_POSITIONS.get(ch, (0, 0)) for ch in actual_channels])
    target_pos = np.array([CHANNEL_POSITIONS.get(ch, (0, 0)) for ch in target_channels])
    
    # Create interpolation weight matrix
    W = np.zeros((num_target, C))
    for i, (target_ch, pos) in enumerate(zip(target_channels, target_pos)):
        if target_ch in actual_channels:
            src_idx = actual_channels.index(target_ch)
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
    """Preprocess data for MIRepNet"""
    print(f"    Original data shape: {X.shape}")
    
    # Normalize labels
    le = preprocessing.LabelEncoder()
    y_processed = le.fit_transform(y)
    
    # Apply Euclidean Alignment
    X_processed = euclidean_alignment(X).astype(np.float32)
    
    # Map channels to MIRepNet standard
    X_mapped = pad_missing_channels(X_processed, MIREPNET_CHANNELS, OUR_CHANNELS)
    
    print(f"    Processed data shape: {X_mapped.shape}")
    return X_mapped, y_processed

def download_pretrained_model():
    """Download pretrained MIRepNet model"""
    try:
        print("  Downloading MIRepNet pretrained model...")
        filepath = hf_hub_download(repo_id="starself/MIRepNet", filename="MIRepNet.pth")
        print(f"  Downloaded to: {filepath}")
        return filepath
    except Exception as e:
        print(f"  Warning: Could not download pretrained model: {e}")
        return None

def load_data(dataset_name, scenario_name, subject_ids):
    """Load data for given dataset and scenario"""
    print(f"  Loading data for {dataset_name}, scenario: {scenario_name}")
    
    data_dir = Path("training_data") / dataset_name / scenario_name
    if not data_dir.exists():
        print(f"    Data directory not found: {data_dir}")
        return None, None, None, None
    
    X_train_list, y_train_list, X_test_list, y_test_list = [], [], [], []
    
    for subject_id in subject_ids:
        try:
            # Define file patterns based on scenario
            if scenario_name == 'inner_vs_rest':
                class1_files = {'train': f'{subject_id}-inner-train.npy', 'test': f'{subject_id}-inner-test.npy'}
                class2_files = {'train': f'{subject_id}-rest-train.npy', 'test': f'{subject_id}-rest-test.npy'}
            else:  # search_vs_selection
                class1_files = {'train': f'{subject_id}-search-train.npy', 'test': f'{subject_id}-search-test.npy'}
                class2_files = {'train': f'{subject_id}-selection-train.npy', 'test': f'{subject_id}-selection-test.npy'}
            
            # Load training data
            class1_train = np.load(data_dir / class1_files['train'])
            class2_train = np.load(data_dir / class2_files['train'])
            
            # Load test data  
            class1_test = np.load(data_dir / class1_files['test'])
            class2_test = np.load(data_dir / class2_files['test'])
            
            # Combine (class1=1, class2=0)
            X_train_list.append(np.concatenate([class2_train, class1_train]))
            y_train_list.append(np.concatenate([np.zeros(len(class2_train)), np.ones(len(class1_train))]))
            X_test_list.append(np.concatenate([class2_test, class1_test]))
            y_test_list.append(np.concatenate([np.zeros(len(class2_test)), np.ones(len(class1_test))]))
            
            print(f"    {subject_id}: Train {len(class1_train)+len(class2_train)}, Test {len(class1_test)+len(class2_test)}")
            
        except Exception as e:
            print(f"    Error loading {subject_id}: {e}")
    
    if not X_train_list:
        print("  No data loaded successfully")
        return None, None, None, None
    
    X_train = np.concatenate(X_train_list)
    y_train = np.concatenate(y_train_list)
    X_test = np.concatenate(X_test_list)
    y_test = np.concatenate(y_test_list)
    
    print(f"  Global dataset: Train {X_train.shape}, Test {X_test.shape}")
    return X_train, y_train, X_test, y_test

def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, n_epochs=30, device='cuda', patience=8):
    """Train the model with early stopping"""
    model = model.to(device)
    best_val_acc = 0
    patience_counter = 0
    train_history = []
    
    for epoch in range(n_epochs):
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            _, outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += batch_y.size(0)
            train_correct += (predicted == batch_y).sum().item()
        
        # Update scheduler with validation accuracy for ReduceLROnPlateau
        # We'll do this after validation loop
        
        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        val_loss = 0
        
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                _, outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += batch_y.size(0)
                val_correct += (predicted == batch_y).sum().item()
        
        train_acc = 100 * train_correct / train_total
        val_acc = 100 * val_correct / val_total
        
        # Update scheduler with validation accuracy
        if scheduler:
            scheduler.step(val_acc)
        
        train_history.append({
            'epoch': epoch + 1,
            'train_loss': train_loss / len(train_loader),
            'train_acc': train_acc,
            'val_loss': val_loss / len(val_loader),
            'val_acc': val_acc
        })
        
        if epoch % 5 == 0:  # Print every 5 epochs
            print(f'    Epoch [{epoch+1}/{n_epochs}] Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%')
        
        # Early stopping
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            # Save best model state
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1
            
        if patience_counter >= patience:
            print(f'    Early stopping at epoch {epoch+1}')
            break
    
    # Load best model
    model.load_state_dict(best_model_state)
    return model, train_history, best_val_acc

def evaluate_model(model, test_loader, device):
    """Evaluate model on test set"""
    model.eval()
    test_correct = 0
    test_total = 0
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            _, outputs = model(batch_X)
            _, predicted = torch.max(outputs.data, 1)
            test_total += batch_y.size(0)
            test_correct += (predicted == batch_y).sum().item()
            
            all_predictions.extend(predicted.cpu().numpy())
            all_targets.extend(batch_y.cpu().numpy())
    
    test_acc = accuracy_score(all_targets, all_predictions)
    balanced_acc = balanced_accuracy_score(all_targets, all_predictions)
    
    return test_acc, balanced_acc, all_predictions, all_targets

def train_and_evaluate_mirepnet(X_train, y_train, X_test, y_test, dataset_config, scenario_config, pretrain_path):
    """Train and evaluate MIRepNet model"""
    print(f"  Training MIRepNet for {dataset_config['duration']} data")
    
    # Preprocess data
    print("  Preprocessing data...")
    X_train_processed, y_train_processed = preprocess_data(X_train, y_train)
    X_test_processed, y_test_processed = preprocess_data(X_test, y_test)
    
    print(f"  Class distribution: Class0={np.sum(y_train_processed==0)}, Class1={np.sum(y_train_processed==1)}")
    
    # Split training data into train/validation
    X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
        X_train_processed, y_train_processed, test_size=0.15, random_state=42, stratify=y_train_processed
    )
    
    print(f"  Train samples: {len(X_train_split)}, Val samples: {len(X_val_split)}")
    
    # Create datasets and data loaders
    train_dataset = EEGDataset(X_train_split, y_train_split)
    val_dataset = EEGDataset(X_val_split, y_val_split)
    test_dataset = EEGDataset(X_test_processed, y_test_processed)
    
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)
    
    # Device setup
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"  CUDA is available! Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("  CUDA not available, using CPU")
    
    # Initialize model with reduced complexity to prevent overfitting
    model = MIRepNet(
        emb_size=128,  # Reduced from 256
        depth=4,       # Reduced from 6
        n_classes=2,
        num_channels=45,  # MIRepNet standard
        pretrain_path=pretrain_path
    )
    
    print(f"  Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Training setup with stronger regularization
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0005, weight_decay=0.01)  # Lower LR, higher weight decay
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5, verbose=True)
    
    # Train model
    print(f"  Training...")
    trained_model, train_history, best_val_acc = train_model(
        model, train_loader, val_loader, criterion, optimizer, scheduler,
        n_epochs=50, device=device, patience=15
    )
    
    # Evaluate on test set
    print(f"  Evaluating on test set...")
    test_acc, balanced_acc, predictions, targets = evaluate_model(trained_model, test_loader, device)
    
    print(f"  Results: Test Acc={test_acc:.3f}, Balanced Acc={balanced_acc:.3f}, Best Val Acc={best_val_acc:.1f}%")
    
    # Store results
    results = {
        'dataset': dataset_config['name'],
        'duration': dataset_config['duration'],
        'scenario': scenario_config['name'],
        'class1_label': scenario_config['class1_label'],
        'class2_label': scenario_config['class2_label'],
        'n_train_samples': len(y_train),
        'n_val_samples': len(y_val_split),
        'n_test_samples': len(y_test),
        'model_parameters': sum(p.numel() for p in trained_model.parameters()),
        'test_accuracy': test_acc,
        'balanced_accuracy': balanced_acc,
        'best_val_accuracy': best_val_acc / 100,
        'train_history': train_history,
        'predictions': predictions,
        'targets': targets,
        'model_state_dict': trained_model.state_dict(),
        'model_config': {
            'emb_size': 256,
            'depth': 6,
            'n_classes': 2,
            'num_channels': 45
        }
    }
    
    return results, trained_model

def save_models(results, model, models_dir):
    """Save trained model and results"""
    dataset_name = results['dataset']
    scenario_name = results['scenario']
    
    # Create model directory
    model_dir = models_dir / f"{dataset_name}_{scenario_name}_mirepnet"
    model_dir.mkdir(exist_ok=True)
    
    # Save model
    model_package = {
        'model_state_dict': results['model_state_dict'],
        'model_config': results['model_config'],
        'test_accuracy': results['test_accuracy'],
        'balanced_accuracy': results['balanced_accuracy'],
        'best_val_accuracy': results['best_val_accuracy'],
        'dataset': dataset_name,
        'scenario': scenario_name,
        'model_type': 'mirepnet',
        'metadata': results
    }
    
    with open(model_dir / 'mirepnet_model.pkl', 'wb') as f:
        pickle.dump(model_package, f)
    
    # Save model state dict separately for easier loading
    torch.save(results['model_state_dict'], model_dir / 'model_weights.pth')
    
    print(f"    Model saved to: {model_dir}")

def main():
    print("Comprehensive EEG MIRepNet Classification Pipeline (3s dataset only)")
    print("=" * 70)
    
    # Check PyTorch and CUDA setup
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device count: {torch.cuda.device_count()}")
        print(f"Current CUDA device: {torch.cuda.current_device()}")
        print(f"CUDA device name: {torch.cuda.get_device_name(0)}")
    print("-" * 70)
    
    # Download pretrained model
    pretrain_path = download_pretrained_model()
    
    # Create output directories
    models_dir = Path("classification_models_mirepnet")
    results_dir = Path("classification_results_mirepnet") 
    models_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)
    
    # Store all results
    all_results = []
    summary_data = []
    
    print(f"\nProcessing Dataset: {DATASET_CONFIG['name']} ({DATASET_CONFIG['duration']})")
    print("=" * 70)
    
    # Process each classification scenario
    for scenario_config in CLASSIFICATION_SCENARIOS:
        print(f"\n{'-'*50}")
        print(f"Scenario: {scenario_config['name']}")
        print(f"Classes: {scenario_config['class1_label']} vs {scenario_config['class2_label']}")
        print(f"{'-'*50}")
        
        # Load data
        X_train, y_train, X_test, y_test = load_data(
            DATASET_CONFIG['name'], 
            scenario_config['name'], 
            SUBJECT_IDS
        )
        
        if X_train is None:
            print("  Skipping due to data loading error")
            continue
        
        # Train and evaluate MIRepNet
        try:
            results, trained_model = train_and_evaluate_mirepnet(
                X_train, y_train, X_test, y_test,
                DATASET_CONFIG, scenario_config, pretrain_path
            )
            
            # Save model
            print("  Saving model...")
            save_models(results, trained_model, models_dir)
            
            # Store results
            all_results.append(results)
            
            # Add to summary
            summary_data.append({
                'Dataset': DATASET_CONFIG['name'],
                'Duration': DATASET_CONFIG['duration'],
                'Scenario': scenario_config['name'],
                'Class1': scenario_config['class1_label'],
                'Class2': scenario_config['class2_label'],
                'N_Train': results['n_train_samples'],
                'N_Val': results['n_val_samples'],
                'N_Test': results['n_test_samples'],
                'Model_Parameters': results['model_parameters'],
                'Test_Accuracy': results['test_accuracy'],
                'Balanced_Accuracy': results['balanced_accuracy'],
                'Best_Val_Accuracy': results['best_val_accuracy']
            })
            
        except Exception as e:
            print(f"  Error processing this configuration: {e}")
            continue
    
    # Create summary report
    print(f"\n{'='*70}")
    print("GENERATING SUMMARY REPORT")
    print(f"{'='*70}")
    
    # Save detailed results
    with open(results_dir / 'detailed_results.json', 'w') as f:
        # Convert non-serializable objects to strings
        serializable_results = []
        for result in all_results:
            clean_result = result.copy()
            # Remove non-serializable objects
            del clean_result['model_state_dict']
            # Convert numpy arrays to lists
            clean_result['predictions'] = [int(x) for x in clean_result['predictions']]
            clean_result['targets'] = [int(x) for x in clean_result['targets']]
            serializable_results.append(clean_result)
        
        json.dump(serializable_results, f, indent=2)
    
    # Create summary CSV
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv(results_dir / 'summary_metrics.csv', index=False)
    
    # Create readable summary report
    with open(results_dir / 'summary_report.txt', 'w') as f:
        f.write("EEG MIRepNet Classification Summary Report\n")
        f.write("=" * 50 + "\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write(f"Dataset: {DATASET_CONFIG['name']} ({DATASET_CONFIG['duration']})\n")
        f.write(f"Scenarios: {len(CLASSIFICATION_SCENARIOS)}\n")
        f.write(f"Subjects: {len(SUBJECT_IDS)}\n\n")
        
        # Results for each scenario
        for result in summary_data:
            f.write(f"{result['Scenario']}:\n")
            f.write(f"  Classes: {result['Class1']} vs {result['Class2']}\n")
            f.write(f"  Data: Train={result['N_Train']}, Val={result['N_Val']}, Test={result['N_Test']}\n")
            f.write(f"  Model Parameters: {result['Model_Parameters']:,}\n")
            f.write(f"  Test Accuracy: {result['Test_Accuracy']:.3f}\n")
            f.write(f"  Balanced Accuracy: {result['Balanced_Accuracy']:.3f}\n")
            f.write(f"  Best Val Accuracy: {result['Best_Val_Accuracy']:.3f}\n\n")
    
    print(f"Results saved to:")
    print(f"  - {results_dir}/summary_metrics.csv")
    print(f"  - {results_dir}/summary_report.txt") 
    print(f"  - {results_dir}/detailed_results.json")
    print(f"  - {models_dir}/ (all trained models)")
    
    print(f"\n{'='*70}")
    print("MIREPNET PIPELINE COMPLETED SUCCESSFULLY")
    print(f"{'='*70}")
    
    return all_results

if __name__ == '__main__':
    main()