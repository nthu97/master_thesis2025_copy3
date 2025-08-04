import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix
import warnings
import os
import pickle
import json
from datetime import datetime
from pathlib import Path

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

class EEGDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)
        
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class PatchEmbedding(nn.Module):
    def __init__(self, num_electrodes=63, sampling_rate=3001, hid_channels=40):
        super().__init__()
        
        # First reduce the temporal dimension
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(num_electrodes, hid_channels, kernel_size=25, stride=12),
            nn.BatchNorm1d(hid_channels),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=4, stride=4)
        )
        
        # Project to the hidden dimension
        self.projection = nn.Linear(hid_channels, hid_channels)
        
    def forward(self, x):
        # Input shape: (batch, channels, time)
        x = self.temporal_conv(x)
        x = x.permute(0, 2, 1)  # (batch, sequence_length, channels)
        x = self.projection(x)  # (batch, sequence_length, hid_channels)
        return x

class MultiHeadAttention(nn.Module):
    def __init__(self, hid_channels, heads, dropout):
        super().__init__()
        self.mha = nn.MultiheadAttention(hid_channels, heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(hid_channels)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        attn_out, _ = self.mha(x, x, x)
        x = x + self.dropout(attn_out)
        x = self.norm(x)
        return x

class FeedForward(nn.Module):
    def __init__(self, hid_channels, forward_expansion, forward_dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hid_channels, hid_channels * forward_expansion),
            nn.GELU(),
            nn.Dropout(forward_dropout),
            nn.Linear(hid_channels * forward_expansion, hid_channels),
            nn.Dropout(forward_dropout)
        )
        self.norm = nn.LayerNorm(hid_channels)
        
    def forward(self, x):
        x = x + self.net(x)
        x = self.norm(x)
        return x

class Conformer(nn.Module):
    def __init__(self, num_electrodes=63, sampling_rate=3001, embed_dropout=0.5,
                 hid_channels=40, depth=6, heads=10, dropout=0.5,
                 forward_expansion=4, forward_dropout=0.5,
                 num_classes=2):
        super().__init__()
        
        # Calculate the sequence length after initial convolutions
        seq_len = ((sampling_rate - 25) // 12 + 1) // 4
        
        self.patch_embedding = PatchEmbedding(num_electrodes, sampling_rate, hid_channels)
        self.pos_embedding = nn.Parameter(torch.randn(1, seq_len, hid_channels))
        self.dropout = nn.Dropout(embed_dropout)
        
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                MultiHeadAttention(hid_channels, heads, dropout),
                FeedForward(hid_channels, forward_expansion, forward_dropout)
            ]))
            
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(hid_channels),
            nn.Linear(hid_channels, num_classes)
        )
        
    def forward(self, x):
        x = self.patch_embedding(x)
        b, n, c = x.shape
        
        # Make sure positional embedding matches the sequence length
        pos_emb = self.pos_embedding[:, :n, :c]
        x = x + pos_emb
        x = self.dropout(x)
        
        for attn, ff in self.layers:
            x = attn(x)
            x = ff(x)
            
        x = x.mean(dim=1)  # Global average pooling
        return self.mlp_head(x)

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
            
            # Normalize each trial
            def normalize_trials(X):
                # Normalize across time dimension for each channel and trial
                X_norm = np.zeros_like(X)
                for trial in range(X.shape[0]):
                    for ch in range(X.shape[1]):
                        trial_ch = X[trial, ch, :]
                        mean_val = np.mean(trial_ch)
                        std_val = np.std(trial_ch)
                        X_norm[trial, ch, :] = (trial_ch - mean_val) / (std_val + 1e-8)
                return np.nan_to_num(X_norm, nan=0.0, posinf=0.0, neginf=0.0)
            
            class1_train = normalize_trials(class1_train)
            class2_train = normalize_trials(class2_train)
            class1_test = normalize_trials(class1_test)
            class2_test = normalize_trials(class2_test)
            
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

def train_model(model, train_loader, val_loader, criterion, optimizer, n_epochs=50, device='cuda', patience=20):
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
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += batch_y.size(0)
            train_correct += (predicted == batch_y).sum().item()
        
        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        val_loss = 0
        
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += batch_y.size(0)
                val_correct += (predicted == batch_y).sum().item()
        
        train_acc = 100 * train_correct / train_total
        val_acc = 100 * val_correct / val_total
        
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
            outputs = model(batch_X)
            _, predicted = torch.max(outputs.data, 1)
            test_total += batch_y.size(0)
            test_correct += (predicted == batch_y).sum().item()
            
            all_predictions.extend(predicted.cpu().numpy())
            all_targets.extend(batch_y.cpu().numpy())
    
    test_acc = accuracy_score(all_targets, all_predictions)
    balanced_acc = balanced_accuracy_score(all_targets, all_predictions)
    
    return test_acc, balanced_acc, all_predictions, all_targets

def train_and_evaluate_conformer(X_train, y_train, X_test, y_test, dataset_config, scenario_config):
    """Train and evaluate Conformer model"""
    print(f"  Training Conformer for {dataset_config['duration']} data")
    print(f"  Input shape: {X_train.shape}")
    print(f"  Class distribution: Class0={np.sum(y_train==0)}, Class1={np.sum(y_train==1)}")
    
    # Split training data into train/validation (not using test for validation as requested)
    X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
        X_train, y_train, test_size=0.15, random_state=42, stratify=y_train
    )
    
    print(f"  Train samples: {len(X_train_split)}, Val samples: {len(X_val_split)}")
    
    # Create datasets and data loaders
    train_dataset = EEGDataset(X_train_split, y_train_split)
    val_dataset = EEGDataset(X_val_split, y_val_split)
    test_dataset = EEGDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
    
    # Device setup with better CUDA detection
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"  CUDA is available! Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"  CUDA version: {torch.version.cuda}")
        print(f"  GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        device = torch.device('cpu')
        print("  CUDA not available, using CPU")
    
    print(f"  Using device: {device}")
    
    # Model parameters
    num_electrodes = X_train.shape[1]
    sampling_rate = X_train.shape[2]  # Should be 3001 for 3s data
    
    # Initialize model
    model = Conformer(
        num_electrodes=num_electrodes,
        sampling_rate=sampling_rate,
        hid_channels=40,
        depth=6,
        heads=10,
        dropout=0.3,
        forward_expansion=4,
        forward_dropout=0.3,
        num_classes=2
    )
    
    print(f"  Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0.01)
    
    # Train model
    print(f"  Training...")
    trained_model, train_history, best_val_acc = train_model(
        model, train_loader, val_loader, criterion, optimizer, 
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
            'num_electrodes': num_electrodes,
            'sampling_rate': sampling_rate,
            'hid_channels': 40,
            'depth': 6,
            'heads': 10,
            'dropout': 0.3,
            'forward_expansion': 4,
            'forward_dropout': 0.3
        }
    }
    
    return results, trained_model

def save_models(results, model, models_dir):
    """Save trained model and results"""
    dataset_name = results['dataset']
    scenario_name = results['scenario']
    
    # Create model directory
    model_dir = models_dir / f"{dataset_name}_{scenario_name}_conformer"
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
        'model_type': 'conformer',
        'metadata': results
    }
    
    with open(model_dir / 'conformer_model.pkl', 'wb') as f:
        pickle.dump(model_package, f)
    
    # Save model state dict separately for easier loading
    torch.save(results['model_state_dict'], model_dir / 'model_weights.pth')
    
    print(f"    Model saved to: {model_dir}")

def main():
    print("Comprehensive EEG Conformer Classification Pipeline (3s dataset only)")
    print("=" * 70)
    
    # Check PyTorch and CUDA setup
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device count: {torch.cuda.device_count()}")
        print(f"Current CUDA device: {torch.cuda.current_device()}")
        print(f"CUDA device name: {torch.cuda.get_device_name(0)}")
    print("-" * 70)
    
    # Create output directories
    models_dir = Path("classification_models_conformer")
    results_dir = Path("classification_results_conformer") 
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
        
        # Train and evaluate Conformer
        try:
            results, trained_model = train_and_evaluate_conformer(
                X_train, y_train, X_test, y_test,
                DATASET_CONFIG, scenario_config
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
        f.write("EEG Conformer Classification Summary Report\n")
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
    print("CONFORMER PIPELINE COMPLETED SUCCESSFULLY")
    print(f"{'='*70}")
    
    return all_results

if __name__ == '__main__':
    main()