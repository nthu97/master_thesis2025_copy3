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
from scipy.interpolate import interp1d
import random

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

class EEGAugmenter:
    def __init__(self, p=0.5):
        """
        EEG Data Augmentation
        p: probability of applying each augmentation
        """
        self.p = p
        
    def add_gaussian_noise(self, data, std_range=(0.01, 0.05)):
        """Add random Gaussian noise to the signal"""
        if np.random.random() > self.p:
            return data
            
        std = np.random.uniform(*std_range)
        noise = np.random.normal(0, std, data.shape)
        return data + noise
    
    def time_shift(self, data, max_shift=100):
        """Randomly shift the signal in time"""
        if np.random.random() > self.p:
            return data
            
        shift = np.random.randint(-max_shift, max_shift)
        return np.roll(data, shift, axis=-1)
    
    def scaling(self, data, scaling_range=(0.8, 1.2)):
        """Randomly scale the signal amplitude"""
        if np.random.random() > self.p:
            return data
            
        scale = np.random.uniform(*scaling_range)
        return data * scale
    
    def time_stretch(self, data, stretch_range=(0.8, 1.2)):
        """Stretch or compress the signal in time"""
        if np.random.random() > self.p:
            return data
            
        stretch_factor = np.random.uniform(*stretch_range)
        
        # Original and new time points
        orig_points = np.arange(data.shape[1])
        new_points = np.linspace(0, data.shape[1]-1, int(data.shape[1] * stretch_factor))
        
        # Interpolate each channel
        stretched_data = np.zeros((data.shape[0], len(new_points)))
        for j in range(data.shape[0]):  # for each channel
            f = interp1d(orig_points, data[j], kind='linear', bounds_error=False, fill_value='extrapolate')
            stretched_data[j] = f(new_points)
        
        # Resize back to original length
        final_points = np.linspace(0, stretched_data.shape[1]-1, data.shape[1])
        final_data = np.zeros_like(data)
        for j in range(data.shape[0]):
            f = interp1d(np.arange(stretched_data.shape[1]), stretched_data[j], kind='linear')
            final_data[j] = f(final_points)
            
        return final_data
    
    def channel_dropout(self, data, drop_rate=0.1):
        """Randomly set some channels to zero"""
        if np.random.random() > self.p:
            return data
            
        mask = np.random.random(data.shape[0]) > drop_rate
        masked_data = data.copy()
        masked_data[~mask] = 0
        return masked_data
    
    def apply_augmentations(self, data):
        """Apply all augmentations in random order"""
        augmentations = [
            self.add_gaussian_noise,
            self.time_shift,
            self.scaling,
            self.time_stretch,
            self.channel_dropout
        ]
        
        # Randomly shuffle augmentations
        np.random.shuffle(augmentations)
        
        # Apply each augmentation
        augmented_data = data.copy()
        for aug_func in augmentations:
            augmented_data = aug_func(augmented_data)
            
        return augmented_data

class AugmentedEEGDataset(Dataset):
    def __init__(self, X, y, augmenter=None, train=True):
        self.X = X
        self.y = torch.LongTensor(y)
        self.augmenter = augmenter
        self.train = train
        
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        X = self.X[idx].copy()
        
        # Apply augmentation only during training
        if self.train and self.augmenter is not None:
            X = self.augmenter.apply_augmentations(X)
            
        return torch.FloatTensor(X), self.y[idx]

# EEGNet Model Implementation
class EEGNet(nn.Module):
    def __init__(self, nb_classes=2, Chans=63, Samples=3001, dropoutRate=0.5, 
                 kernLength=64, F1=8, D=2, F2=16, norm_rate=0.25):
        super(EEGNet, self).__init__()
        
        self.nb_classes = nb_classes
        self.Chans = Chans
        self.Samples = Samples
        self.dropoutRate = dropoutRate
        self.kernLength = kernLength
        self.F1 = F1
        self.D = D
        self.F2 = F2
        self.norm_rate = norm_rate
        
        # Block 1
        self.conv1 = nn.Conv2d(1, F1, (1, kernLength), padding=(0, kernLength//2), bias=False)
        self.batchnorm1 = nn.BatchNorm2d(F1)
        
        # Depthwise Convolution
        self.depthwiseConv = nn.Conv2d(F1, F1 * D, (Chans, 1), groups=F1, bias=False)
        self.batchnorm2 = nn.BatchNorm2d(F1 * D)
        self.activation1 = nn.ELU()
        self.pooling1 = nn.AvgPool2d((1, 4))
        self.dropout1 = nn.Dropout(dropoutRate)
        
        # Block 2
        # Separable Convolution
        self.separableConv = nn.Conv2d(F1 * D, F2, (1, 16), padding=(0, 8), bias=False)
        self.batchnorm3 = nn.BatchNorm2d(F2)
        self.activation2 = nn.ELU()
        self.pooling2 = nn.AvgPool2d((1, 8))
        self.dropout2 = nn.Dropout(dropoutRate)
        
        # Calculate the size of flattened features
        self.feature_size = self._get_conv_output_size()
        
        # Classification block
        self.classifier = nn.Sequential(
            nn.Linear(self.feature_size, nb_classes),
        )
        
    def _get_conv_output_size(self):
        """Calculate the output size after convolution layers"""
        with torch.no_grad():
            x = torch.zeros(1, 1, self.Chans, self.Samples)
            x = self._forward_features(x)
            return x.view(1, -1).size(1)
    
    def _forward_features(self, x):
        """Forward pass through feature extraction layers"""
        # Block 1
        x = self.conv1(x)
        x = self.batchnorm1(x)
        x = self.depthwiseConv(x)
        x = self.batchnorm2(x)
        x = self.activation1(x)
        x = self.pooling1(x)
        x = self.dropout1(x)
        
        # Block 2
        x = self.separableConv(x)
        x = self.batchnorm3(x)
        x = self.activation2(x)
        x = self.pooling2(x)
        x = self.dropout2(x)
        
        return x
    
    def forward(self, x):
        # Input shape: (batch_size, channels, time_points)
        # Reshape to (batch_size, 1, channels, time_points) for Conv2d
        x = x.unsqueeze(1)
        
        # Feature extraction
        x = self._forward_features(x)
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # Classification
        x = self.classifier(x)
        
        return x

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

def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, n_epochs=50, device='cuda', patience=10):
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
                outputs = model(batch_X)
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
        
        if epoch % 10 == 0:  # Print every 10 epochs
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

def train_and_evaluate_eegnet(X_train, y_train, X_test, y_test, dataset_config, scenario_config, use_augmentation=False):
    """Train and evaluate EEGNet model"""
    augment_str = "WITH" if use_augmentation else "WITHOUT"
    print(f"  Training EEGNet {augment_str} data augmentation for {dataset_config['duration']} data")
    print(f"  Input shape: {X_train.shape}")
    print(f"  Class distribution: Class0={np.sum(y_train==0)}, Class1={np.sum(y_train==1)}")
    
    # Split training data into train/validation
    X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
        X_train, y_train, test_size=0.15, random_state=42, stratify=y_train
    )
    
    print(f"  Train samples: {len(X_train_split)}, Val samples: {len(X_val_split)}")
    
    # Create datasets and data loaders
    if use_augmentation:
        augmenter = EEGAugmenter(p=0.5)
        train_dataset = AugmentedEEGDataset(X_train_split, y_train_split, augmenter=augmenter, train=True)
        val_dataset = AugmentedEEGDataset(X_val_split, y_val_split, augmenter=None, train=False)
        test_dataset = AugmentedEEGDataset(X_test, y_test, augmenter=None, train=False)
    else:
        train_dataset = EEGDataset(X_train_split, y_train_split)
        val_dataset = EEGDataset(X_val_split, y_val_split)
        test_dataset = EEGDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
    
    # Device setup
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"  CUDA is available! Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("  CUDA not available, using CPU")
    
    # Model parameters
    nb_classes = 2
    Chans = X_train.shape[1]  # 63 channels
    Samples = X_train.shape[2]  # 3001 time points
    
    # Initialize model with higher dropout for overfitting prevention
    model = EEGNet(
        nb_classes=nb_classes,
        Chans=Chans,
        Samples=Samples,
        dropoutRate=0.7,  # Increased from 0.5
        kernLength=64,
        F1=4,  # Reduced from 8
        D=2,
        F2=8   # Reduced from 16
    )
    
    print(f"  Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Training setup with stronger regularization
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0005, weight_decay=0.1)  # Lower LR, higher weight decay
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5, verbose=True)
    
    # Train model
    print(f"  Training...")
    trained_model, train_history, best_val_acc = train_model(
        model, train_loader, val_loader, criterion, optimizer, scheduler,
        n_epochs=100, device=device, patience=20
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
        'use_augmentation': use_augmentation,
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
            'nb_classes': nb_classes,
            'Chans': Chans,
            'Samples': Samples,
            'dropoutRate': 0.5,
            'kernLength': 64,
            'F1': 8,
            'D': 2,
            'F2': 16
        }
    }
    
    return results, trained_model

def save_models(results, model, models_dir):
    """Save trained model and results"""
    dataset_name = results['dataset']
    scenario_name = results['scenario']
    aug_suffix = "_aug" if results['use_augmentation'] else "_no_aug"
    
    # Create model directory
    model_dir = models_dir / f"{dataset_name}_{scenario_name}_eegnet{aug_suffix}"
    model_dir.mkdir(exist_ok=True)
    
    # Save model
    model_package = {
        'model_state_dict': results['model_state_dict'],
        'model_config': results['model_config'],
        'test_accuracy': results['test_accuracy'],
        'balanced_accuracy': results['balanced_accuracy'],
        'best_val_accuracy': results['best_val_accuracy'],
        'use_augmentation': results['use_augmentation'],
        'dataset': dataset_name,
        'scenario': scenario_name,
        'model_type': 'eegnet',
        'metadata': results
    }
    
    with open(model_dir / 'eegnet_model.pkl', 'wb') as f:
        pickle.dump(model_package, f)
    
    # Save model state dict separately for easier loading
    torch.save(results['model_state_dict'], model_dir / 'model_weights.pth')
    
    print(f"    Model saved to: {model_dir}")

def main():
    print("Comprehensive EEG EEGNet Classification Pipeline (3s dataset only)")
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
    models_dir = Path("classification_models_eegnet")
    results_dir = Path("classification_results_eegnet") 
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
        
        # Test both cases: with and without augmentation
        for use_augmentation in [False, True]:
            aug_str = "WITH augmentation" if use_augmentation else "WITHOUT augmentation"
            print(f"\n  Testing EEGNet {aug_str}")
            print("  " + "-" * 40)
            
            try:
                results, trained_model = train_and_evaluate_eegnet(
                    X_train, y_train, X_test, y_test,
                    DATASET_CONFIG, scenario_config, use_augmentation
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
                    'Augmentation': 'Yes' if use_augmentation else 'No',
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
        f.write("EEG EEGNet Classification Summary Report\n")
        f.write("=" * 50 + "\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write(f"Dataset: {DATASET_CONFIG['name']} ({DATASET_CONFIG['duration']})\n")
        f.write(f"Scenarios: {len(CLASSIFICATION_SCENARIOS)}\n")
        f.write(f"Subjects: {len(SUBJECT_IDS)}\n")
        f.write(f"Augmentation variants: 2 (with and without)\n\n")
        
        # Results for each scenario and augmentation
        for scenario in CLASSIFICATION_SCENARIOS:
            f.write(f"{scenario['name']}:\n")
            scenario_results = [r for r in summary_data if r['Scenario'] == scenario['name']]
            
            for result in scenario_results:
                aug_str = "WITH" if result['Augmentation'] == 'Yes' else "WITHOUT"
                f.write(f"  {aug_str} augmentation:\n")
                f.write(f"    Classes: {result['Class1']} vs {result['Class2']}\n")
                f.write(f"    Data: Train={result['N_Train']}, Val={result['N_Val']}, Test={result['N_Test']}\n")
                f.write(f"    Model Parameters: {result['Model_Parameters']:,}\n")
                f.write(f"    Test Accuracy: {result['Test_Accuracy']:.3f}\n")
                f.write(f"    Balanced Accuracy: {result['Balanced_Accuracy']:.3f}\n")
                f.write(f"    Best Val Accuracy: {result['Best_Val_Accuracy']:.3f}\n\n")
    
    print(f"Results saved to:")
    print(f"  - {results_dir}/summary_metrics.csv")
    print(f"  - {results_dir}/summary_report.txt") 
    print(f"  - {results_dir}/detailed_results.json")
    print(f"  - {models_dir}/ (all trained models)")
    
    print(f"\n{'='*70}")
    print("EEGNET PIPELINE COMPLETED SUCCESSFULLY")
    print(f"{'='*70}")
    
    return all_results

if __name__ == '__main__':
    main()