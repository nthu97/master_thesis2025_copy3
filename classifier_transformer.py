import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import AutoModel, AutoConfig
import warnings
warnings.filterwarnings('ignore')

class EEGDataset(Dataset):
    """Custom dataset for EEG data"""
    
    def __init__(self, data, labels, transform=None):
        """
        Initialize EEG dataset
        
        Parameters:
        - data: EEG data array (trials x channels x time_points)
        - labels: Labels array (trials,)
        - transform: Optional transform to apply to data
        """
        self.data = torch.FloatTensor(data)
        self.labels = torch.LongTensor(labels)
        self.transform = transform
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        sample = self.data[idx]
        label = self.labels[idx]
        
        if self.transform:
            sample = self.transform(sample)
            
        return sample, label

class EEGFormerClassifier(nn.Module):
    """EEGFormer-based classifier"""
    
    def __init__(self, n_channels, n_timepoints, d_model=128, nhead=8, num_layers=4, 
                 num_classes=2, dropout=0.1, patch_size=50):
        """
        Initialize EEGFormer classifier
        
        Parameters:
        - n_channels: Number of EEG channels
        - n_timepoints: Number of time points
        - d_model: Transformer model dimension
        - nhead: Number of attention heads
        - num_layers: Number of transformer layers
        - num_classes: Number of output classes
        - dropout: Dropout rate
        - patch_size: Size of temporal patches
        """
        super(EEGFormerClassifier, self).__init__()
        
        self.n_channels = n_channels
        self.n_timepoints = n_timepoints
        self.patch_size = patch_size
        self.d_model = d_model
        self.num_patches = n_timepoints // patch_size
        
        # Patch embedding
        self.patch_embedding = nn.Linear(n_channels * patch_size, d_model)
        
        # Positional encoding
        self.pos_encoding = nn.Parameter(torch.randn(1, self.num_patches, d_model))
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_classes)
        )
        
        # Class token
        self.class_token = nn.Parameter(torch.randn(1, 1, d_model))
        
    def forward(self, x):
        """
        Forward pass
        
        Parameters:
        - x: Input tensor (batch_size, n_channels, n_timepoints)
        
        Returns:
        - logits: Classification logits
        """
        batch_size = x.size(0)
        
        # Reshape to patches: (batch_size, num_patches, n_channels * patch_size)
        x = x.unfold(2, self.patch_size, self.patch_size)  # (batch_size, n_channels, num_patches, patch_size)
        x = x.permute(0, 2, 1, 3)  # (batch_size, num_patches, n_channels, patch_size)
        x = x.contiguous().view(batch_size, self.num_patches, -1)  # (batch_size, num_patches, n_channels * patch_size)
        
        # Patch embedding
        x = self.patch_embedding(x)  # (batch_size, num_patches, d_model)
        
        # Add positional encoding
        x = x + self.pos_encoding
        
        # Add class token
        class_tokens = self.class_token.expand(batch_size, -1, -1)
        x = torch.cat([class_tokens, x], dim=1)  # (batch_size, num_patches + 1, d_model)
        
        # Transformer
        x = self.transformer(x)  # (batch_size, num_patches + 1, d_model)
        
        # Classification using class token
        cls_token = x[:, 0]  # (batch_size, d_model)
        logits = self.classifier(cls_token)
        
        return logits

class SimpleEEGTransformer(nn.Module):
    """Simple EEG Transformer without pretrained weights"""
    
    def __init__(self, n_channels, n_timepoints, d_model=64, nhead=4, num_layers=2, 
                 num_classes=2, dropout=0.1):
        super(SimpleEEGTransformer, self).__init__()
        
        self.n_channels = n_channels
        self.n_timepoints = n_timepoints
        self.d_model = d_model
        
        # Channel embedding
        self.channel_embedding = nn.Linear(n_timepoints, d_model)
        
        # Positional encoding for channels
        self.pos_encoding = nn.Parameter(torch.randn(1, n_channels, d_model))
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Global average pooling and classification
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_classes)
        )
        
    def forward(self, x):
        """
        Forward pass
        
        Parameters:
        - x: Input tensor (batch_size, n_channels, n_timepoints)
        
        Returns:
        - logits: Classification logits
        """
        batch_size = x.size(0)
        
        # Channel embedding: (batch_size, n_channels, d_model)
        x = self.channel_embedding(x)
        
        # Add positional encoding
        x = x + self.pos_encoding
        
        # Transformer
        x = self.transformer(x)  # (batch_size, n_channels, d_model)
        
        # Global average pooling
        x = x.mean(dim=1)  # (batch_size, d_model)
        
        # Classification
        logits = self.classifier(x)
        
        return logits

class EEGFoundationModelPipeline:
    """EEG classification pipeline using foundation models"""
    
    def __init__(self, subject_id, fs=500, model_type='eegformer', device=None):
        """
        Initialize the EEG foundation model pipeline
        
        Parameters:
        - subject_id: Subject identifier
        - fs: Sampling frequency (default 500 Hz)
        - model_type: Type of model ('eegformer', 'simple_transformer', 'huggingface')
        - device: Device to use ('cuda' or 'cpu')
        """
        self.subject_id = subject_id
        self.fs = fs
        self.model_type = model_type
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.channel_names = [
            "O1", "Oz", "O2",
            "PO7", "PO3", "POz", "PO4", "PO8",
            "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
            "TP9", "TP7", 
            "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
            "TP8", "TP10",
            "T7",
            "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
            "T8",
            "FT7",
            "FC5", "FC3", "FC1", "FC2", "FC4", "FC6",
            "FT8", "FT10",
            "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8",
            "AF7", "AF3", "AF4", "AF8",
            "Fp1", "Fpz", "Fp2", "MGFP"
        ]
        
        print(f"Using device: {self.device}")
        
    def load_data(self):
        """Load training and test data"""
        # Load training data
        rest_train = np.load(f'training_data/inner_vs_rest/{self.subject_id}-rest-train.npy')
        inner_train = np.load(f'training_data/inner_vs_rest/{self.subject_id}-inner-train.npy')
        
        # Load test data
        rest_test = np.load(f'training_data/inner_vs_rest/{self.subject_id}-rest-test.npy')
        inner_test = np.load(f'training_data/inner_vs_rest/{self.subject_id}-inner-test.npy')
        
        # Combine training data
        X_train = np.concatenate([rest_train, inner_train], axis=0)
        y_train = np.concatenate([np.zeros(len(rest_train)), np.ones(len(inner_train))])
        
        # Combine test data
        X_test = np.concatenate([rest_test, inner_test], axis=0)
        y_test = np.concatenate([np.zeros(len(rest_test)), np.ones(len(inner_test))])
        
        print(f"Training data shape: {X_train.shape}")
        print(f"Test data shape: {X_test.shape}")
        print(f"Training labels: Rest={len(rest_train)}, Inner={len(inner_train)}")
        print(f"Test labels: Rest={len(rest_test)}, Inner={len(inner_test)}")
        
        return X_train, y_train, X_test, y_test
    
    def preprocess_data(self, X_train, X_test):
        """Preprocess EEG data"""
        # Standardize across time dimension for each channel
        X_train_processed = []
        X_test_processed = []
        
        for i in range(X_train.shape[1]):  # For each channel
            scaler = StandardScaler()
            
            # Fit on training data and transform both train and test
            train_channel = X_train[:, i, :].reshape(-1, 1)
            test_channel = X_test[:, i, :].reshape(-1, 1)
            
            train_channel_scaled = scaler.fit_transform(train_channel)
            test_channel_scaled = scaler.transform(test_channel)
            
            X_train_processed.append(train_channel_scaled.reshape(X_train.shape[0], -1))
            X_test_processed.append(test_channel_scaled.reshape(X_test.shape[0], -1))
        
        X_train_processed = np.stack(X_train_processed, axis=1)
        X_test_processed = np.stack(X_test_processed, axis=1)
        
        return X_train_processed, X_test_processed
    
    def create_model(self, n_channels, n_timepoints):
        """Create the specified model"""
        
        if self.model_type == 'eegformer':
            model = EEGFormerClassifier(
                n_channels=n_channels,
                n_timepoints=n_timepoints,
                d_model=128,
                nhead=8,
                num_layers=4,
                num_classes=2,
                dropout=0.1,
                patch_size=50
            )
        elif self.model_type == 'simple_transformer':
            model = SimpleEEGTransformer(
                n_channels=n_channels,
                n_timepoints=n_timepoints,
                d_model=64,
                nhead=4,
                num_layers=2,
                num_classes=2,
                dropout=0.1
            )
        elif self.model_type == 'huggingface':
            # For demonstration - you would need to adapt a pretrained model
            # This is a placeholder showing how you might use a HuggingFace model
            try:
                from transformers import AutoModel, AutoConfig
                config = AutoConfig.from_pretrained('microsoft/DialoGPT-medium')
                config.num_labels = 2
                base_model = AutoModel.from_pretrained('microsoft/DialoGPT-medium', config=config)
                
                # Adapt the model for EEG data
                model = nn.Sequential(
                    nn.Linear(n_channels * n_timepoints, 512),
                    nn.ReLU(),
                    nn.Dropout(0.2),
                    nn.Linear(512, 256),
                    nn.ReLU(),
                    nn.Dropout(0.2),
                    nn.Linear(256, 2)
                )
            except:
                print("Could not load HuggingFace model, falling back to simple transformer")
                model = SimpleEEGTransformer(
                    n_channels=n_channels,
                    n_timepoints=n_timepoints,
                    d_model=64,
                    nhead=4,
                    num_layers=2,
                    num_classes=2,
                    dropout=0.1
                )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        return model.to(self.device)
    
    def train_model(self, model, train_loader, val_loader, num_epochs=1000, patience=50):
        """Train the model with early stopping"""
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)
        
        best_val_loss = float('inf')
        best_model_state = None
        epochs_without_improvement = 0
        
        train_losses = []
        val_losses = []
        val_accuracies = []
        
        for epoch in range(num_epochs):
            # Training
            model.train()
            train_loss = 0.0
            
            for batch_data, batch_labels in train_loader:
                batch_data = batch_data.to(self.device)
                batch_labels = batch_labels.to(self.device)
                
                optimizer.zero_grad()
                outputs = model(batch_data)
                loss = criterion(outputs, batch_labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                
                train_loss += loss.item()
            
            # Validation
            model.eval()
            val_loss = 0.0
            correct = 0
            total = 0
            
            with torch.no_grad():
                for batch_data, batch_labels in val_loader:
                    batch_data = batch_data.to(self.device)
                    batch_labels = batch_labels.to(self.device)
                    
                    outputs = model(batch_data)
                    loss = criterion(outputs, batch_labels)
                    val_loss += loss.item()
                    
                    _, predicted = torch.max(outputs.data, 1)
                    total += batch_labels.size(0)
                    correct += (predicted == batch_labels).sum().item()
            
            avg_train_loss = train_loss / len(train_loader)
            avg_val_loss = val_loss / len(val_loader)
            val_accuracy = 100 * correct / total
            
            train_losses.append(avg_train_loss)
            val_losses.append(avg_val_loss)
            val_accuracies.append(val_accuracy)
            
            scheduler.step(avg_val_loss)
            
            if (epoch + 1) % 10 == 0:
                print(f'Epoch [{epoch+1}/{num_epochs}], Train Loss: {avg_train_loss:.4f}, '
                      f'Val Loss: {avg_val_loss:.4f}, Val Acc: {val_accuracy:.2f}%')
            
            # Early stopping
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_model_state = model.state_dict().copy()
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                
                if epochs_without_improvement >= patience:
                    print(f'Early stopping after {epoch+1} epochs')
                    break
        
        # Load best model
        model.load_state_dict(best_model_state)
        
        return model, train_losses, val_losses, val_accuracies
    
    def evaluate_model(self, model, test_loader):
        """Evaluate model on test set"""
        model.eval()
        correct = 0
        total = 0
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch_data, batch_labels in test_loader:
                batch_data = batch_data.to(self.device)
                batch_labels = batch_labels.to(self.device)
                
                outputs = model(batch_data)
                _, predicted = torch.max(outputs.data, 1)
                
                total += batch_labels.size(0)
                correct += (predicted == batch_labels).sum().item()
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(batch_labels.cpu().numpy())
        
        accuracy = 100 * correct / total
        
        print(f'Test Accuracy: {accuracy:.2f}%')
        print('\nClassification Report:')
        print(classification_report(all_labels, all_predictions, target_names=['Rest', 'Inner']))
        
        return accuracy, all_predictions, all_labels
    
    def cross_validate(self, X, y, n_splits=5):
        """Perform cross-validation"""
        kfold = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        cv_scores = []
        
        for fold, (train_idx, val_idx) in enumerate(kfold.split(X, y)):
            print(f"\nFold {fold + 1}/{n_splits}")
            print("-" * 30)
            
            X_train_fold = X[train_idx]
            y_train_fold = y[train_idx]
            X_val_fold = X[val_idx]
            y_val_fold = y[val_idx]
            
            # Create datasets and dataloaders
            train_dataset = EEGDataset(X_train_fold, y_train_fold)
            val_dataset = EEGDataset(X_val_fold, y_val_fold)
            
            train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
            
            # Create and train model
            model = self.create_model(X.shape[1], X.shape[2])
            model, _, _, _ = self.train_model(model, train_loader, val_loader, num_epochs=50, patience=10)
            
            # Evaluate on validation set
            val_accuracy, _, _ = self.evaluate_model(model, val_loader)
            cv_scores.append(val_accuracy)
            
            print(f"Fold {fold + 1} Accuracy: {val_accuracy:.2f}%")
        
        print(f"\nCross-validation results:")
        print(f"Mean CV Accuracy: {np.mean(cv_scores):.2f}% (+/- {np.std(cv_scores) * 2:.2f}%)")
        
        return cv_scores
    
    def plot_training_history(self, train_losses, val_losses, val_accuracies):
        """Plot training history"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Plot losses
        ax1.plot(train_losses, label='Training Loss')
        ax1.plot(val_losses, label='Validation Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Plot validation accuracy
        ax2.plot(val_accuracies, label='Validation Accuracy', color='green')
        ax2.set_title('Validation Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig(f'training_history_{self.subject_id}_{self.model_type}.png')
        plt.show()
    
    def analyze_attention_weights(self, model, test_loader):
        """Analyze attention weights (for transformer models)"""
        if not hasattr(model, 'transformer'):
            print("Model does not have attention weights to analyze")
            return
        
        model.eval()
        attention_weights = []
        
        with torch.no_grad():
            for batch_data, batch_labels in test_loader:
                batch_data = batch_data.to(self.device)
                
                # Get attention weights from the last layer
                # This is a simplified version - actual implementation depends on model structure
                outputs = model(batch_data)
                
                # For demonstration, we'll just show that this is where you'd extract attention
                # In practice, you'd need to modify the model to return attention weights
                break
        
        print("Attention weight analysis would be implemented here")
        print("This requires modifying the model to return attention weights")
    
    def run_pipeline(self):
        """Run the complete foundation model pipeline"""
        print(f"Running EEG Foundation Model Pipeline for Subject {self.subject_id}")
        print(f"Model type: {self.model_type}")
        print("=" * 70)
        
        # Load data
        X_train, y_train, X_test, y_test = self.load_data()
        
        # Preprocess data
        print("\nPreprocessing data...")
        X_train_processed, X_test_processed = self.preprocess_data(X_train, X_test)
        
        # Create datasets
        train_dataset = EEGDataset(X_train_processed, y_train)
        test_dataset = EEGDataset(X_test_processed, y_test)
        
        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
        
        # Create model
        print(f"\nCreating {self.model_type} model...")
        model = self.create_model(X_train.shape[1], X_train.shape[2])
        
        print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
        
        # Train model
        print("\nTraining model...")
        model, train_losses, val_losses, val_accuracies = self.train_model(
            model, train_loader, test_loader, num_epochs=100, patience=15
        )
        
        # Evaluate on test set
        print("\nEvaluating on test set...")
        test_accuracy, predictions, labels = self.evaluate_model(model, test_loader)
        
        # Plot training history
        self.plot_training_history(train_losses, val_losses, val_accuracies)
        
        # Cross-validation
        print("\nPerforming cross-validation...")
        cv_scores = self.cross_validate(X_train_processed, y_train)
        
        # Analyze attention (if applicable)
        self.analyze_attention_weights(model, test_loader)
        
        return {
            'model': model,
            'test_accuracy': test_accuracy,
            'cv_scores': cv_scores,
            'train_losses': train_losses,
            'val_losses': val_losses,
            'val_accuracies': val_accuracies,
            'predictions': predictions,
            'labels': labels
        }

# Example usage
if __name__ == "__main__":
    import sys
    
    # Set subject ID and model type
    subject_id = 'P007'
    model_type = 'eegformer'  # Options: 'eegformer', 'simple_transformer', 'huggingface'
    
    # Redirect output to log file
    f = open(f'logs/foundation_classifier_{subject_id}_{model_type}.log', 'w')
    sys.stdout = f
    
    # Initialize pipeline
    pipeline = EEGFoundationModelPipeline(subject_id, fs=500, model_type=model_type)
    
    # Run the complete pipeline
    results = pipeline.run_pipeline()
    
    # Print summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    print(f"\nModel type: {model_type}")
    print(f"Test accuracy: {results['test_accuracy']:.2f}%")
    print(f"CV accuracy: {np.mean(results['cv_scores']):.2f}% (+/- {np.std(results['cv_scores']) * 2:.2f}%)")
    print(f"Best validation accuracy: {max(results['val_accuracies']):.2f}%")
    
    # Close log file
    f.close()
    
    # Also run comparison with different model types
    print("\n" + "="*70)
    print("COMPARING MODEL TYPES")
    print("="*70)
    
    model_types = ['simple_transformer', 'eegformer']
    comparison_results = {}
    
    for model_type in model_types:
        print(f"\nTesting {model_type}...")
        pipeline = EEGFoundationModelPipeline(subject_id, fs=500, model_type=model_type)
        results = pipeline.run_pipeline()
        comparison_results[model_type] = results
        print(f"{model_type} - Test accuracy: {results['test_accuracy']:.2f}%")
    
    # Print comparison
    print("\n" + "="*70)
    print("MODEL COMPARISON RESULTS")
    print("="*70)
    
    for model_type, results in comparison_results.items():
        print(f"{model_type}:")
        print(f"  Test Accuracy: {results['test_accuracy']:.2f}%")
        print(f"  CV Accuracy: {np.mean(results['cv_scores']):.2f}% (+/- {np.std(results['cv_scores']) * 2:.2f}%)")
        print(f"  Best Val Accuracy: {max(results['val_accuracies']):.2f}%")
        print()