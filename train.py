import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import utils 



class EEGDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)
        
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class PatchEmbedding(nn.Module):
    def __init__(self, num_electrodes=63, sampling_rate=5001, hid_channels=40):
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
    def __init__(self, num_electrodes=63, sampling_rate=5001, embed_dropout=0.5,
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
        # Shape check for debugging
        x = self.patch_embedding(x)  # This should output (batch, electrodes, hidden_dim)
        b, n, c = x.shape
        # print(f"After patch embedding: {x.shape}")
        
        # Make sure positional embedding matches the sequence length
        pos_emb = self.pos_embedding[:, :n, :c]
        x = x + pos_emb
        x = self.dropout(x)
        
        for attn, ff in self.layers:
            x = attn(x)
            x = ff(x)
            
        x = x.mean(dim=1)  # Global average pooling
        return self.mlp_head(x)
def train_model(model, train_loader, val_loader, criterion, optimizer, n_epochs=100, device='cuda', patience=50):
    model = model.to(device)
    best_val_acc = 0
    patience_counter = 0
    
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
        
        print(f'Epoch [{epoch+1}/{n_epochs}]')
        print(f'Train Loss: {train_loss/len(train_loader):.4f}, Train Acc: {train_acc:.2f}%')
        print(f'Val Loss: {val_loss/len(val_loader):.4f}, Val Acc: {val_acc:.2f}%')
        print('--------------------')
        
        # Save best model and periodic checkpoints
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'best_model.pth')
            patience_counter = 0
        else:
            patience_counter += 1
            
        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            checkpoint_path = f'checkpoint_epoch_{epoch+1}.pth'
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss/len(train_loader),
                'val_loss': val_loss/len(val_loader),
                'train_acc': train_acc,
                'val_acc': val_acc,
                'best_val_acc': best_val_acc
            }, checkpoint_path)
            print(f'Saved checkpoint at epoch {epoch+1}')
            
        if patience_counter >= patience:
            print(f'Early stopping triggered after epoch {epoch+1}')
            break

def load_and_preprocess_data(class_paths):
    """
    Load and preprocess multiple .npy files for each class
    
    Args:
        class_paths: dict where keys are class labels (0 or 1) and values are lists of file paths
    Returns:
        X: combined and preprocessed data
        y: labels
    """
    all_data = []
    all_labels = []
    
    for class_label, paths in class_paths.items():
        for path in paths:
            try:
                data = np.load(path)
                # Print shape and check for NaN/Inf for each file
                print(f"Loaded {path}")
                print(f"Shape: {data.shape}")
                print(f"Contains NaN: {np.isnan(data).any()}")
                print(f"Contains Inf: {np.isinf(data).any()}")
                print("--------------------")
                
                # Normalize each file independently
                data = (data - np.mean(data, axis=(0, 2), keepdims=True)) / (np.std(data, axis=(0, 2), keepdims=True) + 1e-8)
                
                all_data.append(data)
                all_labels.extend([class_label] * len(data))
            except Exception as e:
                print(f"Error loading {path}: {str(e)}")
    
    # Combine all data
    X = np.concatenate(all_data, axis=0)
    y = np.array(all_labels)
    
    return X, y

import numpy as np
from scipy.interpolate import interp1d

class EEGAugmenter:
    def __init__(self, p=0.5):
        """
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
        
        # Ensure data is 2D (channels x time)
        if len(data.shape) == 3:
            data = data.squeeze(0)  # Remove batch dimension if present
            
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
        
        # Restore original shape if needed
        if len(data.shape) == 3:
            final_data = final_data[np.newaxis, ...]
            
        return final_data
    
    def channel_dropout(self, data, drop_rate=0.1):
        """Randomly set some channels to zero"""
        if np.random.random() > self.p:
            return data
            
        if len(data.shape) == 3:
            mask = np.random.random(data.shape[1]) > drop_rate
            masked_data = data.copy()
            masked_data[:, ~mask] = 0
        else:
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
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)
        self.augmenter = augmenter
        self.train = train
        
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        X = self.X[idx].numpy()
        
        # Apply augmentation only during training
        if self.train and self.augmenter is not None:
            X = self.augmenter.apply_augmentations(X)
            
        return torch.FloatTensor(X), self.y[idx]
    

def main():
# Define paths for each class
    class_paths = {
        0: [  # Class 0 (rest) paths

            # nowe
            r'preprocessed\classes\P002-S001-inner-001-rest.npy',
            r'preprocessed\classes\P004-S001-inner-001-rest.npy',
            r'preprocessed\classes\P005-S001-inner-001-rest.npy',
            r'preprocessed\classes\P006-S001-inner-001-rest.npy',
            r'preprocessed\classes\P007-S001-inner-001-rest.npy',
            r'preprocessed\classes\P008-S001-inner-001-rest.npy',
            r'preprocessed\classes\P009-S001-inner-001-rest.npy',
            r'preprocessed\classes\P010-S001-inner-001-rest.npy', 
        ],
        1: [  # Class 1 (inner) paths
            r'preprocessed\classes\P003-S001-inner-001-rest.npy', # no rest in this one
            r'preprocessed\classes\P003-S001-inner-001-inner.npy', 
            r'preprocessed\classes\P003-S002-inner-001-rest.npy', # no rest in this one
            r'preprocessed\classes\P003-S002-inner-001-inner.npy',
            r'preprocessed\classes\P004-S001-inner-001-inner.npy', # no rest in this one
            r'preprocessed\classes\P004-S001-inner-001-rest.npy',
            r'preprocessed\classes\P005-S001-inner-001-inner.npy',
            r'preprocessed\classes\P006-S001-inner-001-inner.npy',
            r'preprocessed\classes\P007-S001-inner-001-inner.npy',
            r'preprocessed\classes\P008-S001-inner-001-inner.npy',
            r'preprocessed\classes\P009-S001-inner-001-inner.npy',
            r'preprocessed\classes\P010-S001-inner-001-inner.npy',
            
        ]
    }
    
    # Load and preprocess data
    X, y = load_and_preprocess_data(class_paths)
    
    print("\nFinal dataset statistics:")
    print(f"Total samples: {len(X)}")
    print(f"Class distribution: {np.bincount(y)}")
    
    # Split data with stratification
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Create augmenter
    augmenter = EEGAugmenter(p=0.5)
    
    # Create datasets with augmentation
    train_dataset = AugmentedEEGDataset(X_train, y_train, augmenter=augmenter, train=True)
    test_dataset = AugmentedEEGDataset(X_test, y_test, augmenter=None, train=False)
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
    
    # Initialize model, criterion, and optimizer
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Conformer(num_electrodes=63, 
                     sampling_rate=5001,
                     hid_channels=40,
                     depth=6,
                     heads=10,
                     dropout=0.5,
                     forward_expansion=4,
                     forward_dropout=0.5,
                     num_classes=2)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0.01)
    
    # Train the model
    train_model(model, train_loader, test_loader, criterion, optimizer, n_epochs=100, device=device)
    
    # Test the model
    model.load_state_dict(torch.load('best_model.pth'))
    model.eval()
    
    test_correct = 0
    test_total = 0
    
    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            outputs = model(batch_X)
            _, predicted = torch.max(outputs.data, 1)
            test_total += batch_y.size(0)
            test_correct += (predicted == batch_y).sum().item()
    
    test_acc = 100 * test_correct / test_total
    print(f'Final Test Accuracy: {test_acc:.2f}%')

if __name__ == '__main__':
    main()