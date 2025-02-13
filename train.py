import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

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
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'best_model.pth')
            patience_counter = 0
        else:
            patience_counter += 1
            
        if patience_counter >= patience:
            print(f'Early stopping triggered after epoch {epoch+1}')
            break

def main():
    # Load data
    data_event99 = np.load('epochs_data_subject3_event99-5to0.npy')
    data_event98 = np.load('epochs_data_subject3_event98-0.5to4.5.npy')
    
    # Print shapes and check for NaN/Inf
    print(f"Event 99 shape: {data_event99.shape}")
    print(f"Event 98 shape: {data_event98.shape}")
    print(f"NaN in event 99: {np.isnan(data_event99).any()}")
    print(f"NaN in event 98: {np.isnan(data_event98).any()}")
    
    # Normalize the data
    data_event99 = (data_event99 - np.mean(data_event99, axis=(0, 2), keepdims=True)) / (np.std(data_event99, axis=(0, 2), keepdims=True) + 1e-8)
    data_event98 = (data_event98 - np.mean(data_event98, axis=(0, 2), keepdims=True)) / (np.std(data_event98, axis=(0, 2), keepdims=True) + 1e-8)
    
    # Prepare labels
    labels_event99 = np.zeros(len(data_event99))
    labels_event98 = np.ones(len(data_event98))
    
    # Combine data
    X = np.concatenate([data_event99, data_event98], axis=0)
    y = np.concatenate([labels_event99, labels_event98])
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Create datasets and dataloaders
    train_dataset = EEGDataset(X_train, y_train)
    test_dataset = EEGDataset(X_test, y_test)
    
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