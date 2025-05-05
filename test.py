import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# First, we need to include the model architecture definitions
class PatchEmbedding(nn.Module):
    def __init__(self, num_electrodes=63, sampling_rate=5001, hid_channels=40):
        super().__init__()
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(num_electrodes, hid_channels, kernel_size=25, stride=12),
            nn.BatchNorm1d(hid_channels),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=4, stride=4)
        )
        self.projection = nn.Linear(hid_channels, hid_channels)
        
    def forward(self, x):
        x = self.temporal_conv(x)
        x = x.permute(0, 2, 1)
        x = self.projection(x)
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
        
        pos_emb = self.pos_embedding[:, :n, :c]
        x = x + pos_emb
        x = self.dropout(x)
        
        for attn, ff in self.layers:
            x = attn(x)
            x = ff(x)
            
        x = x.mean(dim=1)
        return self.mlp_head(x)

def predict_eeg(model_path, data_path, device='cuda'):
    """
    Make predictions on a new EEG data file
    
    Args:
        model_path (str): Path to the saved model weights
        data_path (str): Path to the .npy file containing the EEG data
        device (str): Device to run the model on ('cuda' or 'cpu')
        
    Returns:
        predictions (np.ndarray): Array of predicted classes
        probabilities (np.ndarray): Array of class probabilities
    """
    # Set device
    device = torch.device(device if torch.cuda.is_available() and device == 'cuda' else 'cpu')
    print(f"Using device: {device}")
    
    # Load and preprocess the data
    try:
        data = np.load(data_path)
        print(f"Loaded data shape: {data.shape}")
        
        # Apply the same preprocessing as in training
        data = (data - np.mean(data, axis=(0, 2), keepdims=True)) / (np.std(data, axis=(0, 2), keepdims=True) + 1e-8)
        
        # Convert to tensor
        data = torch.FloatTensor(data)
        
    except Exception as e:
        print(f"Error loading data: {str(e)}")
        return None, None
    
    # Initialize model
    model = Conformer(num_electrodes=63, 
                     sampling_rate=5001,
                     hid_channels=40,
                     depth=6,
                     heads=10,
                     dropout=0.5,
                     forward_expansion=4,
                     forward_dropout=0.5,
                     num_classes=2)
    
    # Load model weights
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
        model = model.to(device)
        model.eval()
        print("Model loaded successfully")
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        return None, None
    
    # Create DataLoader
    batch_size = 16
    dataloader = DataLoader(data, batch_size=batch_size, shuffle=False)
    
    # Make predictions
    predictions = []
    probabilities = []
    
    with torch.no_grad():
        for batch in dataloader:
            batch = batch.to(device)
            outputs = model(batch)
            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(outputs, dim=1)
            
            predictions.extend(preds.cpu().numpy())
            probabilities.extend(probs.cpu().numpy())
    
    predictions = np.array(predictions)
    probabilities = np.array(probabilities)
    
    # Print summary
    print("\nPrediction Summary:")
    print(f"Total samples: {len(predictions)}")
    print(f"Class distribution: {np.bincount(predictions)}")
    print(f"Average confidence: {np.mean(np.max(probabilities, axis=1)):.3f}")
    
    return predictions, probabilities

if __name__ == "__main__":
    # Example usage
    MODEL_PATH = "best_model(81.89%).pth"  # Path to your saved model
    DATA_PATH = r"C:\Users\bartek\GitHub\master_thesis\preprocessed\classes\P008-S001-inner-001-inner.npy"  # Path to your new EEG data
    
    predictions, probabilities = predict_eeg(MODEL_PATH, DATA_PATH)
    
    if predictions is not None:
        # You can process the predictions further here
        for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
            print(f"Sample {i+1}: Class {pred} (Confidence: {prob[pred]:.3f})")