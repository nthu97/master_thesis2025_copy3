"""
Subject-Adaptive MIRepNet Prediction
====================================

This script shows how to adapt the trained MIRepNet model for subject-specific prediction
by computing subject-specific Euclidean Alignment reference from example data.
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
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn import preprocessing
from einops import rearrange
from einops.layers.torch import Rearrange

# Import the same components from the original classifier
from test_mirepnet_model import (
    CHANNEL_POSITIONS, OUR_CHANNELS, MIREPNET_CHANNELS,
    PatchEmbedding, MultiHeadAttention, ResidualAdd, 
    FeedForwardBlock, TransformerEncoderBlock, TransformerEncoder, MIRepNet,
    pad_missing_channels
)

class SubjectAdaptiveMIRepNet:
    """
    A wrapper around the trained MIRepNet that adapts preprocessing to specific subjects
    """
    
    def __init__(self, model_path, device='cuda'):
        self.device = device
        self.model = None
        self.subject_ea_reference = None
        self.label_encoder = None
        
        # Load the trained model
        self.load_model(model_path)
    
    def load_model(self, model_path):
        """Load the trained MIRepNet model"""
        print(f"Loading model from {model_path}...")
        
        try:
            with open(model_path, 'rb') as f:
                model_package = pickle.load(f)
            
            # Create model with same architecture
            self.model = MIRepNet(
                emb_size=128,
                depth=4,
                n_classes=2,
                num_channels=45
            )
            
            self.model.load_state_dict(model_package['model_state_dict'])
            self.model.to(self.device)
            self.model.eval()
            
            print(f"Model loaded successfully!")
            print(f"  Test Accuracy: {model_package.get('test_accuracy', 'N/A'):.3f}")
            print(f"  Dataset: {model_package.get('dataset', 'N/A')}")
            print(f"  Scenario: {model_package.get('scenario', 'N/A')}")
            
        except Exception as e:
            raise RuntimeError(f"Error loading model: {e}")
    
    def compute_subject_ea_reference(self, X_examples, y_examples):
        """
        Compute subject-specific Euclidean Alignment reference from example data
        
        Args:
            X_examples: Shape (n_samples, n_channels, n_timepoints) - example data from target subject
            y_examples: Labels for the examples (used for verification only)
        
        This replaces the multi-subject EA reference with subject-specific one
        """
        print(f"Computing subject-specific EA reference from {len(X_examples)} examples...")
        
        # Compute covariance matrices for this subject's examples
        cov_matrices = []
        for i in range(X_examples.shape[0]):
            cov_matrices.append(np.cov(X_examples[i]))
        
        # Create subject-specific reference (instead of multi-subject average)
        self.subject_ea_reference = np.mean(cov_matrices, axis=0)
        
        # Create label encoder that knows about both classes
        self.label_encoder = preprocessing.LabelEncoder()
        self.label_encoder.fit([0, 1])  # Always fit for both classes
        
        print(f"  Subject EA reference shape: {self.subject_ea_reference.shape}")
        print(f"  Classes in examples: {np.unique(y_examples)}")
        
        return self.subject_ea_reference
    
    def subject_specific_euclidean_alignment(self, X):
        """Apply subject-specific Euclidean Alignment"""
        if self.subject_ea_reference is None:
            raise ValueError("Must call compute_subject_ea_reference() first!")
        
        # Use subject-specific reference instead of multi-subject one
        try:
            sqrtRefEA = fractional_matrix_power(self.subject_ea_reference, -0.5)
        except np.linalg.LinAlgError:
            # If matrix is singular, add small regularization
            regularized_ref = self.subject_ea_reference + np.eye(self.subject_ea_reference.shape[0]) * 1e-6
            sqrtRefEA = fractional_matrix_power(regularized_ref, -0.5)
        
        XEA = np.zeros(X.shape)
        for i in range(X.shape[0]):
            XEA[i] = np.dot(sqrtRefEA, X[i])
        
        return XEA
    
    def preprocess_for_subject(self, X, y):
        """Preprocess data using subject-specific EA reference"""
        print(f"    Preprocessing with subject-specific EA...")
        print(f"    Original data shape: {X.shape}")
        
        # Use subject-specific EA
        X_processed = self.subject_specific_euclidean_alignment(X).astype(np.float32)
        
        # Map channels (same as original)
        X_mapped = pad_missing_channels(X_processed, MIREPNET_CHANNELS, OUR_CHANNELS)
        
        # Process labels
        y_processed = self.label_encoder.transform(y)
        
        print(f"    Processed data shape: {X_mapped.shape}")
        return X_mapped, y_processed
    
    def predict(self, X, y):
        """
        Make predictions on new data using subject-specific preprocessing
        
        Args:
            X: EEG data (n_samples, n_channels, n_timepoints)
            y: True labels (for evaluation)
            
        Returns:
            predictions, probabilities, accuracy, balanced_accuracy
        """
        if self.subject_ea_reference is None:
            raise ValueError("Must call compute_subject_ea_reference() first!")
        
        print(f"Making predictions on {len(X)} samples...")
        
        # Preprocess with subject-specific EA
        X_processed, y_processed = self.preprocess_for_subject(X, y)
        
        # Convert to torch tensors
        X_tensor = torch.FloatTensor(X_processed).to(self.device)
        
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
                _, outputs = self.model(batch_X)
                
                # Get predictions and probabilities
                batch_probs = F.softmax(outputs, dim=1)
                batch_preds = torch.argmax(outputs, dim=1)
                
                predictions.extend(batch_preds.cpu().numpy())
                probabilities.extend(batch_probs.cpu().numpy())
        
        predictions = np.array(predictions)
        probabilities = np.array(probabilities)
        
        # Calculate metrics
        accuracy = accuracy_score(y_processed, predictions)
        balanced_acc = balanced_accuracy_score(y_processed, predictions)
        
        print(f"  Accuracy: {accuracy:.3f}")
        print(f"  Balanced Accuracy: {balanced_acc:.3f}")
        
        return predictions, probabilities, accuracy, balanced_acc

def load_subject_data(subject_id, dataset_name='preprocessed_3s_ml_nobad', scenario='search_vs_selection'):
    """Load data for a specific subject"""
    data_dir = Path("training_data") / dataset_name / scenario
    
    if scenario == 'search_vs_selection':
        search_train = np.load(data_dir / f'{subject_id}-search-train.npy')
        selection_train = np.load(data_dir / f'{subject_id}-selection-train.npy')
        search_test = np.load(data_dir / f'{subject_id}-search-test.npy')
        selection_test = np.load(data_dir / f'{subject_id}-selection-test.npy')
        
        # Combine training data for EA reference computation
        X_train = np.concatenate([search_train, selection_train])
        y_train = np.concatenate([np.zeros(len(search_train)), np.ones(len(selection_train))])
        
        # Combine test data for evaluation
        X_test = np.concatenate([search_test, selection_test])
        y_test = np.concatenate([np.zeros(len(search_test)), np.ones(len(selection_test))])
        
    else:  # inner_vs_rest
        inner_train = np.load(data_dir / f'{subject_id}-inner-train.npy')
        rest_train = np.load(data_dir / f'{subject_id}-rest-train.npy')
        inner_test = np.load(data_dir / f'{subject_id}-inner-test.npy')
        rest_test = np.load(data_dir / f'{subject_id}-rest-test.npy')
        
        X_train = np.concatenate([rest_train, inner_train])
        y_train = np.concatenate([np.zeros(len(rest_train)), np.ones(len(inner_train))])
        
        X_test = np.concatenate([rest_test, inner_test])
        y_test = np.concatenate([np.zeros(len(rest_test)), np.ones(len(inner_test))])
    
    return X_train, y_train, X_test, y_test

def test_subject_adaptation():
    """Test the subject adaptation approach"""
    print("Testing Subject-Adaptive MIRepNet")
    print("=" * 50)
    
    # Configuration
    model_path = Path("classification_models_mirepnet/preprocessed_3s_ml_nobad_search_vs_selection_mirepnet/mirepnet_model.pkl")
    test_subject = 'P005'
    scenario = 'search_vs_selection'
    
    if not model_path.exists():
        print(f"Model not found: {model_path}")
        return
    
    # Load subject data
    print(f"Loading data for {test_subject}...")
    X_train, y_train, X_test, y_test = load_subject_data(test_subject, scenario=scenario)
    print(f"  Train: {X_train.shape}, Test: {X_test.shape}")
    
    # Initialize adaptive model
    adaptive_model = SubjectAdaptiveMIRepNet(model_path)
    
    # Method 1: Use subject's training data for EA reference
    print(f"\n--- Method 1: Using subject's training data ---")
    adaptive_model.compute_subject_ea_reference(X_train, y_train)
    pred1, prob1, acc1, bal_acc1 = adaptive_model.predict(X_test, y_test)
    
    # Method 2: Use only first few samples for EA reference (more realistic)
    print(f"\n--- Method 2: Using only first 20 samples ---")
    n_examples = 20
    adaptive_model.compute_subject_ea_reference(X_train[:n_examples], y_train[:n_examples])
    pred2, prob2, acc2, bal_acc2 = adaptive_model.predict(X_test, y_test)
    
    # Method 3: Use a subset of test data as "calibration" (domain adaptation style)
    print(f"\n--- Method 3: Using first 10 test samples as calibration ---")
    n_cal = 10
    adaptive_model.compute_subject_ea_reference(X_test[:n_cal], y_test[:n_cal])
    pred3, prob3, acc3, bal_acc3 = adaptive_model.predict(X_test[n_cal:], y_test[n_cal:])
    
    # Compare results
    print(f"\n{'='*50}")
    print(f"COMPARISON FOR {test_subject}")
    print(f"{'='*50}")
    print(f"Method 1 (Full training): Acc={acc1:.3f}, Balanced={bal_acc1:.3f}")
    print(f"Method 2 (20 examples):   Acc={acc2:.3f}, Balanced={bal_acc2:.3f}")
    print(f"Method 3 (10 calibration): Acc={acc3:.3f}, Balanced={bal_acc3:.3f}")
    
    # Test on multiple subjects
    print(f"\n{'='*50}")
    print(f"TESTING ON MULTIPLE SUBJECTS")
    print(f"{'='*50}")
    
    subjects = ['P005', 'P006', 'P007', 'P008']
    results = {}
    
    for subject in subjects:
        try:
            print(f"\nTesting {subject}...")
            X_train_subj, y_train_subj, X_test_subj, y_test_subj = load_subject_data(subject, scenario=scenario)
            
            # Use 20 examples for EA reference
            adaptive_model.compute_subject_ea_reference(X_train_subj[:20], y_train_subj[:20])
            pred, prob, acc, bal_acc = adaptive_model.predict(X_test_subj, y_test_subj)
            
            results[subject] = {'accuracy': acc, 'balanced_accuracy': bal_acc}
            print(f"  {subject}: Acc={acc:.3f}, Balanced={bal_acc:.3f}")
            
        except Exception as e:
            print(f"  Error with {subject}: {e}")
    
    # Summary
    if results:
        avg_acc = np.mean([r['accuracy'] for r in results.values()])
        avg_bal_acc = np.mean([r['balanced_accuracy'] for r in results.values()])
        
        print(f"\n{'='*50}")
        print(f"SUMMARY ACROSS {len(results)} SUBJECTS")
        print(f"{'='*50}")
        print(f"Average Accuracy: {avg_acc:.3f}")
        print(f"Average Balanced Accuracy: {avg_bal_acc:.3f}")
        print(f"\nCOMPARE TO:")
        print(f"Original multi-subject (data leakage): 0.930")
        print(f"Individual subjects without adaptation: 0.429-0.608")
        print(f"With subject adaptation: {avg_acc:.3f}")

if __name__ == "__main__":
    test_subject_adaptation()