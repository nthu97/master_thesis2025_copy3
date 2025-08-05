"""
Validation script to test that our approach replicates test_mirepnet_model.py exactly.
This loads P006 training data using the exact same functions as test_mirepnet_model.py.
"""

# Import ALL the exact same functions from test_mirepnet_model.py
from test_mirepnet_model import (
    SUBJECT_IDS, DATASET_CONFIG, CLASSIFICATION_SCENARIOS,
    CHANNEL_POSITIONS, OUR_CHANNELS, MIREPNET_CHANNELS,
    PatchEmbedding, MultiHeadAttention, ResidualAdd, FeedForwardBlock,
    TransformerEncoderBlock, TransformerEncoder, MIRepNet,
    pad_missing_channels, euclidean_alignment, preprocess_data,
    load_test_data, evaluate_model
)
import numpy as np
import torch
import pickle
from pathlib import Path

def load_model_with_correct_arch(model_path):
    """Load trained model with correct architecture from model file"""
    print(f"Loading model from {model_path}...")
    
    try:
        with open(model_path, 'rb') as f:
            model_package = pickle.load(f)
        
        # Determine architecture from actual weights (config metadata is wrong)
        state_dict = model_package['model_state_dict']
        
        # Get actual embedding size from classifier head
        clshead_weight = state_dict.get('clshead.weight')
        emb_size = clshead_weight.shape[1] if clshead_weight is not None else 128
        
        # Count transformer layers
        transformer_layers = set()
        for key in state_dict.keys():
            if key.startswith('transformer.'):
                layer_num = int(key.split('.')[1])
                transformer_layers.add(layer_num)
        depth = len(transformer_layers)
        
        n_classes = 2
        num_channels = 45
        
        print(f"Actual model architecture from weights: emb_size={emb_size}, depth={depth}, n_classes={n_classes}, channels={num_channels}")
        
        # Create model with correct architecture from weights
        model = MIRepNet(
            emb_size=emb_size,
            depth=depth,
            n_classes=n_classes,
            num_channels=num_channels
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

def main():
    print("P006 Training Data Validation")
    print("=" * 50)
    print("Testing P006 training data using EXACT functions from test_mirepnet_model.py")
    
    # Check device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load the trained search_vs_selection model
    models_dir = Path("classification_models_mirepnet")
    model_candidates = list(models_dir.glob("*search_vs_selection*/mirepnet_model.pkl"))
    
    if not model_candidates:
        print("No search_vs_selection model found!")
        return
    
    model_path = model_candidates[0]
    print(f"Using model: {model_path}")
    
    # Load model using custom function with correct architecture
    model, model_package = load_model_with_correct_arch(model_path)
    if model is None:
        return
    
    # Load P006 training data using EXACT same function
    print(f"\nLoading P006 training data...")
    X_test, y_test = load_test_data(
        DATASET_CONFIG['name'], 
        'search_vs_selection', 
        ['P006'],  # Only P006
        use_train=True  # Use training data instead of test
    )
    
    if X_test is None:
        print("Failed to load P006 training data")
        return
    
    # Evaluate using EXACT same function
    print(f"\n{'='*50}")
    print("VALIDATION: P006 TRAINING DATA")
    print(f"{'='*50}")
    
    accuracy, balanced_acc, predictions, probabilities = evaluate_model(
        model, X_test, y_test, device
    )
    
    # Compare with expected performance
    reported_acc = model_package.get('test_accuracy', 0)
    reported_bal_acc = model_package.get('balanced_accuracy', 0)
    
    print(f"\nValidation Results:")
    print(f"  Expected (on training): ~95-100% accuracy")
    print(f"  Actual: {accuracy:.3f} accuracy")
    print(f"  Model's reported test accuracy: {reported_acc:.3f}")
    
    # Validation check
    if accuracy > 0.90:  # Should be very high on training data
        print(f"\nSUCCESS: Validation passed!")
        print(f"P006 training data gives high accuracy ({accuracy:.3f})")
        print(f"This confirms our data loading and preprocessing works correctly")
        return True
    else:
        print(f"\nFAILED: Validation failed!")
        print(f"P006 training data should give >90% accuracy, got {accuracy:.3f}")
        print(f"There's an issue with data loading or preprocessing")
        return False

if __name__ == "__main__":
    main()