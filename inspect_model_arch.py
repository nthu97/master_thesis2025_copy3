import pickle
from pathlib import Path

model_path = Path('classification_models_mirepnet/preprocessed_3s_ml_nobad_search_vs_selection_mirepnet/mirepnet_model.pkl')
with open(model_path, 'rb') as f:
    model_package = pickle.load(f)

# Look at actual weight shapes to determine architecture
state_dict = model_package['model_state_dict']

print("Analyzing model weights to determine actual architecture:")
print("\nKey layer shapes:")
for key, tensor in state_dict.items():
    if 'embedding' in key and 'projection' in key and 'weight' in key:
        print(f"  {key}: {tensor.shape}")
    elif 'clshead' in key and 'weight' in key:
        print(f"  {key}: {tensor.shape}")
    elif 'transformer.0' in key and 'fn.0.weight' in key:
        print(f"  {key}: {tensor.shape} (LayerNorm)")
    elif 'transformer.0' in key and 'keys.weight' in key:
        print(f"  {key}: {tensor.shape} (Attention)")

# Count transformer layers
transformer_layers = set()
for key in state_dict.keys():
    if key.startswith('transformer.'):
        layer_num = int(key.split('.')[1])
        transformer_layers.add(layer_num)

print(f"\nTransformer layers found: {sorted(transformer_layers)}")
print(f"Depth: {len(transformer_layers)}")

# Determine embedding size from projection layer
emb_proj_weight = state_dict.get('embedding.projection.0.weight')
if emb_proj_weight is not None:
    emb_size = emb_proj_weight.shape[0]  # Output channels
    print(f"Actual embedding size: {emb_size}")

# Determine final layer size from classifier head
clshead_weight = state_dict.get('clshead.weight')
if clshead_weight is not None:
    final_emb_size = clshead_weight.shape[1]  # Input features
    print(f"Final embedding size (from classifier): {final_emb_size}")

print(f"\nCorrected architecture:")
print(f"  emb_size: {final_emb_size}")
print(f"  depth: {len(transformer_layers)}")
print(f"  n_classes: 2")
print(f"  num_channels: 45")