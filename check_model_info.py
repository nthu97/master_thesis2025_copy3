import pickle
from pathlib import Path

model_path = Path('classification_models_mirepnet/preprocessed_3s_ml_nobad_search_vs_selection_mirepnet/mirepnet_model.pkl')
with open(model_path, 'rb') as f:
    model_package = pickle.load(f)

print('Model info:')
for key, value in model_package.items():
    if key != 'model_state_dict':
        print(f'  {key}: {value}')