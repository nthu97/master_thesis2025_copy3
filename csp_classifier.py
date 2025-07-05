import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, balanced_accuracy_score
from sklearn.pipeline import Pipeline
from mne.decoding import CSP
import matplotlib.pyplot as plt
import seaborn as sns

# Configuration
SUBJECT_ID = 'P010'  # Change this to analyze different subjects

def load_subject_data(subject_id):
    """
    Load data for a single subject
    """
    # Define file paths for the subject
    rest_file = f'preprocessed_3s/classes/{subject_id}-S001-inner-001-rest.npy'
    inner_file = f'preprocessed_3s/classes/{subject_id}-S001-inner-001-inner.npy'
    
    try:
        # Load rest data (class 0)
        rest_data = np.load(rest_file)
        print(f"Loaded {rest_file}")
        print(f"Rest shape: {rest_data.shape}")
        
        # Load inner speech data (class 1) 
        inner_data = np.load(inner_file)
        print(f"Loaded {inner_file}")
        print(f"Inner shape: {inner_data.shape}")
        
        # Combine data and create labels
        X = np.concatenate([rest_data, inner_data], axis=0)
        y = np.concatenate([
            np.zeros(len(rest_data)),      # Rest = 0
            np.ones(len(inner_data))       # Inner = 1
        ])
        
        # Basic preprocessing
        if np.isnan(X).any() or np.isinf(X).any():
            print("Warning: Found NaN or Inf values, replacing with zeros")
            X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Normalize each trial
        for trial in range(X.shape[0]):
            trial_data = X[trial]
            mean_val = np.mean(trial_data, axis=1, keepdims=True)
            std_val = np.std(trial_data, axis=1, keepdims=True)
            X[trial] = (trial_data - mean_val) / (std_val + 1e-8)
        
        print(f"Final data shape: {X.shape}")
        print(f"Class distribution: Rest={np.sum(y==0)}, Inner={np.sum(y==1)}")
        
        return X, y.astype(int)
        
    except Exception as e:
        print(f"Error loading data for {subject_id}: {e}")
        return None, None

def evaluate_csp_classifier(X, y):
    """
    Evaluate CSP + LDA classifier
    """
    print(f"\nEvaluating CSP classifier...")
    print(f"Data shape: {X.shape}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # Create CSP + LDA pipeline
    csp = CSP(n_components=6, reg=None, log=True, norm_trace=False)
    lda = LinearDiscriminantAnalysis()
    pipeline = Pipeline([('CSP', csp), ('LDA', lda)])
    
    # Cross-validation
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5)
    print(f"Cross-validation scores: {cv_scores}")
    print(f"Mean CV accuracy: {np.mean(cv_scores):.3f} ± {np.std(cv_scores):.3f}")
    
    # Fit and test
    pipeline.fit(X_train, y_train)
    test_score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    # Calculate balanced accuracy (better for imbalanced data)
    balanced_acc = balanced_accuracy_score(y_test, y_pred)
    
    print(f"Test accuracy: {test_score:.3f}")
    print(f"Balanced accuracy: {balanced_acc:.3f}")
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Rest', 'Inner']))
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Rest', 'Inner'], yticklabels=['Rest', 'Inner'])
    plt.title(f'Confusion Matrix - Subject {SUBJECT_ID}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.show()
    
    return pipeline, test_score, balanced_acc

def plot_csp_patterns(pipeline):
    """
    Plot CSP spatial patterns
    """
    csp = pipeline.named_steps['CSP']
    patterns = csp.patterns_
    n_components = patterns.shape[1]
    
    # Calculate grid size
    n_cols = 3
    n_rows = (n_components + n_cols - 1) // n_cols  # Ceiling division
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 4*n_rows))
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    axes = axes.flatten()
    
    for i in range(n_components):
        pattern = patterns[:, i]
        axes[i].bar(range(len(pattern)), pattern)
        axes[i].set_title(f'CSP Component {i+1}')
        axes[i].set_xlabel('Channel')
        axes[i].set_ylabel('Weight')
        axes[i].grid(True, alpha=0.3)
    
    # Hide unused subplots
    for i in range(n_components, len(axes)):
        axes[i].set_visible(False)
    
    plt.suptitle(f'CSP Spatial Patterns - Subject {SUBJECT_ID}')
    plt.tight_layout()
    plt.show()

def main():
    print(f"Analyzing Subject: {SUBJECT_ID}")
    print("="*50)
    
    # Load data for the subject
    X, y = load_subject_data(SUBJECT_ID)
    
    if X is None:
        print("Failed to load data. Check file paths and subject ID.")
        return
    
    # Calculate chance level
    chance_level = max(np.mean(y), 1 - np.mean(y))
    print(f"Chance level: {chance_level:.3f}")
    
    # Evaluate classifier
    pipeline, test_accuracy, balanced_accuracy = evaluate_csp_classifier(X, y)
    
    # Plot CSP patterns
    print("\nPlotting CSP spatial patterns...")
    plot_csp_patterns(pipeline)
    
    # Summary
    print(f"\n{'='*50}")
    print(f"SUMMARY FOR SUBJECT {SUBJECT_ID}")
    print(f"Test Accuracy: {test_accuracy:.3f}")
    print(f"Balanced Accuracy: {balanced_accuracy:.3f}")
    print(f"Chance Level: {chance_level:.3f}")
    print(f"Performance: {'Above chance' if balanced_accuracy > 0.5 else 'At/below chance'}")
    print(f"{'='*50}")
    
    return pipeline, test_accuracy

if __name__ == '__main__':
    pipeline, accuracy = main()