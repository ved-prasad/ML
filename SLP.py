import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.linear_model import Perceptron
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.metrics import confusion_matrix, roc_auc_score

# 1. Load the Iris dataset
iris = load_iris()
X, y = iris.data, iris.target
classes = np.unique(y)
n_classes = len(classes)

# 2. Initialize K-Fold Cross-Validation (5-Fold Stratified)
k = 5
skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)

# Store metrics for each fold
fold_metrics = []

for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    
    # Standardize features (crucial for Perceptron convergence)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # 3. Initialize and train the Single Layer Perceptron (SLP)
    slp = Perceptron(max_iter=1000, eta0=0.1, random_state=42)
    slp.fit(X_train, y_train)
    
    # Predictions and decision scores (for AUC)
    y_pred = slp.predict(X_test)
    y_score = slp.decision_function(X_test)
    
    # 4. Compute Confusion Matrix & Per-Class TP, TN, FP, FN
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    
    TP = np.diag(cm)
    FP = cm.sum(axis=0) - TP
    FN = cm.sum(axis=1) - TP
    TN = cm.sum() - (TP + FP + FN)
    
    # 5. Calculate Evaluation Metrics (Macro-Averaged across the 3 classes)
    accuracy = np.sum(TP) / np.sum(cm)
    error_rate = 1.0 - accuracy
    
    # Add small epsilon (1e-10) to avoid division by zero
    precision = np.mean(TP / (TP + FP + 1e-10))
    recall = np.mean(TP / (TP + FN + 1e-10))         # Sensitivity / TPR
    specificity = np.mean(TN / (TN + FP + 1e-10))    # TNR
    f1_score = np.mean(2 * TP / (2 * TP + FP + FN + 1e-10))
    
    # Binarize labels for multi-class One-vs-Rest AUC
    y_test_bin = label_binarize(y_test, classes=classes)
    auc = roc_auc_score(y_test_bin, y_score, multi_class='ovr', average='macro')
    
    fold_metrics.append({
        'Fold': fold,
        'TP (Sum)': np.sum(TP),
        'TN (Sum)': np.sum(TN),
        'FP (Sum)': np.sum(FP),
        'FN (Sum)': np.sum(FN),
        'Accuracy': accuracy,
        'Error Rate': error_rate,
        'Recall': recall,
        'Specificity': specificity,
        'F1-Score': f1_score,
        'AUC': auc
    })

# 6. Display Results per Fold and Overall Average
results_df = pd.DataFrame(fold_metrics)
print("--- K-Fold Cross-Validation Results ---")
print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print("\n--- Mean Performance Across All Folds ---")
print(results_df.drop(columns=['Fold']).mean().to_string(float_format=lambda x: f"{x:.4f}"))
