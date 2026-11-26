import numpy as np
from sklearn.datasets import make_classification
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB

# 1. Generate a sample binary classification dataset
X, y = make_classification(
    n_samples=1000, n_features=10, n_classes=2, random_state=42
)

# 2. Initialize the Naive Bayes model and Stratified K-Fold
# StratifiedKFold preserves class balance across all folds
model = GaussianNB()
k = 5
skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)

# Dictionary to store metrics across folds
metrics = {
    "accuracy": [],
    "error": [],
    "tp": [],
    "tn": [],
    "fp": [],
    "fn": [],
    "recall": [],
    "specificity": [],
    "f1": [],
    "auc": [],
}

# 3. Perform K-Fold Cross-Validation
for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
  X_train, X_test = X[train_idx], X[test_idx]
  y_train, y_test = y[train_idx], y[test_idx]

  # Train the model
  model.fit(X_train, y_train)

  # Make class predictions and probability predictions (for AUC)
  y_pred = model.predict(X_test)
  y_prob = model.predict_proba(X_test)[:, 1]

  # Extract confusion matrix values (for binary classification)
  tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

  # Calculate metrics
  acc = accuracy_score(y_test, y_pred)
  err = 1.0 - acc
  rec = recall_score(y_test, y_pred)  # Sensitivity / True Positive Rate
  spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0  # True Negative Rate
  f1 = f1_score(y_test, y_pred)
  auc = roc_auc_score(y_test, y_prob)

  # Store fold results
  metrics["accuracy"].append(acc)
  metrics["error"].append(err)
  metrics["tp"].append(tp)
  metrics["tn"].append(tn)
  metrics["fp"].append(fp)
  metrics["fn"].append(fn)
  metrics["recall"].append(rec)
  metrics["specificity"].append(spec)
  metrics["f1"].append(f1)
  metrics["auc"].append(auc)

# 4. Print Average Results Across All K Folds
print(f"--- {k}-Fold Cross-Validation Results ---")
print(f"Accuracy:    {np.mean(metrics['accuracy']):.4f}")
print(f"Error Rate:  {np.mean(metrics['error']):.4f}")
print(f"Recall:      {np.mean(metrics['recall']):.4f}")
print(f"Specificity: {np.mean(metrics['specificity']):.4f}")
print(f"F1-Score:    {np.mean(metrics['f1']):.4f}")
print(f"ROC AUC:     {np.mean(metrics['auc']):.4f}")
print("\n--- Average Confusion Matrix Counts per Fold ---")
print(f"TP: {np.mean(metrics['tp']):.1f} | TN: {np.mean(metrics['tn']):.1f}")
print(f"FP: {np.mean(metrics['fp']):.1f} | FN: {np.mean(metrics['fn']):.1f}")
