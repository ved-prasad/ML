import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    recall_score,
    f1_score,
    roc_auc_score,
    make_scorer
)

# 1. Load sample binary classification dataset
data = load_breast_cancer()
X, y = data.data, data.target

# 2. Initialize the Decision Tree Classifier
# max_depth prevents overfitting on training folds
clf = DecisionTreeClassifier(criterion="gini", max_depth=4, random_state=42)

# 3. Configure 5-Fold Stratified Cross-Validation
kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# 4. Generate out-of-fold predictions for confusion matrix metrics
y_pred = cross_val_predict(clf, X, y, cv=kf)
y_prob = cross_val_predict(clf, X, y, cv=kf, method="predict_proba")[:, 1]

# 5. Extract Confusion Matrix components (TP, TN, FP, FN)
tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()

# 6. Calculate overall classification metrics
accuracy = accuracy_score(y, y_pred)
error_rate = 1 - accuracy
recall = recall_score(y, y_pred)                  # Sensitivity / True Positive Rate
specificity = tn / (tn + fp)                      # True Negative Rate
f1 = f1_score(y, y_pred)
auc = roc_auc_score(y, y_prob)

print("--- Overall Out-of-Fold Metrics ---")
print(f"TP: {tp} | TN: {tn} | FP: {fp} | FN: {fn}")
print(f"Accuracy:    {accuracy:.4f}")
print(f"Error Rate:  {error_rate:.4f}")
print(f"Recall:      {recall:.4f}")
print(f"Specificity: {specificity:.4f}")
print(f"F1-Score:    {f1:.4f}")
print(f"ROC-AUC:     {auc:.4f}")

# 7. Alternative: View Mean & Std Dev across individual K-Folds
scoring = {
    "accuracy": "accuracy",
    "recall": "recall",
    "specificity": make_scorer(recall_score, pos_label=0),
    "f1": "f1",
    "roc_auc": "roc_auc"
}

cv_results = cross_validate(clf, X, y, cv=kf, scoring=scoring)

print("\n--- Mean K-Fold Validation Scores ---")
for metric in scoring.keys():
    scores = cv_results[f"test_{metric}"]
    print(f"{metric.capitalize():12s}: {scores.mean():.4f} (+/- {scores.std():.4f})")
print(f"{'Error Rate':12s}: {1 - cv_results['test_accuracy'].mean():.4f}")
