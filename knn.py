import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    recall_score,
    f1_score,
    roc_auc_score,
    make_scorer
)

# 1. Load dataset and split into train/test sets
data = load_breast_cancer()
X, y = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Build a pipeline with StandardScaler and KNN (k=5)
# Scaling prevents features with larger ranges from dominating distances
knn_pipeline = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
knn_pipeline.fit(X_train, y_train)

# 3. Generate predictions and class probabilities
y_pred = knn_pipeline.predict(X_test)
y_prob = knn_pipeline.predict_proba(X_test)[:, 1]

# 4. Extract Confusion Matrix components (TN, FP, FN, TP)
cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()

# 5. Calculate Classification Metrics
accuracy = accuracy_score(y_test, y_pred)
error_rate = 1 - accuracy
recall = recall_score(y_test, y_pred)               # Sensitivity / True Positive Rate
specificity = tn / (tn + fp)                        # True Negative Rate
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_prob)

print("--- Single Train/Test Split Metrics ---")
print(f"TP: {tp} | TN: {tn} | FP: {fp} | FN: {fn}")
print(f"Accuracy:    {accuracy:.4f}")
print(f"Error Rate:  {error_rate:.4f}")
print(f"Recall:      {recall:.4f}")
print(f"Specificity: {specificity:.4f}")
print(f"F1-Score:    {f1:.4f}")
print(f"ROC-AUC:     {auc:.4f}\n")

# 6. K-Fold Cross-Validation (10-Fold Stratified)
cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

# Custom scorer for specificity (recall of the negative class, pos_label=0)
specificity_scorer = make_scorer(recall_score, pos_label=0)

scoring_metrics = {
    'accuracy': 'accuracy',
    'recall': 'recall',
    'specificity': specificity_scorer,
    'f1': 'f1',
    'auc': 'roc_auc'
}

cv_results = cross_validate(knn_pipeline, X, y, cv=cv, scoring=scoring_metrics)

print("--- 10-Fold Cross-Validation Mean Scores ---")
for metric_name in scoring_metrics:
    scores = cv_results[f'test_{metric_name}']
    print(f"{metric_name.capitalize():<12}: {scores.mean():.4f} (+/- {scores.std():.4f})")
print(f"{'Error Rate':<12}: {1 - cv_results['test_accuracy'].mean():.4f}")
