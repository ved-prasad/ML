import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

# 1. Prepare sample data and SVM pipeline with scaling
X, y = make_classification(n_samples=500, n_features=10, n_classes=2, random_state=42)
svm_pipeline = make_pipeline(
    StandardScaler(),
    SVC(kernel='rbf', C=1.0, probability=True, random_state=42)
)

# 2. Define custom scorer for all required metrics
def custom_metrics_scorer(clf, X_val, y_val):
    y_pred = clf.predict(X_val)
    y_prob = clf.predict_proba(X_val)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_val, y_pred).ravel()
    acc = accuracy_score(y_val, y_pred)
    
    return {
        'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn,
        'accuracy': acc,
        'error': 1.0 - acc,
        'recall': recall_score(y_val, y_pred),
        'specificity': tn / (tn + fp),
        'f1_score': f1_score(y_val, y_pred),
        'auc': roc_auc_score(y_val, y_prob)
    }

# 3. Execute 5-fold Stratified Cross-Validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_results = cross_validate(svm_pipeline, X, y, cv=cv, scoring=custom_metrics_scorer)

# Print average results across folds
for metric in ['tp', 'tn', 'fp', 'fn', 'accuracy', 'error', 'recall', 'specificity', 'f1_score', 'auc']:
    scores = cv_results[f'test_{metric}']
    print(f"{metric.upper():<12} | Mean: {np.mean(scores):.4f}")
