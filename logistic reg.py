import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 1. Load sample binary classification dataset
X, y = load_breast_cancer(return_X_y=True)

# 2. Split into training and hold-out test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Build a pipeline with scaling and Logistic Regression
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42)
)

# 4. Set up 5-Fold Cross-Validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Evaluate MSE, R^2, and standard classification metrics across folds
scoring = {
    "mse": "neg_mean_squared_error",
    "r2": "r2",
    "accuracy": "accuracy",
    "roc_auc": "roc_auc"
}

cv_results = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring)

# Scikit-learn returns negative MSE so higher values are better; negate to get positive MSE
mean_cv_mse = -np.mean(cv_results["test_mse"])
mean_cv_r2 = np.mean(cv_results["test_r2"])
mean_cv_acc = np.mean(cv_results["test_accuracy"])

print(f"5-Fold CV Mean MSE:      {mean_cv_mse:.4f}")
print(f"5-Fold CV Mean R^2:      {mean_cv_r2:.4f}")
print(f"5-Fold CV Mean Accuracy: {mean_cv_acc:.4f}")

# 5. Fit final model on full training set and evaluate on test set
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("\n--- Hold-Out Test Set ---")
print(f"Test MSE (Class Labels):  {mean_squared_error(y_test, y_pred):.4f}")
print(f"Test MSE (Probabilities): {mean_squared_error(y_test, y_prob):.4f}")
print(f"Test R^2:                 {r2_score(y_test, y_pred):.4f}")
