import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split

# 1. Generate sample data (1 feature, 100 samples)
np.random.seed(42)
X = 2 * np.random.rand(100, 1)
y = 4 + 3 * X[:, 0] + np.random.randn(100)  # y = 4 + 3x + noise

# 2. Train-Test Split Evaluation
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

# Predict on unseen test data
y_pred = model.predict(X_test)

# Calculate MSE and R^2
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("--- Train-Test Split Results ---")
print(f"Slope (Coefficient): {model.coef_[0]:.4f}")
print(f"Intercept:           {model.intercept_:.4f}")
print(f"Test MSE:            {mse:.4f}")
print(f"Test R^2:            {r2:.4f}\n")

# 3. K-Fold Cross-Validation (k=5)
kf = KFold(n_splits=5, shuffle=True, random_state=42)

# Evaluate both MSE and R^2 simultaneously across all folds
scoring = {"mse": "neg_mean_squared_error", "r2": "r2"}
cv_results = cross_validate(model, X, y, cv=kf, scoring=scoring)

# Scikit-learn returns negative MSE so higher values are "better"; negate to get positive MSE
cv_mse_scores = -cv_results["test_mse"]
cv_r2_scores = cv_results["test_r2"]

print("--- 5-Fold Cross-Validation Results ---")
print(f"Fold MSEs:  {np.round(cv_mse_scores, 4)}")
print(f"Mean MSE:   {cv_mse_scores.mean():.4f} (+/- {cv_mse_scores.std():.4f})")
print(f"Fold R^2s:  {np.round(cv_r2_scores, 4)}")
print(f"Mean R^2:   {cv_r2_scores.mean():.4f} (+/- {cv_r2_scores.std():.4f})")
