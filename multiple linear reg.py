import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split

# 1. Load sample dataset (multiple features -> single continuous target)
data = fetch_california_housing()
X, y = data.data, data.target

# 2. Split into training (80%) and testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Initialize and fit the Multiple Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# 4. Predict on the test set and compute single-split metrics
y_pred = model.predict(X_test)
test_mse = mean_squared_error(y_test, y_pred)
test_r2 = r2_score(y_test, y_pred)

print("--- Single Train-Test Split Results ---")
print(f"Intercept: {model.intercept_:.4f}")
print(f"Coefficients: {np.round(model.coef_, 4)}")
print(f"Test MSE: {test_mse:.4f}")
print(f"Test R^2: {test_r2:.4f}\n")

# 5. Perform K-Fold Cross-Validation (e.g., k = 5) on the training data
kf = KFold(n_splits=5, shuffle=True, random_state=42)

cv_results = cross_validate(
    model,
    X_train,
    y_train,
    cv=kf,
    scoring=("neg_mean_squared_error", "r2"),
)

# Convert negative MSE scores back to positive values
cv_mse_scores = -cv_results["test_neg_mean_squared_error"]
cv_r2_scores = cv_results["test_r2"]

print("--- 5-Fold Cross-Validation Results ---")
print(f"MSE per fold: {np.round(cv_mse_scores, 4)}")
print(f"Mean CV MSE:  {cv_mse_scores.mean():.4f} (+/- {cv_mse_scores.std():.4f})")
print(f"R^2 per fold: {np.round(cv_r2_scores, 4)}")
print(f"Mean CV R^2:  {cv_r2_scores.mean():.4f} (+/- {cv_r2_scores.std():.4f})")
