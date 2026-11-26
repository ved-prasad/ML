import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

# 1. Generate synthetic non-linear data (replace with your own X and y)
rng = np.random.default_rng(42)
X = np.linspace(-3, 3, 120).reshape(-1, 1)
y = 0.8 * X.ravel()**3 - 1.5 * X.ravel()**2 + 2.0 * X.ravel() + 1.0 + rng.normal(0, 1.5, size=len(X))

# 2. Train/test split for hold-out evaluation
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Build polynomial regression pipeline (degree=3)
degree = 3
model = make_pipeline(
    PolynomialFeatures(degree=degree, include_bias=False),
    LinearRegression()
)

# 4. Fit on training data and evaluate on test data
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Test MSE: {mse:.4f}")
print(f"Test R^2: {r2:.4f}")

# 5. K-Fold Cross-Validation across the full dataset
kf = KFold(n_splits=5, shuffle=True, random_state=42)

cv_mse_scores = -cross_val_score(
    model, X, y, scoring="neg_mean_squared_error", cv=kf
)
cv_r2_scores = cross_val_score(
    model, X, y, scoring="r2", cv=kf
)

print(f"5-Fold CV MSE: {cv_mse_scores.mean():.4f} (+/- {cv_mse_scores.std():.4f})")
print(f"5-Fold CV R^2: {cv_r2_scores.mean():.4f} (+/- {cv_r2_scores.std():.4f})")
