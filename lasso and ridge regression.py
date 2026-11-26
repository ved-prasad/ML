import numpy as np
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge, Lasso, RidgeCV, LassoCV
from sklearn.metrics import mean_squared_error, r2_score

# 1. Generate sample dataset (or load your own X, y)
X, y = make_regression(n_samples=200, n_features=15, n_informative=8, noise=15.0, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Define K-Fold Cross-Validation strategy
kf = KFold(n_splits=5, shuffle=True, random_state=42)

# ---------------------------------------------------------
# PART A: Evaluate Fixed Alpha Models with K-Fold CV
# ---------------------------------------------------------
ridge_pipe = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
lasso_pipe = make_pipeline(StandardScaler(), Lasso(alpha=0.1, max_iter=10000))

scoring = {
    'mse': 'neg_mean_squared_error',
    'r2': 'r2'
}

for name, model in [('Ridge', ridge_pipe), ('Lasso', lasso_pipe)]:
    cv_results = cross_validate(model, X_train, y_train, cv=kf, scoring=scoring)
    
    # Scikit-learn returns negative MSE so that higher values are better; negate to get positive MSE
    cv_mse = -cv_results['test_mse'].mean()
    cv_r2 = cv_results['test_r2'].mean()
    
    # Fit on full training set and evaluate on unseen test set
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    print(f"--- {name} (Fixed Alpha) ---")
    print(f"5-Fold CV MSE: {cv_mse:.2f} | CV R^2: {cv_r2:.4f}")
    print(f"Test MSE:      {mean_squared_error(y_test, y_pred):.2f} | Test R^2: {r2_score(y_test, y_pred):.4f}\n")

# ---------------------------------------------------------
# PART B: Tune Optimal Alpha Automatically via K-Fold CV
# ---------------------------------------------------------
alphas = np.logspace(-3, 3, 100)

ridge_cv_pipe = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas, cv=kf))
lasso_cv_pipe = make_pipeline(StandardScaler(), LassoCV(alphas=alphas, cv=kf, max_iter=10000, random_state=42))

for name, model in [('RidgeCV', ridge_cv_pipe), ('LassoCV', lasso_cv_pipe)]:
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    # Extract the best alpha found by the regressor step
    best_alpha = model.named_steps[name.lower()].alpha_
    
    print(f"--- {name} (Tuned Alpha) ---")
    print(f"Optimal Alpha: {best_alpha:.4f}")
    print(f"Test MSE:      {mean_squared_error(y_test, y_pred):.2f} | Test R^2: {r2_score(y_test, y_pred):.4f}")
    
    if name == 'LassoCV':
        coefs = model.named_steps['lassocv'].coef_
        print(f"Non-zero features kept: {np.sum(coefs != 0)} out of {len(coefs)}\n")
