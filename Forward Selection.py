import pandas as pd
from sklearn.datasets import load_iris
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Load Iris dataset
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = iris.target

# Model
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000)
)

# Forward selection: select 2 features
sfs = SequentialFeatureSelector(
    model,
    n_features_to_select=2,
    direction="forward",
    scoring="accuracy",
    cv=5
)

sfs.fit(X, y)

# Selected features
selected_features = X.columns[sfs.get_support()]
print("Selected features:")
print(selected_features.tolist())

# Transformed dataset
X_selected = sfs.transform(X)
print("\nNew shape:", X_selected.shape)