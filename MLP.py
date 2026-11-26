import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# 1. Load the Iris dataset
iris = load_iris()
X, y = iris.data, iris.target
class_names = iris.target_names

# 2. Define K-Fold Cross-Validation
k_folds = 5
skf = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=42)

# 3. Define Classification Models (wrapped in pipelines with StandardScaler)
models = {
    "MLP Classifier": make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(64, 32), max_iter=1000, random_state=42
        ),
    ),
    "Logistic Regression": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)
    ),
    "SVM (RBF)": make_pipeline(
        StandardScaler(), SVC(probability=True, random_state=42)
    ),
    "Random Forest": make_pipeline(
        StandardScaler(), RandomForestClassifier(random_state=42)
    ),
}


def evaluate_model(name, model, X, y, cv):
  # Obtain out-of-fold predictions and probabilities
  y_pred = cross_val_predict(model, X, y, cv=cv, method="predict")
  y_prob = cross_val_predict(model, X, y, cv=cv, method="predict_proba")

  # Confusion Matrix (3x3 for Iris)
  cm = confusion_matrix(y, y_pred)

  # Calculate TP, FP, FN, TN per class (One-vs-Rest)
  tp = np.diag(cm)
  fp = cm.sum(axis=0) - tp
  fn = cm.sum(axis=1) - tp
  tn = cm.sum() - (tp + fp + fn)

  # Core Metrics
  accuracy = accuracy_score(y, y_pred)
  error_rate = 1.0 - accuracy
  recall = recall_score(y, y_pred, average="macro")  # Sensitivity / TPR
  specificity = np.mean(tn / (tn + fp))  # True Negative Rate (TNR)
  f1 = f1_score(y, y_pred, average="macro")
  auc = roc_auc_score(y, y_prob, multi_class="ovr", average="macro")

  return {
      "Model": name,
      "Accuracy": round(accuracy, 4),
      "Error Rate": round(error_rate, 4),
      "TP (Total)": int(tp.sum()),
      "TN (Total)": int(tn.sum()),
      "FP (Total)": int(fp.sum()),
      "FN (Total)": int(fn.sum()),
      "Recall": round(recall, 4),
      "Specificity": round(specificity, 4),
      "F1-Score": round(f1, 4),
      "ROC-AUC": round(auc, 4),
      "Per_Class_CM": (tp, tn, fp, fn),
  }


# 4. Run evaluation across all models
results = []
mlp_details = None

for name, model in models.items():
  metrics = evaluate_model(name, model, X, y, skf)
  if name == "MLP Classifier":
    mlp_details = metrics["Per_Class_CM"]
  # Remove per-class tuple before creating summary table
  summary = {k: v for k, v in metrics.items() if k != "Per_Class_CM"}
  results.append(summary)

# 5. Display Model Comparison Table
df_results = pd.DataFrame(results)
print("=== 5-Fold Cross-Validation Model Comparison ===")
print(df_results.to_string(index=False))

# 6. Display Per-Class Confusion Matrix Breakdown for MLP
print("\n=== MLP Per-Class Breakdown (One-vs-Rest) ===")
tp, tn, fp, fn = mlp_details
for idx, class_name in enumerate(class_names):
  spec = tn[idx] / (tn[idx] + fp[idx])
  rec = tp[idx] / (tp[idx] + fn[idx])
  print(
      f"{class_name:<12} | TP: {tp[idx]:<3} TN: {tn[idx]:<3} FP: {fp[idx]:<3}"
      f" FN: {fn[idx]:<3} | Recall: {rec:.4f} | Specificity: {spec:.4f}"
  )
