import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.ensemble import (
    RandomForestClassifier,
    AdaBoostClassifier,
    GradientBoostingClassifier,
    VotingClassifier
)
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from sklearn.metrics import make_scorer, f1_score

# 1. Loading the Dataset
iris = load_iris()
X, y = iris.data, iris.target

# 2. Function to Evaluate Model Performance
def evaluate_model(model, X, y, model_name="Model"):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, scoring=make_scorer(f1_score, average='macro'), cv=cv)
    print(f"{model_name}: Average F1 Score = {scores.mean():.4f} (+/- {scores.std():.4f})")

# 3. Training and Comparing All Models
rf = RandomForestClassifier(random_state=42)
ada = AdaBoostClassifier(random_state=42)
gb = GradientBoostingClassifier(random_state=42)
xgb = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42)
cat = CatBoostClassifier(verbose=0, random_state=42)
nb = GaussianNB()
svc = SVC(probability=True, random_state=42)

if __name__ == "__main__":
    print("--- Evaluating Individual Models ---")
    evaluate_model(rf, X, y, "Random Forest (Bagging)")
    evaluate_model(ada, X, y, "AdaBoost (Boosting)")
    evaluate_model(gb, X, y, "Gradient Boosting")
    evaluate_model(xgb, X, y, "XGBoost")
    evaluate_model(cat, X, y, "CatBoost")
    evaluate_model(nb, X, y, "Naive Bayes")
    evaluate_model(svc, X, y, "SVM")
    
    print("\n--- Evaluating Ensemble Model ---")
    # 4. Ensemble — Soft Voting Classifier
    ensemble = VotingClassifier(estimators=[
        ('rf', rf),
        ('ada', ada),
        ('xgb', xgb),
        ('cat', cat),
        ('svc', svc),
        ('nb', nb)
    ], voting='soft')

    evaluate_model(ensemble, X, y, "Voting Ensemble (Soft)")
