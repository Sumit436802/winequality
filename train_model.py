"""Train and evaluate a GOOD/BAD wine-quality classifier.

GOOD = quality >= 7; BAD = quality < 7.
Example: python train_model.py --data WineQT.csv
"""
import argparse, json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix)
from sklearn.model_selection import (train_test_split, StratifiedKFold, cross_validate,
    GridSearchCV, cross_val_predict)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 42

def make_scaled(model):
    return Pipeline([("imputer", SimpleImputer(strategy="median")),
                     ("scaler", StandardScaler()), ("model", model)])

def make_tree(model):
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", model)])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", default="artifacts")
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data)
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    if "quality" not in df:
        raise ValueError("CSV must contain a 'quality' column.")
    df = df.drop_duplicates().dropna(subset=["quality"]).copy()

    y = (pd.to_numeric(df["quality"], errors="coerce") >= 7).astype(int)
    # 'Id' is a row identifier, not a chemical property: never train on it.
    X = df.drop(columns=["quality", "id"], errors="ignore")
    X = X.select_dtypes(include=[np.number])
    if X.empty or y.nunique() != 2:
        raise ValueError("Need numeric input features and both target classes.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    models = {
        "Logistic Regression": make_scaled(LogisticRegression(
            max_iter=3000, class_weight="balanced", random_state=SEED)),
        "KNN": make_scaled(KNeighborsClassifier(n_neighbors=7, weights="distance")),
        "SVM": make_scaled(SVC(probability=True, class_weight="balanced", random_state=SEED)),
        "Random Forest": make_tree(RandomForestClassifier(
            n_estimators=350, class_weight="balanced_subsample", random_state=SEED, n_jobs=-1)),
        "Extra Trees": make_tree(ExtraTreesClassifier(
            n_estimators=350, class_weight="balanced", random_state=SEED, n_jobs=-1)),
        "Hist Gradient Boosting": make_tree(HistGradientBoostingClassifier(random_state=SEED)),
    }
    scoring = {"accuracy":"accuracy", "balanced_accuracy":"balanced_accuracy",
               "precision":"precision", "recall":"recall", "f1":"f1",
               "roc_auc":"roc_auc", "pr_auc":"average_precision"}
    rows = []
    for name, model in models.items():
        scores = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        rows.append({"model":name, **{metric:float(np.mean(scores["test_"+metric]))
                    for metric in scoring}})
    table = pd.DataFrame(rows).sort_values(["pr_auc","f1"], ascending=False)
    table.to_csv(out / "model_comparison.csv", index=False)

    best_name = table.iloc[0]["model"]
    grid = {"model__max_depth":[None,8,14],
            "model__min_samples_leaf":[1,2,4],
            "model__max_features":["sqrt",0.8]}
    search = GridSearchCV(clone(models[best_name]), grid, cv=cv,
                          scoring="average_precision", n_jobs=-1, refit=True)
    search.fit(X_train, y_train)
    model = search.best_estimator_

    # Tune threshold from out-of-fold training predictions, never from test labels.
    oof = cross_val_predict(model, X_train, y_train, cv=cv,
                            method="predict_proba", n_jobs=-1)[:,1]
    thresholds = np.arange(0.15, 0.701, 0.01)
    best_t = max(thresholds, key=lambda t: f1_score(y_train, (oof >= t).astype(int),
                                                    zero_division=0))
    prob = model.predict_proba(X_test)[:,1]
    def report(t):
        pred = (prob >= t).astype(int)
        return {"threshold":float(t), "accuracy":float(accuracy_score(y_test,pred)),
            "balanced_accuracy":float(balanced_accuracy_score(y_test,pred)),
            "precision_good":float(precision_score(y_test,pred,zero_division=0)),
            "recall_good":float(recall_score(y_test,pred,zero_division=0)),
            "f1_good":float(f1_score(y_test,pred,zero_division=0)),
            "roc_auc":float(roc_auc_score(y_test,prob)),
            "pr_auc":float(average_precision_score(y_test,prob)),
            "confusion_matrix":confusion_matrix(y_test,pred).tolist()}
    metrics = {"selected_model":best_name, "best_cv_pr_auc":float(search.best_score_),
        "best_parameters":search.best_params_, "selected_threshold":float(best_t),
        "test_at_0_50":report(0.50), "test_at_selected_threshold":report(best_t),
        "feature_names":list(X.columns), "train_rows":len(X_train), "test_rows":len(X_test),
        "class_counts":{"BAD":int((y==0).sum()),"GOOD":int((y==1).sum())},
        "target_rule":"GOOD = quality >= 7; BAD = quality < 7"}
    joblib.dump(model, out / "wine_quality_model.joblib")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(table.to_string(index=False))
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
