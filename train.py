"""Retrain the selected model and save it.   Usage:  python train.py

Hyperparameters and the threshold method match the notebook of the project (section 5).
"""
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from features import MODEL_PATH, RANDOM_STATE, build_pipeline, load_data


def main():
    df = load_data().drop_duplicates().reset_index(drop=True)
    X, y = df.drop(columns="y"), (df["y"] == "yes").astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    model = build_pipeline(HistGradientBoostingClassifier(
        learning_rate=0.02, max_iter=200, max_leaf_nodes=15, min_samples_leaf=50,
        l2_regularization=0.1, early_stopping=False, random_state=RANDOM_STATE))

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    p, r, t = precision_recall_curve(y_train, oof)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-9, None)

    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    print(f"Test ROC-AUC {roc_auc_score(y_test, proba):.3f} | PR-AUC {average_precision_score(y_test, proba):.3f}")

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"pipeline": model, "threshold": float(t[f1.argmax()]),
                 "model_name": "Hist Gradient Boosting (tuned)"}, MODEL_PATH, compress=3)
    print("Saved", MODEL_PATH)


if __name__ == "__main__":
    main()
