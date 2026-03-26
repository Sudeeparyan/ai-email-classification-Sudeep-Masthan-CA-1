import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from Config import Config
from embeddings import get_tfidf_embd

SEED = 0


def _new_model() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=1000,
        random_state=SEED,
        class_weight="balanced_subsample",
    )


def _safe_labels(series: pd.Series) -> pd.Series:
    return series.fillna("UNKNOWN").astype(str)


def run_hierarchical_classification(df: pd.DataFrame) -> dict:
    if df.empty:
        print("Hierarchical classification skipped: input DataFrame is empty.")
        return {}

    working_df = df.copy().reset_index(drop=True)
    working_df[Config.TYPE_2_COL] = _safe_labels(working_df[Config.TYPE_2_COL])
    working_df[Config.TYPE_3_COL] = _safe_labels(working_df[Config.TYPE_3_COL])
    working_df[Config.TYPE_4_COL] = _safe_labels(working_df[Config.TYPE_4_COL])

    X = get_tfidf_embd(working_df)
    idx = np.arange(len(working_df))
    train_idx, test_idx = train_test_split(idx, test_size=0.2, random_state=SEED)

    X_train = X[train_idx]
    X_test = X[test_idx]

    y2_train = working_df.iloc[train_idx][Config.TYPE_2_COL].values
    y2_test = working_df.iloc[test_idx][Config.TYPE_2_COL].values
    y3_train = working_df.iloc[train_idx][Config.TYPE_3_COL].values
    y3_test = working_df.iloc[test_idx][Config.TYPE_3_COL].values
    y4_train = working_df.iloc[train_idx][Config.TYPE_4_COL].values
    y4_test = working_df.iloc[test_idx][Config.TYPE_4_COL].values

    level1 = _new_model()
    level1.fit(X_train, y2_train)
    pred2 = level1.predict(X_test)

    level2_models: dict[str, RandomForestClassifier] = {}
    for cls in np.unique(y2_train):
        cls_mask = y2_train == cls
        if np.sum(cls_mask) < Config.MIN_CLASS_COUNT:
            continue
        mdl = _new_model()
        mdl.fit(X_train[cls_mask], y3_train[cls_mask])
        level2_models[str(cls)] = mdl

    pred3 = np.array(["UNKNOWN"] * len(test_idx), dtype=object)
    has_pred3 = np.zeros(len(test_idx), dtype=bool)
    for i, cls in enumerate(pred2):
        mdl = level2_models.get(str(cls))
        if mdl is None:
            continue
        pred3[i] = mdl.predict(X_test[i].reshape(1, -1))[0]
        has_pred3[i] = True

    level3_models: dict[tuple[str, str], RandomForestClassifier] = {}
    for cls2 in np.unique(y2_train):
        cls2_mask = y2_train == cls2
        if np.sum(cls2_mask) < Config.MIN_CLASS_COUNT:
            continue

        type3_values = np.unique(y3_train[cls2_mask])
        for cls3 in type3_values:
            pair_mask = cls2_mask & (y3_train == cls3)
            if np.sum(pair_mask) < max(3, Config.MIN_CLASS_COUNT - 2):
                continue
            mdl = _new_model()
            mdl.fit(X_train[pair_mask], y4_train[pair_mask])
            level3_models[(str(cls2), str(cls3))] = mdl

    pred4 = np.array(["UNKNOWN"] * len(test_idx), dtype=object)
    has_pred4 = np.zeros(len(test_idx), dtype=bool)
    for i in range(len(test_idx)):
        key = (str(pred2[i]), str(pred3[i]))
        mdl = level3_models.get(key)
        if mdl is None:
            continue
        pred4[i] = mdl.predict(X_test[i].reshape(1, -1))[0]
        has_pred4[i] = True

    acc_l1 = accuracy_score(y2_test, pred2)

    l2_eval_mask = (pred2 == y2_test) & has_pred3
    l3_eval_mask = l2_eval_mask & (pred3 == y3_test) & has_pred4

    acc_l2_cond = float(np.mean(pred3[l2_eval_mask] == y3_test[l2_eval_mask])) if np.any(l2_eval_mask) else 0.0
    acc_l3_cond = float(np.mean(pred4[l3_eval_mask] == y4_test[l3_eval_mask])) if np.any(l3_eval_mask) else 0.0

    overall_23 = float(np.mean((pred2 == y2_test) & (pred3 == y3_test)))
    overall_234 = float(np.mean((pred2 == y2_test) & (pred3 == y3_test) & (pred4 == y4_test)))

    print("\n" + "=" * 60)
    print("HIERARCHICAL EVALUATION RESULTS")
    print("=" * 60)
    print(f"Total test samples: {len(y2_test)}")
    print("-" * 60)
    print(f"Level 1 (Type2) Accuracy: {acc_l1:.4f}")
    print(f"Level 2 (Type3|correct Type2) Accuracy: {acc_l2_cond:.4f}")
    print(f"Level 3 (Type4|correct Type2,3) Accuracy: {acc_l3_cond:.4f}")
    print("-" * 60)
    print(f"Overall Type2+Type3 Chained Accuracy: {overall_23:.4f}")
    print(f"Overall Type2+Type3+Type4 Chained Accuracy: {overall_234:.4f}")
    print("=" * 60)
    print("\nType2 Classification Report:")
    print(classification_report(y2_test, pred2, zero_division=0))

    # Full-data hierarchical predictions for output export.
    full_pred2 = level1.predict(X)
    full_pred3 = np.array(["UNKNOWN"] * len(working_df), dtype=object)
    full_pred4 = np.array(["UNKNOWN"] * len(working_df), dtype=object)

    for i in range(len(working_df)):
        mdl2 = level2_models.get(str(full_pred2[i]))
        if mdl2 is not None:
            full_pred3[i] = mdl2.predict(X[i].reshape(1, -1))[0]

        mdl3 = level3_models.get((str(full_pred2[i]), str(full_pred3[i])))
        if mdl3 is not None:
            full_pred4[i] = mdl3.predict(X[i].reshape(1, -1))[0]

    df["dc2_pred_type2"] = full_pred2
    df["dc2_pred_type3"] = full_pred3
    df["dc2_pred_type4"] = full_pred4

    return {
        "level1_type2_accuracy": acc_l1,
        "level2_type3_conditional_accuracy": acc_l2_cond,
        "level3_type4_conditional_accuracy": acc_l3_cond,
        "overall_type2_type3_accuracy": overall_23,
        "overall_type2_type3_type4_accuracy": overall_234,
    }
