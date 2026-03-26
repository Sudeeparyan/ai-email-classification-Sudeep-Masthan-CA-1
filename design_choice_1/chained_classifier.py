import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from Config import Config
from embeddings import get_tfidf_embd

SEED = 0


def _make_chain_labels(df: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    y2 = df[Config.TYPE_2_COL].fillna("UNKNOWN").astype(str)
    y3 = df[Config.TYPE_3_COL].fillna("UNKNOWN").astype(str)
    y4 = df[Config.TYPE_4_COL].fillna("UNKNOWN").astype(str)

    chain_1 = y2
    chain_2 = y2 + Config.CHAIN_SEPARATOR + y3
    chain_3 = y2 + Config.CHAIN_SEPARATOR + y3 + Config.CHAIN_SEPARATOR + y4
    return chain_1, chain_2, chain_3


def _new_model() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=1000,
        random_state=SEED,
        class_weight="balanced_subsample",
    )


def run_chained_classification(df: pd.DataFrame) -> dict:
    if df.empty:
        print("Chained classification skipped: input DataFrame is empty.")
        return {}

    working_df = df.copy().reset_index(drop=True)
    X = get_tfidf_embd(working_df)
    y1, y2, y3 = _make_chain_labels(working_df)

    X_train, X_test, y1_train, y1_test, y2_train, y2_test, y3_train, y3_test = train_test_split(
        X,
        y1,
        y2,
        y3,
        test_size=0.2,
        random_state=SEED,
    )

    model_1 = _new_model()
    model_2 = _new_model()
    model_3 = _new_model()

    model_1.fit(X_train, y1_train)
    model_2.fit(X_train, y2_train)
    model_3.fit(X_train, y3_train)

    pred_1 = model_1.predict(X_test)
    pred_2 = model_2.predict(X_test)
    pred_3 = model_3.predict(X_test)

    acc_1 = accuracy_score(y1_test, pred_1)
    acc_2 = accuracy_score(y2_test, pred_2)
    acc_3 = accuracy_score(y3_test, pred_3)

    print("\n" + "=" * 60)
    print("CHAINED MULTI-OUTPUT EVALUATION RESULTS")
    print("=" * 60)
    print(f"Total test samples: {len(y1_test)}")
    print("-" * 60)
    print(f"Type2 Accuracy:               {acc_1:.4f}")
    print(f"Type2+Type3 Chained Accuracy: {acc_2:.4f}")
    print(f"Type2+Type3+Type4 Chained:    {acc_3:.4f}")
    print("=" * 60)
    print("\nType2 Classification Report:")
    print(classification_report(y1_test, pred_1, zero_division=0))

    # Full-data predictions for output export.
    model_1.fit(X, y1)
    model_2.fit(X, y2)
    model_3.fit(X, y3)
    working_df["dc1_pred_type2"] = model_1.predict(X)
    working_df["dc1_pred_type2_type3"] = model_2.predict(X)
    working_df["dc1_pred_type2_type3_type4"] = model_3.predict(X)

    for col in ["dc1_pred_type2", "dc1_pred_type2_type3", "dc1_pred_type2_type3_type4"]:
        df[col] = working_df[col].values

    return {
        "type2_accuracy": acc_1,
        "type2_type3_accuracy": acc_2,
        "type2_type3_type4_accuracy": acc_3,
    }
