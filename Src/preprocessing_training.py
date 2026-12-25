"""Preprocessing for the churn project.

Outputs (everything is learned on raw_train.csv only, then applied to raw_test.csv):
  - Data/data_for_training/data_for_classification/train_processed.csv and test_processed.csv
  - Data/data_for_training/data_for_survival_analysis/train_processed.csv and test_processed.csv
  - Artifacts/general_preprocessing_pipeline.joblib (survival preprocessing, used in production)
"""
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import PowerTransformer, StandardScaler

# ---------- paths ----------
root_dir = Path(__file__).resolve().parent.parent
raw_dir = root_dir / "Data" / "raw_data"
cls_dir = root_dir / "Data" / "data_for_training" / "data_for_classification"
surv_dir = root_dir / "Data" / "data_for_training" / "data_for_survival_analysis"
artifacts_dir = root_dir / "Artifacts"

# ---------- feature groups (from the two EDA conclusions) ----------
# classification (general_EDA.ipynb)
cls_yj_features = ["Credit_Limit", "Total_Revolving_Bal", "Total_Amt_Chng_Q4_Q1",
                   "Total_Trans_Amt", "Total_Trans_Ct", "Total_Ct_Chng_Q4_Q1"]
cls_std_features = ["Total_Relationship_Count", "Customer_Age", "Months_Inactive_12_mon",
                    "Contacts_Count_12_mon", "Income_Category"]
cls_flag_features = ["Income_Unknown"]              # 0/1 flag, left unscaled

# survival (EDA_for_survival_analysis.ipynb)
surv_yj_features = ["Credit_Limit", "Total_Revolving_Bal", "Total_Amt_Chng_Q4_Q1",
                    "Total_Trans_Amt", "Total_Trans_Ct", "Total_Ct_Chng_Q4_Q1"]
surv_std_features = ["Total_Relationship_Count", "Dependent_count", "Contacts_Count_12_mon"]

# ---------- fixed mappings (nothing is learned from data here) ----------
income_map = {"Unknown": 0, "Less than $40K": 1, "$40K - $60K": 2,
              "$60K - $80K": 3, "$80K - $120K": 4, "$120K +": 5}
target_map = {"Existing Customer": 0, "Attrited Customer": 1}


def prepare_classification(df):
    """Encode the target and Income_Category (flag first, then the ordinal mapping)."""
    out = df.copy()
    out["Attrition_Flag"] = out["Attrition_Flag"].map(target_map)
    out["Income_Unknown"] = (out["Income_Category"] == "Unknown").astype(int)
    out["Income_Category"] = out["Income_Category"].map(income_map)
    assert out[["Attrition_Flag", "Income_Category"]].notna().all().all(), "unmapped values found"
    return out


def prepare_survival(df):
    """Create the survival targets: entry_time, duration (time axis) and event."""
    out = df.copy()
    event = out["Attrition_Flag"].map(target_map)
    assert event.notna().all(), "unexpected values in Attrition_Flag"
    out["entry_time"] = 12                          # kept for the notebooks, not used by the model
    out["duration"] = out["Months_on_book"]
    out["event"] = event
    return out


def build_transformer(yj_features, std_features, flag_features=()):
    """Yeo-Johnson (+ z-score) for skewed columns, z-score for the others, flags pass through.
    Any other column is dropped, so a raw dataframe can be fed in directly."""
    steps = [("yj", PowerTransformer(method="yeo-johnson", standardize=True), yj_features),
             ("std", StandardScaler(), std_features)]
    if flag_features:
        steps.append(("flags", "passthrough", list(flag_features)))
    return ColumnTransformer(steps, remainder="drop",
                             verbose_feature_names_out=False).set_output(transform="pandas")


def fit_and_apply(transformer, train_df, test_df, keep_cols):
    """Learn on train, apply the same knowledge to test, and put id/target columns in front."""
    train_features = transformer.fit_transform(train_df)     # learned on train only
    test_features = transformer.transform(test_df)           # never fitted on test
    train_out = pd.concat([train_df[keep_cols], train_features], axis=1)
    test_out = pd.concat([test_df[keep_cols], test_features], axis=1)
    assert not train_out.isna().any().any() and not test_out.isna().any().any(), "NaN after preprocessing"
    return train_out, test_out


def save_csv(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"saved {path.relative_to(root_dir)} {df.shape}")


def main():
    train_raw = pd.read_csv(raw_dir / "raw_train.csv")
    test_raw = pd.read_csv(raw_dir / "raw_test.csv")
    assert train_raw["CLIENTNUM"].is_unique and test_raw["CLIENTNUM"].is_unique, "duplicated CLIENTNUM"

    # 1) classification: run once, so the transformer is not saved
    train_cls = prepare_classification(train_raw)
    test_cls = prepare_classification(test_raw)
    cls_transformer = build_transformer(cls_yj_features, cls_std_features, cls_flag_features)
    train_cls_out, test_cls_out = fit_and_apply(
        cls_transformer, train_cls, test_cls, ["CLIENTNUM", "Attrition_Flag"])
    save_csv(train_cls_out, cls_dir / "train_processed.csv")
    save_csv(test_cls_out, cls_dir / "test_processed.csv")

    # 2) survival: targets first, then the transformer
    train_surv = prepare_survival(train_raw)
    test_surv = prepare_survival(test_raw)
    surv_transformer = build_transformer(surv_yj_features, surv_std_features)
    train_surv_out, test_surv_out = fit_and_apply(
        surv_transformer, train_surv, test_surv, ["CLIENTNUM", "entry_time", "duration", "event"])
    save_csv(train_surv_out, surv_dir / "train_processed.csv")
    save_csv(test_surv_out, surv_dir / "test_processed.csv")

    # 3) joblib: only what production needs (raw features in, transformed features out)
    input_features = surv_yj_features + surv_std_features
    bundle = {"preprocessor": surv_transformer,
              "input_features": input_features,
              "sklearn_version": sklearn.__version__}
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, artifacts_dir / "general_preprocessing_pipeline.joblib", compress=3)

    # round-trip check: the reloaded file must reproduce the test features exactly
    reloaded = joblib.load(artifacts_dir / "general_preprocessing_pipeline.joblib")["preprocessor"]
    pd.testing.assert_frame_equal(reloaded.transform(test_raw), test_surv_out[input_features])
    print("joblib saved and round-trip check passed")


if __name__ == "__main__":
    main()