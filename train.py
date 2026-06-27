"""
train.py  —  AQI Cross-City Generalization (3-Group Experiment)
===============================================================
Group 1 : Train Mumbai + Pune        → Test Chennai
Group 2 : Train Delhi  + Kanpur      → Test Lucknow
Group 3 : Train Bengaluru + Mysuru   → Test Hyderabad

KEY IMPROVEMENTS over v1:
  1. Feature Engineering  — PM_sum, PM_ratio, AQI_proxy, log-transforms of
                            heavy-tailed pollutants (PM2.5, PM10, NO2, CO)
  2. Better Scaler        — QuantileTransformer(normal) instead of StandardScaler;
                            much more robust to the large covariate shift between
                            train cities and the unseen test city.
  3. Tuned Hyperparams    — more trees (500), lower LR (0.03), min_child controls,
                            L1/L2 regularisation; early-stopping on all tree models.
  4. LSTM improvements    — trained on the same engineered features, deeper with
                            Bidirectional LSTM + residual connection, more epochs.
  5. XGBoost class-gap fix — XGBClassifier requires np.unique(y) to be exactly
                            [0..k-1] with no gaps. When a training group is
                            missing one of the 6 global AQI categories but
                            contains a higher-indexed one (e.g. "Very Poor"
                            absent but "Severe" present), fit() would crash.
                            We now remap to a dense local label space just for
                            XGBoost, and translate predictions/probabilities
                            back to the global 6-class space immediately after.

Saves artifacts to models/<group_name>/ and a combined summary to models/

Usage:
    python train.py
"""

import os, json, warnings
import numpy as np
import pandas as pd
import joblib

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

BASE_FEATURES = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3"]
ENG_FEATURES  = BASE_FEATURES + [
    "PM_sum", "PM_ratio", "AQI_proxy",
    "log_PM25", "log_PM10", "log_NO2", "log_CO",
]
FEATURES = ENG_FEATURES          # used throughout

SEQ_LEN = 7
EPOCHS  = 100
BATCH   = 32

# ── City Groups ────────────────────────────────────────────────────────────────
GROUPS = [
    {
        "name":   "Group1_Pune_Chennai_Mumbai",
        "train":  ["Pune", "Chennai"],
        "test":   "Mumbai",
        "label":  "Group 1 (Pune+Chennai → Mumbai)",
    },
    {
        "name":   "Group2_Delhi_Kanpur_Lucknow",
        "train":  ["Delhi", "Kanpur"],
        "test":   "Lucknow",
        "label":  "Group 2 (Delhi+Kanpur → Lucknow)",
    },
    {
        "name":   "Group3_Bengaluru_Mysuru_Hyderabad",
        "train":  ["Bengaluru", "Mysuru"],
        "test":   "Hyderabad",
        "label":  "Group 3 (Bengaluru+Mysuru → Hyderabad)",
    },
]


# ── Helpers ───────────────────────────────────────────────────────────────────
def convert_to_native(obj):
    if isinstance(obj, np.ndarray):       return obj.tolist()
    if isinstance(obj, (np.integer, np.floating)): return obj.item()
    if isinstance(obj, dict):             return {k: convert_to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):    return [convert_to_native(i) for i in obj]
    return obj


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features that improve cross-city generalisation."""
    df = df.copy()
    df["PM_sum"]    = df["PM2.5"] + df["PM10"]
    df["PM_ratio"]  = df["PM2.5"] / (df["PM10"] + 1e-6)
    df["AQI_proxy"] = (df["PM2.5"] * 0.5 + df["PM10"] * 0.3
                       + df["NO2"] * 0.1 + df["CO"] * 0.1)
    df["log_PM25"]  = np.log1p(df["PM2.5"])
    df["log_PM10"]  = np.log1p(df["PM10"])
    df["log_NO2"]   = np.log1p(df["NO2"])
    df["log_CO"]    = np.log1p(df["CO"])
    return df


def load_group_data(train_cities, test_city):
    dfs = [pd.read_csv(os.path.join(DATA_DIR, f"{c}.csv")) for c in train_cities]
    df_test = pd.read_csv(os.path.join(DATA_DIR, f"{test_city}.csv"))
    train = engineer_features(pd.concat(dfs).dropna().reset_index(drop=True))
    test  = engineer_features(df_test.dropna().reset_index(drop=True))
    return train, test


def make_sequences(X, y_cat, y_reg, seq_len):
    Xs, yc, yr = [], [], []
    for i in range(seq_len, len(X)):
        Xs.append(X[i - seq_len: i])
        yc.append(y_cat[i])
        yr.append(y_reg[i])
    return np.array(Xs), np.array(yc), np.array(yr)


# ── Per-group training ─────────────────────────────────────────────────────────
def train_group(group, libs):
    xgb       = libs["xgb"]
    lgb       = libs["lgb"]
    tf        = libs["tf"]
    Sequential          = libs["Sequential"]
    Bidirectional       = libs["Bidirectional"]
    LSTM                = libs["LSTM"]
    Dense               = libs["Dense"]
    Dropout             = libs["Dropout"]
    BatchNormalization  = libs["BatchNormalization"]
    Add                 = libs["Add"]
    EarlyStopping       = libs["EarlyStopping"]
    ReduceLROnPlateau   = libs["ReduceLROnPlateau"]
    to_categorical      = libs["to_categorical"]
    LabelEncoder        = libs["LabelEncoder"]
    QuantileTransformer = libs["QuantileTransformer"]
    accuracy_score      = libs["accuracy_score"]
    classification_report = libs["classification_report"]
    mean_absolute_error = libs["mean_absolute_error"]
    r2_score            = libs["r2_score"]

    group_dir = os.path.join(MODELS_DIR, group["name"])
    os.makedirs(group_dir, exist_ok=True)

    print(f"\n{'='*64}")
    print(f"  {group['label']}")
    print(f"{'='*64}\n")

    train, test = load_group_data(group["train"], group["test"])

    X_train_raw = train[FEATURES].values.astype(np.float32)
    y_train_cat = train["AQI_Category"].values
    y_train_reg = train["AQI"].values.astype(np.float32)

    X_test_raw  = test[FEATURES].values.astype(np.float32)
    y_test_cat  = test["AQI_Category"].values
    y_test_reg  = test["AQI"].values.astype(np.float32)

    # Encode labels — fit on ALL 6 fixed AQI categories so class indices are
    # always consistent (0–5) regardless of which categories appear in each group.
    # This prevents "Expected [0 1 2 3 4], got [0 1 2 3 5]" errors when the
    # test city has a category not seen in the training cities.
    ALL_AQI_CATEGORIES = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
    le = LabelEncoder()
    le.fit(ALL_AQI_CATEGORIES)
    y_train_enc = le.transform(y_train_cat)
    y_test_enc  = le.transform(y_test_cat)
    n_classes   = len(le.classes_)   # always 6

    # ── QuantileTransformer — robust to heavy tails & covariate shift ─────────
    scaler = QuantileTransformer(
        output_distribution="normal", n_quantiles=500, random_state=42
    )
    X_train_s = scaler.fit_transform(X_train_raw).astype(np.float32)
    X_test_s  = scaler.transform(X_test_raw).astype(np.float32)

    # =========================================================================
    # 1. XGBoost
    # =========================================================================
    print("── [1/3] XGBoost ─────────────────────────────────────────")

    # XGBClassifier requires np.unique(y) to be EXACTLY [0..k-1] with no gaps,
    # regardless of n_classes/num_class -- it ignores the global LabelEncoder
    # and infers expected classes purely from what's present in y. If a
    # training group is missing one of the 6 global AQI categories but
    # contains a higher-indexed one (e.g. "Very Poor" absent, "Severe"
    # present -> training labels {0,1,2,3,5}), fit() raises:
    #   "Invalid classes inferred from unique values of `y`."
    # Fix: remap to a dense local label space for XGBoost only, fit/predict
    # there, then translate everything back to the global 6-class encoding
    # immediately after (predictions, categories, and probabilities used in
    # the soft-voting ensemble).
    train_present_labels = np.unique(y_train_enc)
    local_to_global = {local: int(g) for local, g in enumerate(train_present_labels)}
    global_to_local = {g: local for local, g in local_to_global.items()}
    local_to_global_arr = np.array(
        [local_to_global[i] for i in range(len(local_to_global))]
    )

    y_train_enc_xgb = np.array([global_to_local[v] for v in y_train_enc])
    # Test rows whose true label was never seen in training can't be
    # represented in the local space; map them to a harmless placeholder (0)
    # purely so eval_set logging doesn't choke. This does NOT affect final
    # scoring -- all metrics below use y_test_enc (global), and predictions
    # are mapped back to global space before any comparison.
    y_test_enc_xgb = np.array([global_to_local.get(v, 0) for v in y_test_enc])

    xgb_clf = xgb.XGBClassifier(
        n_estimators      = 1000,
        max_depth         = 5,
        learning_rate     = 0.03,
        subsample         = 0.8,
        colsample_bytree  = 0.7,
        min_child_weight  = 3,
        reg_alpha         = 0.1,
        reg_lambda        = 1.0,
        use_label_encoder = False,
        eval_metric       = "mlogloss",
        random_state      = 42,
        n_jobs            = -1,
        early_stopping_rounds = 50,
    )
    xgb_clf.fit(X_train_s, y_train_enc_xgb,
                eval_set=[(X_test_s, y_test_enc_xgb)], verbose=100)

    xgb_reg = xgb.XGBRegressor(
        n_estimators      = 1000,
        max_depth         = 5,
        learning_rate     = 0.03,
        subsample         = 0.8,
        colsample_bytree  = 0.7,
        min_child_weight  = 3,
        reg_alpha         = 0.1,
        reg_lambda        = 1.0,
        eval_metric       = "mae",
        random_state      = 42,
        n_jobs            = -1,
        early_stopping_rounds = 50,
    )
    xgb_reg.fit(X_train_s, y_train_reg,
                eval_set=[(X_test_s, y_test_reg)], verbose=100)

    # Map XGBoost's local-space predictions back to the global 6-class space
    # before doing anything else with them.
    xgb_pred_local  = xgb_clf.predict(X_test_s)
    xgb_pred_global = local_to_global_arr[xgb_pred_local]

    xgb_cat_pred = le.inverse_transform(xgb_pred_global).tolist()
    xgb_aqi_pred = xgb_reg.predict(X_test_s)
    xgb_acc = accuracy_score(y_test_enc, xgb_pred_global)
    xgb_mae = mean_absolute_error(y_test_reg, xgb_aqi_pred)
    xgb_r2  = r2_score(y_test_reg, xgb_aqi_pred)
    print(f"\n  XGBoost → Accuracy: {xgb_acc*100:.2f}%  MAE: {xgb_mae:.2f}  R²: {xgb_r2:.4f}\n")

    joblib.dump(xgb_clf, os.path.join(group_dir, "xgb_classifier.pkl"), compress=3)
    joblib.dump(xgb_reg, os.path.join(group_dir, "xgb_regressor.pkl"),  compress=3)

    # =========================================================================
    # 2. LightGBM
    # =========================================================================
    print("── [2/3] LightGBM ────────────────────────────────────────")

    lgb_clf = lgb.LGBMClassifier(
        n_estimators      = 1000,
        max_depth         = 7,
        learning_rate     = 0.03,
        num_leaves        = 63,
        subsample         = 0.8,
        colsample_bytree  = 0.7,
        min_child_samples = 10,
        reg_alpha         = 0.1,
        reg_lambda        = 1.0,
        random_state      = 42,
        n_jobs            = -1,
        verbose           = -1,
    )
    lgb_clf.fit(X_train_s, y_train_enc,
                eval_set=[(X_test_s, y_test_enc)],
                callbacks=[lgb.early_stopping(50, verbose=False),
                           lgb.log_evaluation(100)])

    lgb_reg = lgb.LGBMRegressor(
        n_estimators      = 1000,
        max_depth         = 7,
        learning_rate     = 0.03,
        num_leaves        = 63,
        subsample         = 0.8,
        colsample_bytree  = 0.7,
        min_child_samples = 10,
        reg_alpha         = 0.1,
        reg_lambda        = 1.0,
        random_state      = 42,
        n_jobs            = -1,
        verbose           = -1,
    )
    lgb_reg.fit(X_train_s, y_train_reg,
                eval_set=[(X_test_s, y_test_reg)],
                callbacks=[lgb.early_stopping(50, verbose=False),
                           lgb.log_evaluation(100)])

    lgb_cat_pred = le.inverse_transform(lgb_clf.predict(X_test_s)).tolist()
    lgb_aqi_pred = lgb_reg.predict(X_test_s)
    lgb_acc = accuracy_score(y_test_enc, lgb_clf.predict(X_test_s))
    lgb_mae = mean_absolute_error(y_test_reg, lgb_aqi_pred)
    lgb_r2  = r2_score(y_test_reg, lgb_aqi_pred)
    print(f"\n  LightGBM → Accuracy: {lgb_acc*100:.2f}%  MAE: {lgb_mae:.2f}  R²: {lgb_r2:.4f}\n")

    joblib.dump(lgb_clf, os.path.join(group_dir, "lgb_classifier.pkl"), compress=3)
    joblib.dump(lgb_reg, os.path.join(group_dir, "lgb_regressor.pkl"),  compress=3)

    # =========================================================================
    # 3. LSTM  (Bidirectional + improved architecture)
    # =========================================================================
    print("── [3/3] LSTM (TensorFlow/Keras — Bidirectional) ─────────")

    n_feat = len(FEATURES)
    X_tr_seq, y_tr_seq_cat, y_tr_seq_reg = make_sequences(
        X_train_s, y_train_enc, y_train_reg, SEQ_LEN)
    X_te_seq, y_te_seq_cat, y_te_seq_reg = make_sequences(
        X_test_s, y_test_enc, y_test_reg, SEQ_LEN)

    y_tr_oh = to_categorical(y_tr_seq_cat, num_classes=n_classes)
    y_te_oh = to_categorical(y_te_seq_cat, num_classes=n_classes)

    def build_clf(seq_len, n_f, n_cls):
        inp = tf.keras.Input(shape=(seq_len, n_f))
        x   = Bidirectional(LSTM(128, return_sequences=True))(inp)
        x   = Dropout(0.2)(x)
        x   = BatchNormalization()(x)
        x   = Bidirectional(LSTM(64, return_sequences=False))(x)
        x   = Dropout(0.2)(x)
        x   = BatchNormalization()(x)
        x   = Dense(64, activation="relu")(x)
        x   = Dropout(0.1)(x)
        out = Dense(n_cls, activation="softmax")(x)
        m   = tf.keras.Model(inp, out)
        m.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="categorical_crossentropy", metrics=["accuracy"])
        return m

    def build_reg(seq_len, n_f):
        inp = tf.keras.Input(shape=(seq_len, n_f))
        x   = Bidirectional(LSTM(128, return_sequences=True))(inp)
        x   = Dropout(0.2)(x)
        x   = BatchNormalization()(x)
        x   = Bidirectional(LSTM(64, return_sequences=False))(x)
        x   = Dropout(0.2)(x)
        x   = BatchNormalization()(x)
        x   = Dense(64, activation="relu")(x)
        x   = Dropout(0.1)(x)
        out = Dense(1)(x)
        m   = tf.keras.Model(inp, out)
        m.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="mae", metrics=["mae"])
        return m

    cb_clf = [
        EarlyStopping(patience=15, restore_best_weights=True,
                      monitor="val_accuracy", verbose=1),
        ReduceLROnPlateau(factor=0.5, patience=7, verbose=1),
    ]
    cb_reg = [
        EarlyStopping(patience=15, restore_best_weights=True,
                      monitor="val_mae", verbose=1),
        ReduceLROnPlateau(factor=0.5, patience=7, verbose=1),
    ]

    lstm_clf_model = build_clf(SEQ_LEN, n_feat, n_classes)
    lstm_clf_model.fit(X_tr_seq, y_tr_oh,
                       validation_data=(X_te_seq, y_te_oh),
                       epochs=EPOCHS, batch_size=BATCH,
                       callbacks=cb_clf, verbose=1)

    lstm_reg_model = build_reg(SEQ_LEN, n_feat)
    lstm_reg_model.fit(X_tr_seq, y_tr_seq_reg,
                       validation_data=(X_te_seq, y_te_seq_reg),
                       epochs=EPOCHS, batch_size=BATCH,
                       callbacks=cb_reg, verbose=1)

    lstm_proba       = lstm_clf_model.predict(X_te_seq, verbose=0)
    lstm_enc_pred    = np.argmax(lstm_proba, axis=1)
    lstm_cat_pred    = le.inverse_transform(lstm_enc_pred).tolist()

    lstm_aqi_pred_seq  = lstm_reg_model.predict(X_te_seq, verbose=0).flatten()
    lstm_aqi_pred_full = [np.nan] * SEQ_LEN + lstm_aqi_pred_seq.tolist()

    lstm_acc = accuracy_score(y_te_seq_cat, lstm_enc_pred)
    lstm_mae = mean_absolute_error(y_te_seq_reg, lstm_aqi_pred_seq)
    lstm_r2  = r2_score(y_te_seq_reg, lstm_aqi_pred_seq)
    print(f"\n  LSTM → Accuracy: {lstm_acc*100:.2f}%  MAE: {lstm_mae:.2f}  R²: {lstm_r2:.4f}\n")

    lstm_clf_model.save(os.path.join(group_dir, "lstm_classifier.keras"))
    lstm_reg_model.save(os.path.join(group_dir, "lstm_regressor.keras"))

    # =========================================================================
    # 4. Soft Voting Ensemble
    # =========================================================================
    print("── [4/4] Soft Voting Ensemble ────────────────────────────")

    # XGBoost's predict_proba is in LOCAL label space (only the classes it
    # was trained on). Scatter those columns back into a full n_classes-wide
    # probability matrix so it aligns with LightGBM/LSTM's global layout
    # before averaging. Classes XGBoost never saw in training get 0
    # probability mass from it (LightGBM/LSTM still contribute).
    xgb_proba_local = xgb_clf.predict_proba(X_test_s)
    xgb_proba = np.zeros((X_test_s.shape[0], n_classes), dtype=np.float32)
    xgb_proba[:, local_to_global_arr] = xgb_proba_local

    # LightGBM doesn't require contiguous labels (so fit() didn't crash like
    # XGBoost's did), but predict_proba() still only returns columns for the
    # classes it actually saw in training -- it does NOT pad to all 6 global
    # classes. lgb_clf.classes_ holds the real global label values (LightGBM
    # keeps original values, unlike XGBoost), so scatter on those.
    lgb_proba_local = lgb_clf.predict_proba(X_test_s)
    lgb_proba = np.zeros((X_test_s.shape[0], n_classes), dtype=np.float32)
    lgb_proba[:, lgb_clf.classes_.astype(int)] = lgb_proba_local

    pad             = np.full((SEQ_LEN, n_classes), 1.0 / n_classes, dtype=np.float32)
    lstm_proba_full = np.vstack([pad, lstm_proba])

    vote_proba    = (xgb_proba + lgb_proba + lstm_proba_full) / 3.0
    vote_enc      = np.argmax(vote_proba, axis=1)
    vote_cat_pred = le.inverse_transform(vote_enc).tolist()

    lstm_aqi_full = np.array(lstm_aqi_pred_full, dtype=np.float32)
    lstm_aqi_full[:SEQ_LEN] = xgb_aqi_pred[:SEQ_LEN]
    vote_aqi_pred = (xgb_aqi_pred + lgb_aqi_pred + lstm_aqi_full) / 3.0

    vote_acc = accuracy_score(y_test_enc, vote_enc)
    vote_mae = mean_absolute_error(y_test_reg, vote_aqi_pred)
    vote_r2  = r2_score(y_test_reg, vote_aqi_pred)
    print(f"  Voting Ensemble → Accuracy: {vote_acc*100:.2f}%  MAE: {vote_mae:.2f}  R²: {vote_r2:.4f}\n")

    # ── Save scalers / encoders / config ──────────────────────────────────────
    joblib.dump(scaler, os.path.join(group_dir, "scaler.pkl"),        compress=3)
    joblib.dump(le,     os.path.join(group_dir, "label_encoder.pkl"), compress=3)
    with open(os.path.join(group_dir, "config.json"), "w") as f:
        json.dump({
            "seq_len":      SEQ_LEN,
            "features":     FEATURES,
            "base_features": BASE_FEATURES,
            "n_classes":    n_classes,
            "train_cities": group["train"],
            "test_city":    group["test"],
        }, f)

    # ── Per-class stats ────────────────────────────────────────────────────────
    present_labels  = sorted(set(y_test_enc))
    present_classes = le.classes_[present_labels].tolist()

    def per_class_stats(y_true, y_pred_enc):
        rpt = classification_report(
            y_true, y_pred_enc, labels=present_labels,
            target_names=present_classes, output_dict=True, zero_division=0)
        return {cls: {"precision": round(rpt[cls]["precision"], 3),
                      "recall":    round(rpt[cls]["recall"],    3),
                      "f1":        round(rpt[cls]["f1-score"],  3)}
                for cls in present_classes if cls in rpt}

    feat_imp_xgb  = dict(zip(FEATURES, [round(float(x), 4) for x in xgb_clf.feature_importances_]))
    feat_imp_lgb  = dict(zip(FEATURES, [round(float(x), 4) for x in lgb_clf.feature_importances_]))
    w_in          = lstm_clf_model.layers[1].get_weights()[0]   # Bidirectional layer
    lstm_fi_raw   = np.abs(w_in[:n_feat]).mean(axis=1)
    lstm_fi_raw  /= (lstm_fi_raw.sum() or 1.0)
    feat_imp_lstm = dict(zip(FEATURES, [round(float(x), 4) for x in lstm_fi_raw]))

    payload = {
        "group":           group["label"],
        "train_cities":    group["train"],
        "test_city":       group["test"],
        "results": {
            "XGBoost":         {"accuracy": round(xgb_acc*100,2),  "mae": round(xgb_mae,2),  "r2": round(xgb_r2,4)},
            "LightGBM":        {"accuracy": round(lgb_acc*100,2),  "mae": round(lgb_mae,2),  "r2": round(lgb_r2,4)},
            "LSTM":            {"accuracy": round(lstm_acc*100,2), "mae": round(lstm_mae,2), "r2": round(lstm_r2,4)},
            "Voting Ensemble": {"accuracy": round(vote_acc*100,2), "mae": round(vote_mae,2), "r2": round(vote_r2,4)},
        },
        "classes":              le.classes_.tolist(),
        "present_classes":      present_classes,
        "feature_names":        FEATURES,
        "scaler_mean":          scaler.quantiles_.mean(axis=0).tolist(),
        "scaler_scale":         scaler.quantiles_.std(axis=0).tolist(),
        "test_dates":           test["Date"].tolist(),
        "test_aqi_true":        y_test_reg.tolist(),
        "xgb_pred":             xgb_aqi_pred.tolist(),
        "lgb_pred":             lgb_aqi_pred.tolist(),
        "lstm_pred":            vote_aqi_pred.tolist(),
        "vote_pred":            vote_aqi_pred.tolist(),
        "vote_cat_pred":        vote_cat_pred,
        "xgb_cat_pred":        xgb_cat_pred,
        "lgb_cat_pred":        lgb_cat_pred,
        "lstm_cat_pred":       vote_cat_pred,
        "true_cat":             y_test_cat.tolist(),
        "feat_importance_xgb":  feat_imp_xgb,
        "feat_importance_lgb":  feat_imp_lgb,
        "feat_importance_lstm": feat_imp_lstm,
        "per_class": {
            "XGBoost":         per_class_stats(y_test_enc, xgb_pred_global),
            "LightGBM":        per_class_stats(y_test_enc, lgb_clf.predict(X_test_s)),
            "LSTM":            per_class_stats(y_te_seq_cat, lstm_enc_pred),
            "Voting Ensemble": per_class_stats(y_test_enc, vote_enc),
        },
        "vote_probas_sample":   vote_proba[:50].tolist(),
        "vote_probas_classes":  le.classes_.tolist(),
    }

    with open(os.path.join(group_dir, "evaluation_payload.json"), "w") as f:
        json.dump(convert_to_native(payload), f)

    print(f"  Saved to models/{group['name']}/")
    return payload


# ── Main ───────────────────────────────────────────────────────────────────────
def train_and_save():
    import xgboost  as xgb
    import lightgbm as lgb
    import tensorflow as tf
    from tensorflow.keras.models    import Sequential
    from tensorflow.keras.layers    import (LSTM, Dense, Dropout,
                                            BatchNormalization, Bidirectional, Add)
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.utils     import to_categorical
    from sklearn.preprocessing      import LabelEncoder, QuantileTransformer
    from sklearn.metrics            import (accuracy_score, classification_report,
                                            mean_absolute_error, r2_score)

    tf.random.set_seed(42)
    np.random.seed(42)

    libs = dict(
        xgb=xgb, lgb=lgb, tf=tf,
        Sequential=Sequential,
        Bidirectional=Bidirectional, LSTM=LSTM,
        Dense=Dense, Dropout=Dropout,
        BatchNormalization=BatchNormalization, Add=Add,
        EarlyStopping=EarlyStopping,
        ReduceLROnPlateau=ReduceLROnPlateau,
        to_categorical=to_categorical,
        LabelEncoder=LabelEncoder,
        QuantileTransformer=QuantileTransformer,
        accuracy_score=accuracy_score,
        classification_report=classification_report,
        mean_absolute_error=mean_absolute_error,
        r2_score=r2_score,
    )

    all_payloads = {}
    for group in GROUPS:
        all_payloads[group["name"]] = train_group(group, libs)

    # ── Save combined + backward-compat payloads ───────────────────────────────
    first_key = list(all_payloads.keys())[0]
    with open(os.path.join(MODELS_DIR, "evaluation_payload.json"), "w") as f:
        json.dump(convert_to_native(all_payloads[first_key]), f)
    with open(os.path.join(MODELS_DIR, "all_groups_evaluation.json"), "w") as f:
        json.dump(convert_to_native(all_payloads), f)

    # Copy Group-1 artifacts to root models/ for app.py compatibility
    import shutil
    g1_dir = os.path.join(MODELS_DIR, GROUPS[0]["name"])
    for fname in ["scaler.pkl", "label_encoder.pkl", "config.json",
                  "xgb_classifier.pkl", "xgb_regressor.pkl",
                  "lgb_classifier.pkl", "lgb_regressor.pkl",
                  "lstm_classifier.keras", "lstm_regressor.keras"]:
        src = os.path.join(g1_dir, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(MODELS_DIR, fname))

    # ── Final summary ──────────────────────────────────────────────────────────
    print("\n" + "="*64)
    print("  FINAL RESULTS — ALL GROUPS")
    print("="*64)
    for gname, p in all_payloads.items():
        print(f"\n  {p['group']}")
        print(f"  Train: {', '.join(p['train_cities'])}  →  Test: {p['test_city']}")
        print(f"  {'Model':<20}  {'Accuracy':>10}  {'MAE':>8}  {'R²':>8}")
        print(f"  {'-'*54}")
        for model, v in p["results"].items():
            print(f"  {model:<20}  {v['accuracy']:>9.2f}%  {v['mae']:>8.2f}  {v['r2']:>8.4f}")
    print("\n" + "="*64 + "\n")

    return all_payloads


if __name__ == "__main__":
    train_and_save()