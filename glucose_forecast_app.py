"""End-to-end CGM forecasting and alert dashboard.

Run with ``streamlit run glucose_forecast_app.py``. Raw XML is discovered under
GLUCOSE_XML_DIR (default: ~/OneDrive/Desktop/glucose_web). Converted event
tables and forecasts are written beneath ./data. This is a research/education
tool, not a medical device; alerts must not guide treatment decisions.
"""
from __future__ import annotations

import math
import os
import re
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
XML_DIR = Path(os.environ.get("GLUCOSE_XML_DIR", r"C:\Users\janav\OneDrive\Desktop\glucose_web"))
DATA_DIR = ROOT / "data"
EVENTS_DIR = DATA_DIR / "converted_xml"
ARTIFACTS_DIR = DATA_DIR / "artifacts"
STEP = "5min"
FEATURES = ["glucose", "iob", "cob", "tod_sin", "tod_cos", "glucose_change_15m", "glucose_change_30m"]
HORIZONS = {"30 min": 6, "60 min": 12}
SEED = 42


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower().split("}")[-1])


def _attr(node: ET.Element, candidates: tuple[str, ...]) -> str | None:
    attrs = {_norm(k): v for k, v in node.attrib.items()}
    for candidate in candidates:
        if _norm(candidate) in attrs:
            return attrs[_norm(candidate)]
    return None


def _parse_time(raw: str | None) -> pd.Timestamp | None:
    if not raw:
        return None
    try:
        # Most diabetes XML formats use ISO timestamps. Numeric epoch timestamps
        # are accepted as seconds or milliseconds.
        if re.fullmatch(r"\d+(\.\d+)?", raw.strip()):
            x = float(raw)
            return pd.to_datetime(x, unit="ms" if x > 1e11 else "s", utc=True).tz_localize(None)
        return pd.to_datetime(raw, errors="raise", utc=True).tz_localize(None)
    except (ValueError, TypeError, OverflowError):
        return None


def parse_patient_xml(path: Path) -> pd.DataFrame:
    """Extract CGM and treatment events from common event/tag or row XML formats."""
    root = ET.parse(path).getroot()
    rows: list[dict[str, Any]] = []
    time_keys = ("ts", "timestamp", "time", "datetime", "date")
    glucose_keys = ("value", "glucose", "mgdl", "reading")
    insulin_keys = ("dose", "insulin", "amount", "units", "value")
    carb_keys = ("carbs", "carbohydrates", "carbohydrate", "grams", "amount", "value")
    glucose_tags = {"glucose", "glucoselevel", "cgm", "sensor glucose", "sensor glucose level", "sgv"}
    insulin_tags = {"bolus", "insulin", "insulinevent", "dose"}
    carb_tags = {"meal", "carb", "carbs", "nutrition", "food"}
    # Event type may be carried in an attribute, or inferred from its parent tag.
    parents = {child: parent for parent in root.iter() for child in parent}
    for node in root.iter():
        tag = _norm(node.tag)
        parent = _norm(parents[node].tag) if node in parents else ""
        ts = _parse_time(_attr(node, time_keys))
        if ts is None:
            continue
        value_g = _attr(node, glucose_keys)
        value_i = _attr(node, insulin_keys)
        value_c = _attr(node, carb_keys)
        kind = (_attr(node, ("type", "eventtype", "name", "category")) or "").lower()
        context = f"{tag} {parent} {kind}"
        try:
            if any(x in context for x in ("glucose", "cgm", "sensor", "sgv")) and value_g is not None:
                rows.append({"timestamp": ts, "glucose": float(value_g), "insulin": np.nan, "carbs": np.nan})
            elif any(x in context for x in ("bolus", "insulin", "dose")) and value_i is not None:
                rows.append({"timestamp": ts, "glucose": np.nan, "insulin": float(value_i), "carbs": np.nan})
            elif any(x in context for x in ("meal", "carb", "food", "nutrition")) and value_c is not None:
                rows.append({"timestamp": ts, "glucose": np.nan, "insulin": np.nan, "carbs": float(value_c)})
        except (ValueError, TypeError):
            continue
    if not rows:
        raise ValueError(f"No recognized CGM, insulin, or carbohydrate events found in {path.name}")
    out = pd.DataFrame(rows).groupby("timestamp", as_index=False).sum(min_count=1)
    return out.sort_values("timestamp").reset_index(drop=True)


def parse_uploaded_xml(uploaded_file) -> pd.DataFrame:
    """Parse a Streamlit upload without needing a server-side filesystem path."""
    root = ET.fromstring(uploaded_file.getvalue())
    temp = EVENTS_DIR / f"{Path(uploaded_file.name).stem}_upload.xml"
    EVENTS_DIR.mkdir(parents=True, exist_ok=True)
    temp.write_bytes(ET.tostring(root, encoding="utf-8"))
    try:
        return parse_patient_xml(temp)
    finally:
        temp.unlink(missing_ok=True)


def convert_xml_files(xml_dir: Path = XML_DIR) -> list[Path]:
    EVENTS_DIR.mkdir(parents=True, exist_ok=True)
    paths = sorted(xml_dir.rglob("*.xml")) if xml_dir.exists() else []
    saved = []
    for path in paths:
        try:
            data = parse_patient_xml(path)
            target = EVENTS_DIR / f"{path.stem}_events.csv"
            data.to_csv(target, index=False)
            saved.append(target)
        except (ET.ParseError, OSError, ValueError) as exc:
            warnings.warn(f"Skipping {path}: {exc}")
    return saved


def engineer_patient(events: pd.DataFrame) -> pd.DataFrame:
    frame = events.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    frame = frame.dropna(subset=["timestamp"]).sort_values("timestamp").set_index("timestamp")
    for col in ("glucose", "insulin", "carbs"):
        if col not in frame:
            frame[col] = np.nan
    # Sum multiple treatments within a 5 minute bin; CGM takes the mean.
    grid = pd.DataFrame(index=pd.date_range(frame.index.min().floor(STEP), frame.index.max().ceil(STEP), freq=STEP))
    grid.index.name = "timestamp"
    grid["glucose"] = frame["glucose"].resample(STEP).mean().reindex(grid.index)
    grid["insulin"] = frame["insulin"].resample(STEP).sum(min_count=1).reindex(grid.index).fillna(0)
    grid["carbs"] = frame["carbs"].resample(STEP).sum(min_count=1).reindex(grid.index).fillna(0)
    grid["glucose"] = grid["glucose"].interpolate(method="time", limit=12, limit_direction="both").ffill().bfill()
    # Exponential insulin action, 4 hour window (rapid-acting insulin approximation).
    insulin = grid["insulin"].to_numpy(float)
    carbs = grid["carbs"].to_numpy(float)
    iob = np.zeros(len(grid)); cob = np.zeros(len(grid))
    for lag in range(1, min(48, len(grid)) + 1):
        # IOB exponential half-life of 75 minutes; COB absorption half-life 60 minutes.
        weight_i = math.exp(-math.log(2) * lag * 5 / 75)
        weight_c = math.exp(-math.log(2) * lag * 5 / 60)
        iob[lag:] += insulin[:-lag] * weight_i
        cob[lag:] += carbs[:-lag] * weight_c
    grid["iob"], grid["cob"] = iob, cob
    minutes = grid.index.hour * 60 + grid.index.minute
    grid["tod_sin"] = np.sin(2 * np.pi * minutes / 1440)
    grid["tod_cos"] = np.cos(2 * np.pi * minutes / 1440)
    grid["glucose_change_15m"] = grid.glucose.diff(3)
    grid["glucose_change_30m"] = grid.glucose.diff(6)
    return grid.dropna(subset=FEATURES).reset_index()


def load_patients() -> dict[str, pd.DataFrame]:
    files = convert_xml_files()
    patients: dict[str, pd.DataFrame] = {}
    for p in files:
        try:
            events = pd.read_csv(p, parse_dates=["timestamp"])
            data = engineer_patient(events)
            if len(data) > 100:
                patients[p.stem.replace("_events", "")] = data
        except (OSError, ValueError, KeyError) as exc:
            st.warning(f"Could not prepare {p.name}: {exc}")
    # Also support the processed OhioT1DM-style CSVs supplied with this project.
    # These are already sampled in five-minute steps; timestamps in this format
    # are sequence counters rather than wall-clock dates, so use an explicit grid.
    csv_files = sorted(XML_DIR.glob("*-training_processed.csv")) if XML_DIR.exists() else []
    for train_path in csv_files:
        patient = train_path.name.removesuffix("-training_processed.csv")
        test_path = train_path.with_name(f"{patient}-testing_processed.csv")
        try:
            parts = [pd.read_csv(train_path)]
            if test_path.exists():
                parts.append(pd.read_csv(test_path))
            raw = pd.concat(parts, ignore_index=True)
            normalized = {_norm(col): col for col in raw.columns}
            glucose_col = next((normalized[k] for k in ("cbg", "glucose", "cgm", "sensorglucose") if k in normalized), None)
            if glucose_col is None:
                st.warning(f"Skipping {train_path.name}: no cbg/glucose column found.")
                continue
            def get_column(*names):
                col = next((normalized[_norm(name)] for name in names if _norm(name) in normalized), None)
                return pd.to_numeric(raw[col], errors="coerce") if col else pd.Series(np.nan, index=raw.index)
            events = pd.DataFrame({
                "timestamp": pd.date_range("2020-01-01", periods=len(raw), freq=STEP),
                "glucose": pd.to_numeric(raw[glucose_col], errors="coerce"),
                "insulin": get_column("bolus", "insulin", "dose"),
                "carbs": get_column("carbInput", "carbs", "carbohydrates"),
            })
            data = engineer_patient(events)
            if len(data) > 100:
                patients[patient] = data
        except (OSError, ValueError, KeyError) as exc:
            st.warning(f"Could not prepare {train_path.name}: {exc}")
    return patients


def make_sequences(data: pd.DataFrame, horizon: int, lookback: int = 24):
    values = data[FEATURES].to_numpy(dtype=np.float32)
    target = data["glucose"].to_numpy(dtype=np.float32)
    xs, ys, idx = [], [], []
    for end in range(lookback - 1, len(data) - horizon):
        xs.append(values[end - lookback + 1:end + 1])
        ys.append(target[end + horizon])
        idx.append(end + horizon)
    return np.asarray(xs), np.asarray(ys), np.asarray(idx)


def clarke_zones(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Clarke Error Grid zone assignment (A-E), following the standard regions."""
    zones = []
    for g, p in zip(np.asarray(actual), np.asarray(predicted)):
        if not np.isfinite(g + p):
            continue
        if (g < 70 and p < 70) or (g >= 70 and 0.8 * g <= p <= 1.2 * g):
            z = "A"
        elif (g <= 70 and p >= 180) or (g >= 180 and p <= 70):
            z = "E"
        elif (g <= 70 and 70 <= p <= 180) or (g >= 240 and 70 <= p <= 180):
            z = "D"
        elif (70 <= g <= 290 and p >= 1.2 * g) or (130 <= g <= 180 and p <= (7 / 5) * g - 182):
            z = "C"
        else:
            z = "B"
        zones.append(z)
    n = max(len(zones), 1)
    return {f"Zone {z} %": 100 * zones.count(z) / n for z in "ABCDE"}


def alert_metrics(actual: np.ndarray, predicted: np.ndarray, threshold: float, direction: str) -> dict[str, float]:
    if direction == "high":
        truth, guess = actual >= threshold, predicted >= threshold
    else:
        truth, guess = actual < threshold, predicted < threshold
    return {"Sensitivity": float(recall_score(truth, guess, zero_division=0)),
            "Precision": float(precision_score(truth, guess, zero_division=0)),
            "F1": float(f1_score(truth, guess, zero_division=0))}


def _torch_models():
    import torch
    from torch import nn
    class GRUModel(nn.Module):
        def __init__(self, n):
            super().__init__(); self.rnn = nn.GRU(n, 48, batch_first=True); self.head = nn.Linear(48, 1)
        def forward(self, x): return self.head(self.rnn(x)[0][:, -1]).squeeze(-1)
    class CNNGRU(nn.Module):
        def __init__(self, n):
            super().__init__(); self.conv = nn.Conv1d(n, 32, 3, padding=1); self.rnn = nn.GRU(32, 48, batch_first=True); self.head = nn.Linear(48, 1)
        def forward(self, x): return self.head(self.rnn(torch.relu(self.conv(x.transpose(1, 2))).transpose(1, 2))[0][:, -1]).squeeze(-1)
    class TCN(nn.Module):
        def __init__(self, n):
            super().__init__(); self.net = nn.Sequential(nn.Conv1d(n, 32, 3, padding=2, dilation=1), nn.ReLU(), nn.Conv1d(32, 32, 3, padding=4, dilation=2), nn.ReLU()); self.head = nn.Linear(32, 1)
        def forward(self, x): return self.head(self.net(x.transpose(1, 2))[:, :, -1]).squeeze(-1)
    return torch, {"GRU": GRUModel, "CNN-GRU": CNNGRU, "TCN": TCN}


def fit_deep(name, cls, x_train, y_train, x_val, epochs: int = 18):
    torch, _ = _torch_models()
    torch.manual_seed(SEED)
    model = cls(x_train.shape[-1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = torch.nn.MSELoss()
    xt = torch.tensor(x_train); yt = torch.tensor(y_train); xv = torch.tensor(x_val)
    for _ in range(epochs):
        model.train(); optimizer.zero_grad(); loss_fn(model(xt), yt).backward(); optimizer.step()
    model.eval()
    with torch.no_grad():
        pred = model(xv).numpy()
    return model, pred


def explain_predictions(model, x_train, x_test, feature_names=FEATURES):
    """Return mean absolute SHAP impacts; uses KernelExplainer for sequence inputs."""
    try:
        import shap
        flat_train = x_train.reshape(len(x_train), -1)
        flat_test = x_test.reshape(len(x_test), -1)
        background = flat_train[np.linspace(0, len(flat_train)-1, min(40, len(flat_train))).astype(int)]
        def pred_fn(flat):
            shaped = flat.reshape(-1, x_train.shape[1], x_train.shape[2])
            if hasattr(model, "predict"):
                # Scikit-learn estimators use only the latest window row.
                return model.predict(shaped[:, -1, :])
            import torch
            model.eval()
            with torch.no_grad(): return model(torch.tensor(shaped, dtype=torch.float32)).numpy()
        explainer = shap.KernelExplainer(pred_fn, background)
        raw = explainer.shap_values(flat_test[:min(50, len(flat_test))], nsamples=80)
        values = np.asarray(raw[0] if isinstance(raw, list) else raw)
        by_feature = np.abs(values.reshape(len(values), x_train.shape[1], len(feature_names))).mean(axis=(0, 1))
        return pd.Series(by_feature, index=feature_names).sort_values(ascending=False), None
    except Exception as exc:
        return None, f"SHAP unavailable: {exc}"


def train_evaluate(data: pd.DataFrame, epochs: int = 18):
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    results, predictions, explanations = [], {}, {}
    try:
        from xgboost import XGBRegressor
        xgb_available = True
    except ImportError:
        XGBRegressor = None; xgb_available = False
    try:
        torch, deep = _torch_models()
    except ImportError:
        deep = {}; st.warning("PyTorch is not installed; deep learning models are skipped.")
    for horizon_name, steps in HORIZONS.items():
        x, y, indices = make_sequences(data, steps)
        split = int(len(x) * 0.8)
        if split < 50 or len(x) - split < 20:
            continue
        xtr, xte, ytr, yte = x[:split], x[split:], y[:split], y[split:]
        idx_test = indices[split:]
        # Scale using training data only; fit tabular estimators on the last observed window.
        scaler = StandardScaler().fit(xtr.reshape(-1, xtr.shape[-1]))
        xtr = scaler.transform(xtr.reshape(-1, xtr.shape[-1])).reshape(xtr.shape)
        xte = scaler.transform(xte.reshape(-1, xte.shape[-1])).reshape(xte.shape)
        flat_tr, flat_te = xtr[:, -1, :], xte[:, -1, :]
        last_glucose = data.glucose.to_numpy()[indices[split:] - steps]
        model_specs = {"Persistence": None,
                       "Linear Regression": make_pipeline(SimpleImputer(), LinearRegression())}
        if xgb_available:
            model_specs["XGBoost"] = XGBRegressor(n_estimators=180, max_depth=4, learning_rate=.04,
                                                    objective="reg:squarederror", random_state=SEED, n_jobs=2)
        for model_name, estimator in model_specs.items():
            if estimator is None:
                pred = last_glucose
            else:
                estimator.fit(flat_tr, ytr); pred = estimator.predict(flat_te)
            predictions[(horizon_name, model_name)] = (idx_test, yte, pred)
            explanations[(horizon_name, model_name)] = explain_predictions(estimator, xtr, xte) if model_name != "Persistence" else (None, "Persistence has no learned feature attribution.")
        for model_name, cls in deep.items():
            _model, pred = fit_deep(model_name, cls, xtr, ytr, xte, epochs)
            predictions[(horizon_name, model_name)] = (idx_test, yte, pred)
            explanations[(horizon_name, model_name)] = explain_predictions(_model, xtr, xte)
        for (h, name), (_idx, actual, pred) in list(predictions.items()):
            if h != horizon_name: continue
            row = {"Horizon": h, "Model": name,
                   "RMSE mg/dL": float(np.sqrt(mean_squared_error(actual, pred))),
                   "MAE mg/dL": float(mean_absolute_error(actual, pred))}
            row.update(clarke_zones(actual, pred))
            row.update({f"Hyper {k}": v for k, v in alert_metrics(actual, pred, 180, "high").items()})
            row.update({f"Hypo {k}": v for k, v in alert_metrics(actual, pred, 70, "low").items()})
            results.append(row)
    return pd.DataFrame(results), predictions, explanations


def physiological_check(data: pd.DataFrame, shap_impacts: pd.Series) -> pd.DataFrame:
    """Check expected directional relationships against time-aligned model impact."""
    directions = {"iob": -1, "cob": 1, "glucose_change_15m": 1, "glucose_change_30m": 1}
    rows = []
    for feature, expected in directions.items():
        corr = float(data[feature].corr(data.glucose.shift(-6)))
        impact = float(shap_impacts.get(feature, np.nan)) if shap_impacts is not None else np.nan
        rows.append({"Feature": feature, "Future glucose correlation": corr,
                     "Expected direction": "negative" if expected < 0 else "positive",
                     "Correlation direction consistent": bool(corr * expected > 0), "Mean |SHAP|": impact})
    return pd.DataFrame(rows)


st.set_page_config(page_title="CGM Forecast & Alerts", page_icon="🩸", layout="wide")
st.title("Blood Glucose Forecasting & Alert Dashboard")
st.caption("Research and education only. Forecasts and alerts are not medical advice and must not be used to make treatment decisions.")
with st.sidebar:
    st.subheader("Data and training")
    st.write(f"Local XML folder: `{XML_DIR}`")
    uploads = st.file_uploader("Upload patient XML files", type=["xml"], accept_multiple_files=True,
                               help="Uploads are processed in memory. Avoid uploading identifiable data to a public deployment.")
    epochs = st.slider("Deep model epochs", 5, 60, 18)
    if st.button("Re-scan XML and train models", type="primary"):
        st.cache_data.clear()

@st.cache_data(show_spinner="Scanning XML, converting events, and preparing five-minute data…")
def cached_patients(): return load_patients()

if uploads:
    patients = {}
    for uploaded in uploads:
        try:
            patients[Path(uploaded.name).stem] = engineer_patient(parse_uploaded_xml(uploaded))
        except (ET.ParseError, ValueError) as exc:
            st.error(f"Could not read {uploaded.name}: {exc}")
else:
    patients = cached_patients()
if not patients:
    st.error(f"No usable patient data found. Upload XML files above, or place raw XML files or `*-training_processed.csv` / `*-testing_processed.csv` files in `{XML_DIR}`.")
    st.stop()
patient_id = st.selectbox("Patient file", list(patients))
data = patients[patient_id]
st.success(f"Loaded {len(data):,} five-minute observations. Converted event CSVs are in `{EVENTS_DIR}`.")
st.dataframe(data.tail(8), use_container_width=True)

st.subheader("Train and evaluate")
if st.button("Train forecasting models", type="primary"):
    with st.spinner("Training time-ordered models…"):
        metrics, preds, shap = train_evaluate(data, epochs)
        st.session_state["metrics"], st.session_state["preds"], st.session_state["shap"] = metrics, preds, shap
if "metrics" in st.session_state:
    metrics, preds, shap = st.session_state["metrics"], st.session_state["preds"], st.session_state["shap"]
    st.dataframe(metrics, use_container_width=True)
    horizons = sorted({k[0] for k in preds})
    h = st.selectbox("Forecast horizon", horizons)
    models = sorted(k[1] for k in preds if k[0] == h)
    model = st.selectbox("Model", models)
    indices, actual, predicted = preds[(h, model)]
    plot = pd.DataFrame({"Actual": actual, "Predicted": predicted}, index=data.timestamp.iloc[indices])
    st.line_chart(plot, use_container_width=True)
    current = float(data.glucose.iloc[-1]); forecast = float(predicted[-1])
    c1, c2, c3 = st.columns(3)
    c1.metric("Latest CGM", f"{current:.0f} mg/dL")
    c2.metric(f"Forecast in {h}", f"{forecast:.0f} mg/dL")
    status = "HIGH alert" if forecast >= 180 else "LOW alert" if forecast < 70 else "In range"
    c3.metric("Forecast alert status", status)
    st.caption("Alert thresholds are configurable clinical conventions, not individualized treatment guidance.")
    imp, err = shap.get((h, model), (None, ""))
    if imp is not None:
        st.subheader("SHAP feature impacts")
        st.bar_chart(imp)
        st.subheader("Physiological consistency check")
        checks = physiological_check(data, imp)
        st.dataframe(checks, use_container_width=True)
        if not checks["Correlation direction consistent"].all():
            st.warning("One or more feature correlations do not match the expected direction. This is a diagnostic check, not proof of model or clinical validity.")
    elif err:
        st.info(err)
else:
    st.info("Select **Train forecasting models** to see held-out scores, forecasts, error-grid zones, alerts, and SHAP explanations.")
