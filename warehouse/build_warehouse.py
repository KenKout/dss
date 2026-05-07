from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd


DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the RetailForecast DuckDB data warehouse star schema."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=DEFAULT_PROJECT_ROOT,
        help="RetailForecast project directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_PROJECT_ROOT / "warehouse" / "retail_forecast.duckdb",
        help="Output DuckDB database path.",
    )
    parser.add_argument(
        "--sample-xgb",
        type=Path,
        default=DEFAULT_PROJECT_ROOT / "sample_xgb.pkl",
        help="Notebook-exported feature/evaluation sample used as the fact grain.",
    )
    parser.add_argument(
        "--chronos-history",
        type=Path,
        default=DEFAULT_PROJECT_ROOT / "sample_chronos_hist.pkl",
        help="Historical Chronos sample used to build a warehouse baseline forecast.",
    )
    parser.add_argument(
        "--xgb-model",
        type=Path,
        default=DEFAULT_PROJECT_ROOT / "trained_model_xgboost.pkl",
        help="Optional XGBoost model artifact used to materialize ML forecast facts.",
    )
    parser.add_argument(
        "--meta-model",
        type=Path,
        default=DEFAULT_PROJECT_ROOT / "meta_model_stacker.pkl",
        help="Optional static ensemble-weight artifact for metadata.",
    )
    parser.add_argument(
        "--row-limit",
        type=int,
        default=0,
        help="Optional row limit for fast demos. 0 means all sample rows.",
    )
    parser.add_argument(
        "--skip-xgboost",
        action="store_true",
        help="Skip loading trained_model_xgboost.pkl and only build warehouse baseline forecasts.",
    )
    return parser.parse_args()


def require_file(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")


def read_pickle(path: Path) -> Any:
    with path.open("rb") as file:
        return pickle.load(file)


def utc_run_timestamp() -> str:
    return pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def numeric(series: pd.Series, default: float = 0.0) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(default)


def optional_numeric(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")
    return pd.to_numeric(df[column], errors="coerce")


def as_text(series: pd.Series, default: str = "unknown") -> pd.Series:
    return series.astype("string").fillna(default).astype(str)


def discount_band(discount: pd.Series) -> pd.Series:
    values = pd.to_numeric(discount, errors="coerce")
    return pd.cut(
        values,
        bins=[-np.inf, 0.0, 0.25, 0.5, 0.75, np.inf],
        labels=["none", "low", "medium", "high", "very_high"],
    ).astype("string").fillna("unknown")


def normalize_sample(sample_df: pd.DataFrame, row_limit: int = 0) -> pd.DataFrame:
    df = sample_df.copy()
    if row_limit > 0:
        df = df.head(row_limit).copy()

    if "id" not in df.columns:
        df["id"] = as_text(df["store_id"]) + "_" + as_text(df["product_id"])

    date_col = "date" if "date" in df.columns else "timestamp"
    if date_col not in df.columns:
        raise ValueError("sample_xgb.pkl must contain a date or timestamp column.")

    df["date"] = pd.to_datetime(df[date_col], errors="coerce")
    if df["date"].isna().any():
        bad_rows = int(df["date"].isna().sum())
        raise ValueError(f"sample_xgb.pkl contains {bad_rows} rows with invalid dates.")

    if "hour" in df.columns:
        hour = numeric(df["hour"], default=-1).astype(int)
        df["hour"] = np.where(hour.between(0, 23), hour, df["date"].dt.hour).astype(int)
    else:
        df["hour"] = df["date"].dt.hour.astype(int)

    df["timestamp"] = df["date"].dt.normalize() + pd.to_timedelta(df["hour"], unit="h")
    df["date_key"] = df["timestamp"].dt.strftime("%Y%m%d").astype(int)
    df["time_key"] = df["hour"].astype(int)

    text_defaults = {
        "location": "unknown",
        "store_id": "unknown",
        "product_category": "unknown",
        "product_subcategory": "unknown",
        "product_id": "unknown",
        "promotion_type": "none",
        "weather_condition": "unknown",
    }
    for column, default in text_defaults.items():
        if column not in df.columns:
            df[column] = default
        df[column] = as_text(df[column], default=default)

    numeric_defaults = {
        "units_ordered": 0.0,
        "true_demand": np.nan,
        "stockout_flag": 0.0,
        "discount": 0.0,
        "holiday": 0.0,
        "is_promotion": 0.0,
        "store_traffic_lag_1h": 0.0,
        "category_momentum": 0.0,
        "days_since_last_sale": -1.0,
    }
    for column, default in numeric_defaults.items():
        if column not in df.columns:
            df[column] = default
        df[column] = numeric(df[column], default=default)

    df["observed_demand"] = numeric(df["units_ordered"], default=0.0)
    df["true_demand"] = pd.to_numeric(df["true_demand"], errors="coerce")
    df["demand_signal"] = df["true_demand"].fillna(df["observed_demand"]).clip(lower=0)
    df["latent_demand_gap"] = (df["demand_signal"] - df["observed_demand"]).clip(lower=0)
    df["stock_on_hand"] = optional_numeric(df, "stock_on_hand")
    df["selling_price"] = optional_numeric(df, "selling_price")
    df["product_price"] = optional_numeric(df, "product_price")
    df["discount_band"] = discount_band(df["discount"])

    return df.reset_index(drop=True)


def build_dimensions(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    date_dim = (
        df[["date_key", "timestamp"]]
        .drop_duplicates("date_key")
        .assign(
            date=lambda x: x["timestamp"].dt.date.astype(str),
            day=lambda x: x["timestamp"].dt.day.astype(int),
            month=lambda x: x["timestamp"].dt.month.astype(int),
            year=lambda x: x["timestamp"].dt.year.astype(int),
            day_of_week=lambda x: x["timestamp"].dt.dayofweek.astype(int),
            week_of_year=lambda x: x["timestamp"].dt.isocalendar().week.astype(int),
            is_weekend=lambda x: x["timestamp"].dt.dayofweek.isin([5, 6]),
        )
        [["date_key", "date", "day", "month", "year", "day_of_week", "week_of_year", "is_weekend"]]
        .sort_values("date_key")
    )

    time_dim = pd.DataFrame({"time_key": range(24)})
    time_dim["hour"] = time_dim["time_key"]
    time_dim["day_part"] = pd.cut(
        time_dim["hour"],
        bins=[-1, 5, 11, 16, 20, 23],
        labels=["night", "morning", "afternoon", "evening", "late_evening"],
    ).astype(str)

    store_dim = (
        df[["store_id", "location"]]
        .drop_duplicates()
        .sort_values(["store_id", "location"])
        .reset_index(drop=True)
    )
    store_dim.insert(0, "store_key", np.arange(1, len(store_dim) + 1))

    product_dim = (
        df[["product_id", "product_category", "product_subcategory"]]
        .drop_duplicates()
        .sort_values(["product_id", "product_category", "product_subcategory"])
        .reset_index(drop=True)
    )
    product_dim.insert(0, "product_key", np.arange(1, len(product_dim) + 1))

    promotion_dim = (
        df[["promotion_type", "is_promotion", "holiday", "discount_band"]]
        .drop_duplicates()
        .sort_values(["promotion_type", "is_promotion", "holiday", "discount_band"])
        .reset_index(drop=True)
    )
    promotion_dim.insert(0, "promotion_key", np.arange(1, len(promotion_dim) + 1))

    model_dim = pd.DataFrame(
        [
            {
                "model_key": 1,
                "model_code": "warehouse_baseline",
                "model_name": "Historical hourly warehouse baseline",
                "model_family": "DSS baseline",
                "is_ml_model": False,
                "selection_priority": 20,
            },
            {
                "model_key": 2,
                "model_code": "xgboost",
                "model_name": "XGBoost demand forecaster",
                "model_family": "Gradient boosting",
                "is_ml_model": True,
                "selection_priority": 10,
            },
        ]
    )

    return {
        "dim_date": date_dim,
        "dim_time": time_dim,
        "dim_store": store_dim,
        "dim_product": product_dim,
        "dim_promotion": promotion_dim,
        "dim_model": model_dim,
    }


def attach_dimension_keys(df: pd.DataFrame, dims: dict[str, pd.DataFrame]) -> pd.DataFrame:
    keyed = df.merge(dims["dim_store"], on=["store_id", "location"], how="left")
    keyed = keyed.merge(
        dims["dim_product"],
        on=["product_id", "product_category", "product_subcategory"],
        how="left",
    )
    keyed = keyed.merge(
        dims["dim_promotion"],
        on=["promotion_type", "is_promotion", "holiday", "discount_band"],
        how="left",
    )
    return keyed


def build_demand_fact(keyed: pd.DataFrame) -> pd.DataFrame:
    fact = keyed[
        [
            "date_key",
            "time_key",
            "store_key",
            "product_key",
            "promotion_key",
            "id",
            "timestamp",
            "observed_demand",
            "demand_signal",
            "latent_demand_gap",
            "stockout_flag",
            "stock_on_hand",
            "discount",
            "selling_price",
            "product_price",
            "store_traffic_lag_1h",
            "category_momentum",
            "days_since_last_sale",
            "weather_condition",
        ]
    ].copy()
    fact.insert(0, "demand_fact_id", np.arange(1, len(fact) + 1))
    fact = fact.rename(columns={"demand_signal": "true_demand"})
    fact["source_system"] = "sample_xgb.pkl"
    return fact


def build_baseline_forecast(keyed: pd.DataFrame, chronos_history_path: Path) -> pd.Series:
    if not chronos_history_path.exists():
        return keyed["observed_demand"].clip(lower=0)

    history = pd.read_pickle(chronos_history_path)
    required = {"id", "timestamp", "target"}
    if not required.issubset(history.columns):
        return keyed["observed_demand"].clip(lower=0)

    hist = history[["id", "timestamp", "target"]].copy()
    hist["timestamp"] = pd.to_datetime(hist["timestamp"], errors="coerce")
    hist = hist.dropna(subset=["timestamp"])
    hist["id"] = as_text(hist["id"])
    hist["hour"] = hist["timestamp"].dt.hour.astype(int)
    hist["target"] = numeric(hist["target"], default=0.0).clip(lower=0)

    id_hour_avg = hist.groupby(["id", "hour"], as_index=False)["target"].mean()
    id_hour_avg = id_hour_avg.rename(columns={"target": "id_hour_baseline"})
    id_avg = hist.groupby("id", as_index=False)["target"].mean().rename(
        columns={"target": "id_baseline"}
    )
    hour_avg = hist.groupby("hour", as_index=False)["target"].mean().rename(
        columns={"target": "hour_baseline"}
    )
    global_avg = float(hist["target"].mean()) if len(hist) else 0.0

    baseline = keyed[["id", "hour"]].copy()
    baseline["id"] = as_text(baseline["id"])
    baseline = baseline.merge(id_hour_avg, on=["id", "hour"], how="left")
    baseline = baseline.merge(id_avg, on="id", how="left")
    baseline = baseline.merge(hour_avg, on="hour", how="left")
    return (
        baseline["id_hour_baseline"]
        .fillna(baseline["id_baseline"])
        .fillna(baseline["hour_baseline"])
        .fillna(global_avg)
        .clip(lower=0)
    )


def prediction_features(df: pd.DataFrame, model: Any) -> pd.DataFrame:
    features = df.drop(columns=["true_demand", "id", "timestamp", "date"], errors="ignore").copy()
    expected_features = getattr(model, "feature_names_in_", None)
    if expected_features is not None:
        for column in expected_features:
            if column not in features.columns:
                features[column] = 0
        features = features[list(expected_features)]
    return features


def try_xgboost_predictions(df: pd.DataFrame, model_path: Path) -> tuple[pd.Series | None, str]:
    if not model_path.exists():
        return None, f"Model file not found: {model_path}"
    try:
        model = read_pickle(model_path)
        features = prediction_features(df, model)
        predictions = model.predict(features)
        return pd.Series(predictions, index=df.index).clip(lower=0), "loaded"
    except Exception as exc:  # noqa: BLE001 - error is written to warehouse metadata.
        return None, f"{type(exc).__name__}: {exc}"


def build_forecast_fact(
    keyed: pd.DataFrame,
    chronos_history_path: Path,
    xgb_model_path: Path,
    skip_xgboost: bool,
) -> tuple[pd.DataFrame, str]:
    common_cols = [
        "date_key",
        "time_key",
        "store_key",
        "product_key",
        "promotion_key",
        "id",
        "timestamp",
    ]
    baseline = keyed[common_cols].copy()
    baseline["model_key"] = 1
    baseline["forecast_units"] = build_baseline_forecast(keyed, chronos_history_path)
    baseline["forecast_horizon_hours"] = 168
    baseline["forecast_run"] = utc_run_timestamp()
    baseline["source_artifact"] = chronos_history_path.name if chronos_history_path.exists() else "observed_demand_fallback"

    forecast_frames = [baseline]
    xgb_status = "skipped"
    if not skip_xgboost:
        xgb_predictions, xgb_status = try_xgboost_predictions(keyed, xgb_model_path)
        if xgb_predictions is not None:
            xgb = keyed[common_cols].copy()
            xgb["model_key"] = 2
            xgb["forecast_units"] = xgb_predictions
            xgb["forecast_horizon_hours"] = 168
            xgb["forecast_run"] = utc_run_timestamp()
            xgb["source_artifact"] = xgb_model_path.name
            forecast_frames.append(xgb)

    fact = pd.concat(forecast_frames, ignore_index=True)
    fact.insert(0, "forecast_fact_id", np.arange(1, len(fact) + 1))
    return fact, xgb_status


def build_recommendation_fact(forecast_fact: pd.DataFrame, demand_fact: pd.DataFrame) -> pd.DataFrame:
    ranked = forecast_fact.copy()
    priority = {2: 10, 1: 20}
    ranked["selection_priority"] = ranked["model_key"].map(priority).fillna(99)
    grain_cols = ["date_key", "time_key", "store_key", "product_key", "promotion_key", "id", "timestamp"]
    selected = (
        ranked.sort_values([*grain_cols, "selection_priority"])
        .drop_duplicates(grain_cols, keep="first")
        .drop(columns=["selection_priority"])
    )

    demand_context = demand_fact[
        [
            "date_key",
            "time_key",
            "store_key",
            "product_key",
            "promotion_key",
            "id",
            "stockout_flag",
            "latent_demand_gap",
            "discount",
            "stock_on_hand",
        ]
    ]
    rec = selected.merge(
        demand_context,
        on=["date_key", "time_key", "store_key", "product_key", "promotion_key", "id"],
        how="left",
    )
    stock_on_hand = pd.to_numeric(rec["stock_on_hand"], errors="coerce").fillna(0.0)
    promo_buffer = np.where(pd.to_numeric(rec["discount"], errors="coerce").fillna(0.0) > 0, 0.05, 0.0)
    stockout_buffer = np.where(pd.to_numeric(rec["stockout_flag"], errors="coerce").fillna(0.0) > 0, 0.15, 0.0)
    rec["safety_stock_units"] = rec["forecast_units"] * (0.10 + promo_buffer + stockout_buffer)
    rec["recommended_order_qty"] = (
        rec["forecast_units"] + rec["safety_stock_units"] - stock_on_hand
    ).clip(lower=0)
    rec["stockout_risk_score"] = (
        0.45 * (pd.to_numeric(rec["stockout_flag"], errors="coerce").fillna(0.0) > 0).astype(float)
        + 0.35 * (rec["latent_demand_gap"] / (rec["forecast_units"] + 1.0)).clip(lower=0, upper=1)
        + 0.20 * promo_buffer.clip(0, 1)
    ).clip(0, 1)
    rec["waste_risk_score"] = (
        rec["recommended_order_qty"] / (rec["forecast_units"] + 1.0) - 1.0
    ).clip(lower=0, upper=1)
    rec["decision_action"] = np.select(
        [
            rec["stockout_risk_score"] >= 0.55,
            rec["recommended_order_qty"] > 0,
        ],
        ["urgent_restock", "planned_restock"],
        default="monitor",
    )
    rec.insert(0, "recommendation_fact_id", np.arange(1, len(rec) + 1))
    return rec[
        [
            "recommendation_fact_id",
            "date_key",
            "time_key",
            "store_key",
            "product_key",
            "promotion_key",
            "model_key",
            "id",
            "timestamp",
            "forecast_units",
            "safety_stock_units",
            "recommended_order_qty",
            "stockout_risk_score",
            "waste_risk_score",
            "decision_action",
        ]
    ]


def metadata_table(
    args: argparse.Namespace,
    row_count: int,
    xgb_status: str,
    meta_model_path: Path,
) -> pd.DataFrame:
    weights: dict[str, float] = {}
    if meta_model_path.exists():
        try:
            payload = read_pickle(meta_model_path)
            if isinstance(payload, dict):
                weights = {str(key): float(value) for key, value in payload.items()}
        except Exception:  # noqa: BLE001 - metadata remains optional.
            weights = {}

    return pd.DataFrame(
        [
            {"metric": "warehouse_name", "value": "RetailForecast Demand DSS Warehouse"},
            {"metric": "grain", "value": "store_id + product_id + timestamp hour"},
            {"metric": "source_rows", "value": str(row_count)},
            {"metric": "sample_xgb", "value": str(args.sample_xgb)},
            {"metric": "chronos_history", "value": str(args.chronos_history)},
            {"metric": "xgboost_materialization", "value": xgb_status},
            {"metric": "xgb_weight", "value": str(weights.get("xgb_weight", ""))},
            {"metric": "chronos_weight", "value": str(weights.get("chronos_weight", ""))},
            {"metric": "generated_at", "value": utc_run_timestamp()},
        ]
    )


def write_warehouse(output: Path, tables: dict[str, pd.DataFrame]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        output.unlink()

    with duckdb.connect(str(output)) as conn:
        for table_name, frame in tables.items():
            conn.register(f"_{table_name}", frame)
            conn.execute(f"CREATE TABLE {table_name} AS SELECT * FROM _{table_name}")
            conn.unregister(f"_{table_name}")

        conn.execute(
            """
            CREATE VIEW mart_inventory_recommendation_168h AS
            SELECT
                s.store_id,
                s.location,
                p.product_id,
                p.product_category,
                p.product_subcategory,
                m.model_code AS selected_model,
                SUM(r.forecast_units) AS forecast_units_168h,
                SUM(r.safety_stock_units) AS safety_stock_units_168h,
                CEIL(SUM(r.recommended_order_qty)) AS recommended_order_qty_168h,
                AVG(r.stockout_risk_score) AS avg_stockout_risk_score,
                AVG(r.waste_risk_score) AS avg_waste_risk_score,
                SUM(CASE WHEN r.decision_action = 'urgent_restock' THEN 1 ELSE 0 END) AS urgent_hours,
                SUM(CASE WHEN r.decision_action = 'planned_restock' THEN 1 ELSE 0 END) AS planned_hours
            FROM fact_inventory_recommendation r
            JOIN dim_store s ON r.store_key = s.store_key
            JOIN dim_product p ON r.product_key = p.product_key
            JOIN dim_model m ON r.model_key = m.model_key
            GROUP BY 1, 2, 3, 4, 5, 6
            ORDER BY recommended_order_qty_168h DESC;
            """
        )
        conn.execute(
            """
            CREATE VIEW mart_category_dss_summary AS
            SELECT
                p.product_category,
                p.product_subcategory,
                SUM(d.true_demand) AS true_demand_units,
                SUM(d.observed_demand) AS observed_sales_units,
                SUM(d.latent_demand_gap) AS recovered_latent_demand_units,
                AVG(d.stockout_flag) AS stockout_rate,
                CEIL(SUM(r.recommended_order_qty)) AS recommended_order_qty,
                AVG(r.stockout_risk_score) AS avg_stockout_risk_score
            FROM fact_demand_hourly d
            JOIN dim_product p ON d.product_key = p.product_key
            JOIN fact_inventory_recommendation r
              ON d.date_key = r.date_key
             AND d.time_key = r.time_key
             AND d.store_key = r.store_key
             AND d.product_key = r.product_key
             AND d.promotion_key = r.promotion_key
            GROUP BY 1, 2
            ORDER BY recommended_order_qty DESC;
            """
        )
        conn.execute(
            """
            CREATE VIEW mart_daily_order_plan AS
            SELECT
                dd.date,
                s.store_id,
                p.product_category,
                SUM(r.forecast_units) AS forecast_units,
                SUM(r.safety_stock_units) AS safety_stock_units,
                CEIL(SUM(r.recommended_order_qty)) AS recommended_order_qty,
                AVG(r.stockout_risk_score) AS avg_stockout_risk_score
            FROM fact_inventory_recommendation r
            JOIN dim_date dd ON r.date_key = dd.date_key
            JOIN dim_store s ON r.store_key = s.store_key
            JOIN dim_product p ON r.product_key = p.product_key
            GROUP BY 1, 2, 3
            ORDER BY date, store_id, recommended_order_qty DESC;
            """
        )


def print_summary(output: Path) -> None:
    with duckdb.connect(str(output), read_only=True) as conn:
        rows = conn.execute(
            """
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = 'main'
            ORDER BY table_name
            """
        ).fetchall()
        print(f"Built warehouse: {output}")
        for (table_name,) in rows:
            count = conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
            print(f"  {table_name}: {count:,} rows")


def main() -> None:
    args = parse_args()
    args.project_root = args.project_root.resolve()
    args.output = args.output.resolve()
    args.sample_xgb = args.sample_xgb.resolve()
    args.chronos_history = args.chronos_history.resolve()
    args.xgb_model = args.xgb_model.resolve()
    args.meta_model = args.meta_model.resolve()

    require_file(args.sample_xgb, "sample_xgb.pkl")
    sample = read_pickle(args.sample_xgb)
    if not isinstance(sample, pd.DataFrame):
        raise TypeError("sample_xgb.pkl must contain a pandas DataFrame.")

    normalized = normalize_sample(sample, row_limit=args.row_limit)
    dims = build_dimensions(normalized)
    keyed = attach_dimension_keys(normalized, dims)
    demand_fact = build_demand_fact(keyed)
    forecast_fact, xgb_status = build_forecast_fact(
        keyed=keyed,
        chronos_history_path=args.chronos_history,
        xgb_model_path=args.xgb_model,
        skip_xgboost=args.skip_xgboost,
    )
    recommendation_fact = build_recommendation_fact(forecast_fact, demand_fact)
    metadata = metadata_table(args, len(normalized), xgb_status, args.meta_model)

    tables = {
        **dims,
        "fact_demand_hourly": demand_fact,
        "fact_forecast_hourly": forecast_fact,
        "fact_inventory_recommendation": recommendation_fact,
        "warehouse_run_metadata": metadata,
    }
    write_warehouse(args.output, tables)
    print_summary(args.output)


if __name__ == "__main__":
    main()
