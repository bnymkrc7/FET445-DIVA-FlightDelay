"""Ortak veri yukleme, temizleme, ozellik muhendisligi ve bolme protokolu (Grup DIVA)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42

# Veri sizintisi (sonuc sonrasi bilgi) ve kimlik/sabit sutunlar
LEAKAGE_COLS: List[str] = [
    "DEPARTURE_TIME",
    "DEPARTURE_DELAY",
    "TAXI_OUT",
    "WHEELS_OFF",
    "ELAPSED_TIME",
    "AIR_TIME",
    "WHEELS_ON",
    "TAXI_IN",
    "ARRIVAL_TIME",
    "DIVERTED",
    "CANCELLED",
    "CANCELLATION_REASON",
    "AIR_SYSTEM_DELAY",
    "SECURITY_DELAY",
    "AIRLINE_DELAY",
    "LATE_AIRCRAFT_DELAY",
    "WEATHER_DELAY",
]

ID_OR_CONST_COLS: List[str] = ["YEAR", "TAIL_NUMBER", "FLIGHT_NUMBER"]

FLIGHTS_DTYPES: Dict[str, str] = {
    "YEAR": "int16",
    "MONTH": "int8",
    "DAY": "int8",
    "DAY_OF_WEEK": "int8",
    "AIRLINE": "str",
    "FLIGHT_NUMBER": "int32",
    "TAIL_NUMBER": "str",
    "ORIGIN_AIRPORT": "str",
    "DESTINATION_AIRPORT": "str",
    "SCHEDULED_DEPARTURE": "int16",
    "DEPARTURE_TIME": "float32",
    "DEPARTURE_DELAY": "float32",
    "TAXI_OUT": "float32",
    "WHEELS_OFF": "float32",
    "SCHEDULED_TIME": "float32",
    "ELAPSED_TIME": "float32",
    "AIR_TIME": "float32",
    "DISTANCE": "float32",
    "WHEELS_ON": "float32",
    "TAXI_IN": "float32",
    "SCHEDULED_ARRIVAL": "int16",
    "ARRIVAL_TIME": "float32",
    "ARRIVAL_DELAY": "float32",
    "DIVERTED": "int8",
    "CANCELLED": "int8",
    "CANCELLATION_REASON": "str",
    "AIR_SYSTEM_DELAY": "float32",
    "SECURITY_DELAY": "float32",
    "AIRLINE_DELAY": "float32",
    "LATE_AIRCRAFT_DELAY": "float32",
    "WEATHER_DELAY": "float32",
}

NUMERIC_FEATURES: List[str] = [
    "MONTH",
    "DAY",
    "DAY_OF_WEEK",
    "DEP_HOUR",
    "ARR_HOUR",
    "DEP_HOUR_SIN",
    "DEP_HOUR_COS",
    "ARR_HOUR_SIN",
    "ARR_HOUR_COS",
    "MONTH_SIN",
    "MONTH_COS",
    "DOW_SIN",
    "DOW_COS",
    "IS_WEEKEND",
    "SCHEDULED_TIME",
    "DISTANCE",
    "ORIGIN_LAT",
    "ORIGIN_LON",
    "DEST_LAT",
    "DEST_LON",
]

CATEGORICAL_FEATURES: List[str] = [
    "AIRLINE",
    "ORIGIN_AIRPORT",
    "DESTINATION_AIRPORT",
    "ORIGIN_STATE",
    "DEST_STATE",
]


def get_project_root() -> Path:
    """Proje kok dizinini goreli olarak dondurur."""
    here = Path(__file__).resolve().parent
    return here.parent


def load_raw_tables(data_dir: Path | None = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Ham flights, airlines ve airports tablolarini bellek dostu tiplerle yukler."""
    if data_dir is None:
        data_dir = get_project_root() / "data"

    flights_path = data_dir / "flights.csv"
    if not flights_path.exists():
        flights_path = data_dir / "flights.csv.zip"

    flights = pd.read_csv(flights_path, dtype=FLIGHTS_DTYPES, low_memory=False)
    airlines = pd.read_csv(data_dir / "airlines.csv")
    airports = pd.read_csv(data_dir / "airports.csv")
    return flights, airlines, airports


def engineer_predeparture_features(
    flights: pd.DataFrame,
    airports: pd.DataFrame,
) -> pd.DataFrame:
    """Iptal/yonlendirilen ucuslari ayirir, sizinti sutunlarini cikarir ve kalkis oncesi oznitelikleri uretir."""
    valid = flights[
        (flights["CANCELLED"] == 0)
        & (flights["DIVERTED"] == 0)
        & (flights["ARRIVAL_DELAY"].notna())
    ].copy()

    # Hedef degiskenler
    valid["IS_DELAYED"] = (valid["ARRIVAL_DELAY"] > 15).astype("int8")

    # Sizinti ve kimlik sutunlarini cikar
    drop_cols = [c for c in LEAKAGE_COLS + ID_OR_CONST_COLS if c in valid.columns]
    valid.drop(columns=drop_cols, inplace=True)

    # Planlanan kalkis/varis saatlerinden (HHMM) saat ve dongusel bilesenler
    dep_hour = (valid["SCHEDULED_DEPARTURE"] // 100).clip(0, 23).astype("float32")
    arr_hour = (valid["SCHEDULED_ARRIVAL"] // 100).clip(0, 23).astype("float32")
    valid["DEP_HOUR"] = dep_hour
    valid["ARR_HOUR"] = arr_hour
    valid["DEP_HOUR_SIN"] = np.sin(2 * np.pi * dep_hour / 24.0).astype("float32")
    valid["DEP_HOUR_COS"] = np.cos(2 * np.pi * dep_hour / 24.0).astype("float32")
    valid["ARR_HOUR_SIN"] = np.sin(2 * np.pi * arr_hour / 24.0).astype("float32")
    valid["ARR_HOUR_COS"] = np.cos(2 * np.pi * arr_hour / 24.0).astype("float32")

    valid["MONTH_SIN"] = np.sin(2 * np.pi * valid["MONTH"] / 12.0).astype("float32")
    valid["MONTH_COS"] = np.cos(2 * np.pi * valid["MONTH"] / 12.0).astype("float32")
    valid["DOW_SIN"] = np.sin(2 * np.pi * valid["DAY_OF_WEEK"] / 7.0).astype("float32")
    valid["DOW_COS"] = np.cos(2 * np.pi * valid["DAY_OF_WEEK"] / 7.0).astype("float32")
    valid["IS_WEEKEND"] = valid["DAY_OF_WEEK"].isin([6, 7]).astype("int8")

    # Havalimani koordinat ve eyalet birlesimi (yalnizca statik referans tablosu)
    ap_orig = airports[["IATA_CODE", "STATE", "LATITUDE", "LONGITUDE"]].rename(
        columns={
            "IATA_CODE": "ORIGIN_AIRPORT",
            "STATE": "ORIGIN_STATE",
            "LATITUDE": "ORIGIN_LAT",
            "LONGITUDE": "ORIGIN_LON",
        }
    )
    ap_dest = airports[["IATA_CODE", "STATE", "LATITUDE", "LONGITUDE"]].rename(
        columns={
            "IATA_CODE": "DESTINATION_AIRPORT",
            "STATE": "DEST_STATE",
            "LATITUDE": "DEST_LAT",
            "LONGITUDE": "DEST_LON",
        }
    )
    valid = valid.merge(ap_orig, on="ORIGIN_AIRPORT", how="left")
    valid = valid.merge(ap_dest, on="DESTINATION_AIRPORT", how="left")

    for col in ["ORIGIN_LAT", "ORIGIN_LON", "DEST_LAT", "DEST_LON"]:
        valid[col] = valid[col].astype("float32")

    return valid


def _stratified_sample_by_month(df: pd.DataFrame, n_total: int, seed: int) -> pd.DataFrame:
    """Ay ve hedef sinifina gore tabakali ornekleme alir ve kronolojik sirayi korur."""
    if len(df) <= n_total:
        return df.sort_values(["MONTH", "DAY", "SCHEDULED_DEPARTURE"]).reset_index(drop=True)

    frac = n_total / len(df)
    sampled = (
        df.groupby(["MONTH", "IS_DELAYED"], group_keys=False)
        .apply(lambda g: g.sample(max(1, int(round(len(g) * frac))), random_state=seed))
    )
    return sampled.sort_values(["MONTH", "DAY", "SCHEDULED_DEPARTURE"]).reset_index(drop=True)


def get_modeling_splits(
    train_sample_n: int = 120_000,
    test_sample_n: int = 40_000,
    seed: int = RANDOM_STATE,
):
    """Ortak kronolojik egitim/test bolmesi (Ocak-Eylul egitim, Ekim-Aralik test) ve 5-katli TimeSeriesSplit dondurur."""
    flights, _, airports = load_raw_tables()
    clean_df = engineer_predeparture_features(flights, airports)
    del flights

    train_full = clean_df[clean_df["MONTH"] <= 9]
    test_full = clean_df[clean_df["MONTH"] >= 10]

    train_df = _stratified_sample_by_month(train_full, train_sample_n, seed)
    test_df = _stratified_sample_by_month(test_full, test_sample_n, seed)

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X_train = train_df[feature_cols]
    y_train_clf = train_df["IS_DELAYED"].astype("int8")
    y_train_reg = train_df["ARRIVAL_DELAY"].astype("float32")

    X_test = test_df[feature_cols]
    y_test_clf = test_df["IS_DELAYED"].astype("int8")
    y_test_reg = test_df["ARRIVAL_DELAY"].astype("float32")

    cv = TimeSeriesSplit(n_splits=5)
    return X_train, X_test, y_train_clf, y_test_clf, y_train_reg, y_test_reg, cv


def build_preprocessor(max_categories: int = 25) -> ColumnTransformer:
    """Pipeline icinde ogrenilen ortak on isleme (imputation + scaling + one-hot)."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    max_categories=max_categories,
                    sparse_output=False,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
