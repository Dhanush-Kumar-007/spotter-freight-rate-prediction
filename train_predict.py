from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

def make_features(frame):
    x = frame.drop(columns=["load_id", "posted_rate", "predicted_rate"], errors="ignore").copy()
    x["date"] = pd.to_datetime(x["date"])
    x["month"] = x["date"].dt.month
    x["day"] = x["date"].dt.day
    x["dayofweek"] = x["date"].dt.dayofweek
    x["dayofyear"] = x["date"].dt.dayofyear
    x["weekofyear"] = x["date"].dt.isocalendar().week.astype(int)
    x["route"] = x["pickup"].astype(str) + "__" + x["delivery"].astype(str)
    x["route_reverse"] = x["delivery"].astype(str) + "__" + x["pickup"].astype(str)
    x["lat_diff"] = x["delivery_lat"] - x["pickup_lat"]
    x["lon_diff"] = x["delivery_lon"] - x["pickup_lon"]
    x["abs_lat_diff"] = x["lat_diff"].abs()
    x["abs_lon_diff"] = x["lon_diff"].abs()
    x["weight_missing"] = x["weight"].isna().astype(int)
    x["weight"] = x["weight"].fillna(x["weight"].median())
    x["market_index_missing"] = x["market_index"].isna().astype(int)
    x["market_index"] = x["market_index"].fillna(x["market_index"].median())
    return x.drop(columns=["date"])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    train = pd.read_csv(args.data_dir / "train-test.csv")
    validation = pd.read_csv(args.data_dir / "validation.csv")
    template = pd.read_csv(args.data_dir / "validation-predictions-template.csv")
    dec = pd.read_csv(args.data_dir / "december-chart-inputs.csv")

    X = make_features(train)
    Xv = make_features(validation)
    cat_cols = ["pickup", "delivery", "equipment", "route", "route_reverse"]
    model = CatBoostRegressor(
        iterations=222, depth=8, learning_rate=0.05,
        loss_function="MAE", l2_leaf_reg=5, random_seed=42, verbose=False
    )
    model.fit(X, train["posted_rate"], cat_features=cat_cols)
    val_pred = np.maximum(model.predict(Xv), 0.01)
    output = template[["load_id"]].copy()
    pred_map = dict(zip(validation["load_id"], val_pred))
    output["predicted_rate"] = output["load_id"].map(pred_map)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output_dir / "validation_predictions.csv", index=False)

    # The December template omits coordinates, market_index and quote_signal.
    # Use the observed city coordinates and route/equipment-specific medians
    # from the labeled development data for those unavailable fields.
    city_coords = pd.concat([
        train[["pickup", "pickup_lat", "pickup_lon"]].rename(
            columns={"pickup":"city", "pickup_lat":"lat", "pickup_lon":"lon"}),
        train[["delivery", "delivery_lat", "delivery_lon"]].rename(
            columns={"delivery":"city", "delivery_lat":"lat", "delivery_lon":"lon"})
    ]).drop_duplicates("city").set_index("city")
    route_hist = train[(train.pickup == "Lexington") &
                       (train.delivery == "Fort Wayne") &
                       (train.equipment == "Dry Van")]
    dec["pickup_lat"] = dec["pickup"].map(city_coords.lat)
    dec["pickup_lon"] = dec["pickup"].map(city_coords.lon)
    dec["delivery_lat"] = dec["delivery"].map(city_coords.lat)
    dec["delivery_lon"] = dec["delivery"].map(city_coords.lon)
    dec["market_index"] = route_hist["market_index"].median()
    dec["quote_signal"] = route_hist["quote_signal"].median()
    dec = dec[["pickup","delivery","pickup_lat","pickup_lon","delivery_lat","delivery_lon","distance","equipment","weight","date","market_index","quote_signal","predicted_rate"]]
    Xd = make_features(dec)
    dec["predicted_rate"] = np.maximum(model.predict(Xd), 0.01)
    dec = dec[["pickup","delivery","distance","equipment","weight","date","predicted_rate"]]
    dec.to_csv(args.data_dir / "december-chart-inputs.csv", index=False)
    print(f"Saved {len(output):,} validation predictions.")
    print(f"Saved {len(dec)} December predictions.")
    print("Model: CatBoostRegressor; iterations=222, depth=8, learning_rate=0.05, MAE loss.")

if __name__ == "__main__":
    main()
