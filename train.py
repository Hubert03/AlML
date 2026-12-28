"""Late delivery model. Put the Olist CSV files in ./data, then run: python train.py"""
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report, confusion_matrix
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

COST_MISSED, COST_ALERT = 10, 1  # assumed: missed late order vs one alert


def read(name, **kw):
    return pd.read_csv(f"data/olist_{name}_dataset.csv", **kw)


# ---------- 1. Load and join ----------
dates = ["order_purchase_timestamp", "order_delivered_customer_date",
         "order_estimated_delivery_date"]
df = read("orders", parse_dates=dates).query("order_status == 'delivered'").dropna(subset=dates)

items = read("order_items").merge(read("products"), on="product_id", how="left")
items = items.groupby("order_id").agg(
    seller_id=("seller_id", "first"), n_items=("product_id", "size"),
    price=("price", "sum"), freight=("freight_value", "sum"),
    weight=("product_weight_g", "sum"))
pay = read("order_payments").groupby("order_id").agg(
    payment_type=("payment_type", "first"), installments=("payment_installments", "max"))

geo = read("geolocation").groupby("geolocation_zip_code_prefix")[
    ["geolocation_lat", "geolocation_lng"]].mean()
cust = read("customers").join(geo, on="customer_zip_code_prefix")
sell = read("sellers").join(geo, on="seller_zip_code_prefix")

df = (df.join(items, on="order_id", how="inner").join(pay, on="order_id")
        .merge(cust, on="customer_id").merge(sell, on="seller_id", suffixes=("_c", "_s")))

# ---------- 2. Target and features (only what is known at order time) ----------
df["late"] = (df.order_delivered_customer_date.dt.normalize()
              > df.order_estimated_delivery_date.dt.normalize()).astype(int)
df["promised_days"] = (df.order_estimated_delivery_date - df.order_purchase_timestamp).dt.days
df["month"] = df.order_purchase_timestamp.dt.month
df["weekday"] = df.order_purchase_timestamp.dt.weekday

lat1, lon1, lat2, lon2 = (np.radians(df[c]) for c in
    ["geolocation_lat_c", "geolocation_lng_c", "geolocation_lat_s", "geolocation_lng_s"])
a = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lon2-lon1)/2)**2
df["distance_km"] = 12742 * np.arcsin(np.sqrt(a))

# Seller's past late rate: only orders already delivered before this purchase
hist = df[["seller_id", "order_delivered_customer_date", "late"]].sort_values(
    "order_delivered_customer_date")
g = hist.groupby("seller_id")["late"]
hist["seller_orders"] = g.cumcount() + 1
hist["seller_late_rate"] = g.cumsum() / hist.seller_orders
df = pd.merge_asof(
    df.sort_values("order_purchase_timestamp"), hist.drop(columns="late"),
    left_on="order_purchase_timestamp", right_on="order_delivered_customer_date",
    by="seller_id", allow_exact_matches=False, suffixes=("", "_hist")
).reset_index(drop=True)
df["seller_orders"] = df.seller_orders.fillna(0)

num = ["n_items", "price", "freight", "weight", "installments", "promised_days",
       "month", "weekday", "distance_km", "seller_orders", "seller_late_rate"]
cat = ["payment_type", "customer_state", "seller_state"]

# ---------- 3. Time-based split: newest 20% is the test set ----------
cut = int(len(df) * 0.8)
test = df.iloc[cut:]
train = df.iloc[:cut]
# Keep only training orders whose outcome was known when the test period began
train = train[train.order_delivered_customer_date < test.order_purchase_timestamp.min()]


def build(model):
    prep = make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
        (OneHotEncoder(handle_unknown="ignore"), cat))
    return make_pipeline(prep, model)


models = {
    "logistic": LogisticRegression(max_iter=2000),
    "random_forest": RandomForestClassifier(
        n_estimators=200, min_samples_leaf=20, n_jobs=-1, random_state=42),
    "xgboost": XGBClassifier(
        n_estimators=300, learning_rate=0.03, max_depth=4, subsample=0.8, random_state=42),
}

# ---------- 4. Cross-validation ----------
results = {}
for name, model in models.items():
    scores, truths, probs = [], [], []
    for tr_i, va_i in TimeSeriesSplit(n_splits=5).split(train):
        tr, va = train.iloc[tr_i], train.iloc[va_i]
        tr = tr[tr.order_delivered_customer_date < va.order_purchase_timestamp.min()]
        p = build(model).fit(tr[num + cat], tr.late).predict_proba(va[num + cat])[:, 1]
        scores.append(average_precision_score(va.late, p))
        truths.extend(va.late)
        probs.extend(p)
    results[name] = (np.mean(scores), np.array(truths), np.array(probs))
    print(f"{name}: CV PR-AUC = {np.mean(scores):.3f} +/- {np.std(scores):.3f}")

# ---------- 5. Pick model and cost-based threshold ----------
best = max(results, key=lambda k: results[k][0])
_, y, p = results[best]
thresholds = np.linspace(0.01, 0.90, 90)
costs = [COST_MISSED * ((p < t) & (y == 1)).sum() + COST_ALERT * (p >= t).sum()
         for t in thresholds]
threshold = thresholds[int(np.argmin(costs))]
print(f"\nBest model: {best}, alert threshold: {threshold:.2f}")

# ---------- 6. Final training and one test ----------
final = build(models[best]).fit(train[num + cat], train.late)
p_test = final.predict_proba(test[num + cat])[:, 1]
pred = (p_test >= threshold).astype(int)
print(f"Test PR-AUC: {average_precision_score(test.late, p_test):.3f} "
      f"(random guessing = {test.late.mean():.3f})")
print(confusion_matrix(test.late, pred))
print(classification_report(test.late, pred, zero_division=0))

joblib.dump({"model": final, "threshold": threshold, "features": num + cat}, "model.joblib")
print("Saved model.joblib")