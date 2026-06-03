
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

st.set_page_config(page_title="Used Car Price Prediction", layout="wide")

CURRENT_YEAR = 2026

# ---------- LOAD ARTIFACTS ----------
@st.cache_resource
def load_artifacts():
    model = joblib.load("best_model.pkl")
    scaler = joblib.load("scaler.pkl")
    feature_names = joblib.load("feature_names.pkl")
    category_options = joblib.load("category_options.pkl")
    raw_feature_cols = joblib.load("raw_feature_cols.pkl")
    X_train_scaled = joblib.load("X_train_scaled.pkl")
    X_test_scaled = joblib.load("X_test_scaled.pkl")
    y_train = joblib.load("y_train.pkl")
    y_test = joblib.load("y_test.pkl")
    return (
        model,
        scaler,
        feature_names,
        category_options,
        raw_feature_cols,
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test,
    )

(
    model,
    scaler,
    feature_names,
    category_options,
    raw_feature_cols,
    X_train_scaled,
    X_test_scaled,
    y_train,
    y_test,
) = load_artifacts()

st.title("Прогнозирование стоимости автомобиля")
st.write("Введите параметры автомобиля. Модель строит прогноз цены по характеристикам объявления.")

# ---------- SIDEBAR ----------
st.sidebar.header("Параметры автомобиля")

year = st.sidebar.slider("Year", 1980, CURRENT_YEAR, 2015)
odometer = st.sidebar.slider("Odometer", 0, 500000, 80000, step=1000)

manufacturer = st.sidebar.selectbox(
    "Manufacturer",
    category_options.get("manufacturer", ["unknown"])
)

condition = st.sidebar.selectbox(
    "Condition",
    category_options.get("condition", ["unknown"])
)

fuel = st.sidebar.selectbox(
    "Fuel",
    category_options.get("fuel", ["unknown"])
)

title_status = st.sidebar.selectbox(
    "Title status",
    category_options.get("title_status", ["unknown"])
)

transmission = st.sidebar.selectbox(
    "Transmission",
    category_options.get("transmission", ["unknown"])
)

drive = st.sidebar.selectbox(
    "Drive",
    category_options.get("drive", ["unknown"])
)

car_type = st.sidebar.selectbox(
    "Type",
    category_options.get("type", ["unknown"])
)

paint_color = st.sidebar.selectbox(
    "Paint color",
    category_options.get("paint_color", ["unknown"])
)

st.sidebar.markdown("---")
n_estimators = st.sidebar.slider("n_estimators for demo retraining", 10, 500, 100, step=10)

# ---------- FEATURE ENGINEERING ----------
age = CURRENT_YEAR - year
mileage_per_year = odometer / (age + 1)

input_dict = {
    "year": year,
    "manufacturer": manufacturer,
    "condition": condition,
    "fuel": fuel,
    "odometer": odometer,
    "title_status": title_status,
    "transmission": transmission,
    "drive": drive,
    "type": car_type,
    "paint_color": paint_color,
    "age": age,
    "mileage_per_year": mileage_per_year,
}

input_df = pd.DataFrame([input_dict])

# ---------- ENCODING ----------
input_encoded = pd.get_dummies(input_df, drop_first=True)
input_encoded = input_encoded.reindex(columns=feature_names, fill_value=0)

# ---------- SCALING ----------
X_input = scaler.transform(input_encoded)

# ---------- PREDICTION ----------
pred_price = float(model.predict(X_input)[0])

col1, col2 = st.columns(2)

with col1:
    st.subheader("Результат прогнозирования")
    st.metric("Прогнозируемая цена", f"${pred_price:,.0f}")

with col2:
    st.subheader("Введённые параметры")
    st.write(input_df)

st.success("Прогноз построен успешно.")

# ---------- DEMO RETRAINING ----------
st.markdown("---")
st.subheader("Демонстрация переобучения модели")

if st.button("Переобучить Random Forest"):
    rf = RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train_scaled, y_train)
    pred_test = rf.predict(X_test_scaled)
    score = r2_score(y_test, pred_test)

    st.info("Random Forest переобучен на сохранённой обучающей выборке.")
    st.metric("R² на тесте", f"{score:.4f}")
