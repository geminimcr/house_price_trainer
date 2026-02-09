import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
import pickle

def train_model(file):
    # Load dataset
    if file.filename.endswith(".csv"):
        df = pd.read_csv(file)
    else:
        df = pd.read_excel(file)

    # -------------------------
    # Attribute Selection
    # -------------------------
    df = df[["Area", "Bedrooms", "Price"]]

    # -------------------------
    # Handle Missing Values
    # -------------------------
    df["Area"] = df["Area"].fillna(df["Area"].mean())
    df["Bedrooms"] = df["Bedrooms"].fillna(df["Bedrooms"].mean())
    df["Price"] = df["Price"].fillna(df["Price"].mean())

    # -------------------------
    # Remove Outliers (IQR)
    # -------------------------
    Q1 = df["Price"].quantile(0.25)
    Q3 = df["Price"].quantile(0.75)
    IQR = Q3 - Q1
    df = df[(df["Price"] >= Q1 - 1.5 * IQR) &
            (df["Price"] <= Q3 + 1.5 * IQR)]

    # -------------------------
    # Feature Scaling
    # -------------------------
    X = df[["Area", "Bedrooms"]]
    y = df["Price"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # -------------------------
    # Train Model
    # -------------------------
    model = LinearRegression()
    model.fit(X_scaled, y)

    # Save model & scaler
    pickle.dump(model, open("model.pkl", "wb"))
    pickle.dump(scaler, open("scaler.pkl", "wb"))

def predict_price(area, bedrooms):
    model = pickle.load(open("model.pkl", "rb"))
    scaler = pickle.load(open("scaler.pkl", "rb"))

    scaled_input = scaler.transform([[area, bedrooms]])
    return model.predict(scaled_input)[0]
