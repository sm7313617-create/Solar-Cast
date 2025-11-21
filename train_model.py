import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

# 1. Load data
df = pd.read_csv("data.csv")

# 2. Features & target
X = df[["Region", "Intensity", "Duration"]]
# Support different possible target column names in the CSV
if "Supply" in df.columns:
    y = df["Supply"]
elif "Predicted Supply" in df.columns:
    y = df["Predicted Supply"]
else:
    raise KeyError(
        "No expected target column found. Available columns: {}".format(
            list(df.columns)
        )
    )

# 3. Preprocessing: one-hot encode Region
categorical_features = ["Region"]
numeric_features = ["Intensity", "Duration"]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("num", "passthrough", numeric_features),
    ]
)

# 4. Model pipeline (preprocess + regressor)
model = Pipeline(
    steps=[
        ("preprocess", preprocessor),
        ("regressor", RandomForestRegressor(n_estimators=100, random_state=42)),
    ]
)

# 5. Train + evaluate quickly
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model.fit(X_train, y_train)
pred = model.predict(X_test)
print("MAE:", mean_absolute_error(y_test, pred))



print("R2 Score:", r2_score(y_test, pred))

# 6. Save model
joblib.dump(model, "solar_model.pkl")
print("Model saved as solar_model.pkl")

