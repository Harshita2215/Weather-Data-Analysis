from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import numpy as np


def train_model(df):
    # Features
    X = df[['temp_lag1', 'temp_lag2', 'temp_lag3',
            'rolling_mean',
            'Humidity (%)',
            'Rainfall (mm)',
            'Wind_Speed (km/h)',
            'Pressure (hPa)',
            'Cloud_Cover (%)']]

    # Target
    y = df['temperature']

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    # Model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)

    # Metrics
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    print(f"R2 Score: {r2}")
    print(f"MAE: {mae}")
    print(f"RMSE: {rmse}")

    # ✅ IMPORTANT: return values
    return model, X_test, y_test