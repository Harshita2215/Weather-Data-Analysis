import matplotlib.pyplot as plt
import numpy as np

def predict_next_day(model, df):
    latest = df.iloc[-1:]

    X_latest = latest[['temp_lag1', 'temp_lag2', 'temp_lag3',
                       'rolling_mean',
                       'Humidity (%)',
                       'Rainfall (mm)',
                       'Wind_Speed (km/h)',
                       'Pressure (hPa)',
                       'Cloud_Cover (%)']]

    prediction = model.predict(X_latest)[0]

    return prediction


def plot_results(model, X_test, y_test, city_name):
    y_pred = model.predict(X_test)

    # ===== Graph 1: Actual vs Predicted =====
    plt.figure()
    plt.plot(y_test.values, label="Actual")
    plt.plot(y_pred, label="Predicted")
    plt.title(f"Actual vs Predicted Temperature ({city_name})")
    plt.xlabel("Time")
    plt.ylabel("Temperature (°C)")
    plt.legend()
    plt.show()

    # ===== Graph 2: Last 50 Trend =====
    plt.figure()
    plt.plot(y_test.values[-50:], label="Actual (Last 50)")
    plt.plot(y_pred[-50:], label="Predicted (Last 50)")
    plt.title(f"Temperature Trend - Last 50 Days ({city_name})")
    plt.xlabel("Time")
    plt.ylabel("Temperature (°C)")
    plt.legend()
    plt.show()