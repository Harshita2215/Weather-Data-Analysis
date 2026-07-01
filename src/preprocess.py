import pandas as pd

def load_data(path):
    df = pd.read_csv(path, low_memory=False)

    print("Columns:", df.columns)

    # Date
    df['date'] = pd.to_datetime(df['Date'], errors='coerce')

    # Target
    df['temperature'] = df['Temperature_Avg (°C)']

    # ✅ KEEP City & State (IMPORTANT)
    df = df[['date',
             'City',
             'State',
             'temperature',
             'Humidity (%)',
             'Rainfall (mm)',
             'Wind_Speed (km/h)',
             'Pressure (hPa)',
             'Cloud_Cover (%)']]

    # Clean
    df = df.dropna()

    # Sort by City + Date (VERY IMPORTANT for lag features)
    df = df.sort_values(['City', 'date'])

    # -------------------------------
    # FEATURE ENGINEERING (PER CITY)
    # -------------------------------

    # Lag features (grouped by city)
    df['temp_lag1'] = df.groupby('City')['temperature'].shift(1)
    df['temp_lag2'] = df.groupby('City')['temperature'].shift(2)
    df['temp_lag3'] = df.groupby('City')['temperature'].shift(3)

    # Rolling mean (per city)
    df['rolling_mean'] = df.groupby('City')['temperature'].rolling(3).mean().reset_index(level=0, drop=True)

    # Drop rows created due to lag
    df = df.dropna()

    print("Final dataset:", len(df))

    return df