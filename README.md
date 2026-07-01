# 🌦️ Weather Prediction System (City-Based Machine Learning)

A machine learning project that predicts the **next day's temperature** using historical weather data with **city-level analysis and interactive user selection**.

---

## 🚀 Features

* 🌍 **State & City Selection (Interactive CLI)**
* 📊 Uses real-world weather dataset
* 🌡️ Predicts next-day temperature per city
* 🧠 Machine Learning model (Random Forest)
* 📉 Proper evaluation metrics (R², MAE, RMSE)
* 🔁 Time-series feature engineering (lag + rolling mean)
* 🏙️ City-wise independent modeling (no data leakage)

---

## 🗂️ Project Structure

```
Weather analysis/
│
├── data/
│   └── city_temperature.csv
│
├── models/
│   └── model.pkl
│
├── src/
│   ├── preprocess.py
│   ├── train.py
│   └── predict.py
│
├── main.py   # Interactive CLI app
└── README.md
```

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/weather-prediction.git
cd weather-prediction
```

### 2. Install dependencies

```bash
pip install pandas scikit-learn numpy joblib
```

---

## ▶️ How to Run

```bash
python main.py
```

---

## 🧑‍💻 How It Works

1. User selects **State**
2. User selects **City**
3. Model trains on that city's historical data
4. Predicts **next day temperature**

---

## 📊 Model Details

* **Algorithm:** Random Forest Regressor
* **Training Type:** City-specific model
* **Feature Engineering:**

  * Lag Features (last 3 days temperature)
  * Rolling Mean (3-day average)
  * Weather attributes:

    * Humidity
    * Rainfall
    * Wind Speed
    * Pressure
    * Cloud Cover

---

## 📈 Evaluation Metrics

* **R² Score** → Model accuracy
* **MAE (Mean Absolute Error)** → Average prediction error
* **RMSE (Root Mean Squared Error)** → Error sensitivity

---

## 📌 Example Output

```
Available States:
1. Delhi
2. Gujarat
...
9. Uttar Pradesh

Select State: 9

Available Cities:
1. Lucknow

Select City: 1

R2 Score: 0.89
MAE: 1.52
RMSE: 1.94

🌡️ Predicted Next Day Temperature for Lucknow: 38.58 °C
```

---

## 🧠 Key Concepts Used

* Data Cleaning & Preprocessing
* Time-Series Feature Engineering
* Grouped Lag Features (City-wise)
* Machine Learning Regression
* Model Evaluation


---
## 📜 License

This project is open source and free to use for learning purposes.


## ⭐ If you like this project

Give it a star ⭐ and improve it further!
