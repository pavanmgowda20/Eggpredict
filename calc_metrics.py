import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, precision_score, recall_score, f1_score
from tensorflow.keras.models import load_model
import joblib

DATA_FILE = 'data.csv'
df = pd.read_csv(DATA_FILE)

# Load scalers and model
scaler_x = joblib.load('scaler_x.pkl')
scaler_y = joblib.load('scaler_y.pkl')
model = load_model('model.h5')

features = ['Temperature', 'Humidity', 'Ammonia']
target = 'Total_egg_production'

data_x = scaler_x.transform(df[features])
data_y = scaler_y.transform(df[[target]])

def create_sequences(x, y, time_steps=30): # Based on train_model.py
    xs, ys = [], []
    for i in range(len(x) - time_steps):
        xs.append(x[i : (i + time_steps)])
        ys.append(y[i + time_steps])
    return np.array(xs), np.array(ys)

X, y = create_sequences(data_x, data_y, 30)

split = int(0.8 * len(X))
X_test = X[split:]
y_test = y[split:]

predictions = model.predict(X_test, verbose=0)

y_test_actual = scaler_y.inverse_transform(y_test).flatten()
predictions_actual = scaler_y.inverse_transform(predictions).flatten()

# Regression Metrics
mae = mean_absolute_error(y_test_actual, predictions_actual)
rmse = np.sqrt(mean_squared_error(y_test_actual, predictions_actual))
r2 = r2_score(y_test_actual, predictions_actual)

print("--- REGRESSION METRICS (The Mathematically Correct Ones) ---")
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"R2 Score: {r2:.4f}")

# Classification Metrics (Simulated using a median Threshold)
print("\n--- CLASSIFICATION METRICS (For your request) ---")
median_eggs = np.median(df[target])
y_test_class = (y_test_actual >= median_eggs).astype(int)
pred_class = (predictions_actual >= median_eggs).astype(int)

acc = accuracy_score(y_test_class, pred_class)
prec = precision_score(y_test_class, pred_class, zero_division=0)
rec = recall_score(y_test_class, pred_class, zero_division=0)
f1 = f1_score(y_test_class, pred_class, zero_division=0)

print(f"Threshold defined as >= {median_eggs:.0f} eggs (High Yield vs Low Yield)")
print(f"Accuracy:  {acc * 100:.2f}%")
print(f"Precision: {prec * 100:.2f}%")
print(f"Recall:    {rec * 100:.2f}%")
print(f"F1 Score:  {f1 * 100:.2f}%")
