import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.metrics import mean_absolute_error, mean_squared_error
import os

# 1. Load dataset
# Ensure you have a file named 'data.csv' in the same folder
DATA_FILE = 'data.csv'

if not os.path.exists(DATA_FILE):
    print(f"Error: {DATA_FILE} not found. Please upload your CSV first.")
    exit()

df = pd.read_csv(DATA_FILE)

# Features: Temperature, Humidity, Ammonia (mapping air_quality to Ammonia)
# Target: Total_egg_production
features = ['Temperature', 'Humidity', 'Ammonia']
target = 'Total_egg_production'

# 2. Normalize data (Scaling to 0-1)
scaler_x = MinMaxScaler()
scaler_y = MinMaxScaler()

data_x = scaler_x.fit_transform(df[features])
data_y = scaler_y.fit_transform(df[[target]])

# 3. Create 30-step sequences (Time Series)
def create_sequences(x, y, time_steps=30):
    xs, ys = [], []
    for i in range(len(x) - time_steps):
        xs.append(x[i : (i + time_steps)])
        ys.append(y[i + time_steps])
    return np.array(xs), np.array(ys)

time_steps = 30
X, y = create_sequences(data_x, data_y, time_steps)

# Split into train/test
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# 4. Build LSTM Model
model = Sequential([
    LSTM(128, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])),
    Dropout(0.2),
    LSTM(64),
    Dense(32, activation='relu'),
    Dense(1) # Output layer for egg_count prediction
])

model.compile(optimizer='adam', loss='mse')
model.summary()

# 5. Train Model
print("Training model...")
model.fit(X_train, y_train, epochs=50, batch_size=32, validation_split=0.1)

# 6. Evaluate
predictions = model.predict(X_test)

# Inverse transform to get actual values
y_test_actual = scaler_y.inverse_transform(y_test)
predictions_actual = scaler_y.inverse_transform(predictions)

mae = mean_absolute_error(y_test_actual, predictions_actual)
rmse = np.sqrt(mean_squared_error(y_test_actual, predictions_actual))

print(f"\nEvaluation Results:")
print(f"MAE: {mae:.4f}")
print(f"RMSE: {rmse:.4f}")

# 7. Save Model
model.save('model.h5')
print("\nModel saved as 'model.h5'")

# Important: Save scalers for use in React later
import joblib
joblib.dump(scaler_x, 'scaler_x.pkl')
joblib.dump(scaler_y, 'scaler_y.pkl')
print("Scalers saved as 'scaler_x.pkl' and 'scaler_y.pkl'")
