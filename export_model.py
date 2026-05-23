import os
import tensorflow as tf
import json
import joblib

# 1. Convert the Model
model_path = 'model.h5'
output_dir = 'src/assets/model'

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

print(f"Loading model from {model_path}...")
model = tf.keras.models.load_model(model_path, compile=False)

# 1. Export Model Weights and Info
print("Extracting weights and architecture...")
weights_list = []
for i, weight in enumerate(model.get_weights()):
    print(f"Layer weight {i} shape: {weight.shape}")
    weights_list.append(weight.tolist())

export_data = {
    "weights": weights_list,
    "architecture": {
        "layers": [
            {"type": "LSTM", "units": 128, "return_sequences": True},
            {"type": "Dropout", "rate": 0.2},
            {"type": "LSTM", "units": 64, "return_sequences": False},
            {"type": "Dense", "units": 32},
            {"type": "Dense", "units": 1}
        ]
    }
}

with open('src/assets/model/weights.json', 'w') as f:
    json.dump(export_data, f)

print("Weights and architecture saved to src/assets/model/weights.json")

# 2. Export Scalers
print("Exporting scaler values for the dashboard...")
scaler_x = joblib.load('scaler_x.pkl')
scaler_y = joblib.load('scaler_y.pkl')

# Get min/max values for temperature, humidity, and ammonia
# features: ['Temperature', 'Humidity', 'Ammonia']
scaler_data = {
    "x_min": scaler_x.data_min_.tolist(),
    "x_max": scaler_x.data_max_.tolist(),
    "y_min": scaler_y.data_min_.tolist(),
    "y_max": scaler_y.data_max_.tolist(),
    "features": ['Temperature', 'Humidity', 'Ammonia']
}

with open('src/assets/model/scaler.json', 'w') as f:
    json.dump(scaler_data, f)

print("Scaler values saved to src/assets/model/scaler.json")
