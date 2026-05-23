import time
import json
import urllib.request
import random
from datetime import datetime

# Supabase Credentials (Matching your .env)
SUPABASE_URL = "https://bvfzguoehyqijliceerd.supabase.co"
SUPABASE_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6ImJ2ZnpndW9laHlxaWpsaWNlZXJkIiwicm9sZSI6ImFub24iLCJpYXQiOjE3NzYzNDA4NTIsImV4cCI6MjA5MTkxNjg1Mn0.s_uAnd-XX2QLTbxElR-by3TeSylAliDw1bLIUmIrqOY"

# Endpoint for the sensor_data table
URL = f"{SUPABASE_URL}/rest/v1/sensor_data"

HEADERS = {
    "apikey": SUPABASE_KEY,
    "Authorization": f"Bearer {SUPABASE_KEY}",
    "Content-Type": "application/json",
    "Prefer": "return=minimal" # Do not return the inserted row, saves bandwidth
}

print("🐔 Starting Farm Sensor Hardware Simulator...")
print("Press Ctrl+C to stop.\n")

# Base realistic values
temp = 31.0
humidity = 56.0
air_quality = 196.0

try:
    while True:
        # Simulate slight random fluctuations in the barn
        temp += random.uniform(-0.5, 0.5)
        humidity += random.uniform(-1.5, 1.5)
        air_quality += random.uniform(-5, 5)

        # Keep values within realistic bounds
        temp = max(20.0, min(temp, 40.0))
        humidity = max(40.0, min(humidity, 80.0))
        air_quality = max(50.0, min(air_quality, 300.0))

        data = {
            "temperature": round(temp, 1),
            "humidity": round(humidity, 1),
            "air_quality": round(air_quality, 1) # This corresponds to 'ammonia' in your model
        }

        # Encode data to JSON
        req_data = json.dumps(data).encode('utf-8')
        
        # Create request
        req = urllib.request.Request(URL, data=req_data, headers=HEADERS, method='POST')
        
        # Send to Supabase
        with urllib.request.urlopen(req) as response:
            if response.status in [200, 201]:
                current_time = datetime.now().strftime("%H:%M:%S")
                print(f"[{current_time}] 📡 Pushed Real-time Data -> Temp: {data['temperature']}°C | Hum: {data['humidity']}% | Air: {data['air_quality']}")
            else:
                print("Failed to push data.")

        # Wait 10 seconds before pushing the next reading (matches dashboard polling interval)
        time.sleep(10)

except KeyboardInterrupt:
    print("\n🛑 Sensor Simulator Stopped.")
