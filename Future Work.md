# Infrared Gas Detection Module (ML + Python)

This feature adds **infrared-based gas detection** to the project using an **NDIR (Non-Dispersive Infrared) gas sensor** with **Python-based monitoring and machine learning analysis**.

The module can:

- Read real-time gas concentration values
- Detect abnormal gas levels
- Perform ML-based anomaly detection
- Generate smart environmental insights
- Integrate with Gemini AI for natural-language alerts

---

# Overview

The infrared gas detection system uses sensors such as:

- MH-Z19B
- MH-Z16
- Senseair S8

These sensors communicate over **UART/USB serial** and provide gas concentration values in **PPM (Parts Per Million)**.

The Python module:
- collects sensor data
- preprocesses readings
- runs anomaly detection
- triggers alerts when dangerous conditions are detected

---

# Features

- Real-time CO₂ monitoring
- Infrared-based sensing
- Python serial communication
- Machine learning anomaly detection
- Gemini AI alert generation
- CSV data logging
- Expandable for IoT/cloud dashboards

---

# Recommended Hardware

| Sensor | Gas Type | Interface |
|---|---|---|
| MH-Z19B | CO₂ | UART |
| MH-Z16 | CO₂ | UART |
| Senseair S8 | CO₂ | UART |

---

# Hardware Connections

## USB-to-Serial Connection

| Sensor Pin | USB TTL Adapter |
|---|---|
| VCC | 5V |
| GND | GND |
| TX | RX |
| RX | TX |

---

# Install Dependencies

Install required Python packages:

```bash
pip install pyserial pandas numpy scikit-learn matplotlib
```

---

# Project Structure

```plaintext
project/
│
├── gas_detection/
│   ├── gas_sensor.py
│   ├── anomaly_detection.py
│   ├── gas_logger.py
│
├── data/
│   ├── gas_readings.csv
│
├── main.py
```

---

# Reading Sensor Data

## gas_sensor.py

```python
import serial
import time

SERIAL_PORT = "COM3"
BAUD_RATE = 9600

ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)

def read_gas_ppm():
    while True:
        if ser.in_waiting:
            line = ser.readline().decode(errors='ignore').strip()

            try:
                ppm = int(line)
                return ppm
            except:
                return None
```

---

# Logging Sensor Data

## gas_logger.py

```python
import csv
from datetime import datetime

CSV_FILE = "data/gas_readings.csv"

def log_data(ppm):
    with open(CSV_FILE, "a", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            datetime.now(),
            ppm
        ])
```

---

# Machine Learning Anomaly Detection

## anomaly_detection.py

```python
from sklearn.ensemble import IsolationForest
import numpy as np

model = IsolationForest(contamination=0.05)

history = []

def detect_anomaly(ppm):
    history.append([ppm])

    if len(history) < 20:
        return False

    data = np.array(history)

    model.fit(data)

    prediction = model.predict([[ppm]])

    return prediction[0] == -1
```

---

# Main Program

## main.py

```python
from gas_detection.gas_sensor import read_gas_ppm
from gas_detection.gas_logger import log_data
from gas_detection.anomaly_detection import detect_anomaly

while True:
    ppm = read_gas_ppm()

    if ppm is None:
        continue

    print(f"CO2 Level: {ppm} PPM")

    log_data(ppm)

    if detect_anomaly(ppm):
        print("WARNING: Gas anomaly detected!")
```

---

# Gas Level Reference

| CO₂ PPM | Air Quality |
|---|---|
| 400–800 | Good |
| 800–1000 | Moderate |
| 1000–2000 | Poor |
| 2000+ | Dangerous |

---

# Gemini AI Integration

The detected gas readings can be converted into smart alerts.

Example payload:

```json
{
  "sensor": "infrared_gas_sensor",
  "ppm": 1450,
  "status": "warning"
}
```

Example AI-generated response:

> “Indoor air quality is deteriorating. Ventilation is recommended.”

---

# Future Improvements

Possible upgrades:

- Real-time dashboard
- MQTT cloud streaming
- Predictive gas forecasting
- Deep learning models
- Multi-gas support
- Edge AI deployment
- IoT mobile notifications

---

# Advantages of Infrared Gas Sensors

| Feature | NDIR Sensors | MQ Sensors |
|---|---|---|
| Accuracy | High | Medium |
| Stability | Excellent | Moderate |
| Calibration Frequency | Low | High |
| Temperature Sensitivity | Low | High |
| Long-Term Reliability | Excellent | Moderate |

---

# Troubleshooting

## No Serial Output

Check:
- COM port selection
- UART wiring
- Sensor power supply

---

## Invalid Readings

Allow:
- 3–5 minute warm-up time
- stable 5V supply

---

# License

This module follows the same license as the main project.
