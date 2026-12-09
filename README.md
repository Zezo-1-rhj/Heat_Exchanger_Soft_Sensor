# E04 Heat Exchanger Digital Twin

A Streamlit-based digital twin prototype for an E04 shell-and-tube heat exchanger, developed for heat exchanger performance prediction and fouling monitoring.

## Features

The application provides two operating modes:

### 1. Prediction Mode
- Enter crude and SS4 mass flow rates.
- Specify inlet temperatures.
- Adjust fouling resistance.
- Calculate outlet temperatures and heat duty.
- View heat exchanger performance indicators.

### 2. Soft-Sensor Mode
- Enter operating conditions and measured outlet temperatures.
- Predict clean-baseline outlet temperatures using XGBoost.
- Estimate fouling resistance.
- Evaluate energy-balance mismatch.
- Download calculated results as CSV.

## Technology Stack

- Python
- Streamlit
- NumPy
- Pandas
- XGBoost

## Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run e04_soft_sensor_app.py
```

## Deployment

The application can be deployed using [Streamlit Community Cloud](https://share.streamlit.io/) by connecting this GitHub repository and selecting `e04_soft_sensor_app.py` as the main file.

## Model Disclaimer

This is a simulation prototype using a simplified effectiveness–NTU heat exchanger model. The soft sensor uses synthetic model-generated training data rather than actual plant historian measurements. Its predictions should not be interpreted as validated plant performance.

## Project Objective

To develop a digital twin framework combining physics-based heat exchanger simulation and data-driven fouling estimation to support heat exchanger performance monitoring and analysis.
