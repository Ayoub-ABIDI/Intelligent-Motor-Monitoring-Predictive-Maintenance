
# =========================================
# USAGE EXAMPLE - LOAD AND USE PIPELINE
# =========================================

from tensorflow.keras.models import load_model
import joblib
import json
import numpy as np

# Load deployment package
with open('deployment_package.json', 'r') as f:
    config = json.load(f)

# Load model and scaler
model = load_model(config['lstm_model_path'])
scaler = joblib.load(config['scaler_path'])

# Initialize systems (copy classes from notebook)
physics = MotorPhysics(
    cos_phi=config['physics_params']['cos_phi'],
    U_nominal=config['physics_params']['U_nominal']
)

state_ai = MotorStateAI(
    epsilon_p=config['state_ai_params']['epsilon_p'],
    epsilon_i=config['state_ai_params']['epsilon_i'],
    epsilon_n=config['state_ai_params']['epsilon_n']
)
state_ai.P_vide = config['state_ai_params']['P_vide']
state_ai.I_vide = config['state_ai_params']['I_vide']
state_ai.n_vide = config['state_ai_params']['n_vide']

# Create pipeline
pipeline = CompletePredictionPipeline(model, scaler, physics, state_ai)

# Make prediction
vibration = np.random.randn(1000)  # Your vibration data
current = 5.2  # Amperes
rpm = 1500  # RPM

result = pipeline.analyze_motor(vibration, current, rpm)
print(f"Bearing: {result['bearing_health']}")
print(f"State: {result['motor_state']}")
