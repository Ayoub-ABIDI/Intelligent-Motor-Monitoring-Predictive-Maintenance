#  Intelligent Motor Monitoring & Predictive Maintenance  
### Hybrid Physics + AI System using the Paderborn Bearing Dataset

##  Overview

This project is a **complete motor monitoring and predictive maintenance system** that combines:

- 🟣 **Deep Learning (LSTM)** for bearing fault detection  
- 🔵 **Physics-based equations** for motor operating state and energy analysis  

The system is designed following **industrial best practices**, where **AI is used for diagnosis**, and **physics is used for interpretation, decision-making, and energy optimization**.

---

##  Objectives

- Detect **bearing faults** using vibration signals
- Determine **motor operating condition** (NO_LOAD vs LOADED)
- Identify **energy waste** due to idle operation
- Provide **interpretable, explainable results** using physics laws
- Simulate **real-time monitoring** and alerting

---

##  Key Concept (Very Important)

> **AI detects faults. Physics explains how the machine is operating.**

- **AI (LSTM)** → answers *“Is the bearing healthy or faulty?”*
- **Physics equations** → answer *“Is the motor doing useful work or wasting energy?”*

These two parts solve **different but complementary problems**.

---

##  Dataset

### Paderborn University Bearing Dataset

- Source: Paderborn University (Germany)
- Bearings: 32 (healthy + artificially damaged + real damaged)
- Signals:
  - Vibration
  - Motor current
  - Speed (RPM)
- Sampling frequency: up to 64 kHz
- Operating conditions: multiple speeds and loads

This dataset is widely used in **predictive maintenance research**.

---

## 🏗️ System Architecture
```
┌─────────────────────┐
│   Sensor Layer      │
│─────────────────────│
│  • Vibration        │
│  • Current (I)      │
│  • Speed (RPM)      │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────────────────────┐
│   Feature Engineering Layer         │
│─────────────────────────────────────│
│  • Signal preprocessing             │
│  • Physics-based calculations       │
│  • Power, Torque, Omega             │
└──────────┬──────────────────────────┘
           │
           ▼
┌─────────────────────────────────────┐
│   AI & Decision Layer               │
│─────────────────────────────────────│
│  • LSTM → Bearing Health Detection  │
│  • Physics Rules → Motor State      │
│  • Hybrid AI + Physics Logic        │
└──────────┬──────────────────────────┘
           │
           ▼
┌─────────────────────────────────────┐
│   Output & Action Layer             │
│─────────────────────────────────────│
│  • Fault Detection Alerts           │
│  • Energy Waste Identification      │
│  • Maintenance Recommendations      │
│  • Cost Savings Analysis            │
└─────────────────────────────────────┘
```

---

##  Project Structure (5 Notebooks)

### 1️⃣ Data Loading & Exploration
- Load and inspect the Paderborn dataset
- Visualize vibration and current signals
- Compare healthy vs faulty bearings
- Create a dataset inventory

**Output**
- `dataset_inventory.csv`

---

### 2️⃣ Feature Engineering & Physics Modeling

#### Signal Features
- Time-domain: RMS, mean, variance, kurtosis, skewness
- Frequency-domain: FFT energy, spectral features

#### Physics-Based Features (Estimated)

The following equations are applied using measured current and speed to derive additional features:

**Electrical Power:**
$$P = U \cdot I \cdot \cos(\varphi)$$

Where:
- $P$ = Electrical power (W)
- $U$ = Voltage (V)
- $I$ = Current (A)
- $\cos(\varphi)$ = Power factor

**Angular Velocity:**
$$\omega = \frac{2\pi n}{60}$$

Where:
- $\omega$ = Angular velocity (rad/s)
- $n$ = Speed (RPM)

**Mechanical Power:**
$$P_{mec} = P - P_{vide}$$

Where:
- $P_{mec}$ = Mechanical power (W)
- $P_{vide}$ = No-load power (W)

**Torque:**
$$C = \frac{P_{mec}}{\omega}$$

Where:
- $C$ = Torque (N·m)
- $P_{mec}$ = Mechanical power (W)
- $\omega$ = Angular velocity (rad/s)

> ⚠️ **Important Note:**  
> These values are **engineered features**, not ground truth measurements. They are calculated estimates based on electrical parameters and theoretical motor equations to enhance the predictive model's understanding of the system's physical state.

---
**Purpose of physics features**
- Motor state detection
- Energy analysis
- Explainability
- Industrial relevance

---

### 3️⃣ LSTM Training (Bearing Fault Detection)

- Input: **vibration signal sequences only**
- Models trained:
  - Simple LSTM
  - Deep LSTM
  - Bidirectional LSTM
  - CNN-LSTM
- Metrics: Accuracy, Precision, Recall, F1-score
- Best model selected automatically

**Expected accuracy:** 95–98%

---

### 4️⃣ Deployment Logic (Hybrid AI + Physics)

#### AI Part
- LSTM predicts bearing health:
  - Healthy
  - Faulty

#### Physics-Based Decision Rules
Motor state is determined using thresholds:
IF |P − P_no_load| < ε1
AND |I − I_no_load| < ε2
AND |n − n_no_load| < ε3
THEN Motor = NO_LOAD
ELSE Motor = LOADED


This rule-based logic is:
- Deterministic
- Explainable
- Industry-compliant

---

### 5️⃣ Real-Time Monitoring Simulation

- Simulated real-time data stream
- Live predictions
- Automatic alerts:
  - ⚠️ Energy waste (idle motor)
  - 🚨 Bearing fault detected
- Logs and reports generated (CSV, Excel)

---

##  Why Physics Is Used (Clarification)

Physics equations are **NOT used to train the AI**.

They are used to:
- Understand machine operation
- Detect idle running
- Estimate torque and power
- Calculate wasted energy
- Help humans trust the system

This follows real industrial systems where **AI alone is not sufficient**.

---

##  Inputs to the LSTM

- **Only vibration time-series windows**
- Shape:
(samples, timesteps, channels)


Physics-based features are **not injected into the LSTM** to avoid mixing slow-varying physical indicators with high-frequency vibration signals.

---

##  Outputs

- Bearing condition: Healthy / Faulty
- Motor state: NO_LOAD / LOADED
- Estimated power and torque
- Energy waste alerts
- Maintenance recommendations

---

##  Technologies Used

- Python
- NumPy, Pandas
- SciPy
- Scikit-learn
- TensorFlow / Keras
- Matplotlib / Seaborn

---

## 🚀 How to Run

1. Download the Paderborn dataset (Kaggle or official source)
2. Install dependencies:
```bash
   pip install numpy pandas scipy scikit-learn tensorflow matplotlib
```
3. Place the dataset in the appropriate directory
4. Run the preprocessing script
5. Train the model or use the pre-trained weights

---

##  Industrial Relevance

This project reflects **real-world industrial predictive maintenance systems** by combining
data-driven AI with physics-based reasoning:

- 🔹 **Hybrid Physics + AI** approach (industry-standard)
- 🔹 **Explainable decisions** using engineering equations
- 🔹 **Energy optimization** through idle-state detection
- 🔹 **Ready for edge or cloud deployment** (IoT / Industry 4.0)

---

## References

- Lessmeier et al., *Condition Monitoring of Bearing Damage*, Paderborn University  
- Paderborn University Bearing Dataset  
- IEEE literature on Predictive Maintenance and Condition Monitoring  

---

## 👤 Author

**Ayoub Abidi**  
AI & Data | Predictive Maintenance | Industrial Intelligence  

---

## ⭐ Final Note

> **This project demonstrates that AI alone is not enough in industrial systems.**  
> **Physics gives meaning, AI gives detection.**

