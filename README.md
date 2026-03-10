# 5G Intelligent Frequency Band Classification

**Graduation Project — Haliç University, Computer Engineering, 2025**  
**Mustafa Avaz**

## Overview
A machine learning framework that classifies 5G network sessions into frequency bands — High-Band (mmWave), Mid-Band (Sub-6GHz), and Low-Band — based on real-time network metrics such as signal strength, latency, bandwidth and resource allocation.

## Results

| Model | Accuracy (80:20) | F1 Score |
|---|---|---|
| Random Forest | 100% | 1.0000 |
| XGBoost | 100% | 1.0000 |
| Decision Tree | 100% | 1.0000 |
| Gradient Boosting | 98.75% | 0.9887 |
| MLP | 98.75% | 0.9887 |
| KNN | 98.75% | 0.9875 |
| AdaBoost | 97.50% | 0.9628 |
| SVM | 95.00% | 0.9382 |
| Logistic Regression | 86.25% | 0.8515 |
| Naive Bayes | 78.75% | 0.7875 |

## Dataset
[5G Quality of Service Dataset](https://www.kaggle.com/datasets/osamaalhindi/quality-of-service-5g)
— 400 network sessions across 11 application types from Kaggle.

## Feature Engineering
8 new features derived from 5 raw inputs:

- Signal Quality Score
- Latency Performance Index
- Bandwidth Efficiency Ratio
- QoS Score
- Bandwidth Gap
- Congestion Level
- Resource Efficiency
- Signal-Latency Ratio

## How to Run

### 1. Clone the repo
```
git clone https://github.com/mustafavaz/5g_band_classification.git
cd 5g_band_classification
```

### 2. Install dependencies
```
pip install -r requirements.txt
```

### 3. Add the dataset
Download the CSV from Kaggle and place it in the project folder as:
```
Quality of Service 5G.csv
```

### 4. Train all models
```
python model_training.py
```

### 5. Generate charts
```
python plot_results.py
```

### 6. Run live prediction demo
```
python predict.py
```

## Project Structure
```
├── model_training.py      
├── plot_results.py        
├── predict.py             
├── requirements.txt       
└── README.md              
```

## Tech Stack
Python · scikit-learn · XGBoost · pandas · NumPy · Matplotlib · Seaborn