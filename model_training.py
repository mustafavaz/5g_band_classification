import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.linear_model    import LogisticRegression
from sklearn.ensemble        import (RandomForestClassifier,
                                     GradientBoostingClassifier,
                                     AdaBoostClassifier)
from sklearn.svm             import SVC
from sklearn.neighbors       import KNeighborsClassifier
from sklearn.tree            import DecisionTreeClassifier
from sklearn.naive_bayes     import GaussianNB
from sklearn.neural_network  import MLPClassifier
from xgboost                 import XGBClassifier

df = pd.read_csv("Quality of Service 5G.csv")
print(f"Data loaded. Shape: {df.shape}")

def clean_numeric(val, unit):
    return float(str(val).replace(unit, '').strip())

def convert_bandwidth(val):
    val = str(val).strip()
    if 'Gbps' in val:
        return float(val.replace('Gbps', '').strip()) * 1000
    elif 'Mbps' in val:
        return float(val.replace('Mbps', '').strip())
    elif 'Kbps' in val:
        return float(val.replace('Kbps', '').strip()) / 1000

df['Signal_Strength_num'] = df['Signal_Strength'].apply(lambda x: clean_numeric(x, ' dBm'))
df['Latency_num']         = df['Latency'].apply(lambda x: clean_numeric(x, ' ms'))
df['Required_BW_Mbps']    = df['Required_Bandwidth'].apply(convert_bandwidth)
df['Allocated_BW_Mbps']   = df['Allocated_Bandwidth'].apply(convert_bandwidth)
df['Resource_Alloc_num']  = df['Resource_Allocation'].apply(lambda x: clean_numeric(x, '%'))

def assign_band(row):
    sig = row['Signal_Strength_num']
    lat = row['Latency_num']
    res = row['Resource_Alloc_num']
    if sig >= -75 and lat <= 20 and res >= 80:
        return 'High_Band'
    elif sig >= -90 and lat <= 40:
        return 'Mid_Band'
    else:
        return 'Low_Band'

df['Band'] = df.apply(assign_band, axis=1)
print("\nBand distribution:")
print(df['Band'].value_counts())

df['Signal_Quality_Score'] = (df['Signal_Strength_num'] + 120) / 50
df['Latency_Performance']  = 1 / (df['Latency_num'] + 1)
df['Bandwidth_Efficiency'] = df['Allocated_BW_Mbps'] / (df['Required_BW_Mbps'] + 0.001)
df['QoS_Score']            = df['Signal_Quality_Score'] * df['Latency_Performance'] * df['Resource_Alloc_num']
df['Bandwidth_Gap']        = df['Allocated_BW_Mbps'] - df['Required_BW_Mbps']
df['Congestion_Level']     = df['Required_BW_Mbps'] / (df['Allocated_BW_Mbps'] + 0.001)
df['Resource_Efficiency']  = df['Resource_Alloc_num'] / 100 * df['Bandwidth_Efficiency']
df['Signal_Latency_Ratio'] = df['Signal_Strength_num'] / (df['Latency_num'] + 1)

le = LabelEncoder()
y  = le.fit_transform(df['Band'])

FEATURES = [
    'Signal_Strength_num', 'Latency_num', 'Required_BW_Mbps',
    'Allocated_BW_Mbps', 'Resource_Alloc_num', 'Signal_Quality_Score',
    'Latency_Performance', 'Bandwidth_Efficiency', 'QoS_Score',
    'Bandwidth_Gap', 'Congestion_Level', 'Resource_Efficiency',
    'Signal_Latency_Ratio'
]

X = df[FEATURES]
scaler   = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=FEATURES)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM":                 SVC(probability=True, random_state=42),
    "KNN":                 KNeighborsClassifier(n_neighbors=5),
    "Gradient Boosting":   GradientBoostingClassifier(n_estimators=100, random_state=42),
    "XGBoost":             XGBClassifier(n_estimators=100, random_state=42,
                                          eval_metric='mlogloss', use_label_encoder=False),
    "Decision Tree":       DecisionTreeClassifier(random_state=42),
    "Naive Bayes":         GaussianNB(),
    "MLP":                 MLPClassifier(hidden_layer_sizes=(100, 50),
                                          max_iter=500, random_state=42),
    "AdaBoost":            AdaBoostClassifier(n_estimators=100, random_state=42)
}

splits      = {"80:20": 0.2, "60:40": 0.4, "50:50": 0.5}
all_results = {}

for split_name, test_size in splits.items():
    print(f"\n{'='*55}")
    print(f"SPLIT: {split_name}")
    print(f"{'='*55}")
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=test_size, random_state=42, stratify=y)
    print(f"Training: {len(X_train)} | Testing: {len(X_test)}")

    split_results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)
        split_results[name] = {
            "model":     model,
            "Accuracy":  accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, average='weighted', zero_division=0),
            "Recall":    recall_score(y_test, y_pred, average='weighted', zero_division=0),
            "F1":        f1_score(y_test, y_pred, average='weighted', zero_division=0),
            "AUC-ROC":   roc_auc_score(y_test, y_prob, multi_class='ovr', average='weighted'),
            "y_test": y_test, "y_pred": y_pred
        }
        print(f"  {name:<22} Acc: {split_results[name]['Accuracy']:.4f} | "
              f"F1: {split_results[name]['F1']:.4f} | "
              f"AUC: {split_results[name]['AUC-ROC']:.4f}")
    all_results[split_name] = split_results

best_model_name = max(all_results["80:20"], key=lambda m: all_results["80:20"][m]["F1"])
best_model      = all_results["80:20"][best_model_name]["model"]

joblib.dump(best_model, "best_model.pkl")
joblib.dump(scaler,     "scaler.pkl")
joblib.dump(le,         "label_encoder.pkl")

print(f"\n{'='*55}")
print(f"Best Model : {best_model_name}")
print(f"F1 (80:20) : {all_results['80:20'][best_model_name]['F1']:.4f}")
print(f"Saved      : best_model.pkl | scaler.pkl | label_encoder.pkl")
print(f"{'='*55}")