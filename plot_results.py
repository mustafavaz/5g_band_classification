import matplotlib
matplotlib.use('Agg')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score, confusion_matrix)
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

def clean_numeric(val, unit):
    return float(str(val).replace(unit, '').strip())

def convert_bandwidth(val):
    val = str(val).strip()
    if 'Gbps' in val: return float(val.replace('Gbps', '').strip()) * 1000
    elif 'Mbps' in val: return float(val.replace('Mbps', '').strip())
    elif 'Kbps' in val: return float(val.replace('Kbps', '').strip()) / 1000

df['Signal_Strength_num'] = df['Signal_Strength'].apply(lambda x: clean_numeric(x, ' dBm'))
df['Latency_num']         = df['Latency'].apply(lambda x: clean_numeric(x, ' ms'))
df['Required_BW_Mbps']    = df['Required_Bandwidth'].apply(convert_bandwidth)
df['Allocated_BW_Mbps']   = df['Allocated_Bandwidth'].apply(convert_bandwidth)
df['Resource_Alloc_num']  = df['Resource_Allocation'].apply(lambda x: clean_numeric(x, '%'))

def assign_band(row):
    sig = row['Signal_Strength_num']
    lat = row['Latency_num']
    res = row['Resource_Alloc_num']
    if sig >= -75 and lat <= 20 and res >= 80:   return 'High_Band'
    elif sig >= -90 and lat <= 40:               return 'Mid_Band'
    else:                                        return 'Low_Band'

df['Band'] = df.apply(assign_band, axis=1)

df['Signal_Quality_Score'] = (df['Signal_Strength_num'] + 120) / 50
df['Latency_Performance']  = 1 / (df['Latency_num'] + 1)
df['Bandwidth_Efficiency'] = df['Allocated_BW_Mbps'] / (df['Required_BW_Mbps'] + 0.001)
df['QoS_Score']            = df['Signal_Quality_Score'] * df['Latency_Performance'] * df['Resource_Alloc_num']
df['Bandwidth_Gap']        = df['Allocated_BW_Mbps'] - df['Required_BW_Mbps']
df['Congestion_Level']     = df['Required_BW_Mbps'] / (df['Allocated_BW_Mbps'] + 0.001)
df['Resource_Efficiency']  = df['Resource_Alloc_num'] / 100 * df['Bandwidth_Efficiency']
df['Signal_Latency_Ratio'] = df['Signal_Strength_num'] / (df['Latency_num'] + 1)

FEATURES = [
    'Signal_Strength_num', 'Latency_num', 'Required_BW_Mbps',
    'Allocated_BW_Mbps', 'Resource_Alloc_num', 'Signal_Quality_Score',
    'Latency_Performance', 'Bandwidth_Efficiency', 'QoS_Score',
    'Bandwidth_Gap', 'Congestion_Level', 'Resource_Efficiency',
    'Signal_Latency_Ratio'
]

le      = joblib.load("label_encoder.pkl")
y       = le.transform(df['Band'])
X       = df[FEATURES]
scaler  = joblib.load("scaler.pkl")
X_scaled = pd.DataFrame(scaler.transform(X), columns=FEATURES)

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
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=test_size, random_state=42, stratify=y)
    split_results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)
        split_results[name] = {
            "Accuracy":  accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, average='weighted', zero_division=0),
            "Recall":    recall_score(y_test, y_pred, average='weighted', zero_division=0),
            "F1":        f1_score(y_test, y_pred, average='weighted', zero_division=0),
            "AUC-ROC":   roc_auc_score(y_test, y_prob, multi_class='ovr', average='weighted'),
            "y_test": y_test, "y_pred": y_pred
        }
    all_results[split_name] = split_results

print("All models evaluated. Generating charts...")

plt.rcParams.update({'font.size': 10, 'figure.facecolor': '#f8f9fa'})
COLORS       = ['#E74C3C','#2ECC71','#3498DB','#F39C12','#9B59B6',
                 '#1ABC9C','#E67E22','#34495E','#E91E63','#00BCD4']
MODEL_NAMES  = list(models.keys())
SPLIT_LABELS = list(splits.keys())
METRICS      = ["Accuracy", "F1", "Precision", "Recall", "AUC-ROC"]
CLASS_LABELS = le.classes_

fig, axes = plt.subplots(3, 5, figsize=(26, 14), facecolor='#f8f9fa')
fig.suptitle("5G Band Classification — Full Metrics Overview",
             fontsize=15, fontweight='bold', y=1.01)
for row, split_name in enumerate(SPLIT_LABELS):
    for col, metric in enumerate(METRICS):
        ax   = axes[row][col]
        vals = [all_results[split_name][m][metric] for m in MODEL_NAMES]
        bars = ax.bar(MODEL_NAMES, vals, color=COLORS, edgecolor='white', linewidth=1)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                    f'{v:.2f}', ha='center', fontsize=7, fontweight='bold')
        ax.set_title(f"{metric} | Split {split_name}", fontsize=9, fontweight='bold')
        ax.set_ylim(0.70, 1.05)
        ax.set_xticklabels(MODEL_NAMES, rotation=40, ha='right', fontsize=7)
        ax.set_facecolor('white')
        ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig("chart1_all_metrics.png", dpi=150, bbox_inches='tight')
print("Chart 1 saved.")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), facecolor='#f8f9fa')
fig.suptitle("Model Stability Across Train/Test Splits", fontsize=14, fontweight='bold')
for ax, metric in zip([ax1, ax2], ["Accuracy", "F1"]):
    ax.set_facecolor('white')
    for i, name in enumerate(MODEL_NAMES):
        vals = [all_results[s][name][metric] for s in SPLIT_LABELS]
        ax.plot(SPLIT_LABELS, vals, marker='o', linewidth=2.5,
                markersize=8, label=name, color=COLORS[i])
        for j, v in enumerate(vals):
            ax.annotate(f'{v:.2f}', (SPLIT_LABELS[j], v),
                        textcoords="offset points", xytext=(0, 8),
                        ha='center', fontsize=7)
    ax.set_title(f"{metric} Across Splits", fontweight='bold', fontsize=12)
    ax.set_xlabel("Train:Test Split")
    ax.set_ylabel(metric)
    ax.set_ylim(0.70, 1.03)
    ax.legend(fontsize=8, loc='lower left')
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("chart2_stability.png", dpi=150, bbox_inches='tight')
print("Chart 2 saved.")

fig, axes = plt.subplots(1, 3, figsize=(18, 5), facecolor='#f8f9fa')
fig.suptitle("Confusion Matrices — Random Forest", fontsize=14, fontweight='bold')
for ax, (split_name, test_size) in zip(axes, splits.items()):
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_scaled, y, test_size=test_size, random_state=42, stratify=y)
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_tr, y_tr)
    cm     = confusion_matrix(y_te, rf.predict(X_te))
    cm_pct = cm.astype(float) / cm.sum(axis=1)[:, np.newaxis] * 100
    sns.heatmap(cm_pct, annot=True, fmt='.1f', cmap='Blues',
                xticklabels=CLASS_LABELS, yticklabels=CLASS_LABELS,
                ax=ax, linewidths=0.5, vmin=0, vmax=100)
    ax.set_title(f"Split {split_name}", fontweight='bold')
    ax.set_xlabel("Predicted Band", fontsize=9)
    ax.set_ylabel("True Band", fontsize=9)
    for text in ax.texts:
        text.set_text(text.get_text() + '%')
plt.tight_layout()
plt.savefig("chart3_confusion_matrices.png", dpi=150, bbox_inches='tight')
print("Chart 3 saved.")

fig, ax = plt.subplots(figsize=(14, 11), facecolor='#f8f9fa')
corr = X[FEATURES].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdYlGn',
            center=0, square=True, linewidths=0.5,
            annot_kws={"size": 8}, ax=ax, vmin=-1, vmax=1)
ax.set_title("Feature Correlation Matrix", fontsize=14, fontweight='bold', pad=20)
plt.xticks(rotation=45, ha='right', fontsize=9)
plt.yticks(rotation=0, fontsize=9)
plt.tight_layout()
plt.savefig("chart4_correlation_matrix.png", dpi=150, bbox_inches='tight')
print("Chart 4 saved.")

X_tr, _, y_tr, _ = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)
rf_fi = RandomForestClassifier(n_estimators=100, random_state=42)
rf_fi.fit(X_tr, y_tr)
importances  = rf_fi.feature_importances_
sorted_idx   = np.argsort(importances)
sorted_feat  = [FEATURES[i] for i in sorted_idx]
sorted_imp   = importances[sorted_idx]
fig, ax = plt.subplots(figsize=(11, 7), facecolor='#f8f9fa')
ax.set_facecolor('white')
bars = ax.barh(sorted_feat, sorted_imp,
               color=[COLORS[i % len(COLORS)] for i in range(len(sorted_feat))],
               edgecolor='white')
for bar, val in zip(bars, sorted_imp):
    ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
            f'{val:.4f}', va='center', fontsize=9)
ax.set_title("Feature Importance — Random Forest", fontsize=13, fontweight='bold')
ax.set_xlabel("Importance Score")
ax.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig("chart5_feature_importance.png", dpi=150, bbox_inches='tight')
print("Chart 5 saved.")

heat_data = pd.DataFrame(
    {split: [all_results[split][m]["F1"] for m in MODEL_NAMES] for split in SPLIT_LABELS},
    index=MODEL_NAMES
)
fig, ax = plt.subplots(figsize=(10, 7), facecolor='#f8f9fa')
sns.heatmap(heat_data, annot=True, fmt='.3f', cmap='YlGn',
            linewidths=0.5, ax=ax, vmin=0.75, vmax=1.0,
            annot_kws={"size": 12, "weight": "bold"})
ax.set_title("F1 Score Heatmap — All Models × All Splits",
             fontsize=13, fontweight='bold', pad=15)
ax.set_xlabel("Train:Test Split", fontsize=11)
ax.set_ylabel("Model", fontsize=11)
plt.xticks(fontsize=11)
plt.yticks(rotation=0, fontsize=10)
plt.tight_layout()
plt.savefig("chart6_f1_heatmap.png", dpi=150, bbox_inches='tight')
print("Chart 6 saved.")

print("\nAll charts generated and saved.")