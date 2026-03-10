import numpy as np
import pandas as pd
import joblib

model  = joblib.load("best_model.pkl")
scaler = joblib.load("scaler.pkl")
le     = joblib.load("label_encoder.pkl")

COLUMNS = [
    'Signal_Strength_num', 'Latency_num', 'Required_BW_Mbps',
    'Allocated_BW_Mbps', 'Resource_Alloc_num', 'Signal_Quality_Score',
    'Latency_Performance', 'Bandwidth_Efficiency', 'QoS_Score',
    'Bandwidth_Gap', 'Congestion_Level', 'Resource_Efficiency',
    'Signal_Latency_Ratio'
]

def predict_band(signal, latency, bandwidth, resource):
   
    alloc_bw = bandwidth
    req_bw   = bandwidth * 0.8

    sig_quality = (signal + 120) / 50
    lat_perf    = 1 / (latency + 1)
    bw_eff      = alloc_bw / (req_bw + 0.001)
    qos         = sig_quality * lat_perf * resource
    bw_gap      = alloc_bw - req_bw
    congestion  = req_bw / (alloc_bw + 0.001)
    res_eff     = resource / 100 * bw_eff
    sig_lat     = signal / (latency + 1)

    features_df     = pd.DataFrame([[
        signal, latency, req_bw, alloc_bw, resource,
        sig_quality, lat_perf, bw_eff, qos,
        bw_gap, congestion, res_eff, sig_lat
    ]], columns=COLUMNS)
    features_scaled = pd.DataFrame(scaler.transform(features_df), columns=COLUMNS)

    pred_num  = model.predict(features_scaled)[0]
    probs     = model.predict_proba(features_scaled)[0]
    pred_name = le.inverse_transform([pred_num])[0]
    return pred_name, probs

band_info = {
    "High_Band": "mmWave (>24 GHz) — Ultra-fast, short range, ideal for dense areas",
    "Mid_Band":  "Sub-6 GHz — Best balance of speed and coverage for most 5G use cases",
    "Low_Band":  "Below 1 GHz — Wide coverage, slower speeds, used as 5G backbone"
}

print("=" * 58)
print("  5G INTELLIGENT FREQUENCY BAND CLASSIFIER")
print("  Model: Random Forest  |  Trained on 400 network sessions")
print("=" * 58)

examples = [
    ("Strong signal, ultra-low latency",  -72,  8,  8.0,  85),
    ("Good signal, moderate latency",     -82, 25, 12.0,  75),
    ("Weak signal, high latency",         -95, 60,  2.5,  55),
    ("Emergency service conditions",      -70, 10,  1.5,  90),
    ("IoT device, minimal resources",    -100, 80,  0.12, 50),
]

print("\nTESTING WITH EXAMPLE SCENARIOS:\n")
for desc, sig, lat, bw, res in examples:
    band, probs = predict_band(sig, lat, bw, res)
    print(f"  Scenario : {desc}")
    print(f"  Inputs   : Signal={sig}dBm | Latency={lat}ms | BW={bw}Mbps | Resource={res}%")
    print(f"  Band     : {band}  ({probs.max()*100:.1f}% confidence)")
    print(f"  Info     : {band_info[band]}")
    print()

print("=" * 58)
print("  INTERACTIVE DEMO")
print("=" * 58)

while True:
    print("\nEnter 5G network session values (or 'quit' to exit):\n")
    try:
        s = input("  Signal Strength dBm  (e.g. -75, range -120 to -50) : ")
        if s.lower() == 'quit':
            print("\nGoodbye!")
            break
        signal    = float(s)
        latency   = float(input("  Latency ms           (e.g. 20,  range 5  to 100) : "))
        bandwidth = float(input("  Bandwidth Mbps       (e.g. 10.0)                 : "))
        resource  = float(input("  Resource Alloc %     (e.g. 75,  range 0  to 100) : "))

        band, probs = predict_band(signal, latency, bandwidth, resource)

        print("\n" + "─" * 45)
        print(f"  PREDICTED BAND : {band}")
        print(f"  DESCRIPTION    : {band_info[band]}")
        print(f"\n  Confidence breakdown:")
        for cls, prob in sorted(zip(le.classes_, probs), key=lambda x: x[1], reverse=True):
            filled = int(prob * 28)
            bar    = "█" * filled + "░" * (28 - filled)
            print(f"    {cls:<12} {bar} {prob*100:5.1f}%")
        print("─" * 45)

    except ValueError:
        print("  Please enter numbers only.")
    except KeyboardInterrupt:
        print("\n\nGoodbye!")
        break