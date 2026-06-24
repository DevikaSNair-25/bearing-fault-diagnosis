"""
=============================================================
  Bearing Fault Diagnosis — ML Training Script
  CWRU Dataset | Team: Electronics Dept.
  Mech preprocessing by: Chih-Ling Chang (AH-CHANG)
=============================================================

Features extracted by mech team via FFT + Envelope Demodulation:
  1. envelope_energy  — Normalized envelope energy baseline
  2. kurtosis         — Signal kurtosis (impulsiveness indicator)
  3. ball_3rd         — Ball fault: 3rd-harmonic sum (BSF × 3)
  4. inner_160hz      — Inner race fault frequency energy (BPFI ~160 Hz)
  5. outer_107hz      — Outer race fault frequency energy (BPFO ~107 Hz)
  6. rot_30hz         — Shaft rotation frequency energy (~30 Hz)

Classes (4-way classification):
  - Normal
  - InnerRace
  - Ball
  - OuterRace
=============================================================
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score
)

# ─────────────────────────────────────────────
# 1. DATASET
#    Source: CWRU Bearing Dataset (Case Western
#    Reserve University), preprocessed by mech team
# ─────────────────────────────────────────────

RAW_DATA = [
    # (label, file, envelope_energy, kurtosis, ball_3rd, inner_160hz, outer_107hz, rot_30hz)

    # --- Normal (Healthy) ---
    ("Normal",    "97.mat",   0.024779, 2.76,  0.1065, 0.0450, 0.0309, 1.0000),
    ("Normal",    "98.mat",   0.014538, 2.93,  0.1176, 0.0245, 0.0381, 1.0000),
    ("Normal",    "99.mat",   0.014538, 2.93,  0.1176, 0.0245, 0.0381, 1.0000),
    ("Normal",    "100.mat",  0.010875, 2.96,  0.1642, 0.0300, 0.0621, 1.0000),

    # --- Inner Race Fault ---
    ("InnerRace", "105.mat",  0.191446, 5.40,  0.1101, 1.0000, 0.0295, 0.0738),
    ("InnerRace", "106.mat",  0.190224, 5.54,  0.1544, 1.0000, 0.0121, 0.1357),
    ("InnerRace", "107.mat",  0.186690, 5.56,  0.1142, 1.0000, 0.0255, 0.1314),
    ("InnerRace", "108.mat",  0.155135, 5.29,  0.3494, 0.3334, 0.0403, 0.2704),
    ("InnerRace", "169.mat",  0.090237, 21.96, 0.9643, 1.0000, 0.4413, 0.9497),
    ("InnerRace", "170.mat",  0.064928, 22.08, 1.2248, 1.0000, 0.1201, 0.8636),
    ("InnerRace", "171.mat",  0.058899, 21.69, 1.1658, 0.8849, 0.1312, 0.8236),
    ("InnerRace", "172.mat",  0.069284, 18.16, 1.5978, 1.0000, 0.0948, 0.9904),
    ("InnerRace", "209.mat",  0.263280, 7.45,  0.5081, 0.8550, 0.0278, 1.0000),
    ("InnerRace", "210.mat",  0.220145, 7.67,  0.6853, 1.0000, 0.0458, 0.6056),
    ("InnerRace", "211.mat",  0.285770, 8.06,  0.6415, 1.0000, 0.0445, 0.5328),
    ("InnerRace", "212.mat",  0.262125, 8.35,  0.9679, 1.0000, 0.0495, 0.5824),
    ("InnerRace", "3001.mat", 0.199980, 3.40,  0.2948, 0.2060, 1.0000, 0.4063),
    ("InnerRace", "3002.mat", 0.170818, 3.20,  0.3374, 0.3020, 0.8562, 0.2831),
    ("InnerRace", "3003.mat", 0.148535, 3.29,  0.5787, 0.2523, 0.7927, 0.5177),
    ("InnerRace", "3004.mat", 0.212133, 3.32,  0.3237, 0.1311, 0.5188, 0.3459),

    # --- Ball Fault ---
    ("Ball",      "118.mat",  0.018538, 2.98,  1.3509, 0.5894, 0.5287, 0.8999),
    ("Ball",      "119.mat",  0.015579, 2.96,  1.8557, 1.0000, 0.9794, 0.4777),
    ("Ball",      "120.mat",  0.019872, 2.83,  1.1700, 0.8587, 0.9387, 0.2525),
    ("Ball",      "121.mat",  0.016506, 2.89,  1.4639, 0.3419, 0.4807, 0.6085),
    ("Ball",      "185.mat",  0.039207, 17.77, 0.4547, 0.1322, 0.1555, 0.3905),
    ("Ball",      "186.mat",  0.029256, 8.84,  0.5979, 0.1711, 0.2456, 0.3633),
    ("Ball",      "187.mat",  0.038803, 9.75,  0.3601, 0.1185, 0.1302, 0.2655),
    ("Ball",      "188.mat",  0.036108, 14.86, 0.4486, 0.1035, 0.1620, 0.5127),
    ("Ball",      "222.mat",  0.025271, 8.55,  0.6211, 1.0000, 0.8308, 0.8444),
    ("Ball",      "223.mat",  0.021035, 9.41,  1.1072, 0.8775, 0.2590, 0.8081),
    ("Ball",      "224.mat",  0.019783, 3.30,  0.5310, 0.8707, 0.3340, 0.8845),
    ("Ball",      "225.mat",  0.023674, 3.11,  0.7302, 0.5213, 0.2331, 0.8037),
    ("Ball",      "3005.mat", 0.629710, 3.87,  1.1154, 0.1517, 0.3663, 0.0911),
    ("Ball",      "3006.mat", 0.495399, 3.91,  1.2403, 0.1437, 0.5032, 0.1159),
    ("Ball",      "3007.mat", 0.601271, 3.77,  1.0462, 0.1257, 0.4554, 0.1256),
    ("Ball",      "3008.mat", 0.628335, 3.90,  0.7633, 0.1669, 0.1008, 0.1032),

    # --- Outer Race Fault (Orthogonal) ---
    ("OuterRace", "144.mat",  0.456986, 4.24,  0.2131, 0.5583, 1.0000, 0.2967),
    ("OuterRace", "145.mat",  0.453267, 4.05,  0.5699, 0.0295, 1.0000, 0.2916),
    ("OuterRace", "146.mat",  0.399510, 3.94,  0.9127, 0.2281, 1.0000, 0.1764),
    ("OuterRace", "147.mat",  0.348733, 4.09,  1.1132, 0.2440, 1.0000, 0.3400),
    ("OuterRace", "246.mat",  0.117409, 6.95,  0.6005, 0.3351, 1.0000, 0.9143),
    ("OuterRace", "247.mat",  0.138949, 7.10,  0.6665, 0.0479, 0.8629, 1.0000),
    ("OuterRace", "248.mat",  0.121371, 6.86,  0.5947, 0.2118, 1.0000, 0.8261),
    ("OuterRace", "249.mat",  0.118240, 6.38,  1.1028, 0.1998, 1.0000, 0.7727),
    # --- Outer Race Fault (Centered) ---
    ("OuterRace", "130.mat",  0.561741, 7.65,  0.1881, 0.0487, 1.0000, 0.2249),
    ("OuterRace", "131.mat",  0.373873, 7.59,  1.2204, 0.0147, 1.0000, 0.2731),
    ("OuterRace", "132.mat",  0.358782, 7.85,  1.0475, 0.1167, 1.0000, 0.3428),
    ("OuterRace", "133.mat",  0.473652, 7.96,  0.6861, 0.0825, 1.0000, 0.2304),
    ("OuterRace", "197.mat",  0.008630, 3.06,  1.1903, 0.6940, 0.3704, 0.6730),
    ("OuterRace", "198.mat",  0.010425, 2.94,  0.9763, 0.8280, 0.3191, 0.3241),
    ("OuterRace", "199.mat",  0.010213, 3.02,  1.1678, 0.8282, 0.5323, 0.2210),
    ("OuterRace", "200.mat",  0.007795, 3.80,  1.5953, 0.2788, 0.3146, 0.7045),
    ("OuterRace", "234.mat",  0.388807, 21.01, 0.9414, 0.3151, 1.0000, 0.8635),
    ("OuterRace", "235.mat",  0.407838, 21.97, 1.0712, 0.0342, 1.0000, 0.8916),
    ("OuterRace", "236.mat",  0.404037, 23.16, 0.6067, 0.2422, 1.0000, 0.7813),
    ("OuterRace", "237.mat",  0.389018, 23.54, 1.0790, 0.3304, 1.0000, 0.6682),
    # --- Outer Race Fault (Opposite) ---
    ("OuterRace", "156.mat",  0.108221, 8.05,  0.6615, 0.4043, 1.0000, 0.5148),
    ("OuterRace", "158.mat",  0.088965, 8.02,  0.7859, 0.4557, 1.0000, 0.4278),
    ("OuterRace", "159.mat",  0.164568, 8.66,  0.5210, 0.2258, 1.0000, 0.3051),
    ("OuterRace", "160.mat",  0.149914, 8.29,  0.8913, 0.2422, 1.0000, 0.3406),
    ("OuterRace", "258.mat",  0.228959, 34.95, 0.6669, 0.3775, 0.7034, 1.0000),
    ("OuterRace", "259.mat",  0.192193, 33.70, 1.1413, 0.1127, 0.9875, 1.0000),
    ("OuterRace", "260.mat",  0.185937, 33.82, 0.5036, 0.5454, 0.8986, 0.7288),
    ("OuterRace", "261.mat",  0.166788, 33.07, 1.2893, 0.5703, 0.9619, 0.6833),
]

FEATURE_COLS = [
    "envelope_energy", "kurtosis", "ball_3rd",
    "inner_160hz", "outer_107hz", "rot_30hz"
]
FEATURE_LABELS = [
    "Envelope Energy", "Kurtosis", "Ball 3rd Sum",
    "Inner 160Hz", "Outer 107Hz", "Rotation 30Hz"
]
CLASS_LABELS = ["Ball", "InnerRace", "Normal", "OuterRace"]


# ─────────────────────────────────────────────
# 2. LOAD DATA
# ─────────────────────────────────────────────

def load_data():
    cols = ["label", "file"] + FEATURE_COLS
    df = pd.DataFrame(RAW_DATA, columns=cols)
    X = df[FEATURE_COLS].values
    y = df["label"].values
    print(f"Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Class distribution:\n{pd.Series(y).value_counts().to_string()}\n")
    return X, y, df


# ─────────────────────────────────────────────
# 3. MODELS
# ─────────────────────────────────────────────

def build_models():
    return {
        "Random Forest": (
            RandomForestClassifier(n_estimators=200, max_depth=None,
                                   min_samples_split=2, random_state=42),
            False   # needs_scaling
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(n_estimators=100, learning_rate=0.1,
                                       max_depth=3, random_state=42),
            False
        ),
        "SVM (RBF)": (
            SVC(kernel='rbf', C=10, gamma='scale', probability=True, random_state=42),
            True    # SVM needs feature scaling
        ),
        "KNN (k=3)": (
            KNeighborsClassifier(n_neighbors=3, metric='euclidean'),
            True    # KNN is distance-based, needs scaling
        ),
    }


# ─────────────────────────────────────────────
# 4. TRAIN & EVALUATE (5-Fold CV)
# ─────────────────────────────────────────────

def evaluate_all_models(X, y):
    models = build_models()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    results = {}
    print("=" * 55)
    print("  5-Fold Stratified Cross-Validation Results")
    print("=" * 55)

    for name, (model, needs_scaling) in models.items():
        X_in = X_scaled if needs_scaling else X
        scores = cross_val_score(model, X_in, y, cv=cv, scoring='accuracy')
        results[name] = {
            "model": model,
            "needs_scaling": needs_scaling,
            "mean_acc": scores.mean(),
            "std_acc": scores.std(),
            "scores": scores,
        }
        print(f"  {name:<22s}  Acc: {scores.mean():.3f} ± {scores.std():.3f}")

    print()
    best_name = max(results, key=lambda k: results[k]["mean_acc"])
    print(f"  Best model: {best_name}  ({results[best_name]['mean_acc']:.1%})\n")
    return results, scaler, best_name


# ─────────────────────────────────────────────
# 5. DETAILED REPORT FOR BEST MODEL
# ─────────────────────────────────────────────

def detailed_report(X, y, results, scaler, best_name):
    best = results[best_name]
    model = best["model"]
    X_in = scaler.transform(X) if best["needs_scaling"] else X
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_pred = cross_val_predict(model, X_in, y, cv=cv)

    print("=" * 55)
    print(f"  Detailed Report — {best_name}")
    print("=" * 55)
    print(classification_report(y, y_pred, target_names=CLASS_LABELS, zero_division=0))

    cm = confusion_matrix(y, y_pred, labels=CLASS_LABELS)
    print("  Confusion Matrix (rows=Actual, cols=Predicted):")
    header = f"  {'':12s}" + "".join(f"{l[:5]:>8}" for l in CLASS_LABELS)
    print(header)
    for i, row in enumerate(cm):
        print(f"  {CLASS_LABELS[i]:12s}" + "".join(f"{v:8d}" for v in row))
    print()

    # Fit on full data to get feature importances
    model.fit(X_in, y)
    return y_pred, cm, model


# ─────────────────────────────────────────────
# 6. VISUALIZATIONS
# ─────────────────────────────────────────────

def plot_results(X, y, y_pred, cm, model, results, best_name, save_path="bearing_fault_results.png"):
    fig = plt.figure(figsize=(18, 14))
    fig.patch.set_facecolor('#0d1117')

    fig.text(0.5, 0.97, 'Bearing Fault Diagnosis — Training Results',
             ha='center', fontsize=20, fontweight='bold', color='white')
    fig.text(0.5, 0.945, f'CWRU Dataset  ·  {best_name}  ·  5-Fold Cross-Validation',
             ha='center', fontsize=12, color='#aaaaaa')

    # ── (A) Confusion Matrix ──────────────────
    ax1 = fig.add_axes([0.05, 0.60, 0.38, 0.30])
    im = ax1.imshow(cm, cmap='Blues')
    ax1.set_xticks(range(4))
    ax1.set_yticks(range(4))
    short = ["Ball", "Inner\nRace", "Normal", "Outer\nRace"]
    ax1.set_xticklabels(short, color='white', fontsize=10)
    ax1.set_yticklabels(short, color='white', fontsize=10)
    ax1.set_xlabel('Predicted Label', color='white', fontsize=11)
    ax1.set_ylabel('True Label', color='white', fontsize=11)
    ax1.set_title('Confusion Matrix', color='white', fontsize=14, fontweight='bold', pad=10)
    ax1.set_facecolor('#0d1117')
    ax1.tick_params(colors='white')
    for spine in ax1.spines.values():
        spine.set_edgecolor('#444')
    for i in range(4):
        for j in range(4):
            color = 'white' if cm[i, j] > cm.max() * 0.5 else '#cccccc'
            ax1.text(j, i, str(cm[i, j]), ha='center', va='center',
                     color=color, fontsize=15, fontweight='bold')

    # ── (B) Feature Importance ────────────────
    ax2 = fig.add_axes([0.57, 0.60, 0.40, 0.30])
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        idx = np.argsort(importances)
        palette = ['#3498db','#e67e22','#9b59b6','#1abc9c','#e74c3c','#f1c40f']
        bars = ax2.barh(range(6), importances[idx],
                        color=[palette[i] for i in idx], height=0.6, edgecolor='none')
        ax2.set_yticks(range(6))
        ax2.set_yticklabels([FEATURE_LABELS[i] for i in idx], color='white', fontsize=10)
        ax2.set_xlabel('Importance Score', color='white', fontsize=11)
        ax2.set_title('Feature Importance', color='white', fontsize=14, fontweight='bold', pad=10)
        for bar, val in zip(bars, importances[idx]):
            ax2.text(val + 0.002, bar.get_y() + bar.get_height() / 2,
                     f'{val:.3f}', va='center', color='white', fontsize=9)
    ax2.set_facecolor('#161b22')
    ax2.tick_params(colors='white')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    for s in ['bottom', 'left']:
        ax2.spines[s].set_edgecolor('#444')

    # ── (C) Model Comparison ──────────────────
    ax3 = fig.add_axes([0.05, 0.23, 0.38, 0.27])
    names = list(results.keys())
    accs  = [results[n]["mean_acc"] for n in names]
    stds  = [results[n]["std_acc"]  for n in names]
    short_names = [n.replace(" ", "\n") for n in names]
    bar_colors = ['#2ecc71' if n == best_name else '#5dade2' for n in names]
    brs = ax3.bar(range(len(names)), accs, yerr=stds, capsize=5,
                  color=bar_colors, width=0.55, edgecolor='none',
                  error_kw={'ecolor': 'white', 'elinewidth': 1.5})
    ax3.set_xticks(range(len(names)))
    ax3.set_xticklabels(short_names, color='white', fontsize=9)
    ax3.set_ylabel('CV Accuracy', color='white', fontsize=11)
    ax3.set_title('Model Comparison', color='white', fontsize=14, fontweight='bold', pad=10)
    ax3.set_ylim(0.75, 1.05)
    ax3.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.0%}'))
    ax3.set_facecolor('#161b22')
    ax3.tick_params(colors='white')
    ax3.spines['top'].set_visible(False)
    ax3.spines['right'].set_visible(False)
    for s in ['bottom', 'left']:
        ax3.spines[s].set_edgecolor('#444')
    for bar, v in zip(brs, accs):
        ax3.text(bar.get_x() + bar.get_width() / 2, v + 0.005,
                 f'{v:.1%}', ha='center', color='white', fontsize=10, fontweight='bold')

    # ── (D) Per-class F1 / Precision / Recall ─
    ax4 = fig.add_axes([0.57, 0.23, 0.40, 0.27])
    from sklearn.metrics import precision_recall_fscore_support
    prec, rec, f1, _ = precision_recall_fscore_support(y, y_pred, labels=CLASS_LABELS, zero_division=0)
    x = np.arange(len(CLASS_LABELS))
    w = 0.25
    ax4.bar(x - w, prec, w, label='Precision', color='#3498db', edgecolor='none')
    ax4.bar(x,     rec,  w, label='Recall',    color='#e67e22', edgecolor='none')
    ax4.bar(x + w, f1,   w, label='F1',        color='#2ecc71', edgecolor='none')
    ax4.set_xticks(x)
    ax4.set_xticklabels(["Ball", "Inner\nRace", "Normal", "Outer\nRace"], color='white', fontsize=10)
    ax4.set_ylim(0, 1.18)
    ax4.set_ylabel('Score', color='white', fontsize=11)
    ax4.set_title('Per-Class Metrics', color='white', fontsize=14, fontweight='bold', pad=10)
    ax4.set_facecolor('#161b22')
    ax4.tick_params(colors='white')
    ax4.legend(facecolor='#222', edgecolor='#555', labelcolor='white', fontsize=9, loc='lower right')
    ax4.spines['top'].set_visible(False)
    ax4.spines['right'].set_visible(False)
    for s in ['bottom', 'left']:
        ax4.spines[s].set_edgecolor('#444')

    # ── (E) Summary Cards ────────────────────
    overall_acc = accuracy_score(y, y_pred)
    macro_f1    = f1_score(y, y_pred, average='macro', zero_division=0)
    best_feat_idx = np.argmax(model.feature_importances_) if hasattr(model, 'feature_importances_') else 0
    cards = [
        ("Overall Accuracy", f"{overall_acc:.1%}", "#2ecc71"),
        ("Macro F1 Score",   f"{macro_f1:.1%}",    "#3498db"),
        ("Top Feature",      FEATURE_LABELS[best_feat_idx].replace(" ", "\n"), "#e67e22"),
        ("Total Samples",    f"{X.shape[0]} / {len(CLASS_LABELS)} classes", "#9b59b6"),
    ]
    for i, (title, val, col) in enumerate(cards):
        ax_c = fig.add_axes([0.05 + i * 0.237, 0.06, 0.20, 0.11])
        ax_c.set_facecolor(col + '22')
        ax_c.set_xlim(0, 1)
        ax_c.set_ylim(0, 1)
        for s in ax_c.spines.values():
            s.set_edgecolor(col)
            s.set_linewidth(2)
        ax_c.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        ax_c.text(0.5, 0.68, val,   ha='center', va='center', fontsize=16, fontweight='bold', color=col)
        ax_c.text(0.5, 0.22, title, ha='center', va='center', fontsize=9,  color='#cccccc')

    plt.savefig(save_path, dpi=150, bbox_inches='tight',
                facecolor='#0d1117', edgecolor='none')
    print(f"  Plot saved → {save_path}")


# ─────────────────────────────────────────────
# 7. PREDICT NEW SAMPLE (Inference Demo)
# ─────────────────────────────────────────────

def predict_new_sample(model, scaler, needs_scaling,
                        envelope_energy, kurtosis, ball_3rd,
                        inner_160hz, outer_107hz, rot_30hz):
    """
    Call this to classify a new, unseen bearing sample.

    Example:
        predict_new_sample(model, scaler, False,
                           envelope_energy=0.19,
                           kurtosis=5.5,
                           ball_3rd=0.12,
                           inner_160hz=1.0,
                           outer_107hz=0.03,
                           rot_30hz=0.10)
    """
    sample = np.array([[envelope_energy, kurtosis, ball_3rd,
                        inner_160hz, outer_107hz, rot_30hz]])
    if needs_scaling:
        sample = scaler.transform(sample)
    prediction = model.predict(sample)[0]
    if hasattr(model, 'predict_proba'):
        proba = model.predict_proba(sample)[0]
        classes = model.classes_
        print(f"\n  Prediction: {prediction}")
        print(f"  Confidence scores:")
        for cls, p in zip(classes, proba):
            print(f"    {cls:<12s}: {p:.1%}")
    else:
        print(f"\n  Prediction: {prediction}")
    return prediction


# ─────────────────────────────────────────────
# 8. MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":

    print("\n" + "=" * 55)
    print("  BEARING FAULT DIAGNOSIS — CWRU DATASET")
    print("=" * 55 + "\n")

    # Step 1: Load data
    X, y, df = load_data()

    # Step 2: Train & compare all models
    results, scaler, best_name = evaluate_all_models(X, y)

    # Step 3: Detailed report for best model
    y_pred, cm, trained_model = detailed_report(X, y, results, scaler, best_name)

    # Step 4: Visualize everything
    plot_results(X, y, y_pred, cm, trained_model, results, best_name,
                 save_path="bearing_fault_results.png")

    # Step 5: Demo — predict a new sample
    print("\n" + "=" * 55)
    print("  DEMO: Predicting a new bearing sample")
    print("=" * 55)
    needs_scaling = results[best_name]["needs_scaling"]
    predict_new_sample(
        trained_model, scaler, needs_scaling,
        envelope_energy=0.19,
        kurtosis=5.5,
        ball_3rd=0.12,
        inner_160hz=1.0,
        outer_107hz=0.03,
        rot_30hz=0.10
    )

    print("\n  Done! Check bearing_fault_results.png for the full report.\n")
