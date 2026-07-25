"""
CardioSense — ECG Arrhythmia Detection Dashboard
==================================================
An interactive clinical-grade dashboard applying the Proximity Forest
algorithm (Lucas et al., 2019) to cardiac arrhythmia detection.

Metrics collected and displayed:
    - Accuracy
    - Precision (per class and weighted)
    - Recall (per class and weighted)
    - F1-Score (per class and weighted)
    - Confusion Matrix
    - Prediction Confidence (predict_proba)
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="CardioSense | ECG Arrhythmia Detection",
    page_icon="❤",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .hero-title {
        font-size: 2.6rem;
        font-weight: 700;
        background: linear-gradient(90deg, #4C9BE8, #68D391);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    .hero-sub {
        color: #A0AEC0;
        font-size: 1rem;
        margin-top: 4px;
        margin-bottom: 24px;
    }
    .metric-card {
        background: linear-gradient(135deg, #1C2333, #2D3748);
        border: 1px solid #2D3748;
        border-radius: 12px;
        padding: 18px 20px;
        text-align: center;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #4C9BE8;
    }
    .metric-value-green { color: #68D391; }
    .metric-value-orange { color: #F6AD55; }
    .metric-value-red { color: #FC8181; }
    .metric-label {
        font-size: 0.78rem;
        color: #A0AEC0;
        margin-top: 4px;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .prediction-box-normal {
        background: linear-gradient(135deg, #1A3A2A, #22543D);
        border: 2px solid #38A169;
        border-radius: 16px;
        padding: 28px;
        text-align: center;
    }
    .prediction-box-abnormal {
        background: linear-gradient(135deg, #3A1A1A, #742A2A);
        border: 2px solid #FC8181;
        border-radius: 16px;
        padding: 28px;
        text-align: center;
    }
    .prediction-label {
        font-size: 1.8rem;
        font-weight: 700;
        margin-bottom: 8px;
    }
    .prediction-normal { color: #68D391; }
    .prediction-abnormal { color: #FC8181; }
    .confidence-bar-container {
        background: #2D3748;
        border-radius: 20px;
        height: 12px;
        margin: 10px 0;
        overflow: hidden;
    }
    .section-header {
        border-left: 4px solid #4C9BE8;
        padding-left: 12px;
        margin: 28px 0 16px 0;
        font-size: 1.1rem;
        font-weight: 600;
    }
    .upload-zone {
        border: 2px dashed #4C9BE8;
        border-radius: 12px;
        padding: 24px;
        text-align: center;
        background: #1C2333;
        color: #A0AEC0;
    }
    div[data-testid="stSidebarContent"] { background-color: #1C2333; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Dataset configuration
# ---------------------------------------------------------------------------
DATASETS = {
    "ECG200": {
        "clinical_task": "Normal Heartbeat vs. Myocardial Infarction",
        "description": "Each sample is a single 96-step ECG cycle. The task is to distinguish a **normal heartbeat** from one caused by **Myocardial Infarction** (heart attack).",
        "classes": {"-1": "Normal", "1": "Myocardial Infarction"},
        "class_colors": {"-1": "#68D391", "1": "#FC8181"},
        "normal_class": "-1",
        "series_length": 96,
        "accuracy_pf": 0.8900, "accuracy_dtw": 0.7700,
        "accuracy_euc": 0.8800, "accuracy_rf": 0.8100,
        "clinical_note": "Myocardial Infarction causes ST-segment elevation and Q-wave changes detectable in waveform shape.",
    },
    "TwoLeadECG": {
        "clinical_task": "Two-Lead Patient Rhythm Classification",
        "description": "Classifies the difference signal between two ECG leads, distinguishing between **two patients' cardiac rhythm patterns**.",
        "classes": {"1": "Patient A", "2": "Patient B"},
        "class_colors": {"1": "#4C9BE8", "2": "#F6AD55"},
        "normal_class": "1",
        "series_length": 82,
        "accuracy_pf": 0.9824, "accuracy_dtw": 0.9043,
        "accuracy_euc": 0.7471, "accuracy_rf": 0.7120,
        "clinical_note": "Shape-based measures capture inter-patient rhythm differences where Euclidean distance fails by 23.5%.",
    },
    "ECGFiveDays": {
        "clinical_task": "Intra-Patient Session Classification",
        "description": "ECG recordings from **one patient taken 5 days apart**. Tests robustness of temporal pattern recognition across recording sessions.",
        "classes": {"1": "Day 1", "2": "Day 6"},
        "class_colors": {"1": "#4C9BE8", "2": "#B794F4"},
        "normal_class": "1",
        "series_length": 136,
        "accuracy_pf": 0.8525, "accuracy_dtw": 0.7677,
        "accuracy_euc": 0.7967, "accuracy_rf": 0.7700,
        "clinical_note": "Intra-patient ECG variability across days tests the temporal robustness of distance-based classifiers.",
    },
}

# ---------------------------------------------------------------------------
# Cached resource loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_aeon():
    from aeon.classification.distance_based import ProximityForest
    from aeon.datasets import load_classification
    return ProximityForest, load_classification


@st.cache_resource(show_spinner=False)
def get_dataset(name):
    _, load_classification = get_aeon()
    X_train, y_train = load_classification(name, split="train")
    X_test, y_test = load_classification(name, split="test")
    return X_train, y_train, X_test, y_test


@st.cache_resource(show_spinner=False)
def get_trained_model(name):
    ProximityForest, _ = get_aeon()
    X_train, y_train, _, _ = get_dataset(name)
    clf = ProximityForest(n_trees=20, n_splitters=5, random_state=42)
    clf.fit(X_train, y_train)
    return clf


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------
FIG_BG = "#0E1117"
AX_BG = "#1C2333"
GRID_COLOR = "#2D3748"
TEXT_COLOR = "#A0AEC0"


def styled_fig(figsize):
    fig, ax = plt.subplots(figsize=figsize, facecolor=FIG_BG)
    ax.set_facecolor(AX_BG)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_COLOR)
    ax.tick_params(colors=TEXT_COLOR)
    ax.grid(True, alpha=0.15, color=GRID_COLOR)
    return fig, ax


def plot_waveform(signal, label, color, title="ECG Waveform"):
    fig, ax = styled_fig((9, 2.8))
    ax.plot(signal, color=color, linewidth=2.0)
    ax.fill_between(range(len(signal)), signal, alpha=0.08, color=color)
    ax.set_xlabel("Time Step", color=TEXT_COLOR, fontsize=9)
    ax.set_ylabel("Amplitude (z-norm)", color=TEXT_COLOR, fontsize=9)
    ax.set_title(f"{title} — {label}", color="#FAFAFA", fontsize=11, pad=8)
    fig.patch.set_facecolor(FIG_BG)
    plt.tight_layout()
    return fig


def plot_multi_waveforms(X, y, class_map, class_colors, n=3):
    classes = np.unique(y)
    fig, axes = plt.subplots(len(classes), 1,
                              figsize=(9, 2.8 * len(classes)), facecolor=FIG_BG)
    if len(classes) == 1:
        axes = [axes]
    for ax, cls in zip(axes, classes):
        idxs = np.where(y == cls)[0][:n]
        color = class_colors.get(str(cls), "#4C9BE8")
        label = class_map.get(str(cls), str(cls))
        for i, idx in enumerate(idxs):
            ax.plot(X[idx, 0, :], color=color, alpha=0.85 - i * 0.2,
                    linewidth=1.6, label=f"Sample {i+1}" if i == 0 else "")
        ax.set_facecolor(AX_BG)
        ax.set_title(f"Class: {label}", color="#FAFAFA", fontsize=10, pad=6)
        ax.set_xlabel("Time Step", color=TEXT_COLOR, fontsize=9)
        ax.set_ylabel("Amplitude", color=TEXT_COLOR, fontsize=9)
        ax.tick_params(colors=TEXT_COLOR)
        for spine in ax.spines.values():
            spine.set_edgecolor(GRID_COLOR)
        ax.grid(True, alpha=0.12, color=GRID_COLOR)
    fig.suptitle("ECG Sample Waveforms by Class", color="#FAFAFA", fontsize=12, y=1.01)
    fig.patch.set_facecolor(FIG_BG)
    plt.tight_layout()
    return fig


def plot_cm(cm, labels):
    fig, ax = plt.subplots(figsize=(4.5, 3.8), facecolor=FIG_BG)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax,
                linewidths=0.5, cbar_kws={"shrink": 0.75})
    ax.set_xlabel("Predicted", color=TEXT_COLOR)
    ax.set_ylabel("Actual", color=TEXT_COLOR)
    ax.set_title("Confusion Matrix", color="#FAFAFA", pad=10)
    ax.tick_params(colors=TEXT_COLOR)
    ax.set_facecolor(AX_BG)
    fig.patch.set_facecolor(FIG_BG)
    plt.tight_layout()
    return fig


def plot_accuracy_bars(info):
    names = ["Proximity Forest", "KNN-DTW", "1-NN Euclidean", "Random Forest"]
    vals = [info["accuracy_pf"], info["accuracy_dtw"],
            info["accuracy_euc"], info["accuracy_rf"]]
    colors = ["#4C9BE8", "#68D391", "#F6AD55", "#FC8181"]

    fig, ax = styled_fig((7, 3.2))
    bars = ax.bar(names, [v * 100 for v in vals], color=colors,
                  edgecolor=GRID_COLOR, linewidth=0.6)
    ax.set_ylabel("Accuracy (%)", color=TEXT_COLOR)
    ax.set_ylim(0, 115)
    ax.set_xticklabels(names, rotation=15, ha="right", fontsize=9)
    ax.set_title("Classifier Accuracy Comparison", color="#FAFAFA", pad=10)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
                f"{val*100:.1f}%", ha="center", va="bottom",
                color="#FAFAFA", fontsize=9, fontweight="bold")
    fig.patch.set_facecolor(FIG_BG)
    plt.tight_layout()
    return fig


def metric_card(value, label, color_class=""):
    return f"""
    <div class="metric-card">
        <div class="metric-value {color_class}">{value}</div>
        <div class="metric-label">{label}</div>
    </div>"""


# ===========================================================================
# SIDEBAR
# ===========================================================================
with st.sidebar:
    st.markdown("## CardioSense")
    st.markdown("*ECG Arrhythmia Detection*")
    st.caption("Proximity Forest | Lucas et al., 2019")
    st.markdown("---")
    page = st.radio("Navigation", [
        "Home",
        "Dataset Explorer",
        "Model Performance",
        "Live Prediction",
    ], label_visibility="collapsed")
    st.markdown("---")
    st.markdown("**Links**")
    st.markdown(
        "[Research Paper](https://arxiv.org/abs/1808.10594)  \n"
        "[GitHub Repository](https://github.com/manaskng/proximity-forest)  \n"
        "[UCR Archive](https://timeseriesclassification.com)"
    )
    st.markdown("---")
    st.caption("Built with `aeon` · `scikit-learn` · `streamlit`")


# ===========================================================================
# PAGE 1 — HOME
# ===========================================================================
if page == "Home":
    st.markdown('<div class="hero-title">CardioSense</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-sub">ECG Arrhythmia Detection using Proximity Forest — Lucas et al. (2019)</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    Cardiac arrhythmia is an irregular heartbeat pattern and a leading cause of stroke and sudden cardiac death.
    An **ECG (electrocardiogram)** captures this as a time-series waveform. The challenge is to automatically
    classify the waveform as **normal or abnormal** — a problem standard ML models solve poorly because they
    ignore the temporal shape of the signal.

    **Proximity Forest** solves this by measuring the **geometric shape similarity** between waveforms using
    11 temporal distance measures (DTW, LCSS, MSM, ERP, TWE, and more) — analogous to how a cardiologist
    reads the morphology of a heartbeat visually.
    """)

    st.markdown("---")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(metric_card("93.63%", "Average Accuracy"), unsafe_allow_html=True)
    with c2:
        st.markdown(metric_card("98.24%", "Best ECG Accuracy", "metric-value-green"), unsafe_allow_html=True)
    with c3:
        st.markdown(metric_card("+6%", "Over KNN-DTW Baseline", "metric-value-orange"), unsafe_allow_html=True)
    with c4:
        st.markdown(metric_card("4 / 7", "Dataset Wins", "metric-value-green"), unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<div class="section-header">ECG Benchmark Results</div>', unsafe_allow_html=True)

    results_df = pd.DataFrame({
        "Dataset": ["ECG200", "TwoLeadECG", "ECGFiveDays"],
        "Clinical Task": ["Normal vs. Myocardial Infarction",
                          "Two-lead patient rhythm", "Intra-patient session"],
        "Proximity Forest": ["89.00%", "98.24%", "85.25%"],
        "KNN-DTW": ["77.00%", "90.43%", "76.77%"],
        "1-NN Euclidean": ["88.00%", "74.71%", "79.67%"],
        "Random Forest": ["81.00%", "71.20%", "77.00%"],
    })
    st.dataframe(results_df, use_container_width=True, hide_index=True)

    st.info(
        "On **TwoLeadECG**, Proximity Forest achieves **98.24%** while 1-NN Euclidean reaches only **74.71%** "
        "— a 23.5-point gap. Temporal shape-based distance measures are critical for ECG classification.",
        icon="ℹ️"
    )

    st.markdown("---")
    st.markdown('<div class="section-header">How It Works</div>', unsafe_allow_html=True)
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Standard ML — Fails on ECG**")
        st.code("""# Flatten → lose temporal order
X_flat = X.reshape(n, -1)  # (n, 96)
rf = RandomForestClassifier()
rf.fit(X_flat, y)
# PROBLEM: t=5 and t=6 treated as independent features
# Waveform shape is completely lost""", language="python")
    with col_b:
        st.markdown("**Proximity Forest — Correct for ECG**")
        st.code("""# Use raw waveform shape directly
clf = ProximityForest(n_trees=20, n_splitters=5)
clf.fit(X_train, y_train)  # shape: (n, 1, 96)
proba = clf.predict_proba(X_test)
# Preserved: DTW shape alignment, morphology""", language="python")

    st.markdown("---")
    st.markdown('<div class="section-header">Quick Test: Classify Your ECG</div>', unsafe_allow_html=True)
    st.markdown("Try Proximity Forest right now by uploading an ECG time-series.")

    quick_dataset = st.selectbox("Select Model for Inference", list(DATASETS.keys()), key="home_select")
    q_info = DATASETS[quick_dataset]
    q_len = q_info["series_length"]

    with st.spinner(f"Loading {quick_dataset} model..."):
        try:
            q_clf = get_trained_model(quick_dataset)
            _, _, q_X_test, _ = get_dataset(quick_dataset)
            
            q_sample = q_X_test[0, 0, :]
            q_df = pd.DataFrame([q_sample])
            q_csv = q_df.to_csv(index=False, header=False).encode()
            
            col_dl, col_up = st.columns([1, 2])
            with col_dl:
                st.download_button(
                    label=f"Download Example ECG ({q_len} steps)",
                    data=q_csv,
                    file_name=f"{quick_dataset}_example.csv",
                    mime="text/csv",
                    key="home_dl"
                )
            with col_up:
                q_uploaded = st.file_uploader(
                    f"Upload CSV (exactly {q_len} values)",
                    type=["csv"],
                    key="home_up"
                )
                
            if q_uploaded is not None:
                df_up = pd.read_csv(q_uploaded, header=None)
                if df_up.shape[1] != q_len:
                    st.error(f"Error: Expected {q_len} values per row, got {df_up.shape[1]}.")
                else:
                    X_up = df_up.values[:, np.newaxis, :]
                    preds = q_clf.predict(X_up)
                    probas = q_clf.predict_proba(X_up)
                    
                    for i, (pred, proba_row) in enumerate(zip(preds, probas)):
                        pred_name = q_info["classes"].get(str(pred), str(pred))
                        confidence = proba_row[list(q_clf.classes_).index(pred)]
                        is_normal = str(pred) == q_info["normal_class"]
                        
                        color = "#68D391" if is_normal else "#FC8181"
                        st.success(f"**Prediction:** {pred_name} (Confidence: {confidence*100:.1f}%)")
                        st.pyplot(plot_waveform(X_up[i, 0, :], pred_name, color, "Uploaded ECG"), use_container_width=True)

        except Exception as e:
            st.error(f"Error: {e}")


# ===========================================================================
# PAGE 2 — DATASET EXPLORER
# ===========================================================================
elif page == "Dataset Explorer":
    st.markdown("# Dataset Explorer")
    st.markdown("Visualize the ECG time-series datasets used in this study.")
    st.markdown("---")

    selected = st.selectbox("Select Dataset", list(DATASETS.keys()),
                            format_func=lambda x: f"{x} — {DATASETS[x]['clinical_task']}")
    info = DATASETS[selected]

    st.markdown(f"**Clinical Task:** {info['description']}")
    st.info(info["clinical_note"], icon="ℹ️")

    with st.spinner(f"Loading {selected}..."):
        try:
            X_train, y_train, X_test, y_test = get_dataset(selected)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Train Samples", X_train.shape[0])
            c2.metric("Test Samples", X_test.shape[0])
            c3.metric("Series Length", X_train.shape[2])
            c4.metric("Classes", len(np.unique(y_train)))

            st.markdown("---")
            col_l, col_r = st.columns([3, 2])
            with col_l:
                st.markdown("**Sample Waveforms by Class**")
                fig = plot_multi_waveforms(X_train, y_train,
                                           info["classes"], info["class_colors"])
                st.pyplot(fig, use_container_width=True)
            with col_r:
                st.markdown("**Class Distribution (Training Set)**")
                classes, counts = np.unique(y_train, return_counts=True)
                labels = [info["classes"].get(str(c), str(c)) for c in classes]
                colors = [info["class_colors"].get(str(c), "#4C9BE8") for c in classes]
                fig2, ax2 = styled_fig((5, 2.8))
                ax2.bar(labels, counts, color=colors, edgecolor=GRID_COLOR, linewidth=0.7)
                ax2.set_ylabel("Count", color=TEXT_COLOR)
                ax2.set_title("Class Distribution", color="#FAFAFA", pad=8)
                fig2.patch.set_facecolor(FIG_BG)
                plt.tight_layout()
                st.pyplot(fig2, use_container_width=True)

                st.markdown("**Classifier Comparison**")
                st.pyplot(plot_accuracy_bars(info), use_container_width=True)
        except Exception as e:
            st.error(f"Could not load {selected}: {e}")


# ===========================================================================
# PAGE 3 — MODEL PERFORMANCE
# ===========================================================================
elif page == "Model Performance":
    st.markdown("# Model Performance")
    st.markdown("Full evaluation metrics: Accuracy, Precision, Recall, F1, and Confusion Matrix.")
    st.markdown("---")

    selected = st.selectbox("Select Dataset", list(DATASETS.keys()),
                            format_func=lambda x: f"{x} — {DATASETS[x]['clinical_task']}")
    info = DATASETS[selected]

    with st.spinner(f"Loading model and evaluating on {selected} test set..."):
        try:
            X_train, y_train, X_test, y_test = get_dataset(selected)
            clf = get_trained_model(selected)
            y_pred = clf.predict(X_test)

            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
            rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
            f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

            st.markdown('<div class="section-header">Overall Metrics — Proximity Forest</div>',
                        unsafe_allow_html=True)
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.markdown(metric_card(f"{acc*100:.2f}%", "Accuracy"), unsafe_allow_html=True)
            with c2:
                st.markdown(metric_card(f"{prec*100:.2f}%", "Precision (Weighted)",
                                        "metric-value-green"), unsafe_allow_html=True)
            with c3:
                st.markdown(metric_card(f"{rec*100:.2f}%", "Recall (Weighted)",
                                        "metric-value-orange"), unsafe_allow_html=True)
            with c4:
                st.markdown(metric_card(f"{f1*100:.2f}%", "F1-Score (Weighted)",
                                        "metric-value-green"), unsafe_allow_html=True)

            st.markdown("---")
            col_cm, col_rep = st.columns([1, 2])
            with col_cm:
                st.markdown("**Confusion Matrix**")
                class_labels = [info["classes"].get(str(c), str(c))
                                 for c in sorted(np.unique(y_test))]
                cm = confusion_matrix(y_test, y_pred)
                st.pyplot(plot_cm(cm, class_labels), use_container_width=True)

            with col_rep:
                st.markdown("**Per-Class Classification Report**")
                report_dict = classification_report(
                    y_test, y_pred,
                    target_names=class_labels,
                    output_dict=True,
                    zero_division=0
                )
                report_rows = []
                for cls in class_labels:
                    if cls in report_dict:
                        r = report_dict[cls]
                        report_rows.append({
                            "Class": cls,
                            "Precision": f"{r['precision']*100:.2f}%",
                            "Recall": f"{r['recall']*100:.2f}%",
                            "F1-Score": f"{r['f1-score']*100:.2f}%",
                            "Support": int(r["support"]),
                        })
                st.dataframe(pd.DataFrame(report_rows), use_container_width=True,
                             hide_index=True)

                st.markdown("**Accuracy vs. Baselines**")
                st.pyplot(plot_accuracy_bars(info), use_container_width=True)

        except Exception as e:
            st.error(f"Error during evaluation: {e}")


# ===========================================================================
# PAGE 4 — LIVE PREDICTION
# ===========================================================================
elif page == "Live Prediction":
    st.markdown("# Live Prediction")
    st.markdown(
        "Classify an ECG signal and receive a prediction with confidence score, "
        "waveform visualization, and full model metrics."
    )
    st.markdown("---")

    selected = st.selectbox("Select Dataset", list(DATASETS.keys()),
                            format_func=lambda x: f"{x} — {DATASETS[x]['clinical_task']}")
    info = DATASETS[selected]
    series_len = info["series_length"]

    tab1, tab2 = st.tabs(["Random Test Sample", "Upload Your Own ECG (.csv)"])

    with st.spinner(f"Loading model for {selected}..."):
        try:
            X_train, y_train, X_test, y_test = get_dataset(selected)
            clf = get_trained_model(selected)
            model_ready = True
        except Exception as e:
            st.error(f"Model loading failed: {e}")
            model_ready = False

    if model_ready:
        # --- TAB 1: RANDOM TEST SAMPLE ---
        with tab1:
            st.markdown(f"**Dataset:** {selected} — {info['clinical_task']}")
            if st.button("Classify a Random ECG Sample", type="primary",
                         use_container_width=True, key="random_btn"):
                idx = np.random.randint(0, len(X_test))
                sample = X_test[idx:idx+1]
                true_label = y_test[idx]
                true_name = info["classes"].get(str(true_label), str(true_label))
                color = info["class_colors"].get(str(true_label), "#4C9BE8")

                pred_label = clf.predict(sample)[0]
                pred_name = info["classes"].get(str(pred_label), str(pred_label))
                proba = clf.predict_proba(sample)[0]
                classes_order = clf.classes_
                pred_idx = list(classes_order).index(pred_label)
                confidence = proba[pred_idx]
                correct = str(true_label) == str(pred_label)

                st.markdown("---")
                col_wave, col_result = st.columns([3, 2])

                with col_wave:
                    st.markdown("**ECG Waveform**")
                    st.pyplot(
                        plot_waveform(sample[0, 0, :], true_name, color),
                        use_container_width=True
                    )

                with col_result:
                    is_normal = str(pred_label) == info["normal_class"]
                    if is_normal:
                        box_class = "prediction-box-normal"
                        label_class = "prediction-normal"
                        icon = "✓"
                    else:
                        box_class = "prediction-box-abnormal"
                        label_class = "prediction-abnormal"
                        icon = "!"

                    st.markdown(f"""
                    <div class="{box_class}">
                        <div style="font-size:2.5rem">{icon}</div>
                        <div class="prediction-label {label_class}">{pred_name}</div>
                        <div style="color:#A0AEC0; font-size:0.9rem">Predicted Class</div>
                    </div>""", unsafe_allow_html=True)

                    st.markdown("")
                    cc1, cc2 = st.columns(2)
                    with cc1:
                        st.metric("True Class", true_name)
                    with cc2:
                        result_str = "CORRECT" if correct else "INCORRECT"
                        st.metric("Result", result_str)

                    st.markdown(f"**Prediction Confidence**")
                    st.progress(float(confidence))
                    st.markdown(f"<div style='text-align:center; font-size:1.4rem; font-weight:700; color:#4C9BE8'>{confidence*100:.1f}%</div>",
                                unsafe_allow_html=True)

                st.markdown("---")
                st.markdown("**Full Test Set Metrics — Proximity Forest**")
                y_pred_all = clf.predict(X_test)
                proba_all = clf.predict_proba(X_test)
                acc = accuracy_score(y_test, y_pred_all)
                prec = precision_score(y_test, y_pred_all, average="weighted", zero_division=0)
                rec = recall_score(y_test, y_pred_all, average="weighted", zero_division=0)
                f1 = f1_score(y_test, y_pred_all, average="weighted", zero_division=0)

                m1, m2, m3, m4 = st.columns(4)
                with m1:
                    st.markdown(metric_card(f"{acc*100:.2f}%", "Accuracy"), unsafe_allow_html=True)
                with m2:
                    st.markdown(metric_card(f"{prec*100:.2f}%", "Precision", "metric-value-green"),
                                unsafe_allow_html=True)
                with m3:
                    st.markdown(metric_card(f"{rec*100:.2f}%", "Recall", "metric-value-orange"),
                                unsafe_allow_html=True)
                with m4:
                    st.markdown(metric_card(f"{f1*100:.2f}%", "F1-Score", "metric-value-green"),
                                unsafe_allow_html=True)

                class_labels = [info["classes"].get(str(c), str(c))
                                 for c in sorted(np.unique(y_test))]
                col_cm, col_cr = st.columns([1, 2])
                with col_cm:
                    st.markdown("**Confusion Matrix**")
                    cm = confusion_matrix(y_test, y_pred_all)
                    st.pyplot(plot_cm(cm, class_labels), use_container_width=True)
                with col_cr:
                    st.markdown("**Per-Class Report**")
                    report_dict = classification_report(
                        y_test, y_pred_all, target_names=class_labels,
                        output_dict=True, zero_division=0
                    )
                    rows = []
                    for cls in class_labels:
                        if cls in report_dict:
                            r = report_dict[cls]
                            rows.append({
                                "Class": cls,
                                "Precision": f"{r['precision']*100:.2f}%",
                                "Recall": f"{r['recall']*100:.2f}%",
                                "F1-Score": f"{r['f1-score']*100:.2f}%",
                                "Support": int(r["support"]),
                            })
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        # --- TAB 2: UPLOAD CSV ---
        with tab2:
            st.markdown(f"""
            Upload a CSV file containing one or more ECG time-series samples.
            Each **row** should be one sample with exactly **{series_len} comma-separated values**
            representing the amplitude at each time step (z-normalized).
            """)

            sample_data = X_test[0, 0, :]
            sample_df = pd.DataFrame([sample_data])
            csv_bytes = sample_df.to_csv(index=False, header=False).encode()
            st.download_button(
                label=f"Download Example ECG CSV ({series_len} values)",
                data=csv_bytes,
                file_name=f"{selected}_example.csv",
                mime="text/csv",
            )

            uploaded = st.file_uploader(
                f"Upload ECG CSV ({series_len} columns per row)",
                type=["csv"],
                key="ecg_upload"
            )

            if uploaded is not None:
                try:
                    df_up = pd.read_csv(uploaded, header=None)
                    if df_up.shape[1] != series_len:
                        st.error(
                            f"Incorrect number of columns. Expected {series_len}, got {df_up.shape[1]}. "
                            f"Please download the example CSV above for the correct format."
                        )
                    else:
                        X_up = df_up.values[:, np.newaxis, :]  # (n, 1, series_len)
                        preds = clf.predict(X_up)
                        probas = clf.predict_proba(X_up)
                        classes_order = clf.classes_

                        st.success(f"Classified {len(preds)} sample(s).", icon="✓")
                        st.markdown("---")

                        for i, (pred, proba_row) in enumerate(zip(preds, probas)):
                            pred_name = info["classes"].get(str(pred), str(pred))
                            pred_idx = list(classes_order).index(pred)
                            confidence = proba_row[pred_idx]
                            is_normal = str(pred) == info["normal_class"]

                            with st.expander(f"Sample {i+1} — Prediction: **{pred_name}** ({confidence*100:.1f}% confidence)",
                                             expanded=(i == 0)):
                                col_w, col_r = st.columns([3, 2])
                                with col_w:
                                    color = "#68D391" if is_normal else "#FC8181"
                                    st.pyplot(
                                        plot_waveform(X_up[i, 0, :], pred_name, color,
                                                      f"Sample {i+1}"),
                                        use_container_width=True
                                    )
                                with col_r:
                                    box_class = "prediction-box-normal" if is_normal else "prediction-box-abnormal"
                                    label_class = "prediction-normal" if is_normal else "prediction-abnormal"
                                    icon = "✓" if is_normal else "!"
                                    st.markdown(f"""
                                    <div class="{box_class}">
                                        <div style="font-size:2rem">{icon}</div>
                                        <div class="prediction-label {label_class}">{pred_name}</div>
                                        <div style="color:#A0AEC0; font-size:0.85rem">Predicted Class</div>
                                    </div>""", unsafe_allow_html=True)
                                    st.markdown("")
                                    st.markdown("**Confidence**")
                                    st.progress(float(confidence))
                                    st.markdown(
                                        f"<div style='text-align:center;font-size:1.4rem;font-weight:700;color:#4C9BE8'>{confidence*100:.1f}%</div>",
                                        unsafe_allow_html=True
                                    )

                except Exception as e:
                    st.error(f"Error processing file: {e}")
