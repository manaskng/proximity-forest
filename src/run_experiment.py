"""
Proximity Forest Benchmark Experiment
======================================
Evaluates the Proximity Forest classifier (Lucas et al., 2019) against
baseline classifiers across multiple UCR Time Series Archive datasets.

Classifiers compared:
    - Proximity Forest (distance-based ensemble)
    - KNN with Dynamic Time Warping (k=1, DTW distance)
    - 1-NN Euclidean (simplest time-series baseline)
    - Random Forest (non-time-series baseline using flattened features)

Outputs:
    - results/full_results.csv
    - results/dataset_summary.csv
    - results/model_evaluation.txt
    - results/accuracy_comparison.png
    - results/eda/*.png
    - results/confusion_matrices/*.png
"""

import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Dependency checks
# ---------------------------------------------------------------------------
try:
    from aeon.classification.distance_based import ProximityForest
    from aeon.classification.distance_based import KNeighborsTimeSeriesClassifier
    from aeon.datasets import load_classification
except ImportError:
    print(
        "Error: Required library 'aeon' is not installed.\n"
        "Install it with: pip install aeon\n"
    )
    sys.exit(1)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
EDA_DIR = os.path.join(RESULTS_DIR, "eda")
CM_DIR = os.path.join(RESULTS_DIR, "confusion_matrices")

# Datasets selected to cover diverse application domains.
# All are small enough to train in a reasonable time on a local machine.
DATASETS = [
    ("ECG200", "Medical / ECG"),
    ("ECGFiveDays", "Medical / ECG"),
    ("GunPoint", "Motion Capture"),
    ("ItalyPowerDemand", "Sensor / Power"),
    ("SonyAIBORobotSurface1", "Sensor / Robot"),
    ("TwoLeadECG", "Medical / ECG"),
    ("MoteStrain", "Sensor"),
    ("Coffee", "Spectral"),
]

# Proximity Forest hyperparameters
PF_N_TREES = 20
PF_N_SPLITTERS = 5
RANDOM_STATE = 42

# Plot styling
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
})


# ===========================================================================
# Helper functions
# ===========================================================================

def ensure_dirs():
    """Create output directories if they do not exist."""
    for d in [RESULTS_DIR, EDA_DIR, CM_DIR]:
        os.makedirs(d, exist_ok=True)


def load_dataset(name):
    """
    Load a UCR dataset via aeon.

    Note on data pre-processing:
        The UCR Time Series Classification Archive provides datasets that are
        already z-normalized and cleaned. This standardization is intentional:
        it isolates the performance of the classification algorithm from
        variation caused by differing data-cleaning pipelines.

        In a production environment, raw time-series data would first require:
        1. Missing-value imputation (e.g., linear interpolation, forward-fill).
        2. Outlier detection and removal.
        3. Noise smoothing (e.g., moving average, Savitzky-Golay filter).
        4. Z-score normalization to ensure amplitude invariance.
    """
    X_train, y_train = load_classification(name, split="train")
    X_test, y_test = load_classification(name, split="test")
    return X_train, y_train, X_test, y_test


# ===========================================================================
# Exploratory Data Analysis
# ===========================================================================

def run_eda(name, domain, X_train, y_train):
    """Generate and save EDA plots for a single dataset."""

    classes = np.unique(y_train)

    # --- Sample waveforms per class ---
    fig, axes = plt.subplots(
        1, len(classes), figsize=(5 * len(classes), 3.5), sharey=True
    )
    if len(classes) == 1:
        axes = [axes]
    for ax, cls in zip(axes, classes):
        mask = y_train == cls
        # Plot up to 5 sample time-series for this class
        for i, idx in enumerate(np.where(mask)[0][:5]):
            ax.plot(X_train[idx, 0, :], alpha=0.7, linewidth=0.9)
        ax.set_title(f"Class {cls}")
        ax.set_xlabel("Time Step")
        if ax == axes[0]:
            ax.set_ylabel("Amplitude")
    fig.suptitle(f"{name} -- Sample Waveforms ({domain})", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_DIR, f"{name}_waveforms.png"))
    plt.close(fig)

    # --- Class distribution ---
    fig, ax = plt.subplots(figsize=(4, 3))
    unique, counts = np.unique(y_train, return_counts=True)
    ax.bar(unique, counts, color="#4C72B0", edgecolor="black", linewidth=0.5)
    ax.set_xlabel("Class")
    ax.set_ylabel("Count")
    ax.set_title(f"{name} -- Training Class Distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_DIR, f"{name}_class_distribution.png"))
    plt.close(fig)


def build_dataset_summary(datasets_info):
    """Build a summary table of all datasets."""
    rows = []
    for name, domain, X_train, y_train, X_test, y_test in datasets_info:
        rows.append({
            "Dataset": name,
            "Domain": domain,
            "Train Samples": X_train.shape[0],
            "Test Samples": X_test.shape[0],
            "Series Length": X_train.shape[2],
            "Num Classes": len(np.unique(y_train)),
        })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, "dataset_summary.csv"), index=False)
    return df


# ===========================================================================
# Model training and evaluation
# ===========================================================================

def get_classifiers():
    """
    Instantiate the classifiers to be compared.

    Proximity Forest:
        An ensemble of proximity trees that use randomized distance measures
        (including DTW, ERP, LCSS, MSM, TWE, WDTW, etc.) to split time-series
        data at each tree node. Reference: Lucas et al. (2019).

    KNN-DTW (k=1):
        A nearest-neighbour classifier using Dynamic Time Warping as the
        distance metric. This is the most common time-series baseline.

    1-NN Euclidean:
        The simplest time-series baseline. Uses Euclidean distance with k=1.

    Random Forest:
        A standard scikit-learn Random Forest applied to flattened time-series
        features. Serves as a non-time-series-aware baseline to demonstrate
        the importance of temporal distance measures.
    """
    return {
        "Proximity Forest": ProximityForest(
            n_trees=PF_N_TREES,
            n_splitters=PF_N_SPLITTERS,
            random_state=RANDOM_STATE,
        ),
        "KNN-DTW (k=1)": KNeighborsTimeSeriesClassifier(
            n_neighbors=1,
            distance="dtw",
        ),
        "1-NN Euclidean": KNeighborsTimeSeriesClassifier(
            n_neighbors=1,
            distance="euclidean",
        ),
        "Random Forest": None,  # handled separately (needs flattened input)
    }


def train_and_evaluate(clf_name, clf, X_train, y_train, X_test, y_test):
    """Train a single classifier and return metrics."""

    # Random Forest requires 2-D input (samples x features)
    if clf_name == "Random Forest":
        X_tr_flat = X_train.reshape(X_train.shape[0], -1)
        X_te_flat = X_test.reshape(X_test.shape[0], -1)
        clf = RandomForestClassifier(
            n_estimators=100, random_state=RANDOM_STATE
        )
        start = time.time()
        clf.fit(X_tr_flat, y_train)
        train_time = time.time() - start
        y_pred = clf.predict(X_te_flat)
    else:
        start = time.time()
        clf.fit(X_train, y_train)
        train_time = time.time() - start
        y_pred = clf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    return acc, train_time, report, cm, y_pred


def plot_confusion_matrix(cm, dataset_name, clf_name, labels):
    """Save a confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(4, 3.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
        linewidths=0.5,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{dataset_name}\n{clf_name}")
    plt.tight_layout()
    safe_name = clf_name.replace(" ", "_").replace("(", "").replace(")", "")
    plt.savefig(os.path.join(CM_DIR, f"{dataset_name}_{safe_name}_cm.png"))
    plt.close(fig)


# ===========================================================================
# Summary visualizations
# ===========================================================================

def plot_accuracy_comparison(results_df):
    """Generate grouped bar chart comparing classifier accuracies."""
    pivot = results_df.pivot(
        index="Dataset", columns="Classifier", values="Accuracy"
    )
    # Reorder columns for consistent display
    col_order = ["Proximity Forest", "KNN-DTW (k=1)", "1-NN Euclidean", "Random Forest"]
    pivot = pivot[[c for c in col_order if c in pivot.columns]]

    fig, ax = plt.subplots(figsize=(12, 5))
    pivot.plot(kind="bar", ax=ax, edgecolor="black", linewidth=0.4)
    ax.set_ylabel("Accuracy")
    ax.set_title("Classifier Accuracy Comparison Across UCR Datasets")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right", fontsize=9)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right")

    # Add value labels on bars
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=7, padding=2)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "accuracy_comparison.png"))
    plt.close(fig)


def plot_training_time_comparison(results_df):
    """Generate grouped bar chart comparing training times."""
    pivot = results_df.pivot(
        index="Dataset", columns="Classifier", values="Train Time (s)"
    )
    col_order = ["Proximity Forest", "KNN-DTW (k=1)", "1-NN Euclidean", "Random Forest"]
    pivot = pivot[[c for c in col_order if c in pivot.columns]]

    fig, ax = plt.subplots(figsize=(12, 5))
    pivot.plot(kind="bar", ax=ax, edgecolor="black", linewidth=0.4)
    ax.set_ylabel("Training Time (seconds)")
    ax.set_title("Training Time Comparison Across UCR Datasets")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "training_time_comparison.png"))
    plt.close(fig)


# ===========================================================================
# Main execution
# ===========================================================================

def main():
    print("=" * 60)
    print("PROXIMITY FOREST BENCHMARK EXPERIMENT")
    print("=" * 60)

    ensure_dirs()

    # ------------------------------------------------------------------
    # Phase 1: Load all datasets and run EDA
    # ------------------------------------------------------------------
    print("\n[Phase 1] Loading datasets and running Exploratory Data Analysis...")
    datasets_info = []
    for name, domain in DATASETS:
        print(f"  Loading {name} ({domain})...")
        try:
            X_train, y_train, X_test, y_test = load_dataset(name)
            datasets_info.append((name, domain, X_train, y_train, X_test, y_test))
            run_eda(name, domain, X_train, y_train)
            print(f"    Train: {X_train.shape}, Test: {X_test.shape}, "
                  f"Classes: {len(np.unique(y_train))}")
        except Exception as e:
            print(f"    WARNING: Failed to load {name}: {e}")

    if not datasets_info:
        print("ERROR: No datasets could be loaded. Exiting.")
        sys.exit(1)

    summary_df = build_dataset_summary(datasets_info)
    print(f"\n  Dataset summary saved. {len(datasets_info)} datasets loaded.\n")

    # ------------------------------------------------------------------
    # Phase 2: Train and evaluate all classifiers
    # ------------------------------------------------------------------
    print("[Phase 2] Training and evaluating classifiers...\n")
    all_results = []

    for name, domain, X_train, y_train, X_test, y_test in datasets_info:
        print(f"--- {name} ({domain}) ---")
        classifiers = get_classifiers()

        for clf_name, clf in classifiers.items():
            print(f"  Training {clf_name}...", end=" ", flush=True)
            try:
                acc, t_time, report, cm, y_pred = train_and_evaluate(
                    clf_name, clf, X_train, y_train, X_test, y_test
                )
                print(f"Accuracy: {acc:.4f} | Time: {t_time:.2f}s")

                all_results.append({
                    "Dataset": name,
                    "Domain": domain,
                    "Classifier": clf_name,
                    "Accuracy": round(acc, 4),
                    "Train Time (s)": round(t_time, 2),
                })

                # Save confusion matrix plot
                labels = sorted(np.unique(y_test))
                plot_confusion_matrix(cm, name, clf_name, labels)

            except Exception as e:
                print(f"FAILED: {e}")
                all_results.append({
                    "Dataset": name,
                    "Domain": domain,
                    "Classifier": clf_name,
                    "Accuracy": None,
                    "Train Time (s)": None,
                })
        print()

    # ------------------------------------------------------------------
    # Phase 3: Save results and generate summary visualizations
    # ------------------------------------------------------------------
    print("[Phase 3] Generating result summaries and visualizations...\n")

    results_df = pd.DataFrame(all_results)
    results_df.to_csv(
        os.path.join(RESULTS_DIR, "full_results.csv"), index=False
    )

    # Accuracy comparison chart
    valid_results = results_df.dropna(subset=["Accuracy"])
    if not valid_results.empty:
        plot_accuracy_comparison(valid_results)
        plot_training_time_comparison(valid_results)

    # Human-readable text report
    report_path = os.path.join(RESULTS_DIR, "model_evaluation.txt")
    with open(report_path, "w") as f:
        f.write("PROXIMITY FOREST BENCHMARK EVALUATION REPORT\n")
        f.write("=" * 50 + "\n\n")

        f.write("DATASET SUMMARY\n")
        f.write("-" * 50 + "\n")
        f.write(summary_df.to_string(index=False))
        f.write("\n\n")

        f.write("ACCURACY RESULTS\n")
        f.write("-" * 50 + "\n")
        pivot = valid_results.pivot(
            index="Dataset", columns="Classifier", values="Accuracy"
        )
        f.write(pivot.to_string())
        f.write("\n\n")

        # Per-classifier average accuracy
        f.write("AVERAGE ACCURACY BY CLASSIFIER\n")
        f.write("-" * 50 + "\n")
        avg = valid_results.groupby("Classifier")["Accuracy"].mean()
        avg = avg.sort_values(ascending=False)
        for clf_name, avg_acc in avg.items():
            f.write(f"  {clf_name:25s} : {avg_acc:.4f}\n")
        f.write("\n")

        # Winner counts
        f.write("WINS PER CLASSIFIER (best accuracy per dataset)\n")
        f.write("-" * 50 + "\n")
        if not pivot.empty:
            winners = pivot.idxmax(axis=1)
            win_counts = winners.value_counts()
            for clf_name, count in win_counts.items():
                f.write(f"  {clf_name:25s} : {count} dataset(s)\n")

    print(f"  Text report saved to: {report_path}")
    print(f"  Full results CSV saved to: {os.path.join(RESULTS_DIR, 'full_results.csv')}")
    print(f"  Dataset summary saved to: {os.path.join(RESULTS_DIR, 'dataset_summary.csv')}")
    print(f"  Accuracy comparison chart saved to: {os.path.join(RESULTS_DIR, 'accuracy_comparison.png')}")
    print(f"  Training time chart saved to: {os.path.join(RESULTS_DIR, 'training_time_comparison.png')}")
    print(f"  EDA plots saved to: {EDA_DIR}")
    print(f"  Confusion matrices saved to: {CM_DIR}")
    print("\n" + "=" * 60)
    print("EXPERIMENT COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
