import os
from sklearn.metrics import accuracy_score, classification_report
# Attempt to import ProximityForest from aeon
try:
    from aeon.classification.distance_based import ProximityForest
except ImportError:
    # Fallback to sktime if aeon is not available or differently structured
    try:
        from sktime.classification.distance_based import ProximityForest
    except ImportError:
        ProximityForest = None

try:
    from aeon.datasets import load_classification
except ImportError:
    load_classification = None

def evaluate_model():
    """
    Evaluates the Proximity Forest classifier across multiple standard 
    UCR Time Series Classification benchmark datasets.
    """
    
    # Define output path for results
    output_dir = os.path.join("..", "results")
    os.makedirs(output_dir, exist_ok=True)
    results_file = os.path.join(output_dir, "model_evaluation.txt")
    
    # Select a diverse subset of UCR datasets to demonstrate domain versatility
    datasets = [
        "ECG200",      # Domain: Medical / Electrocardiogram
        "Earthquakes", # Domain: Seismic
        "GunPoint"     # Domain: Motion Capture
    ]
    
    if ProximityForest is None or load_classification is None:
        error_msg = "Error: ProximityForest or datasets could not be imported from aeon. Please install aeon (pip install aeon).\n"
        print(error_msg)
        with open(results_file, "w") as f:
            f.write(error_msg)
        return

    with open(results_file, "w") as f:
        f.write("PROXIMITY FOREST BENCHMARK EVALUATION\n")
        f.write("======================================\n\n")
        
        for dataset_name in datasets:
            print(f"Loading dataset: {dataset_name}...")
            
            # ---------------------------------------------------------
            # Note on Data Pre-processing:
            # ---------------------------------------------------------
            # In a production environment, raw time series data often requires
            # extensive pre-processing, including:
            # 1. Missing value imputation (e.g., linear interpolation).
            # 2. Noise reduction and smoothing (e.g., moving averages).
            # 3. Normalization (e.g., z-score normalization) to ensure amplitude invariance.
            #
            # However, the datasets retrieved from the UCR archive are strictly 
            # pre-processed and z-normalized. This standardization allows for 
            # objective comparisons of algorithm architecture (like Proximity Forest)
            # without the confounding variables introduced by differing data cleaning pipelines.
            # ---------------------------------------------------------
            
            try:
                # Load train and test splits
                X_train, y_train = load_classification(dataset_name, split="train")
                X_test, y_test = load_classification(dataset_name, split="test")
                
                # Initialize the Proximity Forest classifier
                # We limit n_estimators to 10 for demonstration efficiency. 
                # In formal benchmarking, n_estimators is typically higher (e.g., 100).
                clf = ProximityForest(n_estimators=10, random_state=42)
                
                print(f"Training Proximity Forest on {dataset_name}...")
                clf.fit(X_train, y_train)
                
                print(f"Evaluating {dataset_name}...")
                y_pred = clf.predict(X_test)
                
                acc = accuracy_score(y_test, y_pred)
                report = classification_report(y_test, y_pred)
                
                # Write results
                result_str = (
                    f"Dataset: {dataset_name}\n"
                    f"Accuracy: {acc:.4f}\n"
                    f"Classification Report:\n{report}\n"
                    f"{'-'*40}\n"
                )
                print(result_str)
                f.write(result_str)
                
            except Exception as e:
                error_str = f"Failed to process dataset {dataset_name}. Error: {str(e)}\n{'-'*40}\n"
                print(error_str)
                f.write(error_str)
                
    print(f"Evaluation complete. Results saved to {results_file}")

if __name__ == "__main__":
    evaluate_model()
