"""Train and evaluate ML models for employee attrition prediction.

Models: Logistic Regression (baseline) and Random Forest (ensemble).
The preprocessing transformer lives INSIDE the sklearn Pipeline so it is fitted
on the training data only (no data leakage).

Outputs written to artifacts/:
  - model.joblib                (best pipeline)
  - model_logistic_regression.joblib / model_random_forest.joblib
  - metrics.json                (metrics + confusion matrices for both models)
  - model_meta.json             (feature metadata, defaults, top features)
  - cm_<model>.png, roc_curve.png, feature_importance_<model>.png

Run: python train_model.py
"""

import json  # Imports json to save metrics and metadata files.

import joblib  # Imports joblib to save trained models to disk.
import matplotlib  # Imports matplotlib for plots.
matplotlib.use("Agg")  # Uses a non-interactive backend so plots can be saved without a window.
import matplotlib.pyplot as plt  # Imports the plotting interface.
import numpy as np  # Imports numpy for numerical operations on arrays.
import pandas as pd  # Imports pandas for tabular data handling.
from sklearn.ensemble import RandomForestClassifier  # Imports the Random Forest classifier.
from sklearn.linear_model import LogisticRegression  # Imports the Logistic Regression classifier.
from sklearn.metrics import (  # Imports evaluation metrics.
    accuracy_score,  # Fraction of correct predictions.
    classification_report,  # Per-class precision/recall/F1 text report.
    confusion_matrix,  # Table of true/false positives and negatives.
    f1_score,  # Harmonic mean of precision and recall.
    precision_score,  # Share of positive predictions that are correct.
    recall_score,  # Share of actual positives that are found.
    roc_auc_score,  # Area under the ROC curve.
    roc_curve,  # Points of the ROC curve for plotting.
)
from sklearn.pipeline import Pipeline  # Chains preprocessing and the classifier into one estimator.

from data_pipeline import (  # Imports shared helpers and constants from the data pipeline.
    ARTIFACTS_DIR,  # Folder for output files.
    RANDOM_STATE,  # Fixed random seed.
    TARGET,  # Name of the target column.
    TEST_SIZE,  # Test split proportion.
    build_preprocessor,  # Builds the ColumnTransformer.
    clean_data,  # Cleans the dataset.
    get_feature_types,  # Splits columns into numeric and categorical.
    load_data,  # Loads the CSV file.
    split_data,  # Splits into train and test sets.
    split_features_target,  # Separates features and target.
)

plt.rcParams.update({"figure.dpi": 110, "font.size": 10})  # Sets default figure resolution and font size.


def evaluate_pipeline(name, pipe, X_test, y_test):
    """Evaluate a fitted pipeline on the test set, save its confusion matrix plot
    and return (metrics_dict, predicted_probabilities)."""
    y_pred = pipe.predict(X_test)  # Predicts class labels (0 or 1) for the test set.
    y_proba = pipe.predict_proba(X_test)[:, 1]  # Takes the predicted probability of class 1 (left the company).

    cm = confusion_matrix(y_test, y_pred)  # Builds the 2x2 confusion matrix.
    metrics = {  # Stores all evaluation metrics in a dictionary.
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),  # Computes accuracy rounded to 4 decimals.
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),  # Computes precision (0 if no positive predictions).
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),  # Computes recall (0 if no actual positives found).
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),  # Computes F1 score.
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),  # Computes ROC-AUC from predicted probabilities.
        "confusion_matrix": cm.tolist(),  # Converts the matrix to nested lists so it is JSON-serialisable.
        "classification_report": classification_report(  # Builds a readable per-class report text.
            y_test, y_pred, target_names=["Stayed (No)", "Left (Yes)"], digits=3,  # Uses readable class names and 3 decimals.
            output_dict=False,  # Returns the report as plain text.
        ),
    }

    # Confusion matrix plot
    fig, ax = plt.subplots(figsize=(4.8, 4))  # Creates a figure for the confusion matrix.
    im = ax.imshow(cm, cmap="Blues")  # Displays the matrix as a blue heatmap.
    for i in range(2):  # Loops over the two rows.
        for j in range(2):  # Loops over the two columns.
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",  # Writes the count inside each cell.
                    fontsize=14, fontweight="bold",  # Uses a large bold font.
                    color="white" if cm[i, j] > cm.max() / 2 else "black")  # Uses white text on dark cells for contrast.
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])  # Places ticks at the two matrix positions.
    ax.set_xticklabels(["Pred No", "Pred Yes"])  # Labels the predicted columns.
    ax.set_yticklabels(["Actual No", "Actual Yes"])  # Labels the actual rows.
    ax.set_title(f"Confusion matrix - {name}", fontsize=11, fontweight="bold")  # Sets the chart title with the model name.
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)  # Adds a colour scale bar.
    fig.tight_layout()  # Adjusts layout to avoid clipping.
    fig.savefig(ARTIFACTS_DIR / f"cm_{name}.png")  # Saves the confusion matrix image.
    plt.close(fig)  # Frees memory by closing the figure.

    return metrics, y_proba  # Returns the metrics dictionary and predicted probabilities.


def plot_feature_importance(name, labels, values, top_n=15):
    """Plot the top_n most important features and return them as a list of dicts."""
    order = np.argsort(np.abs(values))[::-1][:top_n]  # Sorts indices by absolute value, descending, and keeps the top_n.
    labels = [labels[i] for i in order][::-1]  # Selects the top labels and reverses them for a bottom-up bar chart.
    values = [values[i] for i in order][::-1]  # Selects the matching values and reverses them too.

    fig, ax = plt.subplots(figsize=(7.5, 5))  # Creates a figure for the horizontal bar chart.
    colors = ["#dc2626" if v > 0 else "#2563eb" for v in values]  # Red for positive values, blue for negative values.
    ax.barh(labels, values, color=colors)  # Draws horizontal bars for each feature.
    ax.axvline(0, color="black", linewidth=0.8)  # Draws a vertical line at zero for reference.
    ax.set_title(f"Top {top_n} features - {name}", fontsize=12, fontweight="bold")  # Sets the chart title.
    ax.set_xlabel("Coefficient (logistic) / Importance (random forest)")  # Sets the x-axis label.
    fig.tight_layout()  # Adjusts layout to avoid clipping.
    fig.savefig(ARTIFACTS_DIR / f"feature_importance_{name}.png")  # Saves the feature importance image.
    plt.close(fig)  # Frees memory by closing the figure.

    top = [{"feature": labels[i], "value": round(float(values[i]), 5)}  # Builds a list of feature/value dicts, highest first.
           for i in range(len(labels) - 1, -1, -1)]  # Iterates from the end because labels are reversed.
    return top  # Returns the top features list.


def main():
    """Run the full training, evaluation, saving and reporting pipeline."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)  # Ensures the artifacts folder exists.

    raw = load_data()  # Loads the raw dataset.
    df = clean_data(raw)  # Cleans the dataset.
    X, y = split_features_target(df)  # Separates features and target.
    numeric_cols, categorical_cols = get_feature_types(X)  # Detects numeric and categorical columns.

    X_train, X_test, y_train, y_test = split_data(X, y)  # Splits data into train and test sets (stratified).

    candidates = {  # Defines the two candidate classifiers.
        "logistic_regression": LogisticRegression(  # Logistic Regression baseline model.
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE  # Allows enough iterations, balances classes, fixes the seed.
        ),
        "random_forest": RandomForestClassifier(  # Random Forest ensemble model.
            n_estimators=300, class_weight="balanced", random_state=RANDOM_STATE,  # Uses 300 trees, balances classes, fixes the seed.
            n_jobs=-1,  # Uses all available CPU cores.
        ),
    }

    results = {}  # Stores metrics per model.
    probas = {}  # Stores predicted probabilities per model.
    fitted = {}  # Stores fitted pipelines per model.

    for name, clf in candidates.items():  # Loops over both candidate models.
        preprocessor = build_preprocessor(numeric_cols, categorical_cols)  # Builds a fresh preprocessor for this model.
        pipe = Pipeline([("prep", preprocessor), ("clf", clf)])  # Chains preprocessing and classifier into one pipeline.
        pipe.fit(X_train, y_train)  # Fits the preprocessor and classifier on the training data only.
        metrics, y_proba = evaluate_pipeline(name, pipe, X_test, y_test)  # Evaluates the model on the test set.
        results[name] = metrics  # Stores the metrics.
        probas[name] = y_proba  # Stores the predicted probabilities.
        fitted[name] = pipe  # Stores the fitted pipeline.
        print(f"\n=== {name} ===")  # Prints a header with the model name.
        print(metrics["classification_report"])  # Prints the per-class classification report.

    # ROC curve comparison
    fig, ax = plt.subplots(figsize=(6.5, 5))  # Creates a figure for the ROC comparison plot.
    for name, y_proba in probas.items():  # Loops over both models' predicted probabilities.
        fpr, tpr, _ = roc_curve(y_test, y_proba)  # Computes false positive rate and true positive rate points.
        ax.plot(fpr, tpr, linewidth=2,  # Draws the ROC curve for this model.
                label=f"{name} (AUC = {results[name]['roc_auc']:.3f})")  # Adds the model name and AUC to the legend.
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random baseline")  # Draws the diagonal random-guess line.
    ax.set_xlabel("False Positive Rate")  # Sets the x-axis label.
    ax.set_ylabel("True Positive Rate")  # Sets the y-axis label.
    ax.set_title("ROC curve comparison", fontsize=12, fontweight="bold")  # Sets the chart title.
    ax.legend(loc="lower right")  # Places the legend in the lower right corner.
    ax.grid(alpha=0.3)  # Adds a faint grid.
    fig.tight_layout()  # Adjusts layout to avoid clipping.
    fig.savefig(ARTIFACTS_DIR / "roc_curve.png")  # Saves the ROC comparison image.
    plt.close(fig)  # Frees memory by closing the figure.

    # Feature importance / coefficients
    feature_importance = {}  # Stores top features per model.
    for name, pipe in fitted.items():  # Loops over both fitted pipelines.
        prep = pipe.named_steps["prep"]  # Gets the preprocessing step of the pipeline.
        feature_names = list(prep.get_feature_names_out())  # Gets the output feature names after preprocessing.
        # Make one-hot names readable: "cat__Department_Sales" -> "Department_Sales"
        feature_names = [f.split("__", 1)[1] for f in feature_names]  # Removes the transformer prefix from each feature name.
        if name == "logistic_regression":  # If the model is Logistic Regression...
            values = pipe.named_steps["clf"].coef_[0]  # ...uses the model coefficients as feature importance.
        else:  # Otherwise (Random Forest)...
            values = pipe.named_steps["clf"].feature_importances_  # ...uses the impurity-based feature importances.
        feature_importance[name] = plot_feature_importance(name, feature_names, values)  # Plots and stores the top features.

    # Choose the best model: highest ROC-AUC, then highest F1
    best_name = max(results, key=lambda n: (results[n]["roc_auc"], results[n]["f1"]))  # Picks the best model by ROC-AUC, breaking ties with F1.
    best_pipe = fitted[best_name]  # Gets the best fitted pipeline.

    joblib.dump(best_pipe, ARTIFACTS_DIR / "model.joblib")  # Saves the best pipeline as model.joblib.
    for name, pipe in fitted.items():  # Loops over all fitted pipelines.
        joblib.dump(pipe, ARTIFACTS_DIR / f"model_{name}.joblib")  # Saves each model under its own name.

    metrics_out = {  # Builds the metrics JSON structure.
        "dataset": {  # Dataset information.
            "name": "IBM HR Analytics Employee Attrition & Performance",  # Dataset name.
            "rows": int(raw.shape[0]),  # Number of rows.
            "features_used": int(X.shape[1]),  # Number of input features.
            "attrition_rate": round(float(y.mean()), 4),  # Overall attrition rate.
        },
        "split": {  # Train/test split information.
            "test_size": TEST_SIZE,  # Test proportion.
            "random_state": RANDOM_STATE,  # Random seed used.
            "stratified": True,  # Indicates stratified splitting was used.
            "train_rows": int(X_train.shape[0]),  # Number of training rows.
            "test_rows": int(X_test.shape[0]),  # Number of test rows.
        },
        "models": results,  # Metrics for each model.
        "best_model": best_name,  # Name of the selected best model.
    }
    (ARTIFACTS_DIR / "metrics.json").write_text(  # Writes the metrics dictionary to a JSON file.
        json.dumps(metrics_out, indent=2), encoding="utf-8"  # Formats with indentation and UTF-8 encoding.
    )

    # Metadata used by tools.py (defaults for prediction, feature names, top features)
    defaults = {}  # Stores a default value for every feature.
    for col in X.columns:  # Loops over every feature column.
        if pd.api.types.is_numeric_dtype(X[col]):  # If the column is numeric...
            med = X[col].median()  # ...takes the median as the default value.
            defaults[col] = int(med) if X[col].dtype.kind in "iu" else float(med)  # Casts integer columns to int and float columns to float.
        else:  # Otherwise the column is categorical...
            defaults[col] = str(X[col].mode()[0])  # ...takes the most frequent category as the default value.

    meta = {  # Builds the metadata JSON structure used by the assistant tools.
        "target": TARGET,  # Target column name.
        "columns": list(X.columns),  # Ordered list of all feature columns.
        "numeric_columns": numeric_cols,  # Numeric feature names.
        "categorical_columns": categorical_cols,  # Categorical feature names.
        "defaults": defaults,  # Default value for each feature.
        "best_model": best_name,  # Name of the best model.
        "best_model_metrics": results[best_name],  # Metrics of the best model.
        "feature_importance": feature_importance,  # Top features per model.
    }
    (ARTIFACTS_DIR / "model_meta.json").write_text(  # Writes the metadata dictionary to a JSON file.
        json.dumps(meta, indent=2, default=str), encoding="utf-8"  # Uses str as a fallback JSON serialiser.
    )

    print("\n=== MODEL COMPARISON ===")  # Prints a header for the comparison table.
    print(f"{'model':<22}{'acc':>7}{'prec':>7}{'rec':>7}{'f1':>7}{'auc':>7}")  # Prints the table column headers.
    for name, m in results.items():  # Loops over each model's metrics.
        print(f"{name:<22}{m['accuracy']:>7.4f}{m['precision']:>7.4f}"  # Prints the model name, accuracy and precision.
              f"{m['recall']:>7.4f}{m['f1']:>7.4f}{m['roc_auc']:>7.4f}")  # Prints recall, F1 and ROC-AUC.
    print("\nBest model:", best_name)  # Prints the selected best model.
    print("Saved artifacts to:", ARTIFACTS_DIR)  # Prints where the outputs were saved.


if __name__ == "__main__":  # Runs main() only when this file is executed directly.
    main()  # Starts the training pipeline.
