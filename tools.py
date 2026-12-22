"""Assistant tools (Task 3 - function calling) for the Manager AI Assistant.

Every function in TOOL_MAP can be called by the LLM through tool calling.
Each function returns a JSON-serialisable dict (never raises for bad user
input: execute_tool catches exceptions and returns {"error": ...}).

Run `python tools.py` for a smoke test without needing any API key.
"""

import json  # Imports json to read metadata files and print results as JSON.
from pathlib import Path  # Imports Path for OS-independent file paths.

import joblib  # Imports joblib to load the saved scikit-learn pipeline.
import pandas as pd  # Imports pandas for tabular data operations.

from data_pipeline import (  # Imports shared helpers and constants from the data pipeline.
    ARTIFACTS_DIR,  # Folder where saved model, metadata and charts live.
    TARGET,  # Name of the target column.
    clean_data,  # Function that cleans the dataset.
    load_data,  # Function that loads the CSV file.
)

BASE_DIR = Path(__file__).resolve().parent  # Absolute path of the project folder.

_CACHE = {}  # Module-level cache so data/model are loaded only once per process.


def _dataset() -> pd.DataFrame:
    """Return the cleaned dataset, loading it lazily on first use."""
    if "df" not in _CACHE:  # If the dataset has not been loaded yet...
        _CACHE["df"] = clean_data(load_data())  # ...loads and cleans it, then stores it in the cache.
    return _CACHE["df"]  # Returns the cached DataFrame.


def _meta() -> dict:
    """Return the model metadata (columns, defaults, feature importance), cached."""
    if "meta" not in _CACHE:  # If metadata has not been loaded yet...
        _CACHE["meta"] = json.loads((ARTIFACTS_DIR / "model_meta.json").read_text(encoding="utf-8"))  # ...reads and parses model_meta.json.
    return _CACHE["meta"]  # Returns the cached metadata dictionary.


def _model():
    """Return the best trained pipeline loaded from artifacts/model.joblib, cached."""
    if "model" not in _CACHE:  # If the model has not been loaded yet...
        _CACHE["model"] = joblib.load(ARTIFACTS_DIR / "model.joblib")  # ...loads the saved pipeline from disk.
    return _CACHE["model"]  # Returns the cached model.


def _resolve_column(name: str) -> str:
    """Case-insensitive column lookup with a helpful error message."""
    df = _dataset()  # Gets the cleaned dataset.
    if name in df.columns:  # If the name matches a column exactly...
        return name  # ...returns it immediately.
    lookup = {c.lower(): c for c in df.columns}  # Builds a lowercase-to-actual-name mapping.
    key = str(name).strip().lower()  # Normalises the requested name (string, trimmed, lowercase).
    if key in lookup:  # If a case-insensitive match exists...
        return lookup[key]  # ...returns the real column name.
    raise ValueError(  # Otherwise raises an error listing all valid columns.
        f"Unknown column '{name}'. Available columns: {sorted(df.columns.tolist())}"  # Helpful message with valid names.
    )


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------

def dataset_overview() -> dict:
    """Summary of the HR employee dataset: shape, columns, target distribution, sample."""
    df = _dataset()  # Gets the cleaned dataset.
    meta = _meta()  # Gets the saved metadata.
    target_counts = df[TARGET].map({1: "Yes", 0: "No"}).value_counts().to_dict()  # Counts No/Yes values of the target.
    return {  # Builds the JSON-serialisable overview dictionary.
        "dataset_name": "IBM HR Analytics Employee Attrition & Performance",  # Human-readable dataset name.
        "rows": int(df.shape[0]),  # Number of employee rows.
        "columns_count": int(df.shape[1]),  # Number of columns.
        "target_column": TARGET,  # Name of the target column.
        "target_distribution": {k: int(v) for k, v in target_counts.items()},  # Count of Yes/No employees.
        "attrition_rate": round(float(df[TARGET].mean()), 4),  # Overall attrition rate (mean of 0/1 target).
        "numeric_columns": meta["numeric_columns"],  # List of numeric feature names.
        "categorical_columns": meta["categorical_columns"],  # List of categorical feature names.
        "sample_rows": df.head(3).to_dict(orient="records"),  # First 3 rows as a list of dicts.
        "best_model": meta["best_model"],  # Name of the best trained model.
        "model_metrics": {  # Key metrics of the best model.
            k: meta["best_model_metrics"][k]  # Reads each metric value.
            for k in ["accuracy", "precision", "recall", "f1", "roc_auc"]  # Keeps only the main five metrics.
        },
    }


def column_stats(column: str) -> dict:
    """Descriptive statistics for one column (numeric summary or value counts)."""
    df = _dataset()  # Gets the cleaned dataset.
    col = _resolve_column(column)  # Resolves the column name case-insensitively.
    series = df[col]  # Gets the column as a pandas Series.
    out = {"column": col, "dtype": str(series.dtype),  # Starts the result dict with the column name and data type.
           "missing": int(series.isna().sum()),  # Adds the number of missing values.
           "unique_values": int(series.nunique())}  # Adds the number of distinct values.
    if pd.api.types.is_numeric_dtype(series):  # If the column is numeric...
        out.update({  # ...adds summary statistics:
            "mean": round(float(series.mean()), 2),  # Mean value.
            "median": round(float(series.median()), 2),  # Median value.
            "std": round(float(series.std()), 2),  # Standard deviation.
            "min": round(float(series.min()), 2),  # Minimum value.
            "max": round(float(series.max()), 2),  # Maximum value.
            "q1": round(float(series.quantile(0.25)), 2),  # First quartile (25th percentile).
            "q3": round(float(series.quantile(0.75)), 2),  # Third quartile (75th percentile).
        })
    else:  # Otherwise the column is categorical...
        counts = series.astype(str).value_counts()  # Counts occurrences of each category.
        total = int(counts.sum())  # Total number of non-null values.
        out["value_counts"] = [  # Adds the top 20 categories with counts and percentages.
            {"value": str(k), "count": int(v), "percent": round(100.0 * v / total, 2)}  # One category entry.
            for k, v in counts.head(20).items()  # Iterates over the 20 most frequent categories.
        ]
    return out  # Returns the statistics dictionary.


def group_analysis(group_col: str, metric: str = "attrition_rate") -> dict:
    """Grouped analysis by a categorical column.

    metric:
      - "attrition_rate": count, attrition rate and average monthly income per group
      - "count": number of employees per group
      - "mean_income": average MonthlyIncome per group
    """
    df = _dataset()  # Gets the cleaned dataset.
    col = _resolve_column(group_col)  # Resolves the grouping column name.
    metric = (metric or "attrition_rate").strip().lower()  # Normalises the metric name (defaults to attrition_rate).
    if metric not in {"attrition_rate", "count", "mean_income"}:  # If the metric is not supported...
        raise ValueError("metric must be one of: attrition_rate, count, mean_income")  # ...raises a clear error.
    if df[col].nunique() > 25:  # If the column has too many distinct values (looks continuous)...
        raise ValueError(  # ...raises an error suggesting categorical columns.
            f"'{col}' has {df[col].nunique()} unique values (looks numeric/continuous). "  # Explains the problem.
            f"Use a categorical column such as Department, JobRole, OverTime, "  # Suggests alternatives.
            f"MaritalStatus, BusinessTravel, Gender, EducationField."  # More alternatives.
        )

    if metric == "count":  # If the user requested employee counts per group...
        grouped = df.groupby(col).size().sort_values(ascending=False)  # Counts rows per group, sorted descending.
        return {"group_column": col, "metric": metric,  # Builds the result dictionary.
                "overall": int(len(df)),  # Total number of employees.
                "groups": [{"group": str(k), "count": int(v)} for k, v in grouped.items()]}  # List of group/count pairs.

    if metric == "mean_income":  # If the user requested average income per group...
        grouped = df.groupby(col)["MonthlyIncome"].mean().sort_values(ascending=False)  # Computes mean income per group, sorted descending.
        return {"group_column": col, "metric": metric,  # Builds the result dictionary.
                "overall_mean_income": round(float(df["MonthlyIncome"].mean()), 2),  # Overall mean income across all employees.
                "groups": [{"group": str(k), "mean_income": round(float(v), 2)}  # One group entry with its mean income.
                           for k, v in grouped.items()]}  # Iterates over all groups.

    # default: attrition_rate
    agg = df.groupby(col).agg(  # Aggregates three statistics per group.
        count=(TARGET, "size"),  # Number of employees in the group.
        attrition_rate=(TARGET, "mean"),  # Mean of the 0/1 target equals the attrition rate.
        mean_monthly_income=("MonthlyIncome", "mean"),  # Average monthly income in the group.
    ).sort_values("attrition_rate", ascending=False)  # Sorts groups from highest to lowest attrition rate.
    return {  # Builds the result dictionary.
        "group_column": col,  # Name of the grouping column.
        "metric": metric,  # Metric that was computed.
        "overall_attrition_rate": round(float(df[TARGET].mean()), 4),  # Overall attrition rate for comparison.
        "groups": [  # List of per-group results.
            {
                "group": str(idx),  # Group name.
                "count": int(row["count"]),  # Number of employees in the group.
                "attrition_rate": round(float(row["attrition_rate"]), 4),  # Attrition rate of the group.
                "mean_monthly_income": round(float(row["mean_monthly_income"]), 2),  # Mean monthly income of the group.
            }
            for idx, row in agg.iterrows()  # Iterates over each group row.
        ],
    }


def create_chart(group_col: str) -> dict:
    """Create a bar chart of attrition rate by a categorical column and save it as PNG."""
    import matplotlib  # Imports matplotlib locally so other tools do not depend on it.
    matplotlib.use("Agg")  # Uses a non-interactive backend for saving images.
    import matplotlib.pyplot as plt  # Imports the plotting interface.

    data = group_analysis(group_col, metric="attrition_rate")  # Reuses group_analysis to get the numbers.
    col = data["group_column"]  # Gets the resolved column name.
    groups = data["groups"]  # Gets the per-group statistics list.
    labels = [g["group"] for g in groups]  # Extracts the group labels.
    rates = [g["attrition_rate"] for g in groups]  # Extracts the attrition rates.

    fig, ax = plt.subplots(figsize=(8, 4.5))  # Creates a figure for the bar chart.
    bars = ax.bar(labels, rates, color="#dc2626")  # Draws red bars for each group.
    ax.axhline(data["overall_attrition_rate"], color="#1e3a8a", linestyle="--",  # Draws a dashed line for the overall rate.
               linewidth=1.2, label=f"Overall = {data['overall_attrition_rate']:.2%}")  # Labels the overall line with a percentage.
    for b, v in zip(bars, rates):  # Loops over each bar and value.
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1%}",  # Writes the percentage above the centre of each bar.
                ha="center", va="bottom", fontsize=8)  # Centres and aligns the text above the bar.
    ax.set_title(f"Attrition rate by {col}", fontsize=12, fontweight="bold")  # Sets the chart title.
    ax.set_ylabel("Attrition rate")  # Sets the y-axis label.
    ax.tick_params(axis="x", rotation=30 if len(labels) > 5 else 0)  # Rotates x labels when there are many groups.
    ax.grid(axis="y", alpha=0.3)  # Adds faint horizontal grid lines.
    ax.legend()  # Shows the legend with the overall rate.
    fig.tight_layout()  # Adjusts layout to avoid clipping.

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)  # Ensures the artifacts folder exists.
    safe_name = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in col)  # Makes the column name safe for a filename.
    rel_path = f"artifacts/chart_{safe_name}.png"  # Relative path of the output image.
    fig.savefig(BASE_DIR / rel_path, dpi=110)  # Saves the chart image into artifacts/.
    plt.close(fig)  # Frees memory by closing the figure.

    return {  # Builds the result dictionary.
        "group_column": col,  # Column used for grouping.
        "chart_type": "bar",  # Type of chart created.
        "image_path": rel_path,  # Path the UI can use to display the image.
        "description": f"Bar chart of attrition rate by {col} "  # Human-readable description.
                       f"(overall rate {data['overall_attrition_rate']:.2%}).",  # Includes the overall rate.
        "data": groups,  # Underlying numbers shown in the chart.
    }


def predict_attrition(employee: dict | None = None, **features) -> dict:
    """Predict attrition risk for one employee profile using the trained ML pipeline.

    Accepts the employee features either as a dict (employee={...}) or as
    keyword arguments (Age=30, OverTime="Yes", ...), which is how the LLM
    tool-calling schema sends them. Any feature that is not supplied is filled
    with the training-set default (median for numeric, mode for categorical)
    stored in artifacts/model_meta.json.
    """
    df = _dataset()  # Gets the cleaned dataset (used to validate categorical values).
    meta = _meta()  # Gets the saved metadata (columns, defaults, categories).
    model = _model()  # Gets the trained best pipeline.
    provided = {}  # Collects the employee features supplied by the caller.
    if isinstance(employee, dict):  # If features were passed as a dict...
        provided.update(employee)  # ...copies them into the provided dict.
    provided.update(features)  # Adds any keyword-argument features (how the LLM sends them).

    row = dict(meta["defaults"])  # Starts from the training-set default value for every feature.
    applied = {}  # Keeps track of which features were explicitly provided.

    for key, value in provided.items():  # Loops over every supplied feature.
        try:  # Tries to resolve the feature name...
            col = _resolve_column(key)  # ...case-insensitively against the dataset columns.
        except ValueError:  # If the key is not a real column...
            continue  # ...silently ignores it instead of failing the whole prediction.
        if col == TARGET:  # Ignores the target column if someone passes it.
            continue  # Skips to the next feature.
        if col in meta["categorical_columns"]:  # If the feature is categorical...
            valid = sorted(df[col].astype(str).unique().tolist())  # ...lists all valid category values.
            if str(value) not in valid:  # If the supplied value is not valid...
                raise ValueError(  # ...raises an error listing allowed values.
                    f"Invalid value '{value}' for '{col}'. Valid values: {valid}"  # Helpful validation message.
                )
            row[col] = str(value)  # Stores the validated string value.
        else:  # Otherwise the feature is numeric...
            row[col] = float(value)  # ...converts and stores it as a float.
        applied[col] = row[col]  # Records that this feature was provided.

    # Build a single-row DataFrame with the original feature order / dtypes.
    X = pd.DataFrame([row], columns=meta["columns"])  # Creates a one-row DataFrame in the training column order.
    for col in meta["numeric_columns"]:  # Loops over numeric columns.
        X[col] = pd.to_numeric(X[col])  # Ensures numeric dtypes match the training data.

    proba = float(model.predict_proba(X)[0, 1])  # Predicts the probability of Attrition = Yes.
    prediction = "Yes" if proba >= 0.5 else "No"  # Uses a 0.5 threshold for the class label.
    risk_level = "High" if proba >= 0.65 else ("Medium" if proba >= 0.35 else "Low")  # Maps probability to a risk band.

    provided_cols = set(applied)  # Set of columns explicitly provided.
    not_provided = [c for c in meta["columns"] if c not in provided_cols]  # List of columns filled with defaults.

    return {  # Builds the prediction result dictionary.
        "prediction": prediction,  # Predicted class ("Yes" or "No").
        "prediction_label": "Likely to leave (Attrition = Yes)" if prediction == "Yes"  # Readable label for Yes.
                            else "Likely to stay (Attrition = No)",  # Readable label for No.
        "probability_attrition": round(proba, 4),  # Probability of Attrition = Yes.
        "risk_level": risk_level,  # Risk band (Low/Medium/High).
        "model_used": meta["best_model"],  # Name of the model that produced the prediction.
        "provided_features": {k: applied[k] for k in applied},  # Echo of the features actually used.
        "assumed_defaults_for_other_features": len(not_provided),  # Count of features filled with defaults.
        "note": "Probability comes from the trained scikit-learn pipeline. "  # Explanation note part 1.
                "Features not provided use training-set medians/modes, "  # Explanation note part 2.
                "so predictions are most reliable when the key fields "  # Explanation note part 3.
                "(OverTime, MonthlyIncome, Age, JobRole, Department, "  # Lists key fields part 1.
                "YearsAtCompany, StockOptionLevel, JobSatisfaction) are supplied.",  # Lists key fields part 2.
    }


def top_risk_factors(n: int = 10) -> dict:
    """Return the top features that drive the best model's attrition predictions."""
    meta = _meta()  # Gets the saved metadata.
    best = meta["best_model"]  # Gets the name of the best model.
    features = meta["feature_importance"][best][: max(1, min(int(n), 20))]  # Takes n features, clamped between 1 and 20.
    return {  # Builds the result dictionary.
        "model": best,  # Name of the best model.
        "metric": "coefficient" if best == "logistic_regression" else "feature_importance",  # Type of importance value.
        "top_features": features,  # List of top features with their values.
        "interpretation_hint": "Positive values push towards Attrition = Yes; "  # How to read positive values.
                               "negative coefficients push towards staying.",  # How to read negative values.
    }


# ---------------------------------------------------------------------------
# Tool schemas (OpenAI/DeepSeek-compatible function calling) + dispatcher
# ---------------------------------------------------------------------------

def _build_tool_schemas() -> list:
    """Build the JSON schemas that describe all tools to the LLM."""
    meta = _meta()  # Gets the saved metadata.
    df = _dataset()  # Gets the cleaned dataset.
    props = {}  # Will hold one JSON schema property per feature column.
    for col in meta["columns"]:  # Loops over every feature column.
        default = meta["defaults"][col]  # Gets the default value for this column.
        if col in meta["numeric_columns"]:  # If the column is numeric...
            jtype = "number" if isinstance(default, float) and not float(default).is_integer() else "integer"  # Chooses number or integer type.
            props[col] = {"type": jtype,  # Builds a numeric property schema.
                          "description": f"{col}. Default if omitted: {default}."}  # Describes the property and its default.
        else:  # Otherwise the column is categorical...
            valid = sorted(df[col].astype(str).unique().tolist())  # Lists all valid category values.
            props[col] = {"type": "string", "enum": valid,  # Builds a string property with allowed values.
                          "description": f"{col}. Default if omitted: {default}."}  # Describes the property and its default.

    group_col_schema = {  # Reusable schema for a categorical grouping column.
        "type": "string",  # The value is a string.
        "description": "Categorical column to group by, e.g. Department, JobRole, "  # Explains the parameter part 1.
                       "OverTime, MaritalStatus, BusinessTravel, Gender, EducationField.",  # Explains the parameter part 2.
        "enum": ["Department", "JobRole", "OverTime", "MaritalStatus", "BusinessTravel",  # Allowed group columns part 1.
                 "Gender", "EducationField", "JobLevel", "Education",  # Allowed group columns part 2.
                 "EnvironmentSatisfaction", "JobInvolvement", "JobSatisfaction",  # Allowed group columns part 3.
                 "PerformanceRating", "RelationshipSatisfaction", "StockOptionLevel",  # Allowed group columns part 4.
                 "WorkLifeBalance"],  # Allowed group columns part 5.
    }

    return [  # Returns the list of tool schemas sent to the LLM.
        {  # Schema for dataset_overview.
            "type": "function",  # Marks this entry as a function tool.
            "function": {  # Function description object.
                "name": "dataset_overview",  # Tool (function) name.
                "description": "Get an overview of the HR employee dataset: rows, columns, "  # Description part 1.
                               "attrition rate, target distribution, sample rows and model metrics.",  # Description part 2.
                "parameters": {"type": "object", "properties": {}, "required": []},  # No parameters are needed.
            },
        },
        {  # Schema for column_stats.
            "type": "function",  # Marks this entry as a function tool.
            "function": {  # Function description object.
                "name": "column_stats",  # Tool (function) name.
                "description": "Get descriptive statistics for one column: mean/median/std/quartiles "  # Description part 1.
                               "for numeric columns, or value counts for categorical columns.",  # Description part 2.
                "parameters": {  # Parameter schema.
                    "type": "object",  # Parameters are a JSON object.
                    "properties": {  # Defines the "column" parameter.
                        "column": {
                            "type": "string",  # The column name is a string.
                            "description": "Column name, e.g. MonthlyIncome, Age, Department.",  # Help text.
                            "enum": list(meta["columns"]),  # Only real dataset columns are allowed.
                        }
                    },
                    "required": ["column"],  # The "column" parameter is mandatory.
                },
            },
        },
        {  # Schema for group_analysis.
            "type": "function",  # Marks this entry as a function tool.
            "function": {  # Function description object.
                "name": "group_analysis",  # Tool (function) name.
                "description": "Group the dataset by a categorical column and compute attrition rate, "  # Description part 1.
                               "employee count and mean monthly income per group (or count / mean_income).",  # Description part 2.
                "parameters": {  # Parameter schema.
                    "type": "object",  # Parameters are a JSON object.
                    "properties": {  # Defines the parameters.
                        "group_col": group_col_schema,  # The grouping column parameter.
                        "metric": {  # The metric parameter.
                            "type": "string",  # The metric is a string.
                            "enum": ["attrition_rate", "count", "mean_income"],  # Allowed metric names.
                            "description": "Metric to compute per group. Default: attrition_rate.",  # Help text.
                        },
                    },
                    "required": ["group_col"],  # Only group_col is mandatory.
                },
            },
        },
        {  # Schema for create_chart.
            "type": "function",  # Marks this entry as a function tool.
            "function": {  # Function description object.
                "name": "create_chart",  # Tool (function) name.
                "description": "Create and save a bar chart of attrition rate by a categorical column. "  # Description part 1.
                               "Returns the PNG path, which the UI displays to the user.",  # Description part 2.
                "parameters": {  # Parameter schema.
                    "type": "object",  # Parameters are a JSON object.
                    "properties": {"group_col": group_col_schema},  # Only the grouping column parameter.
                    "required": ["group_col"],  # The grouping column is mandatory.
                },
            },
        },
        {  # Schema for predict_attrition.
            "type": "function",  # Marks this entry as a function tool.
            "function": {  # Function description object.
                "name": "predict_attrition",  # Tool (function) name.
                "description": "Predict the probability that an employee will leave (Attrition = Yes) "  # Description part 1.
                               "using the trained ML model. Provide any subset of employee features; "  # Description part 2.
                               "omitted features use training-set defaults.",  # Description part 3.
                "parameters": {  # Parameter schema.
                    "type": "object",  # Parameters are a JSON object.
                    "properties": props,  # One property per dataset feature.
                    "required": [],  # All features are optional.
                },
            },
        },
        {  # Schema for top_risk_factors.
            "type": "function",  # Marks this entry as a function tool.
            "function": {  # Function description object.
                "name": "top_risk_factors",  # Tool (function) name.
                "description": "Return the top features (with coefficients / importances) that "  # Description part 1.
                               "influence attrition in the trained model.",  # Description part 2.
                "parameters": {  # Parameter schema.
                    "type": "object",  # Parameters are a JSON object.
                    "properties": {  # Defines the "n" parameter.
                        "n": {"type": "integer", "description": "Number of features (1-20). Default 10."}  # Integer count parameter.
                    },
                    "required": [],  # The parameter is optional.
                },
            },
        },
    ]


TOOL_MAP = {  # Maps tool names (used by the LLM) to Python functions.
    "dataset_overview": dataset_overview,  # Overview tool.
    "column_stats": column_stats,  # Column statistics tool.
    "group_analysis": group_analysis,  # Grouped analysis tool.
    "create_chart": create_chart,  # Chart creation tool.
    "predict_attrition": predict_attrition,  # Prediction tool.
    "top_risk_factors": top_risk_factors,  # Feature importance tool.
}

try:  # Tries to build the tool schemas at import time...
    TOOL_SCHEMAS = _build_tool_schemas()  # ...which requires the artifacts folder to exist.
except Exception as exc:  # pragma: no cover - only if artifacts are missing  # If building fails (missing artifacts)...
    TOOL_SCHEMAS = []  # ...exposes an empty tool list so the app can still start.
    _schema_error = str(exc)  # ...and stores the error message for debugging.


def execute_tool(name: str, arguments: dict | None = None):
    """Execute a tool by name safely; always returns a JSON-serialisable dict."""
    fn = TOOL_MAP.get(name)  # Looks up the tool function by name.
    if fn is None:  # If the tool name does not exist...
        return {"error": f"Unknown tool '{name}'. Available tools: {sorted(TOOL_MAP)}"}  # ...returns an error listing valid tools.
    args = arguments or {}  # Falls back to an empty dict if no arguments were given.
    if not isinstance(args, dict):  # If the arguments are not a JSON object...
        return {"error": "Tool arguments must be a JSON object."}  # ...returns an argument error.
    try:  # Tries to call the tool with the given keyword arguments...
        return fn(**args)  # ...and returns its result dict.
    except TypeError as exc:  # If the argument names/types are wrong...
        return {"error": f"Invalid arguments for '{name}': {exc}"}  # ...returns a clear argument error.
    except Exception as exc:  # If the tool raises any other error...
        return {"error": str(exc)}  # ...returns the error message as a dict.


if __name__ == "__main__":  # Runs a built-in smoke test when this file is executed directly.
    demo_calls = [  # List of (tool name, arguments) pairs to test.
        ("dataset_overview", {}),  # Calls the dataset overview tool.
        ("column_stats", {"column": "MonthlyIncome"}),  # Gets stats for a numeric column.
        ("column_stats", {"column": "Department"}),  # Gets stats for a categorical column.
        ("group_analysis", {"group_col": "Department"}),  # Attrition rate by department.
        ("group_analysis", {"group_col": "OverTime"}),  # Attrition rate by overtime status.
        ("create_chart", {"group_col": "JobRole"}),  # Creates a chart by job role.
        ("predict_attrition", {"Gender": "Male", "Department": "Sales", "OverTime": "Yes",  # Example employee profile part 1.
                               "MonthlyIncome": 3000, "Age": 30, "JobRole": "Sales Executive"}),  # Example employee profile part 2.
        ("top_risk_factors", {"n": 8}),  # Returns the top 8 risk factors.
    ]
    for tool_name, tool_args in demo_calls:  # Loops over every demo call.
        result = execute_tool(tool_name, tool_args)  # Executes the tool safely.
        print(f"\n>>> {tool_name}({tool_args})")  # Prints a header showing which tool was called.
        print(json.dumps(result, indent=2, default=str)[:1500])  # Prints the first 1500 characters of the JSON result.
