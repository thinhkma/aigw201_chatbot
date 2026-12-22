"""Exploratory Data Analysis (EDA) for the HR Employee Attrition dataset.

Saves PNG charts into artifacts/ and prints key insights to the console.
Run: python eda.py
"""

import json  # Imports json to save the EDA summary as a JSON file.

import matplotlib  # Imports matplotlib for creating charts.
matplotlib.use("Agg")  # Uses the non-interactive Agg backend so charts can be saved without a display window.
import matplotlib.pyplot as plt  # Imports the plotting interface.

from data_pipeline import (  # Imports shared constants and helpers from the data pipeline.
    ARTIFACTS_DIR,  # Folder for output files.
    TARGET,  # Name of the target column.
    clean_data,  # Function that cleans the dataset.
    load_data,  # Function that loads the CSV file.
    split_features_target,  # Function that separates features and target.
)

plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.grid": True,  # Sets global chart style options.
                     "grid.alpha": 0.3, "axes.axisbelow": True})  # Makes grid lines faint and behind the bars.


def save_bar(series, title, xlabel, ylabel, filename, color="#2563eb", rotate=0):
    """Draw a labelled bar chart from a pandas Series and save it as a PNG file."""
    fig, ax = plt.subplots(figsize=(7, 4))  # Creates a figure and axes with a fixed size.
    bars = ax.bar(series.index.astype(str), series.values, color=color)  # Draws one bar per category.
    ax.set_title(title, fontsize=12, fontweight="bold")  # Sets the chart title.
    ax.set_xlabel(xlabel)  # Sets the x-axis label.
    ax.set_ylabel(ylabel)  # Sets the y-axis label.
    if rotate:  # If a rotation angle was provided...
        ax.tick_params(axis="x", rotation=rotate)  # ...rotates the x-axis tick labels.
    for b, v in zip(bars, series.values):  # Loops over each bar and its value.
        label = f"{v:.2f}" if isinstance(v, float) and v < 10 else f"{v}"  # Formats rates with two decimals and counts as integers.
        ax.text(b.get_x() + b.get_width() / 2, v, label,  # Places the value label above the centre of each bar.
                ha="center", va="bottom", fontsize=8)  # Centres the text horizontally and aligns it to the bottom.
    fig.tight_layout()  # Adjusts spacing so labels are not clipped.
    fig.savefig(ARTIFACTS_DIR / filename)  # Saves the chart into the artifacts folder.
    plt.close(fig)  # Frees memory by closing the figure.


def main():
    """Run all EDA steps, save charts and summary statistics."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)  # Ensures the artifacts folder exists.

    raw = load_data()  # Loads the raw dataset.
    df = clean_data(raw)  # Cleans the dataset.
    X, y = split_features_target(df)  # Separates features and target (target is used for analysis).

    summary = {  # Builds a dictionary with general dataset statistics.
        "rows": int(raw.shape[0]),  # Number of rows in the raw data.
        "columns_raw": int(raw.shape[1]),  # Number of columns in the raw data.
        "columns_after_drop": int(df.shape[1]),  # Number of columns after dropping useless ones.
        "missing_values": int(raw.isna().sum().sum()),  # Total count of missing cells.
        "duplicated_rows": int(raw.duplicated().sum()),  # Total count of duplicated rows.
        "attrition_yes": int((df[TARGET] == 1).sum()),  # Number of employees who left.
        "attrition_no": int((df[TARGET] == 0).sum()),  # Number of employees who stayed.
        "attrition_rate": round(float(df[TARGET].mean()), 4),  # Overall share of employees who left.
    }

    # 1. Class distribution
    counts = df[TARGET].map({1: "Yes", 0: "No"}).value_counts().reindex(["No", "Yes"])  # Counts No/Yes in a fixed order.
    save_bar(counts, "Attrition class distribution (imbalanced)",  # Draws the class distribution bar chart.
             "Attrition", "Number of employees", "eda_class_distribution.png",  # Sets labels and output filename.
             color="#2563eb")  # Uses blue for the bars.

    # 2. Attrition rate by Department
    dep = df.groupby("Department")[TARGET].mean().sort_values(ascending=False)  # Mean of 0/1 target equals attrition rate per department.
    save_bar(dep, "Attrition rate by Department", "Department", "Attrition rate",  # Draws attrition rate by department.
             "eda_attrition_by_department.png", color="#dc2626")  # Uses red for the bars.
    summary["attrition_rate_by_department"] = {k: round(float(v), 4) for k, v in dep.items()}  # Stores department rates in the summary.

    # 3. Attrition rate by OverTime
    ot = df.groupby("OverTime")[TARGET].mean().reindex(["No", "Yes"])  # Attrition rate for overtime No and Yes.
    save_bar(ot, "Attrition rate by OverTime", "OverTime", "Attrition rate",  # Draws attrition rate by overtime status.
             "eda_attrition_by_overtime.png", color="#ea580c")  # Uses orange for the bars.
    summary["attrition_rate_by_overtime"] = {k: round(float(v), 4) for k, v in ot.items()}  # Stores overtime rates in the summary.

    # 4. Attrition rate by JobRole
    role = df.groupby("JobRole")[TARGET].mean().sort_values(ascending=False)  # Attrition rate per job role, sorted high to low.
    save_bar(role, "Attrition rate by JobRole", "JobRole", "Attrition rate",  # Draws attrition rate by job role.
             "eda_attrition_by_jobrole.png", color="#7c3aed", rotate=35)  # Uses purple bars and rotates labels.
    summary["attrition_rate_by_jobrole"] = {k: round(float(v), 4) for k, v in role.items()}  # Stores job role rates in the summary.

    # 5. Correlation heatmap of numeric features (top 15 by |corr| with target)
    numeric_df = df.select_dtypes(include=["int64", "int32", "float64", "float32"])  # Keeps only numeric columns.
    corr = numeric_df.corr()  # Computes the correlation matrix between numeric columns.
    target_corr = corr[TARGET].drop(TARGET).abs().sort_values(ascending=False)  # Ranks features by absolute correlation with the target.
    top_cols = list(target_corr.head(14).index) + [TARGET]  # Takes the top 14 features plus the target itself.
    sub = corr.loc[top_cols, top_cols]  # Extracts the smaller correlation matrix for plotting.

    fig, ax = plt.subplots(figsize=(9, 7))  # Creates a larger figure for the heatmap.
    im = ax.imshow(sub.values, cmap="RdBu_r", vmin=-1, vmax=1)  # Displays the correlation matrix as colours from -1 to 1.
    ax.set_xticks(range(len(sub.columns)))  # Places x-axis ticks at each column position.
    ax.set_yticks(range(len(sub.columns)))  # Places y-axis ticks at each row position.
    ax.set_xticklabels(sub.columns, rotation=55, ha="right", fontsize=8)  # Sets rotated column labels.
    ax.set_yticklabels(sub.columns, fontsize=8)  # Sets row labels.
    for i in range(len(sub.columns)):  # Loops over rows of the matrix.
        for j in range(len(sub.columns)):  # Loops over columns of the matrix.
            ax.text(j, i, f"{sub.values[i, j]:.2f}", ha="center", va="center",  # Prints the correlation value in each cell.
                    fontsize=6.5, color="black")  # Uses a small black font.
    ax.set_title("Correlation heatmap (top features vs Attrition)", fontsize=12, fontweight="bold")  # Sets the heatmap title.
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)  # Adds a colour scale bar next to the heatmap.
    fig.tight_layout()  # Adjusts layout to avoid clipping.
    fig.savefig(ARTIFACTS_DIR / "eda_correlation_heatmap.png")  # Saves the heatmap image.
    plt.close(fig)  # Closes the figure to free memory.

    summary["top_correlations_with_attrition"] = {  # Stores the 8 strongest correlations with the target.
        k: round(float(corr[TARGET][k]), 4) for k in target_corr.head(8).index  # Keeps the sign of each correlation.
    }

    # 6. Monthly income vs Attrition (boxplot)
    fig, ax = plt.subplots(figsize=(6, 4))  # Creates a new figure for the boxplot.
    groups = [df.loc[df[TARGET] == 0, "MonthlyIncome"], df.loc[df[TARGET] == 1, "MonthlyIncome"]]  # Separates income of stayers and leavers.
    ax.boxplot(groups, tick_labels=["Stayed (No)", "Left (Yes)"])  # Draws one boxplot per group.
    ax.set_ylabel("MonthlyIncome")  # Sets the y-axis label.
    ax.set_title("MonthlyIncome by Attrition", fontsize=12, fontweight="bold")  # Sets the chart title.
    fig.tight_layout()  # Adjusts layout to avoid clipping.
    fig.savefig(ARTIFACTS_DIR / "eda_income_by_attrition.png")  # Saves the boxplot image.
    plt.close(fig)  # Closes the figure to free memory.

    summary["mean_monthly_income"] = {  # Stores the average income for each group.
        "stayed": round(float(df.loc[df[TARGET] == 0, "MonthlyIncome"].mean()), 1),  # Average income of employees who stayed.
        "left": round(float(df.loc[df[TARGET] == 1, "MonthlyIncome"].mean()), 1),  # Average income of employees who left.
    }

    (ARTIFACTS_DIR / "eda_summary.json").write_text(  # Writes the summary dictionary to a JSON file.
        json.dumps(summary, indent=2), encoding="utf-8"  # Formats the JSON with indentation and UTF-8 encoding.
    )

    print("=== EDA SUMMARY ===")  # Prints a header for the console output.
    print(json.dumps(summary, indent=2))  # Prints the full summary as formatted JSON.
    print("Charts saved to:", ARTIFACTS_DIR)  # Prints where the chart images were saved.


if __name__ == "__main__":  # Runs main() only when this file is executed directly.
    main()  # Starts the EDA process.
