# Manager AI Assistant — AIGW201 Coursework MVP

An AI chatbot that works as an assistant for a manager: human-like English chat,
data analysis on an HR dataset, an ML attrition model, and **function calling**
so the LLM can call Python tools for real numbers, charts and predictions.

## Features (mapped to the coursework)

| Task | Where | What it does |
|---|---|---|
| Task 1 – AI Chatbot | `app.py` | Streamlit chat UI, multi-turn memory (`st.session_state`), DeepSeek API (model `deepseek-chat` via the OpenAI-compatible SDK), system prompt for the manager-assistant persona |
| Task 2 – Data pipeline + ML model | `data_pipeline.py`, `eda.py`, `train_model.py` | Load → clean → EDA charts → stratified split → Pipeline(StandardScaler + OneHotEncoder) → Logistic Regression & Random Forest → metrics, confusion matrix, ROC, feature importance → `artifacts/model.joblib` |
| Task 3 – Function calling | `tools.py`, `app.py` | 6 tools exposed as JSON schemas; LLM calls them, results are sent back and summarised for the manager; charts are rendered in the UI |

## Project structure

```
aigw201_chatbot/
├─ app.py                 # Streamlit UI + chat + function-calling loop
├─ data_pipeline.py       # load, clean, feature types, split, preprocessor
├─ eda.py                 # EDA charts + summary json
├─ train_model.py         # train/evaluate models, save artifacts
├─ tools.py               # assistant tools + tool schemas + dispatcher
├─ requirements.txt
├─ .env.example           # copy to .env and add your API key
├─ data/WA_Fn-UseC_-HR-Employee-Attrition.csv
└─ artifacts/             # generated: model.joblib, metrics.json, *.png, ...
```

## Setup & run (Windows / macOS / Linux)

```bash
# 1. (optional) create a virtual environment
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

# 2. install dependencies
pip install -r requirements.txt

# 3. create .env and add your DeepSeek API key
#    copy .env.example -> .env, then edit it
#    DEEPSEEK_API_KEY=sk-...

# 4. run the pipeline, EDA and training (creates artifacts/)
python data_pipeline.py
python eda.py
python train_model.py

# 5. (optional) smoke-test all tools without an API key
python tools.py

# 6. launch the chatbot
streamlit run app.py
```

Then open http://localhost:8501 and start chatting. The DeepSeek API key is loaded
from `.env` automatically (it can also be entered in the sidebar).

## Dataset

IBM HR Analytics Employee Attrition & Performance (1,470 employees, 35 columns,
target `Attrition`). Source: IBM sample dataset, distributed in the IBM
`employee-attrition-aif360` repository
(https://raw.githubusercontent.com/IBM/employee-attrition-aif360/master/data/emp_attrition.csv).
Included at `data/WA_Fn-UseC_-HR-Employee-Attrition.csv`.

## The 6 assistant tools (`tools.py`)

| Tool | Purpose |
|---|---|
| `dataset_overview()` | shape, columns, attrition rate, sample rows, model metrics |
| `column_stats(column)` | numeric summary or value counts for one column |
| `group_analysis(group_col, metric)` | attrition rate / count / mean income per group |
| `create_chart(group_col)` | saves `artifacts/chart_<col>.png` and returns the path |
| `predict_attrition(employee)` | predicts Attrition Yes/No + probability with the trained model |
| `top_risk_factors(n)` | top features driving attrition (coefficients / importances) |

All tools return JSON-serialisable dicts and errors are caught by `execute_tool`.

## Demo prompts for screenshots

1. "Give me an overview of the employee dataset."
2. "Which department has the highest attrition rate?"
3. "Show me attrition by OverTime as a chart."
4. "What is the average monthly income of employees who left vs stayed?"
5. "Which factors drive attrition the most?"
6. "Predict attrition for a 30-year-old Sales Executive in Sales who works overtime and earns 3000 per month."

For each turn the UI shows a **"Tool called: …"** expander with the arguments
and the JSON result returned by Python, which is the evidence for Task 3.

## Generated artifacts (for the report)

- EDA: `eda_class_distribution.png`, `eda_attrition_by_department.png`,
  `eda_attrition_by_overtime.png`, `eda_attrition_by_jobrole.png`,
  `eda_correlation_heatmap.png`, `eda_income_by_attrition.png`, `eda_summary.json`
- Model: `model.joblib` (best), `model_logistic_regression.joblib`,
  `model_random_forest.joblib`, `metrics.json`, `model_meta.json`,
  `cm_logistic_regression.png`, `cm_random_forest.png`, `roc_curve.png`,
  `feature_importance_logistic_regression.png`,
  `feature_importance_random_forest.png`
- Charts created by the chatbot tool: `artifacts/chart_<Column>.png`

## Notes / limitations

- Model metrics come from a single stratified 80/20 split (`random_state=42`) and
  are written to `artifacts/metrics.json` — use those exact numbers in the report.
- `predict_attrition` fills omitted features with training-set medians/modes;
  predictions are most reliable when the key fields are supplied (see `note` in the result).
- Do not commit `.env` or API keys.
- AI use should be acknowledged according to your university's policy.
