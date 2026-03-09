# Cars Dashboard (Streamlit)

## What this is
Interactive Formula-1 themed Streamlit dashboard for `cars_clean.csv` with:
- Descriptive analytics
- EV vs Petrol price modeling (full + winsorized)
- SHAP explainability
- Interactive prediction

## Project files
- `app.py` - main Streamlit app
- `cars_clean.csv` - dataset
- `requirements.txt` - Python dependencies

## Quick start
1. Create and activate a virtual environment (recommended):
   - macOS/Linux:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the app:
   ```bash
   streamlit run app.py
   ```
4. Open the URL shown in terminal (usually `http://localhost:8501`).

## Notes
- Keep `cars_clean.csv` in the same folder as `app.py`.
- If `xgboost` is unavailable, the app automatically uses a Gradient Boosting fallback.
- Trained model bundle is persisted at `artifacts/analysis_bundle.joblib` and reused on startup.
- Use the sidebar button `Retrain Models Now` to force retraining and overwrite the saved bundle.
