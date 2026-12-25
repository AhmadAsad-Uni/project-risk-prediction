# RiskLens — FastAPI + React + GSAP

A web add-on for the existing `project-risk-prediction` repository. It does not replace the notebooks or retrain any model. The intended deployed model is the final binary XGBoost pipeline (0 = Low/Medium, 1 = High/Critical), based on the previous project results. The live repository and original model were not accessible during creation, so the actual artifact must be checked locally. No model file is bundled or fabricated.

## Install on Windows

Extract `risk-web` into the root of your existing repository, alongside `data`, `models`, and `notebooks`. Keep the existing files unchanged. Install Node.js 20 or 22 and Python 3.13 (prefer the exact environment used to save the model). From the repository root:

```powershell
cd risk-web
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload --port 8000
```

In a second terminal, from the repository root:

```powershell
cd risk-web\frontend
npm install
npm run dev
```

Open http://localhost:5173. API documentation: http://127.0.0.1:8000/docs. Health check: http://127.0.0.1:8000/api/health.

The API locates exactly one XGBoost `.joblib` or `.pkl` file in `models/models-new`. If the file is named differently or there are multiple candidates, use the verified final pipeline explicitly before starting Uvicorn:

```powershell
$env:RISK_MODEL_PATH = 'C:\full\path\to\your\verified-final-xgboost.joblib'
```

Only load trusted artifacts saved by your own team. If the artifact is not a fitted scikit-learn Pipeline, contains custom transformers defined in a notebook, or was saved with different library versions, review the existing training/export code and match its environment before inference. `requirements.txt` uses the previously reported scikit-learn and pandas versions; XGBoost and other dependency versions need confirmation against the original training environment. Do not silently retrain or replace the model to make the website run.

## Update: quick input and evaluation exports

Copy this update over the existing `risk-web` folder (keep `.venv` and `frontend/node_modules`). Install the added Excel reader using the existing environment: ` .\.venv\Scripts\python.exe -m pip install openpyxl ` from `risk-web`. Restart the backend and frontend.

The Assessment page now accepts one pasted project: JSON, CSV, or tab-separated Excel data with a header. A headerless row is accepted in exact fitted model feature order (or original dataset order if its column count uniquely matches). Copy the model column header using the button. Named extra columns, including the target, are ignored; required values and categories must be valid. No missing values are silently invented. The known `COMPLEXITY_SCORE` to `Estimated_Complexity_Score` rename is supported. Use **Fill form** to review, or **Paste & predict** to submit directly.

Results searches the final model directory, `docs`, `results`, and `models` for matching CSV or XLSX files. Each displayed table identifies its source. Verify the source against the final binary evaluation, especially when multiple exports exist. You may explicitly select a verified folder or workbook using `$env:RISK_RESULTS_PATH = 'C:\path\to\evaluation.xlsx'` before starting FastAPI. Missing tables are never fabricated. Recognized workbook tabs include Binary Model Results, Validation Results, and Feature Importance. Inspect `/api/results` for discovered files and warnings.

## What the app does

- `/`: landing page and project workflow.
- `/assess`: multi-step input form generated from fitted pipeline feature names and category options; optional dataset example if all inputs exist in the CSV; real prediction from the API only.
- `/methodology`: binary target, selected model and architecture.
- `/results`: read-only comparison, cross-validation and feature importance tables from the existing CSV or Excel exports (when present). Other models are not loaded.
- `/about`: purpose, team and limitations.
- GSAP entry animations, scroll-triggered reveals, scroll progress, and animated radar artwork (illustration, not prediction data). Reduced-motion preference is respected.
- The model is loaded once at startup. Form values are converted into a DataFrame in training-column order. The fitted pipeline handles its own preprocessing and calls `predict` and `predict_proba`. The latter returns model-estimated class probabilities, not necessarily calibrated real-world failure probabilities.
- No prediction or demo data is fabricated if the model fails to load; the API returns 503 and the UI shows an error. Numeric observed ranges are informational, not hard constraints. Check feature availability before project start, business units, and valid numeric ranges against the actual feature dictionary.

## Production build (one server)

From `risk-web/frontend`, run `npm install` and `npm run build`. Then from `risk-web`, run `python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000` using the virtual environment. The API serves the built React site on the same origin. For Render, use a build environment with both Python and Node and ensure the model artifact is included. No public deployment is performed by this archive.

## Verify before submission

1. Check the assignment: the previously retrieved handout listed Flask/Django/Streamlit, not FastAPI. Confirm your instructor accepts FastAPI and a single prediction model before submitting. The requested website does not implement general dataset upload, model selection/training or confusion-matrix/ROC plots, which are also listed in the handout.
2. Confirm the selected binary artifact, training dependency versions, field names and target mapping against the notebooks.
3. Verify `/api/health` returns `ready: true`, and `/api/schema` matches training inputs. If the pipeline was fitted on engineered features, confirm their formulas and expose the appropriate raw inputs before presenting to users.
4. Compare API predictions on known test rows against the notebook's `predict` and `predict_proba`. Check invalid inputs and both predicted classes.
5. Run the React production build and test all pages on desktop/mobile.

This add-on was checked with a synthetic XGBoost test fixture, not your real saved model. Frontend dependency installation/build and actual repo integration still require local verification.

## Input validation (v1.2)

The fitted pipeline determines the feature names and valid categories. Numeric fields use the finite minimum and maximum observed in the local original CSV as conservative inference limits, not theoretical domain limits. Numeric columns with entirely integral observed values require whole numbers; count fields also require whole numbers. Known count, budget and timeline fields cannot be negative. If a numeric column has no matching data, its range is marked unverified (known count/budget/timeline rules still apply). Check `/api/schema` for `min`, `max`, `integer` and `range_source` per numeric field.

React shows the allowed range and inline errors, counts only valid entries, and blocks progression/submission of invalid entries. FastAPI independently enforces the same constraints on both `/api/predict` and `/api/import-input`, including Excel/CSV/JSON paste. Values are not silently clipped or changed. Dataset-derived bounds are intentionally conservative and may exclude otherwise plausible projects. Verify them against the original feature definitions before expanding them.

No retraining or new ML dependencies are required.
