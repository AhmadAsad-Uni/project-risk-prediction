# Evaluation export provenance

`binary_model_results.csv` and `feature_importance.csv` were copied from `project-risk-prediction-final.zip` (project-risk-prediction/docs). They were not recomputed.

XGBoost test metrics match the saved notebook output to four decimal places. SVM CV accuracy differs: archive 0.887857 vs notebook 0.890357.

With XGBoost 3.5.0 and scikit-learn 1.8.0, the loaded XGBoost pipeline matched the archived test metrics on the known 1,200-row split (see risk-web/backend/test_model_compatibility.py).

This is a regression check, not independent validation or proof of full cross-version compatibility. Other exports remain unverified against the loaded model files.

The original training version is unknown and the XGBoost serialization warning remains. The backend pins 3.5.0 to the tested runtime, not the training version.

Notebook: notebooks/04_model_evaluation.ipynb. Verify or re-run evaluation before treating all results as current.
