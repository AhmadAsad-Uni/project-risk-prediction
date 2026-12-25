# Project Risk Prediction
Predict the lower-risk (Low/Medium = 0) or higher-risk (High/Critical = 1) group before initiation using five independent classifiers. This does not predict observed failure or success.

## Run the project
Install Python and the dependencies, then open Jupyter from the notebooks folder:

```bash
python -m pip install -r requirements.txt
cd notebooks
jupyter notebook
```

1. `01_data_exploration.ipynb`: explore the original data.
2. `02_preprocessing.ipynb`: select features, encode the target, split 70/30 and define the preprocessing pipeline.
3. `03_model_training.ipynb`: separate training, 5-fold stratified CV, grid search and saving sections for five classifiers. Run only if you want to retrain. The executed outputs and fitted models are included.
4. `04_model_evaluation.ipynb`: loads the five saved models and validation results without retraining. Generates metrics, confusion matrices, ROC curves, comparison and feature importance.

Notebook 03 and 04 run notebook 02 automatically. If you simply want to see results, open the executed notebooks or run 04. If you change the data, preprocessing or split, rerun 03 before 04.

## Results
XGBoost was selected by mean training CV accuracy (89.89%). Its test accuracy was 89.42%, macro F1 89.30%, and ROC AUC 0.9662. The 90% test accuracy target was not reached.

The test rows were previously inspected; these results are retrospective. Confirm the binary task, dataset provenance/license and pre-start feature definitions with the TA.

## Saved files
- `models/models-new/*.joblib`: five fitted sklearn pipelines (load trusted files only). Each accepts a DataFrame with the 42 original selected feature names. SVM exposes `decision_function` for ROC scores.
- `docs/validation_results.csv`: baseline and tuned CV means, standard deviations and best parameters.
- `docs/binary_model_results.csv`: final CV/test comparison.
- `docs/feature_importance.csv`: descriptive feature importance.
- `docs/feature_dictionary.md`: input schema.
- `docs/Project_Risk_Prediction_Report.pdf` and `docs/Project_Risk_Prediction_Presentation.pptx`: model-stage drafts; add final student details, data source and app demo before submission.

See `docs/project_status.md` for remaining work. The website and deployment are a separate stage.
