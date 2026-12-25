"""Synthetic fixture tests only: no substitute for the team's model."""
import os
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import joblib
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier
from backend.main import app, read_results, RiskService

class ApiTest(unittest.TestCase):
    def test_pipeline_and_validation(self):
        X = pd.DataFrame({'size': [1,2,3,4,5,6,7,8], 'kind': ['a','a','a','a','b','b','b','b']})
        prep = ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore'), ['kind']), ('num', 'passthrough', ['size'])])
        model = Pipeline([('prep', prep), ('classifier', XGBClassifier(n_estimators=3,max_depth=1,n_jobs=1))]).fit(X,[0,0,0,0,1,1,1,1])
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)/'fixture.joblib'
            joblib.dump(model,p)
            old = os.environ.get('RISK_MODEL_PATH')
            os.environ['RISK_MODEL_PATH'] = str(p)
            try:
                with TestClient(app) as client:
                    self.assertTrue(client.get('/api/health').json()['ready'])
                    schema = client.get('/api/schema').json()
                    self.assertEqual(schema['fields'][1]['options'], ['a','b'])
                    features = {'size': 7, 'kind': 'b'}
                    res = client.post('/api/predict',json={'features':features})
                    self.assertEqual(res.status_code,200)
                    self.assertEqual(res.json()['label'],int(model.predict(pd.DataFrame([features]))[0]))
                    self.assertAlmostEqual(res.json()['probabilities']['higher'],float(model.predict_proba(pd.DataFrame([features]))[0,1]))
                    for pasted in ['7,b', 'kind,size\nb,7', 'kind\tsize\tRisk_Level\nb\t7\tHigh', '{"size":7,"kind":"b"}']:
                        imported = client.post('/api/import-input', json={'text':pasted})
                        self.assertEqual(imported.status_code, 200, imported.text)
                        self.assertEqual(imported.json()['features'], features)
                        actual = client.post('/api/predict', json=imported.json()).json()
                        self.assertEqual(actual, res.json())
                    for pasted in ['7', '7,wrong', '{"size":null,"kind":"b"}', 'size,size\n7,8']:
                        self.assertEqual(client.post('/api/import-input', json={'text':pasted}).status_code, 422)
                    self.assertEqual(client.post('/api/predict',json={'features':{'size':7}}).status_code,422)
                    self.assertEqual(client.post('/api/predict',json={'features':{'size':7,'kind':'wrong'}}).status_code,422)
            finally:
                if old is None: os.environ.pop('RISK_MODEL_PATH',None)
                else: os.environ['RISK_MODEL_PATH'] = old

    def test_numeric_limits_on_both_endpoints(self):
        X = pd.DataFrame({'Team_Size': [2, 3, 4, 5, 6, 7],
                          'Score': [1, 2, 3, 7, 8, 10],
                          'Project_Budget_USD': [100.5, 200.5, 300.5, 400.5, 500.5, 600.5],
                          'kind': ['a', 'a', 'a', 'b', 'b', 'b']})
        prep = ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore'), ['kind']),
                                  ('num', 'passthrough', list(X.columns[:3]))])
        model = Pipeline([('prep', prep), ('classifier', XGBClassifier(n_estimators=2, max_depth=1, n_jobs=1))]).fit(X, [0,0,0,1,1,1])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'data').mkdir()
            X.to_csv(root / 'data' / 'project_risk_raw_dataset.csv', index=False)
            artifact = root / 'fixture.joblib'
            joblib.dump(model, artifact)
            with patch.dict(os.environ, {'RISK_MODEL_PATH': str(artifact)}), patch('backend.main.ROOT', root), TestClient(app) as client:
                self.assertTrue(client.get('/api/health').json()['ready'])
                fields = {f['name']: f for f in client.get('/api/schema').json()['fields']}
                self.assertEqual((fields['Score']['min'], fields['Score']['max'], fields['Score']['integer']), (1,10,True))
                self.assertFalse(fields['Project_Budget_USD']['integer'])
                good = {'Team_Size': 2, 'Score': 10, 'Project_Budget_USD': 100.5, 'kind': 'a'}
                self.assertEqual(client.post('/api/predict', json={'features': good}).status_code, 200)
                self.assertEqual(client.post('/api/import-input', json={'text': '2,10,100.5,a'}).status_code, 200)
                import json
                for name, value in [('Team_Size', -2), ('Team_Size', 2.5), ('Score', 0), ('Score', 11), ('Score', 5.5), ('Project_Budget_USD', -1), ('Project_Budget_USD', 700), ('kind', 'unknown')]:
                    bad = {**good, name: value}
                    with self.subTest(name=name, value=value):
                        self.assertEqual(client.post('/api/predict', json={'features': bad}).status_code, 422)
                        self.assertEqual(client.post('/api/import-input', json={'text': json.dumps(bad)}).status_code, 422)
                        row = ','.join(str(bad[k]) for k in X.columns)
                        self.assertEqual(client.post('/api/import-input', json={'text': row}).status_code, 422)
        # Known domain rule remains active if the raw CSV is unavailable.
        service = RiskService(model)
        with self.assertRaises(ValueError):
            service.validate({**good, 'Team_Size': -1})
        with self.assertRaises(ValueError):
            service.validate({**good, 'Project_Budget_USD': -1})

    def test_results_discovery(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            docs = root / 'docs'
            docs.mkdir()
            frame = pd.DataFrame({'Model':['XGBoost'], 'Accuracy':[.89]})
            with pd.ExcelWriter(docs / 'evaluation.xlsx', engine='openpyxl') as writer:
                frame.to_excel(writer, sheet_name='Binary Model Results', index=False)
                frame.to_excel(writer, sheet_name='Validation Results', index=False)
                pd.DataFrame({'Feature':['size'], 'Importance':[.2]}).to_excel(writer, sheet_name='Feature Importance', index=False)
            output = read_results(root)
            self.assertEqual(len(output['tables']), 3)
            self.assertEqual(output['tables'][0]['rows'], [['XGBoost', .89]])
            self.assertEqual(output['warnings'], [])
            self.assertEqual(read_results(root, docs / 'evaluation.xlsx')['tables'], output['tables'])
            # A final export under models-new takes priority over docs.
            folder = root / 'models' / 'models-new'
            folder.mkdir(parents=True)
            frame.assign(Accuracy=.91).to_csv(folder / 'binary_model_results.csv', index=False)
            self.assertEqual(read_results(root)['tables'][0]['rows'], [['XGBoost', .91]])

if __name__ == '__main__': unittest.main()
