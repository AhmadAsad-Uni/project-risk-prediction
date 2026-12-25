"""Serve the existing final binary XGBoost pipeline. No training at runtime."""
from pathlib import Path
from contextlib import asynccontextmanager
import os
import math
import logging
import csv
import io
import json
import re

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

WEB = Path(__file__).resolve().parents[1]
ROOT = WEB.parent
DIST = WEB / 'frontend' / 'dist'
log = logging.getLogger(__name__)


def find_model():
    explicit = os.getenv('RISK_MODEL_PATH')
    if explicit:
        return Path(explicit).expanduser().resolve()
    folder = ROOT / 'models' / 'models-new'
    matches = [p for p in folder.glob('*') if p.suffix.lower() in {'.joblib', '.pkl'}
               and 'xgboost' in p.stem.lower().replace('_', '').replace('-', '')]
    if len(matches) != 1:
        raise ValueError('Expected exactly one XGBoost artifact in models/models-new. Set RISK_MODEL_PATH to the verified final binary pipeline.')
    return matches[0]


def category_options(model, names):
    """Extract actual categorical levels from fitted encoders, not guesses."""
    result = {}
    def walk(obj, columns):
        if isinstance(obj, ColumnTransformer):
            for _, trans, cols in obj.transformers_:
                if isinstance(cols, slice):
                    cols = columns[cols]
                elif isinstance(cols, str):
                    cols = [cols]
                else:
                    cols = list(cols)
                    if cols and isinstance(cols[0], (bool, np.bool_)):
                        cols = [c for c, keep in zip(columns, cols) if keep]
                    elif cols and isinstance(cols[0], (int, np.integer)):
                        cols = [columns[int(i)] for i in cols]
                if not isinstance(trans, str):
                    walk(trans, list(cols))
        elif isinstance(obj, (OneHotEncoder, OrdinalEncoder)):
            for name, values in zip(columns, obj.categories_):
                result[name] = [v.item() if isinstance(v, np.generic) else v for v in values if not pd.isna(v)]
        elif hasattr(obj, 'steps'):
            for _, step in obj.steps:
                walk(step, columns)
    walk(model, names)
    return result


def normalize(value):
    return re.sub(r'[^a-z0-9]', '', str(value).lower())


def numeric_constraints(name, values=None):
    """Use the dataset's observed domain as a conservative inference guard.

    Observed extrema are not necessarily theoretical limits. Known physical
    constraints still apply, and unknown domains are not guessed.
    """
    key = normalize(name)
    rules = {'integer': False, 'min': None, 'max': None, 'range_source': 'unverified'}
    if values is not None:
        finite = pd.to_numeric(values, errors='coerce').dropna().astype(float)
        finite = finite[np.isfinite(finite)]
        if len(finite):
            low, high = float(finite.min()), float(finite.max())
            rules.update(min=low, max=high, integer=bool((finite % 1 == 0).all()),
                         range_source='dataset')
    # Counts must be whole numbers, even when missing values made the CSV float.
    count = key in {'teamsize', 'stakeholdercount'} or key.endswith('count')
    nonnegative = count or key in {'projectbudgetusd', 'estimatedtimelinemonths'}
    if count:
        rules['integer'] = True
    if nonnegative:
        floor = 1 if key == 'teamsize' else 0
        rules['min'] = max(floor, rules['min']) if rules['min'] is not None else floor
        if rules['range_source'] == 'unverified':
            rules['range_source'] = 'known domain'
    if rules['integer']:
        if rules['min'] is not None:
            rules['min'] = math.ceil(rules['min'])
        if rules['max'] is not None:
            rules['max'] = math.floor(rules['max'])
    if rules['min'] is not None and rules['max'] is not None and rules['min'] > rules['max']:
        raise ValueError(f'No valid range for {name}; check the dataset.')
    return rules


class RiskService:
    def __init__(self, model, data=None):
        self.model = model
        if not hasattr(model, 'feature_names_in_') or not hasattr(model, 'steps'):
            raise ValueError('The selected artifact must be the fitted end-to-end pipeline with named input columns.')
        self.names = list(model.feature_names_in_)
        self.raw_names = list(data.columns) if data is not None else []
        if set(model.classes_) != {0, 1}:
            raise ValueError('Expected binary labels 0 and 1, not the old multiclass model.')
        if 'XGBClassifier' not in type(model.steps[-1][1]).__name__:
            raise ValueError('The selected pipeline must end with XGBClassifier.')
        categories = category_options(model, self.names)
        if data is not None:
            # Use the same explicitly known rename for dataset examples only.
            aliases = {normalize(c): c for c in data.columns}
            rename = {aliases[key]: name for name in self.names
                      for key in [normalize(name)] if key in aliases and aliases[key] != name}
            for name in self.names:
                if normalize(name) == 'estimatedcomplexityscore' and name not in data and 'complexityscore' in aliases:
                    rename[aliases['complexityscore']] = name
            data = data.rename(columns=rename)
        self.fields = []
        self.example = None
        for name in self.names:
            field = {'name': name, 'label': name.replace('_', ' '), 'type': 'number'}
            if name in categories:
                field.update(type='select', options=categories[name])
            elif data is not None and name in data and not pd.api.types.is_numeric_dtype(data[name]):
                raise ValueError(f'Cannot identify fitted categorical encoder for {name}. Check the pipeline.')
            else:
                values = data[name] if data is not None and name in data else None
                field.update(numeric_constraints(name, values))
                if field['range_source'] == 'dataset':
                    finite = pd.to_numeric(values, errors='coerce').dropna().astype(float)
                    finite = finite[np.isfinite(finite)]
                    field['observed_range'] = [float(finite.min()), float(finite.max())]
            self.fields.append(field)
        # An example uses one actual input row, never its target or a fake prediction.
        if data is not None and set(self.names).issubset(data.columns):
            for _, row in data[self.names].dropna().head(100).iterrows():
                try:
                    self.example = self.validate(row.to_dict())
                    break
                except ValueError:
                    continue

    def validate(self, features):
        missing = set(self.names) - features.keys()
        extra = features.keys() - set(self.names)
        if missing or extra:
            raise ValueError(f'Missing: {sorted(missing)}; unexpected: {sorted(extra)}')
        clean = {}
        for f in self.fields:
            name = f['name']
            value = features[name]
            if f['type'] == 'select':
                if value not in f['options'] or isinstance(value, bool):
                    raise ValueError(f'Choose a valid value for {name}.')
                clean[name] = value
            else:
                if isinstance(value, bool) or not isinstance(value, (int, float, np.number)) or not math.isfinite(value):
                    raise ValueError(f'{name} must be a finite number.')
                if f['min'] is not None and value < f['min']:
                    raise ValueError(f'{f["label"]} must be at least {f["min"]:g}.')
                if f['max'] is not None and value > f['max']:
                    raise ValueError(f'{f["label"]} must be at most {f["max"]:g}.')
                if f['integer'] and not float(value).is_integer():
                    raise ValueError(f'{f["label"]} must be a whole number.')
                clean[name] = float(value)
        return clean

    def parse_input(self, text):
        """Import a single project; do not estimate or fill missing inputs."""
        text = text.strip().lstrip('\ufeff')
        if not text:
            raise ValueError('Paste one project first.')
        if len(text) > 100000:
            raise ValueError('Paste only one project (maximum 100,000 characters).')
        if text.startswith('{'):
            try:
                values = json.loads(text)
            except json.JSONDecodeError as e:
                raise ValueError(f'Invalid JSON: {e.msg}') from e
            if isinstance(values, dict) and isinstance(values.get('features'), dict):
                values = values['features']
        else:
            delimiter = '\t' if '\t' in text else ','
            rows = [r for r in csv.reader(io.StringIO(text), delimiter=delimiter, skipinitialspace=True) if any(v.strip() for v in r)]
            if len(rows) == 2:
                header, row = rows
            elif len(rows) == 1:
                row = rows[0]
                if len(row) == len(self.names):
                    header = self.names
                elif self.raw_names and len(row) == len(self.raw_names):
                    header = self.raw_names
                else:
                    raise ValueError(f'Expected {len(self.names)} model values in order, or paste the original column header and one row.')
            else:
                raise ValueError('Paste one row, or one header followed by one row.')
            if len(header) != len(row) or len(set(map(normalize, header))) != len(header):
                raise ValueError('Header and row must have equal lengths and unique column names.')
            values = dict(zip(header, row))
        if not isinstance(values, dict):
            raise ValueError('Expected a JSON object or a single CSV/Excel row.')
        lookup = {}
        for key, value in values.items():
            k = normalize(key)
            if k in lookup:
                raise ValueError(f'Duplicate input column: {key}')
            lookup[k] = value
        clean = {}
        missing = []
        for field in self.fields:
            name = field['name']
            key = normalize(name)
            if key not in lookup and key == 'estimatedcomplexityscore' and 'complexityscore' in lookup:
                key = 'complexityscore'
            if key not in lookup or lookup[key] is None or str(lookup[key]).strip() == '':
                missing.append(name)
                continue
            value = lookup[key]
            if field['type'] == 'select':
                if isinstance(value, bool):
                    raise ValueError(f'Invalid option for {name}.')
                options = [x for x in field['options'] if str(x).strip() == str(value).strip()]
                if len(options) != 1:
                    raise ValueError(f'Invalid option for {name}: {value}. Allowed: {field["options"]}')
                clean[name] = options[0]
            else:
                try:
                    if isinstance(value, bool):
                        raise ValueError()
                    clean[name] = float(value)
                except (ValueError, TypeError) as e:
                    raise ValueError(f'{name} must be a number.') from e
        if missing:
            raise ValueError('Missing inputs: ' + ', '.join(missing))
        return self.validate(clean)

    def predict(self, features):
        clean = self.validate(features)
        row = pd.DataFrame([clean], columns=self.names)
        label = int(self.model.predict(row)[0])
        probabilities = self.model.predict_proba(row)[0]
        p = {int(c): float(v) for c, v in zip(self.model.classes_, probabilities)}
        return {'label': label, 'risk_group': 'Higher risk' if label else 'Lower risk',
                'probabilities': {'lower': p[0], 'higher': p[1]},
                'model': 'XGBoost', 'feature_count': len(self.names)}


@asynccontextmanager
async def lifespan(app):
    app.state.service = None
    try:
        path = find_model()
        data_path = ROOT / 'data' / 'project_risk_raw_dataset.csv'
        data = pd.read_csv(data_path) if data_path.exists() else None
        app.state.service = RiskService(joblib.load(path), data)
        log.info('Loaded final XGBoost pipeline: %s', path.name)
    except Exception:
        log.exception('Model unavailable. Verify artifact path, versions and schema.')
    yield


app = FastAPI(title='RiskLens API', version='1.0', lifespan=lifespan)


class PredictionRequest(BaseModel):
    features: dict[str, str | int | float | bool | None]


def service():
    if app.state.service is None:
        raise HTTPException(503, 'Model unavailable. Check backend logs and the final XGBoost artifact.')
    return app.state.service


@app.get('/api/health')
def health():
    return {'ready': app.state.service is not None, 'model': 'XGBoost'}


@app.get('/api/schema')
def schema():
    s = service()
    return {'model': 'XGBoost', 'fields': s.fields, 'example': s.example,
            'classes': {'0': 'Low / Medium', '1': 'High / Critical'}}


class PasteRequest(BaseModel):
    text: str


@app.post('/api/import-input')
def import_input(request: PasteRequest):
    try:
        return {'features': service().parse_input(request.text)}
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


def result_kind(name):
    n = normalize(name)
    if 'multiclass' in n or 'old' in n:
        return None
    if 'featureimportance' in n or 'permutationimportance' in n:
        return 'Feature importance'
    if 'validation' in n or 'crossval' in n or n.startswith('cvresults') or n in {'cvresults', 'cv', 'binarycvresults'}:
        return 'Cross-validation results'
    if n in {'binarymodelresults', 'binaryresults', 'binarytestresults', 'binarymodelcomparison',
             'binaryclassificationresults', 'finaltestresults', 'testresults', 'finalresults', 'modelcomparison', 'modelresults', 'modelperformance', 'binarytest', 'test'} or ('binary' in n and any(x in n for x in ('results', 'comparison', 'performance', 'metrics'))):
        return 'Final test results'
    return None

def tidy_sheet(df, title):
    """Extract formatted workbook tables while preserving their notes."""
    signatures = {'Cross-validation results': ('Model', 'Baseline acc.'), 'Feature importance': ('Rank', 'Feature')}
    signature = signatures.get(title)
    if not signature or not any(str(c).startswith('Unnamed:') for c in df.columns):
        return df, []
    for i, cells in enumerate(df.itertuples(index=False, name=None)):
        if tuple(cells[:2]) != signature:
            continue
        headers = list(cells)
        if any(not isinstance(c, str) or not c.strip() for c in headers) or len(set(headers)) != len(headers):
            break
        body = df.iloc[i + 1:].reset_index(drop=True)
        end = next((j for j, blank in enumerate(body.isna().all(axis=1)) if blank), len(body))
        extra = pd.concat([df.iloc[:i], body.iloc[end:]])
        if end == 0 or any(r.notna().sum() > 1 for _, r in extra.iterrows()):
            break
        notes = [str(v) for _, r in extra.iterrows() for v in r.dropna().tolist()]
        clean = body.iloc[:end].copy()
        clean.columns = headers
        return clean, notes
    return df, []

def read_results(root, explicit=None):
    """Find existing final exports in the known project locations, without inventing metrics."""
    candidates = [root / 'models' / 'models-new' / 'results', root / 'models' / 'models-new',
                  root / 'docs', root / 'results', root / 'models' / 'results', root / 'models']
    if explicit:
        candidates = [Path(explicit).expanduser().resolve()]
    seen, tables, warnings, discovered = set(), [], [], []
    for folder in candidates:
        paths = [folder] if folder.is_file() else sorted(folder.rglob('*')) if folder.is_dir() else []
        for path in paths:
            if not path.is_file() or path.suffix.lower() not in {'.csv', '.xlsx'} or path in seen:
                continue
            seen.add(path)
            if any('multiclass' in normalize(part) or normalize(part) in {'old', 'modelsold', 'legacy', 'archive'} for part in path.parts):
                continue
            try:
                source = path.relative_to(root).as_posix()
            except ValueError:
                source = path.name
            discovered.append(source)
            try:
                if path.suffix.lower() == '.csv':
                    kind = result_kind(path.stem)
                    if not kind:
                        continue
                    df = pd.read_csv(path)
                    if kind == 'Feature importance' and list(df.columns) == ['Unnamed: 0', 'Decrease in macro F1']:
                        df = df.rename(columns={'Unnamed: 0': 'Feature'})
                    frames = [(kind, df, source)]
                else:
                    with pd.ExcelFile(path, engine='openpyxl') as book:
                        frames = []
                        for sheet in book.sheet_names:
                            kind = result_kind(sheet)
                            if not kind and len(book.sheet_names) == 1:
                                kind = result_kind(path.stem)
                            if kind:
                                frames.append((kind, book.parse(sheet), f'{source} / {sheet}'))
                for title, df, origin in frames:
                    if not explicit and title == 'Final test results' and not ('binary' in normalize(origin) or 'modelsnew' in normalize(source) or 'final' in normalize(origin)):
                        warnings.append(f'{origin}: ambiguous test results; select the verified binary results via RISK_RESULTS_PATH.')
                        continue
                    if df.empty:
                        continue
                    df, notes = tidy_sheet(df, title) if path.suffix.lower() == '.xlsx' else (df, [])
                    # Prefer first matching source by location priority. Retain provenance.
                    if any(t['title'] == title for t in tables):
                        continue
                    # to_json encodes non-finite values as null.
                    rows = json.loads(df.to_json(orient='values', date_format='iso'))
                    tables.append({'title': title, 'columns': [str(c) for c in df.columns], 'rows': rows, 'source': origin, 'notes': notes})
            except Exception as e:
                warnings.append(f'{source}: {type(e).__name__}: {e}')
    return {'tables': tables, 'discovered': discovered, 'warnings': warnings}


@app.get('/api/results')
def results():
    return read_results(ROOT, os.getenv('RISK_RESULTS_PATH'))


@app.post('/api/predict')
def predict(request: PredictionRequest):
    s = service()
    try:
        return s.predict(request.features)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    except Exception as e:
        log.exception('Prediction failed')
        raise HTTPException(500, 'Prediction failed. Check backend logs.') from e


if DIST.exists():
    app.mount('/assets', StaticFiles(directory=DIST / 'assets'), name='assets')
    @app.api_route('/favicon.svg', methods=['GET', 'HEAD'])
    @app.api_route('/favicon.ico', methods=['GET', 'HEAD'])
    def favicon():
        return FileResponse(DIST / 'favicon.svg', media_type='image/svg+xml')

    @app.head('/')
    @app.get('/')
    @app.get('/assess')
    @app.get('/methodology')
    @app.get('/about')
    @app.get('/results')
    def frontend():
        return FileResponse(DIST / 'index.html')
