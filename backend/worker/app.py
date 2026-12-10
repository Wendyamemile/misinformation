"""Private ML service. Go is the only public API; do not expose this port."""
import json
import os
import re
from pathlib import Path
from threading import Lock
from contextlib import asynccontextmanager

import numpy as np
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

ROOT = Path(os.environ.get('MODEL_DIR', Path(__file__).resolve().parents[1] / 'models'))
lock = Lock()
state = {}

@asynccontextmanager
async def lifespan(app):
    weights = json.loads((ROOT / 'minilm_lr.json').read_text())
    state['coef'] = np.asarray(weights['coef'], dtype=np.float64)
    state['bias'] = float(weights['bias'])
    if state['coef'].shape != (384,):
        raise RuntimeError('Invalid MiniLM classifier dimensions')
    for model in ('hybrid_text', 'hybrid'):
        b = xgb.Booster(params={'nthread': 1})
        b.load_model(ROOT / f'{model}.json')
        state[model] = b
    state['encoder'] = SentenceTransformer(os.getenv('MINILM_MODEL', 'sentence-transformers/all-MiniLM-L6-v2'), device='cpu')
    yield
    state.clear()

app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

class Input(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    model: str
    tfidf_fake: float = Field(ge=0, le=1)

@app.get('/health')
def health():
    if 'encoder' not in state:
        raise HTTPException(503, 'Model is loading')
    return {'status': 'ok'}

def features(text):
    # Exact feature order from notebook 05_hybrid_xgboost.ipynb.
    return [len(text.split()), text.count('!'), text.count('?'), text.count(','), text.count('.'), len(re.findall('[A-Z]', text))]

@app.post('/predict')
def predict(payload: Input):
    if payload.model not in ('minilm', 'average', 'hybrid_text', 'hybrid'):
        raise HTTPException(400, 'Unknown semantic model')
    if not payload.text.strip():
        raise HTTPException(400, 'Empty headline')
    with lock:
        # Training used encode() with default normalization and pooling.
        vector = state['encoder'].encode([payload.text], show_progress_bar=False)[0]
        logit = float(np.dot(vector.astype(np.float64), state['coef']) + state['bias'])
        semantic = float(np.exp(-np.logaddexp(0, -logit)))
        if payload.model == 'minilm':
            score = semantic
        elif payload.model == 'average':
            score = (payload.tfidf_fake + semantic) / 2
        else:
            row = [payload.tfidf_fake, semantic]
            if payload.model == 'hybrid_text':
                row.extend(features(payload.text))
            score = float(state[payload.model].predict(xgb.DMatrix(np.asarray([row], dtype=np.float32)))[0])
    return {'fake': score, 'real': 1-score}
