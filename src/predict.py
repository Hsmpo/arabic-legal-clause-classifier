"""Load a trained engine and classify clauses.

Engines
  a5       character TF-IDF + linear SVM (models/a5_char_svm.joblib), always available, CPU, instant.
  arabert  fine-tuned AraBERT (models/arabert_d2/), optional; created by scripts/train_arabert_colab.ipynb.
"""
import json
from pathlib import Path

import numpy as np

from .data import LABELS, ROOT
from .text import light_clean, normalize_arabic, tokenize
from .m2 import prepare

MIN_TOKENS = 6   # Milestone 1 'too_short' rule: shorter segments are headings or titles, not clauses

MODEL_DIR = ROOT / 'models'
A5_PATH = MODEL_DIR / 'a5_char_svm.joblib'
A5_META = MODEL_DIR / 'a5_meta.json'
ARABERT_DIR = MODEL_DIR / 'arabert_d2'


def available_engines():
    engines = []
    if A5_PATH.exists() or any((ROOT / 'data').glob('*.csv')):
        engines.append('a5')                              # A5 can always be (re)trained from data/
    if (ARABERT_DIR / 'config.json').exists():
        engines.append('arabert')
    return engines


class A5Engine:
    name = 'Final model · char-SVM (Milestone 2 B2) + AI-assisted labels'

    def __init__(self):
        import joblib
        try:
            self.model = joblib.load(A5_PATH)
            self.model.decision_function(['اختبار'])        # fails if saved with another scikit-learn version
        except Exception:
            from .train import main as train_a5           # retrain locally (about 15 s)
            train_a5()
            self.model = joblib.load(A5_PATH)
        self.meta = json.loads(A5_META.read_text(encoding='utf-8'))
        self.temperature = self.meta['temperature']
        self.classes = list(self.model.classes_)

    def predict_proba(self, clauses):
        scores = self.model.decision_function([prepare(c) for c in clauses])
        z = (scores - scores.max(1, keepdims=True)) / self.temperature
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        return self._reorder(p)

    def _reorder(self, p):
        return p[:, [self.classes.index(lab) for lab in LABELS]]

    def top_features(self, label, k=12):
        """Character n-grams with the largest positive weight for one label (for the 'why' panel)."""
        vec = self.model.named_steps['tfidf']
        svm = self.model.named_steps['clf']
        w = svm.coef_[self.classes.index(label)]
        vocab = np.array(vec.get_feature_names_out())
        out, seen = [], set()
        for i in np.argsort(-w):
            piece = vocab[i].strip()
            if len(piece) >= 3 and piece not in seen:
                seen.add(piece)
                out.append((piece, float(w[i])))
            if len(out) == k:
                break
        return out


class AraBertEngine:
    name = 'D2 · fine-tuned AraBERT'

    def __init__(self, max_len=256, batch_size=16):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(ARABERT_DIR)
        self.model = AutoModelForSequenceClassification.from_pretrained(ARABERT_DIR).eval()
        self.max_len, self.batch_size = max_len, batch_size
        id2label = self.model.config.id2label
        self.order = [int(i) for lab in LABELS for i, v in id2label.items() if v == lab]
        meta = ARABERT_DIR / 'meta.json'
        self.meta = json.loads(meta.read_text(encoding='utf-8')) if meta.exists() else {}

    def predict_proba(self, clauses):
        out = []
        with self.torch.no_grad():
            for i in range(0, len(clauses), self.batch_size):
                batch = [light_clean(c) for c in clauses[i:i + self.batch_size]]
                enc = self.tok(batch, padding=True, truncation=True, max_length=self.max_len, return_tensors='pt')
                out.append(self.torch.softmax(self.model(**enc).logits, -1).numpy())
        return np.vstack(out)[:, self.order]


def load_engine(name):
    return A5Engine() if name == 'a5' else AraBertEngine()


def classify(engine, clauses, review_threshold=0.5):
    """Return one dict per clause: label, confidence, runner-up label and the review flag."""
    clauses = list(clauses)
    if not clauses:
        return []
    is_heading = [len(tokenize(normalize_arabic(c))) < MIN_TOKENS for c in clauses]
    to_score = [c for c, h in zip(clauses, is_heading) if not h]
    proba = iter(engine.predict_proba(to_score)) if to_score else iter(())
    rows = []
    for text, heading in zip(clauses, is_heading):
        if heading:
            rows.append(dict(text=text, label='heading', confidence=None, second=None,
                             second_confidence=None, needs_review=False, probabilities={}))
            continue
        p = next(proba)
        order = np.argsort(-p)
        rows.append(dict(text=text, label=LABELS[order[0]], confidence=float(p[order[0]]),
                         second=LABELS[order[1]], second_confidence=float(p[order[1]]),
                         needs_review=bool(p[order[0]] < review_threshold),
                         probabilities={LABELS[j]: float(p[j]) for j in order}))
    return rows
