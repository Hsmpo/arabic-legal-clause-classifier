"""The Milestone 2 setup (notebooks/Milestone2_Notebook.ipynb) as reusable code for the final delivery.

* `data/m2/m2_labelled_dataset.csv` holds the 298 human-labelled clauses together with the frozen
  Milestone 2 split (`split`: 229 train / 69 test, test-set hash 77f24196bd2c), the leakage-safe
  `group` ids and the 5x5 grouped cross-validation folds (`cvall_r0` ... `cvall_r4`).
* `model_text` is the Milestone 2 text cleaning (on top of the Milestone 1 normalisation).
* The final classifier is B2 from Milestone 2: character TF-IDF (char_wb 2-5) + linear SVM, C=1,
  balanced class weights, here trained on human labels + AI-assisted labels (weight 0.5).
"""
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .text import normalize_arabic

ROOT = Path(__file__).resolve().parents[1]
M2_DATA = ROOT / 'data' / 'm2' / 'm2_labelled_dataset.csv'
AI_DATA = ROOT / 'data' / 'ai_assisted' / 'ai_labelled_clauses.csv'
AI_WEIGHT = 0.5
TEST_HASH = '77f24196bd2c'
CV_ALL = [f'cvall_r{r}' for r in range(5)]

_ORD = set("""اول ثاني ثالث رابع خامس سادس سابع ثامن تاسع عاشر حادي ثاني ثالث رابع خامس سادس سابع ثامن تاسع عشر
عشرون ثلاثون اربعون خمسون واحد واحدة ثانية ثالثة رابعة خامسة سادسة سابعة ثامنة تاسعة عاشرة و""".split())
_CUT = re.compile(r'ملاحظ[ةه]\s+قانوني[ةه]|ملاحظات\s+قانوني[ةه]|وزارة العدل مصلحة الشهر العقاري')


def _is_ord(t):
    t = re.sub(r'^و?ال', '', t)
    return t in _ORD or t.isdigit()


def model_text(clean: str) -> str:
    """Milestone 2 cleaning of Milestone 1 `clean_text`: cut editorial notes, drop the leading heading
    (البند/المادة + ordinal), every number -> 0, drop punctuation."""
    x = _CUT.split(str(clean))[0]
    x = re.sub(r'^\s*\d+\s*[-–—.)/:]*\s*', '', x)
    toks = x.split()
    if toks and toks[0] in ('البند', 'المادة', 'مادة'):
        i = 1
        while i < len(toks) and i < 6 and _is_ord(toks[i]):
            i += 1
        toks = toks[i:]
    x = re.sub(r'[\d٠-٩]+', ' 0 ', ' '.join(toks))
    x = re.sub(r'[^ء-يA-Za-z0 ]+', ' ', x)
    return re.sub(r'\s+', ' ', x).strip()


def prepare(raw: str) -> str:
    """Raw clause text -> the text the model sees (M1 normalisation + M2 cleaning)."""
    return model_text(normalize_arabic(raw))


def load_m2() -> pd.DataFrame:
    df = pd.read_csv(M2_DATA, encoding='utf-8-sig')
    df['model_text'] = df.clean_text.map(model_text)
    test = df.clause_id[df.split == 'test']
    assert hashlib.md5(','.join(sorted(test)).encode()).hexdigest()[:12] == TEST_HASH, 'not the Milestone 2 test set'
    return df


def load_ai(human: pd.DataFrame) -> pd.DataFrame:
    """AI-assisted clauses (training data only), without overlaps with the human-labelled clauses."""
    if not AI_DATA.exists():
        return pd.DataFrame(columns=['clause_id', 'document_id', 'model_text', 'label'])
    ai = pd.read_csv(AI_DATA, encoding='utf-8-sig')
    ai['label'] = ai.label.str.strip().str.lower()
    ai['model_text'] = ai.clause_text_raw.map(prepare)
    ai = ai[(ai.model_text.str.len() > 0) & ~ai.clause_id.isin(human.clause_id)]
    return ai[~ai.model_text.isin(set(human.model_text))].drop_duplicates('model_text').reset_index(drop=True)


class AIFilter:
    """Which AI clauses may be used while some human clauses are being tested: never one from a tested
    document, and never a near-duplicate (char cosine >= 0.85, the Milestone 2 rule) of a tested clause."""

    def __init__(self, human: pd.DataFrame, ai: pd.DataFrame):
        self.human, self.ai = human, ai
        if len(ai):
            vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True)
            vec.fit(pd.concat([human.model_text, ai.model_text]))
            self.sim = cosine_similarity(vec.transform(ai.model_text), vec.transform(human.model_text))

    def allowed(self, test_rows) -> np.ndarray:
        if not len(self.ai):
            return np.zeros(0, dtype=bool)
        docs = set(self.human.document_id.values[test_rows])
        near = (self.sim[:, test_rows] >= 0.85).any(1)
        return ~self.ai.document_id.isin(docs).values & ~near


def make_model(C=1.0) -> Pipeline:
    """B2 of Milestone 2: char_wb 2-5 TF-IDF (min_df 2, sub-linear tf) + linear SVM, balanced classes."""
    return Pipeline([('tfidf', TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), sublinear_tf=True,
                                               min_df=2, lowercase=False)),
                     ('clf', LinearSVC(C=C, class_weight='balanced'))])


def training_set(human, ai, filt, train_rows, test_rows, ai_weight=AI_WEIGHT):
    """Texts, labels and sample weights: human training rows + the AI rows allowed for `test_rows`."""
    X = list(human.model_text.values[train_rows])
    y = list(human.label.values[train_rows])
    w = [1.0] * len(train_rows)
    if ai_weight > 0 and len(ai):
        ok = filt.allowed(test_rows) if test_rows is not None else np.ones(len(ai), dtype=bool)
        X += list(ai.model_text.values[ok]); y += list(ai.label.values[ok]); w += [ai_weight] * int(ok.sum())
    return np.array(X, dtype=object), np.array(y), np.array(w)
