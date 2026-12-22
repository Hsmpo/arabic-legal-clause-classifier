"""Train the final model and save it to models/a5_char_svm.joblib (file name kept from earlier versions).

Final model = Milestone 2 model B2 (character TF-IDF + linear SVM, C=1, balanced classes, the
Milestone 2 settings) trained on the 298 human-labelled clauses + the AI-assisted clauses (weight 0.5).

The confidence shown in the app comes from temperature scaling, fitted on out-of-fold scores of the
Milestone 2 grouped cross-validation (`cvall_r0`); the same scores give the review-flag table.

Run from the repository root:  python -m src.train
"""
import json
import time

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from .data import LABELS, ROOT
from .m2 import AI_WEIGHT, AIFilter, load_ai, load_m2, make_model, training_set

MODEL_DIR = ROOT / 'models'


def softmax(scores, temperature):
    """SVM decision scores -> probabilities with temperature scaling (Guo et al., 2017)."""
    z = (scores - scores.max(1, keepdims=True)) / temperature
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(scores, y_idx):
    """Temperature that minimises the negative log-likelihood of the out-of-fold scores."""
    best = None
    for t in np.exp(np.linspace(np.log(0.01), np.log(5), 200)):
        p = softmax(scores, t)[np.arange(len(y_idx)), y_idx]
        nll = -np.log(np.clip(p, 1e-12, 1)).mean()
        if best is None or nll < best[0]:
            best = (nll, t)
    return float(best[1])


def main():
    t0 = time.time()
    df = load_m2()
    ai = load_ai(df)
    filt = AIFilter(df, ai)
    y = df.label.values
    print(f'{len(df)} human clauses + {len(ai)} AI-assisted clauses (weight {AI_WEIGHT})')

    # 1) out-of-fold decision scores on the Milestone 2 folds (cvall_r0) -> temperature -> review table
    folds = df.cvall_r0.values
    oof = np.zeros((len(df), len(LABELS)))
    classes = None
    for k in range(5):
        tr = np.where(folds != k)[0]; te = np.where(folds == k)[0]
        X, yy, w = training_set(df, ai, filt, tr, te)
        m = make_model().fit(X, yy, clf__sample_weight=w)
        classes = list(m.classes_)
        oof[te] = m.decision_function(df.model_text.values[te])
    y_idx = np.array([classes.index(v) for v in y])
    temperature = fit_temperature(oof, y_idx)
    conf = softmax(oof, temperature)
    pred = np.array(classes, dtype=object)[conf.argmax(1)]
    top = conf.max(1)
    correct = pred == y
    rows = []
    for t in np.round(np.arange(0.20, 0.81, 0.05), 2):
        low = top < t
        rows.append(dict(threshold=float(t), share_flagged=round(float(low.mean()), 3),
                         acc_flagged=round(float(correct[low].mean()), 3) if low.any() else None,
                         acc_kept=round(float(correct[~low].mean()), 3) if (~low).any() else None))

    # 2) final model on everything
    X, yy, w = training_set(df, ai, filt, np.arange(len(df)), None)
    final = make_model().fit(X, yy, clf__sample_weight=w)
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(final, MODEL_DIR / 'a5_char_svm.joblib')
    meta = dict(model='Final model: B2 char-SVM, human + AI-assisted labels', trained_on=int(len(yy)),
                human_clauses=int(len(df)), ai_assisted_clauses=int(len(ai)), ai_weight=AI_WEIGHT,
                hyperparameters=dict(analyzer='char_wb', ngram_range=[2, 5], min_df=2, C=1.0,
                                     class_weight='balanced'),
                oof_macro_f1=round(float(f1_score(y, pred, average='macro')), 3),
                oof_accuracy=round(float(accuracy_score(y, pred)), 3),
                temperature=round(temperature, 4), classes=classes, review_threshold=0.5,
                threshold_table=rows, labels=LABELS,
                results=dict(test_macro_f1=0.701, test_accuracy=0.696, cv_macro_f1=0.659, cv_accuracy=0.704))
    (MODEL_DIR / 'a5_meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: meta[k] for k in ['oof_macro_f1', 'oof_accuracy', 'temperature']}, indent=1))
    for r in rows:
        print(r)
    print(f'saved to {MODEL_DIR} ({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    main()
