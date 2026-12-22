"""Load the team's annotated clauses and build leakage-safe folds (same logic as the Milestone 2 notebook)."""
from pathlib import Path

import numpy as np
import pandas as pd

from .text import normalize_arabic, light_clean, stem_text

LABELS = ['payment', 'termination', 'liability', 'scope_of_work', 'dispute_resolution',
          'amendments', 'confidentiality', 'intellectual_property', 'other']

LABEL_AR = {
    'payment': 'الدفع والمقابل المالي',
    'termination': 'الفسخ والإنهاء',
    'liability': 'المسؤولية والتعويض',
    'scope_of_work': 'موضوع العقد والالتزامات',
    'dispute_resolution': 'تسوية النزاعات',
    'amendments': 'التعديلات',
    'confidentiality': 'السرية',
    'intellectual_property': 'الملكية الفكرية',
    'other': 'أخرى',
}

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'data'


def load_annotations(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    files = sorted((p for p in Path(data_dir).glob('*.csv')
                    if {'clause_id', 'reviewed_label', 'clause_text_raw'}
                    <= set(pd.read_csv(p, nrows=1, encoding='utf-8-sig').columns)),
                   key=lambda p: p.name)
    if not files:
        raise FileNotFoundError(f'No annotated CSV files in {data_dir}')
    df = pd.concat([pd.read_csv(p, encoding='utf-8-sig') for p in files], ignore_index=True)
    df['reviewed_label'] = df['reviewed_label'].str.strip().str.lower()
    df['clean_text'] = df.clause_text_raw.map(normalize_arabic)
    df['light_text'] = df.clause_text_raw.map(light_clean)
    df['stem_text'] = df.clause_text_raw.map(stem_text)
    df = df.drop_duplicates('clean_text', keep='first').reset_index(drop=True)
    df['group'] = build_groups(df)
    df['fold'] = grouped_stratified_folds(df.reviewed_label, df.group, n_folds=5, seed=42)
    return df


def build_groups(df: pd.DataFrame) -> pd.Series:
    """Same document -> same group; documents sharing a near-identical clause are merged."""
    parent = {d: d for d in df.document_id.unique()}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    body = (df.clean_text.str.replace(r'^\s*(?:البند|المادة)\s+\S+(?:\s+\S+)?\s*[:\-–—.]?', '', regex=True)
              .str.replace(r'[^ء-ي ]', '', regex=True).str.strip().str[:120])
    for _, idx in df.groupby(body).groups.items():
        docs = df.loc[idx, 'document_id'].unique()
        for d in docs[1:]:
            parent[find(d)] = find(docs[0])
    return df.document_id.map(find)


def grouped_stratified_folds(labels, groups, n_folds=5, seed=42):
    """Deterministic grouped + stratified K-fold (identical to the Milestone 2 notebook)."""
    labels = np.asarray(labels)
    groups = np.asarray(groups)
    classes = sorted(set(labels))
    cidx = {c: i for i, c in enumerate(classes)}
    ug = sorted(set(groups))
    gidx = {g: i for i, g in enumerate(ug)}
    G = np.zeros((len(ug), len(classes)))
    for lab, g in zip(labels, groups):
        G[gidx[g], cidx[lab]] += 1
    totals = G.sum(0)
    rng = np.random.RandomState(seed)
    order = rng.permutation(len(ug))
    order = order[np.argsort(-(G[order] / totals).max(1), kind='stable')]
    F = np.zeros((n_folds, len(classes)))
    fold_of_group = np.empty(len(ug), dtype=int)
    for gi in order:
        best = None
        for f in range(n_folds):
            trial = F.copy()
            trial[f] += G[gi]
            key = (round((trial / totals).std(0).sum(), 12), F[f].sum())
            if best is None or key < best[0]:
                best = (key, f)
        F[best[1]] += G[gi]
        fold_of_group[gi] = best[1]
    return np.array([fold_of_group[gidx[g]] for g in groups])


AI_LABELS = DATA_DIR / 'ai_assisted' / 'ai_labelled_clauses.csv'
AI_WEIGHT = 0.5   # an AI-assisted label counts half as much as a human label (final delivery, Experiment 7)


def load_ai_labels(human: pd.DataFrame, path: Path = AI_LABELS) -> pd.DataFrame:
    """Extra clauses labelled with AI assistance (final delivery). Training data only, never test data.

    Adds `ugroup` to both frames: document groups merged through near-identical clauses over
    human + AI clauses together, so an AI clause from a test-fold template is never trained on.
    """
    if not Path(path).exists():
        human['ugroup'] = human['group']
        return pd.DataFrame(columns=['clause_id', 'document_id', 'clause_text_raw', 'label', 'stem_text', 'ugroup'])
    ai = pd.read_csv(path, encoding='utf-8-sig')
    ai['label'] = ai['label'].str.strip().str.lower()
    ai['clean_text'] = ai.clause_text_raw.map(normalize_arabic)
    ai['stem_text'] = ai.clause_text_raw.map(stem_text)
    ai = ai[~ai.clean_text.isin(set(human.clean_text))].drop_duplicates('clean_text').reset_index(drop=True)
    both = pd.concat([human[['document_id', 'clean_text']], ai[['document_id', 'clean_text']]], ignore_index=True)
    ug = build_groups(both)
    human['ugroup'] = ug.iloc[:len(human)].values
    ai['ugroup'] = ug.iloc[len(human):].values
    return ai


def training_splits(human: pd.DataFrame, ai: pd.DataFrame):
    """5 splits over the concatenated [human; ai] rows: train = human train folds + allowed AI rows,
    test = the human test fold (the Milestone 2 folds)."""
    n = len(human)
    splits = []
    for k in range(5):
        tr_h = np.where(human.fold.values != k)[0]
        te_h = np.where(human.fold.values == k)[0]
        test_groups = set(human.ugroup.values[te_h])
        ok = np.where(~ai.ugroup.isin(test_groups).values)[0] + n
        splits.append((np.concatenate([tr_h, ok]), te_h))
    return splits
