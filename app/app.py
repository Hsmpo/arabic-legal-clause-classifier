"""Arabic Legal Clause Classifier: Streamlit demo app.

Run from the repository root:   streamlit run app/app.py
"""
import html
import io
import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import LABELS, LABEL_AR, load_annotations  # noqa: E402
from src.predict import available_engines, classify, load_engine  # noqa: E402
from src.segment import split_contract  # noqa: E402

st.set_page_config(page_title='Arabic Legal Clause Classifier', page_icon='⚖️', layout='wide')

COLORS = {'payment': '#2E7D32', 'termination': '#C62828', 'liability': '#EF6C00', 'scope_of_work': '#1565C0',
          'dispute_resolution': '#6A1B9A', 'amendments': '#00838F', 'confidentiality': '#AD1457',
          'intellectual_property': '#5D4037', 'other': '#616161', 'heading': '#9E9E9E'}

st.markdown("""
<style>
.rtl {direction: rtl; text-align: right; font-size: 1.05rem; line-height: 1.9;
      font-family: 'Segoe UI', 'Noto Naskh Arabic', 'Arial', sans-serif;}
.chip {display:inline-block; padding:2px 10px; border-radius:12px; color:white; font-size:0.85rem; font-weight:600;}
.card {border:1px solid #e3e3e3; border-radius:10px; padding:10px 14px; margin-bottom:10px;}
.review {border-left:6px solid #F9A825;}
.muted {color:#777; font-size:0.85rem;}
textarea {direction: rtl; text-align: right; font-size: 1.02rem !important;}
</style>""", unsafe_allow_html=True)


# ---------- cached resources ----------
@st.cache_resource(show_spinner='Loading model…')
def get_engine(name):
    return load_engine(name)


@st.cache_data(show_spinner=False)
def get_training_docs():
    try:
        docs = set(load_annotations().document_id)
        docs |= set(pd.read_csv(ROOT / 'data' / 'm2' / 'm2_labelled_dataset.csv', encoding='utf-8-sig').document_id)
        ai = ROOT / 'data' / 'ai_assisted' / 'ai_labelled_clauses.csv'
        if ai.exists():
            docs |= set(pd.read_csv(ai, encoding='utf-8-sig').document_id)
        return docs
    except Exception:
        return set()


@st.cache_data(show_spinner='Loading dataset…')
def get_source_documents():
    for name in ['contract_documents.csv', 'source_documents.csv']:
        p = ROOT / 'data' / name
        if p.exists():
            df = pd.read_csv(p, encoding='utf-8-sig', dtype=str)
            if 'document_id' not in df.columns:
                df.insert(0, 'document_id', ['S%04d' % (i + 1) for i in range(len(df))])
            cat = df.columns[df.columns.str.contains('الموسوعة')]
            if len(cat):
                df = df[df[cat[0]].fillna('').str.startswith(('عقود', 'صيغ عقود'))]
            return df[['document_id', 'title', 'text']].dropna(subset=['text']).reset_index(drop=True)
    return None


def chip(label):
    if label == 'heading':
        return f"<span class='chip' style='background:{COLORS[label]}'>heading</span>"
    return (f"<span class='chip' style='background:{COLORS[label]}'>{label}</span> "
            f"<span class='muted'><bdi>{LABEL_AR[label]}</bdi></span>")


# ---------- sidebar ----------
engines = available_engines()
if not engines:
    st.error('No trained model found. Run `python -m src.train` first (see README).')
    st.stop()
names = {'a5': 'Final model · char-SVM + AI-assisted labels (fast, offline)', 'arabert': 'Fine-tuned AraBERT (optional)'}
with st.sidebar:
    st.header('⚙️ Settings')
    engine_key = st.radio('Model', engines, format_func=names.get,
                          index=0)
    engine = get_engine(engine_key)
    default_t = 0.5
    threshold = st.slider('Flag for human review if confidence <', 0.0, 0.95, float(default_t), 0.05)
    st.caption('Clauses below this confidence are marked ⚠️ so a lawyer checks them first.')
    st.divider()
    st.subheader('Model quality')
    st.caption('Same 69 test clauses as Milestone 2, plus 5×5 grouped cross-validation on all 298 human-labelled clauses')
    st.markdown('| model | test F1 | CV F1 |\n|---|---|---|\n'
                '| **Final** (B2 + AI labels) | **0.701** | **0.659** |\n'
                '| B1 char LR (M2) | 0.702 | 0.603 |\n'
                '| B2 char SVM (M2) | 0.689 | 0.629 |\n'
                '| AraBERT (M2) | 0.625 | – |\n'
                '| Keyword rules (M1) | 0.440 | 0.493 |')
    st.caption('F1 = macro-F1. The final model is best in cross-validation (+0.030 over B2, better in all 5 repeats); '
               'on the 69-clause test set the top models are tied. The true label is the top or runner-up label for 85% of clauses.')
    if engine_key == 'a5':
        t = next((r for r in engine.meta['threshold_table'] if abs(r['threshold'] - threshold) < 1e-6), None)
        if t and t['acc_flagged'] is not None:
            st.caption(f"At this threshold, in cross-validation {t['share_flagged']:.0%} of clauses were flagged; "
                       f"flagged clauses were right {t['acc_flagged']:.0%} of the time vs "
                       f"{t['acc_kept']:.0%} for the rest.")

# ---------- header ----------
st.title('⚖️ Arabic Legal Clause Classifier')
st.markdown('Split an Arabic contract into clauses and label each one by legal function: '
            + ' '.join(chip(lab) for lab in LABELS), unsafe_allow_html=True)

tab_contract, tab_clause, tab_about = st.tabs(['📄 Analyse a contract', '🔎 Classify one clause', 'ℹ️ About'])

# ---------- tab 1: whole contract ----------
with tab_contract:
    src = st.radio('Input', ['Paste text', 'Upload .txt', 'Pick from dataset'], horizontal=True)
    text, doc_note = '', ''
    if src == 'Paste text':
        sample = ROOT / 'examples' / 'sample_contract.txt'
        if st.button('Load example contract') and sample.exists():
            st.session_state['pasted'] = sample.read_text(encoding='utf-8')
        text = st.text_area('Contract text (Arabic)', key='pasted', height=260)
    elif src == 'Upload .txt':
        up = st.file_uploader('Arabic contract as a UTF-8 .txt file', type=['txt'])
        if up:
            text = up.read().decode('utf-8', errors='replace')
    else:
        docs = get_source_documents()
        if docs is None:
            st.info('Put `contract_documents.csv` or `source_documents.csv` (from Milestone 1) in the `data/` folder '
                    'to pick contracts from the dataset.')
        else:
            seen = get_training_docs()
            only_new = st.checkbox('Only contracts never used for training (fair demo)', value=True)
            pool = docs[~docs.document_id.isin(seen)] if only_new else docs
            choice = st.selectbox(f'Contract ({len(pool)} available)', pool.index,
                                  format_func=lambda i: f"{pool.at[i, 'document_id']} · {pool.at[i, 'title']}")
            if choice is not None:
                text = pool.at[choice, 'text']
                doc_note = ('⚠️ This contract was partly used for training.' if pool.at[choice, 'document_id'] in seen
                            else '✅ The model never saw this contract during training.')

    if text and text.strip():
        clauses = split_contract(text)
        rows = classify(engine, clauses, threshold)
        res = pd.DataFrame(rows)
        res.insert(0, 'clause', range(1, len(res) + 1))
        body = res[res.label != 'heading']
        if doc_note:
            st.caption(doc_note)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric('Segments found', len(res))
        c2.metric('Clauses classified', len(body))
        c3.metric('⚠️ Need review', int(body.needs_review.sum()))
        c4.metric('Mean confidence', f"{body.confidence.mean():.0%}" if len(body) else '–')

        left, right = st.columns([1, 2])
        with left:
            st.subheader('Clause types')
            counts = body.label.value_counts().reindex(LABELS).fillna(0).astype(int)
            cdf = counts[counts > 0].rename_axis('label').reset_index(name='clauses')
            st.altair_chart(alt.Chart(cdf).mark_bar().encode(
                x=alt.X('clauses:Q', axis=alt.Axis(tickMinStep=1)),
                y=alt.Y('label:N', sort='-x', title=None),
                color=alt.Color('label:N', scale=alt.Scale(domain=list(COLORS), range=list(COLORS.values())),
                                legend=None)).properties(height=40 + 28 * len(cdf)), use_container_width=True)
            show = st.multiselect('Show only', LABELS, format_func=lambda x: f'{x} · {LABEL_AR[x]}')
            only_review = st.checkbox('Only clauses that need review')
        with right:
            st.subheader('Clauses')
            view = res
            if show:
                view = view[view.label.isin(show)]
            if only_review:
                view = view[view.needs_review]
            for _, r in view.iterrows():
                if r.label == 'heading':
                    st.markdown(f"<div class='card'>{chip('heading')} <span class='muted'>#{r.clause} "
                                f"(too short to classify)</span><div class='rtl'>{html.escape(r.text)}</div></div>",
                                unsafe_allow_html=True)
                    continue
                flag = ' ⚠️ <b>check</b>' if r.needs_review else ''
                st.markdown(
                    f"<div class='card{' review' if r.needs_review else ''}'>"
                    f"<b>#{r.clause}</b> {chip(r.label)} &nbsp;<b>{r.confidence:.0%}</b> confidence{flag}"
                    f"<span class='muted'> · runner-up: {r.second} ({r.second_confidence:.0%})</span>"
                    f"<div class='rtl'>{html.escape(r.text[:700])}{'…' if len(r.text) > 700 else ''}</div></div>",
                    unsafe_allow_html=True)

        out = res.assign(label_ar=res.label.map(lambda x: LABEL_AR.get(x, '')))
        out = out[['clause', 'label', 'label_ar', 'confidence', 'second', 'second_confidence', 'needs_review', 'text']]
        buf = io.StringIO()
        out.to_csv(buf, index=False)
        st.download_button('⬇️ Download results (CSV)', buf.getvalue().encode('utf-8-sig'),
                           'clause_predictions.csv', 'text/csv')
    else:
        st.info('Paste a contract, upload a .txt file or pick one from the dataset to start.')

# ---------- tab 2: one clause ----------
with tab_clause:
    clause = st.text_area('One clause (Arabic)', height=140,
                          placeholder='مثال: يلتزم المستأجر بسداد الأجرة الشهرية مقدما في موعد أقصاه اليوم الخامس من كل شهر')
    if clause.strip():
        r = classify(engine, [clause], threshold)[0]
        if r['label'] == 'heading':
            st.warning('This text is too short to classify (fewer than 6 words).')
        else:
            st.markdown(f"### {chip(r['label'])} &nbsp; {r['confidence']:.0%}"
                        + ('  ⚠️ needs review' if r['needs_review'] else ''), unsafe_allow_html=True)
            pdf = pd.Series(r['probabilities']).rename_axis('label').reset_index(name='probability')
            st.altair_chart(alt.Chart(pdf).mark_bar().encode(
                x=alt.X('probability:Q', scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format='%')),
                y=alt.Y('label:N', sort='-x', title=None),
                color=alt.Color('label:N', scale=alt.Scale(domain=list(COLORS), range=list(COLORS.values())),
                                legend=None)).properties(height=300), use_container_width=True)
            if engine_key == 'a5':
                with st.expander('Why? Character pieces the model links most strongly to this label'):
                    feats = engine.top_features(r['label'], 15)
                    st.markdown('<div class="rtl">' + ' · '.join(f'«{html.escape(f)}»' for f, _ in feats) + '</div>',
                                unsafe_allow_html=True)
                    st.caption('Character n-grams with the largest weight for this label in the linear SVM '
                               '(after Arabic normalisation and the Milestone 2 cleaning).')

# ---------- tab 3: about ----------
with tab_about:
    st.markdown("""
**Problem.** Reviewing Arabic contracts clause by clause is slow. Lawyers and businesses need to find the payment,
termination, liability or confidentiality terms quickly.

**Pipeline.** contract → clause segmentation (Milestone 1 heading rules) → Arabic normalisation (NFKC, invisible
characters, tatweel, diacritics, alef and alif-maqsura unification) → Milestone 2 cleaning (headings and legal notes
removed, numbers → 0) → classifier → label + confidence → ⚠️ review flag for low-confidence clauses.

**Data.** 298 clauses labelled by our team from 162 contracts of the Sukuna404 *Arabic Legal Documents and Verified
Forms* dataset, plus 382 more clauses labelled with AI assistance for the final delivery (from 175 contracts, marked
`ai_assisted`, weight 0.5 in training). Evaluation as in Milestone 2: a fixed test set of 69 clauses (40 contracts) and
5×5 cross-validation, both split by document and near-copy template; **test clauses are always human-labelled**.

**Models.**
* **Final model**: Milestone 2 model B2 (TF-IDF on character 2–5-grams + linear SVM, C = 1, balanced classes) trained on
  human + AI-assisted labels. Test macro-F1 0.701 / accuracy 0.696; cross-validation macro-F1 0.659 / accuracy 0.704.
  Instant, CPU-only, explainable.
* In Milestone 2, fine-tuned AraBERT (0.625) and sentence embeddings (0.62–0.66) did not beat the character models.

**Limits.** Only 298 human-labelled clauses; the AI-assisted labels surely contain some mistakes. Confidentiality is
rare in the whole dataset (about 12 clauses exist), so it stays the weakest class. One label per clause, although some clauses mix two topics (the runner-up label helps).
Always check flagged clauses.

Team: Seif Waleed · Omar Sayed · Hamdy Elsaeed
""")
