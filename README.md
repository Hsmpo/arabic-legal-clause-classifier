# ⚖️ Arabic Legal Clause Classification

Splits an Arabic contract into clauses and labels each clause by its legal function:
**payment, termination, liability, scope of work, dispute resolution, amendments, confidentiality, intellectual property** or **other**.
Clauses the model is unsure about are flagged ⚠️ for human review.

University NLP course project: **Seif Waleed (23-101024) · Omar Sayed (23-101091) · Hamdy Elsaeed (23-101232)**

---

## The problem
Reviewing Arabic contracts clause by clause is slow. Lawyers, businesses and researchers need to find the payment terms,
termination conditions, liability or confidentiality obligations quickly. Arabic makes this harder for keyword search:
prefixes and suffixes attach to words (العقد / بالعقد / للعقد), and spelling varies (إنهاء / انهاء, على / علي, with or without diacritics).

## Our solution
```
contract text ─► clause segmentation ─► Arabic normalisation ─► Milestone 2 cleaning ─► char-SVM ─► label + confidence ─► ⚠️ review flag
               (Milestone 1 rules)     (NFKC, tatweel, diacritics,  (headings and notes cut,
                                         alef / alif-maqsura)          numbers → 0)
```

| Model | Training labels | Test macro-F1 | Test acc. | CV macro-F1 |
|---|---|---|---|---|
| **Final model (app)** = B2 + AI-assisted labels | 298 human + 382 AI-assisted (weight 0.5) | 0.701 | 0.696 | **0.659** |
| B1 char TF-IDF + LR (Milestone 2 best on test) | human | **0.702** | **0.710** | 0.603 |
| B2 char TF-IDF + SVM (Milestone 2) | human | 0.689 | 0.710 | 0.629 |
| A1 neural network on TF-IDF (Milestone 2) | human | 0.689 | – | 0.630 |
| mpnet sentence embeddings + LR (Milestone 2) | human | 0.656 | – | 0.621 |
| AraBERT fine-tuned, 3 seeds (Milestone 2) | human | 0.625 | – | – |
| Milestone 1 keyword rules | – | 0.440 | – | 0.493 |
| majority class | – | 0.035 | – | 0.036 |

**Test** = the fixed Milestone 2 test set of 69 human-labelled clauses from 40 contracts (95% interval for the final
model: 0.53–0.79). **CV** = 5×5 grouped cross-validation over all 298 human-labelled clauses. Both split by contract and by
near-copy template, so no contract is ever in training and test at the same time. **Every test clause is human-labelled.**

## What the final delivery adds
Milestone 2 found that the learning curve is still rising and that the rare classes are the weakest, so the final step
was **more labelled data**:
1. We rebuilt the 3,385 candidate clauses of Milestone 1 and labelled **382 more clauses with AI assistance** (Claude),
   mostly for the weak classes. They live in `data/ai_assisted/` with `label_source = ai_assisted`, count half as much
   as a human label, are **never used for testing**, and any AI clause from a tested contract or near-copy of a tested
   clause is left out.
2. **Experiment 9** (`notebooks/Final_Delivery_Notebook.ipynb`): the CV macro-F1 of B2 rises 0.629 → **0.659**, better
   in all 5 repeats; B1 rises 0.603 → 0.643. Intellectual property: CV F1 0.36 → 0.75. On the 69 test clauses the
   top models stay statistically tied (+0.020 over B2, interval contains 0). Confidentiality got worse (only ~12 such
   clauses exist in the whole dataset).
3. **Review flag:** at the default threshold (0.50), 30% of clauses are flagged; flagged clauses are right 46% of the
   time vs 79% for the rest.

## Repository contents
| Path | Contents |
|---|---|
| `app/app.py` | Streamlit web app (the demo) |
| `src/` | `m2.py` (Milestone 2 data, cleaning and model), `train.py` (trains the final model), `predict.py` (used by the app), `segment.py` (clause splitting), `text.py` (Arabic normalisation), `data.py` (Milestone 1 label files) |
| `models/` | The trained final model (`a5_char_svm.joblib`, `a5_meta.json`; file names kept from earlier versions) |
| `data/` | `m2/m2_labelled_dataset.csv` (298 human labels with the Milestone 2 split and folds), the 3 Milestone 1 label files, `ai_assisted/ai_labelled_clauses.csv` and `contract_documents.csv` (the 293 contracts) |
| `notebooks/` | `Milestone1_Notebook.ipynb`, `Milestone2_Notebook.ipynb` (as submitted) and `Final_Delivery_Notebook.ipynb` |
| `examples/` | Two test contracts written by the team (a lease and a software contract), not from the dataset |
| `docs/` | Combined report (PDF), project explanation video (English) and an animated Arabic version with Egyptian narration |

## Run the app

**Windows:** double-click `run_app.bat`. **macOS / Linux:** `./run_app.sh`.
The first run creates a virtual environment and installs the packages (needs internet once). The app then opens at
http://localhost:8501 and works **offline**.

Manual setup (Python 3.10+):
```bash
python -m venv .venv
.venv\Scripts\activate            # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m src.train               # optional: retrains the final model in a few seconds (the app also does this if needed)
streamlit run app/app.py
```

## Using the app
* **Analyse a contract:** paste text, upload a `.txt` file or pick one of the dataset's contracts (by default only the 70
  never used for training, so demos are fair). You get every clause with its label, confidence and runner-up label,
  counts per clause type, filters and a CSV download.
* **⚠️ Review flag:** clauses below the confidence threshold (sidebar, default 0.50) are flagged.
* **Classify one clause:** probabilities for all 9 labels and the character n-grams that drive the label.

## Data and evaluation (summary)
* **Data:** 1,061 Arabic legal forms → 293 contracts → 3,385 candidate clauses (Milestone 1). Our team labelled **298
  clauses** from 162 contracts. Classes are imbalanced: 57 payment … 8 confidentiality, 8 IP.
* **Milestone 2 findings:** character n-grams beat words (+0.17 macro-F1); class weighting helps; tuning and extra cleaning
  give no measurable gain; a random split would inflate macro-F1 by 0.07–0.11; pretrained models (AraBERT, CAMeLBERT,
  sentence embeddings) and English LEDGAR data do not beat character TF-IDF at this data size.
* **Error analysis (40 errors):** one third are mixed-topic clauses, about one third come from noisy source text, 12% are
  debatable gold labels. The most confident quarter of predictions is wrong only 9% of the time.

## Limitations
Only 298 human-labelled clauses and a 69-clause test set; the AI-assisted labels were spot-checked, not fully reviewed,
and surely contain some mistakes. Confidentiality is rare in the whole dataset. One label per clause, although some
clauses mix two topics. Segmentation is rule-based. **This is a review aid, not legal advice.**

## References
Sukuna404, *Arabic Legal Documents and Verified Forms* (Hugging Face) · Pedregosa et al. (2011) scikit-learn ·
Antoun et al. (2020) AraBERT · Reimers & Gurevych (2019) Sentence-BERT · Wang et al. (2024) Multilingual E5 ·
Chalkidis et al. (2022) LexGLUE / LEDGAR · Guo et al. (2017) temperature scaling · Anthropic Claude (AI-assisted labelling).
