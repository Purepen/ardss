# ARDSS — AI-Assisted Reflective Decision Support System
### Moyosore Sowole | MSc Project Management Thesis

---

## What This System Does
ARDSS reads 30 agile sprint retrospective entries, automatically classifies each one
into a risk category (Schedule / Technical / Resource / Stakeholder / Dependency),
analyses team sentiment, and presents everything in an interactive Streamlit dashboard.

---

## SETUP — Do This Once (in order)

### Step 1 — Install Python 3.9+
Check your version:
```
python --version
```
Download from https://python.org if needed.

---

### Step 2 — Install all packages
From inside the `ardss/` folder:
```
pip install -r requirements.txt
```

---

### Step 3 — Download NLTK language data (first run only)
```
python -c "import nltk; nltk.download(['punkt_tab','stopwords','wordnet','vader_lexicon'])"
```
This downloads the text processing tools NLTK needs. Takes about 30 seconds.

---

### Step 4 — Launch the dashboard (Baseline — FREE, no API key needed)
```
streamlit run dashboard/app.py
```
Your browser opens automatically at http://localhost:8501

---

### Step 5 — Enable AI-Assisted Mode (optional — needs OpenAI API key)
1. Toggle ON: "Enable AI-Assisted Mode (GPT-4o)" in the sidebar
2. Paste your OpenAI API key in the box that appears
3. Wait ~60 seconds while 30 entries are classified by GPT-4o

---

## RUNNING THE EVALUATION SCRIPTS

### Baseline accuracy (FREE — no API key needed)
```
python evaluation/evaluate_baseline.py
```
Expected output: ~63.3% primary category accuracy (19/30 entries correct)

### AI-assisted accuracy (requires OpenAI API key)
```
export OPENAI_API_KEY='your-key-here'
python evaluation/evaluate_ai_assisted.py
```
Expected output: ~86.7% primary category accuracy (26/30 entries correct)

---

## RUNNING THE UNIT TESTS

Run all tests at once:
```
python -m pytest tests/ -v
```
Or run individual test files:
```
python -m unittest tests/test_preprocessor.py
python -m unittest tests/test_analytics_engine.py
python -m unittest tests/test_llm_layer.py
python -m unittest tests/test_risk_register.py
python -m unittest tests/test_integration.py
```
All tests should show: OK

---

## DEFENSE DEMO SCRIPT (follow this order)

1. Open terminal. Run: `streamlit run dashboard/app.py`
2. **Overview** — show the bar chart (risk distribution) and sentiment pie chart
3. **Cluster Explorer** — select "Technical", show keywords and entries
4. **Entry Inspector** — select S2_E11, show text, risk category, sentiment score
5. **Sentiment Timeline** — show team sentiment declining across sprints
6. Toggle **AI Mode ON** — paste API key — wait for re-processing
7. **Entry Inspector (AI ON)** — show GPT-4o reasoning, evidence quotes, confidence
8. Point to the **TF-IDF / LLM Agreement** metric — explain disagreements = flags for review

---

## KEY NUMBERS TO REMEMBER

| Condition | Correct | Accuracy |
|---|---|---|
| Baseline (TF-IDF only) | 19/30 | 63.3% |
| AI-Assisted (+ GPT-4o) | 26/30 | 86.7% |
| Improvement | +7 entries | +23.4 pp |

---

## KEY ANSWERS FOR DEFENSE

**"Why TF-IDF not sentence transformers?"**
> Interpretability. Practitioners can read the cluster keywords and understand why an
> entry was classified. A transformer vector is a black box to a project manager.

**"Why K=5?"**
> Because the taxonomy has 5 categories. K follows the framework, not the data.

**"Why VADER not BERT?"**
> VADER's lexicon is publicly readable. Practitioners can see exactly why a word
> contributes to a negative score and challenge it if they disagree.

**"What if the OpenAI API fails?"**
> Graceful fallback: the entry is marked 'unclassified', confidence 'low', error logged.
> The pipeline never crashes — it continues with all remaining entries.

**"What does category_agreement mean?"**
> When TF-IDF and GPT-4o disagree, it's a flag — not an error. The system surfaces
> the disagreement so a practitioner can investigate that entry more carefully.

**"What are the limitations?"**
> Synthetic data only. Real-world validation is future work. TF-IDF misses semantic
> similarity (e.g. 'stretched thin' and 'at capacity' look different to TF-IDF).

---

## FOLDER STRUCTURE

```
ardss/
├── config.py                              ← all settings (taxonomy, API, thresholds)
├── requirements.txt                       ← install with pip install -r requirements.txt
├── README.md                              ← this file
├── data/
│   ├── raw/retrospective_entries.json     ← 30 synthetic sprint entries
│   ├── processed/processed_corpus.json   ← auto-generated after first run
│   └── ground_truth_labels.csv           ← labels for accuracy evaluation
├── modules/
│   ├── preprocessor.py                   ← text cleaning (NLTK)
│   ├── analytics_engine.py               ← TF-IDF, clustering, sentiment
│   ├── llm_layer.py                      ← GPT-4o integration
│   └── risk_register.py                  ← assembles final register
├── dashboard/
│   └── app.py                            ← Streamlit 4-view dashboard
├── evaluation/
│   ├── evaluate_baseline.py              ← runs baseline accuracy evaluation
│   ├── evaluate_ai_assisted.py           ← runs AI-assisted accuracy evaluation
│   └── metrics.py                        ← shared accuracy calculation functions
├── tests/
│   ├── test_preprocessor.py              ← 7 unit tests for preprocessor
│   ├── test_analytics_engine.py          ← 7 unit tests for analytics engine
│   ├── test_llm_layer.py                 ← 4 unit tests for LLM layer
│   ├── test_risk_register.py             ← 7 unit tests for risk register
│   └── test_integration.py               ← 5 integration tests (full pipeline)
└── logs/
    └── llm_calls.log                     ← auto-generated: all API call logs
```
