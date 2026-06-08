# Customer Support Assistant

An intelligent customer support chatbot built with Streamlit that combines intent classification, multi-source entity extraction, FAISS-powered FAQ retrieval, and template-based response generation with automatic human escalation for sensitive or low-confidence queries.

Built on the **Bitext 27K Customer Support Training Dataset**, this assistant demonstrates a complete NLP pipeline — from text preprocessing through classification, retrieval, and response generation — in a single deployable Streamlit application. It achieves **99.4% intent accuracy** and **92.2% retrieval relevance** (Intent@1), while routing only 1.9% of queries to human agents through a confidence-based escalation system.

### Key Capabilities

- **Intent Classification** — TF-IDF + Logistic Regression achieving 99.4% accuracy across 27+ intent categories.
- **Entity Extraction** — Three-layer extraction: regex patterns (emails, phones, orders, money, dates), spaCy NER, and BERT token classification (`dslim/bert-base-NER`).
- **FAQ Retrieval** — FAISS inner-product index over TF-IDF+SVD embeddings for fast, relevant answer lookup.
- **Response Generation** — Template filling from retrieved FAQ responses with entity-aware placeholders.
- **Human Escalation** — Automatic escalation when confidence falls below threshold or legal, medical, or security-sensitive terms are detected.
- **Interactive UI** — Streamlit chat interface with adjustable confidence threshold, retrieval depth, conversation history, and per-message classification/retrieval details.

## What It Includes

## What It Includes

- Intent classification with TF-IDF and Logistic Regression.
- Mandatory entity extraction with regex, spaCy NER, and BERT token classification.
- FAQ storage from the CSV dataset.
- Mandatory FAISS vector retrieval over FAQ rows.
- Template-based response generation using retrieved support answers.
- Human escalation when confidence is low or a legal, medical, or security-sensitive issue appears.
- Evaluation for intent accuracy, F1, retrieval relevance, and escalation rate.
- Streamlit chat UI with conversation history.

## Setup

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

The app loads `dslim/bert-base-NER` for BERT token classification by default. If you are running offline, download the model first and point the app at the local path:

```bash
export SUPPORT_BOT_BERT_MODEL=/path/to/local/bert-ner-model
```

## Run

```bash
streamlit run app.py
```

## Evaluate

```bash
python evaluate.py
```

## Evaluation Results (2026-06-08)

| Metric | Value |
|---|---|
| Dataset rows | 26,872 |
| Train / Test split | 21,497 / 5,375 |
| Intent Accuracy | 99.4% |
| Macro F1 | 0.994 |
| Weighted F1 | 0.994 |
| Human Escalation Rate | 1.9% |
| Retrieval Intent@1 (FAISS) | 92.2% |

### Lowest Intent F1 Scores

| Intent | F1 | Support |
|---|---|---|
| change_order | 0.973 | 199 |
| track_order | 0.985 | 199 |
| check_invoice | 0.985 | 200 |
| get_invoice | 0.987 | 200 |
| registration_problems | 0.988 | 200 |

Full results are stored in `evaluation_results.json`.

## Notes

FAISS is the only vector store used by this project.
