# Customer Churn & Risk Scoring Engine with LLM Explainability

End-to-end machine learning + GenAI retention analytics app combining **XGBoost**, **SMOTE** class-imbalance handling, **GridSearchCV** tuning, **Google Gemini API** structured JSON explanations, and a **Streamlit** dashboard.

## Measured Benchmark Results (7,043 Accounts, Stratified 80/20 Split)

| Model | Recall | Precision | F1 Score | ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression (Baseline) | 0.5230 | 0.6570 | 0.5824 | 0.8703 |
| Random Forest | 0.4638 | 0.7015 | 0.5584 | 0.8631 |
| XGBoost (No SMOTE) | 0.5362 | 0.6520 | 0.5884 | 0.8690 |
| **XGBoost + SMOTE (GridSearchCV)** | **0.7467** | 0.5392 | **0.6262** | **0.8654** *(0.8809 CV)* |

- **SMOTE + GridSearchCV Impact:** Improved minority-class churn **recall from 53.6% to 74.7% (+21.1% gain)** and boosted **F1 from 0.588 to 0.626** without data leakage (`imblearn.pipeline.Pipeline` inside 5-fold `StratifiedKFold`).

## Project Structure

- `src/data.py` — Imbalanced SaaS/Telco customer dataset generator & feature schema (21.55% positive churn rate).
- `src/train.py` — Trains baseline models + 5-fold `GridSearchCV` `XGBoost + SMOTE` pipeline and exports `artifacts/metrics.json`.
- `src/explainer.py` — Pydantic-validated `ChurnExplanation` structured JSON generator via **Google Gemini 2.5 Flash** (`google-genai`), with deterministic offline fallback when no API key is configured.
- `app.py` — Interactive Streamlit dashboard (Single Customer Risk & Gemini Retention Plan, Model Benchmarks, Batch CSV Scoring).
- `tests/test_pipeline.py` — Automated pytest suite.

## Quickstart

```bash
pip install -r requirements.txt
cp .env.example .env  # Add GEMINI_API_KEY (optional; offline fallback included)
python -m src.train
pytest -v
streamlit run app.py
```
