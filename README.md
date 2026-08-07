# Financial Vulnerability Prediction: Dashboard & Artefact Code

**Predicting Financial Vulnerability in UK Retail Banking:** A Comparative
Study of Classical Machine Learning and Transformer-Based Models with
RAG-Enhanced Explainability for FCA Consumer Duty Compliance

Olayemi Odobo | Student ID: 16489222
MSc Data Science | Module 7005SCN | Coventry University
Supervisor: Dr Stenford Ruvinga PhD | 2nd Supervisor: Dr Omid Chatrabgoun

---

## Quick Links

- **Live interactive dashboard:** https://financialvulnerabilitydashboard.streamlit.app
- **Full artefact (notebook, dataset, ethics certificate, Gantt chart):** available via Google Drive, see link in the dissertation, Appendix C

---

## What's in this repo

This repository holds the dashboard source code only, the code actually deployed at the live link above. The complete artefact set (Colab notebook, dataset, project documents) lives in a separate Google Drive folder, linked from the dissertation, to keep this repo focused and the dashboard deployment simple.

app.py Streamlit dashboard application
requirements.txt Python dependencies
dashboard_model_results.csv Model comparison results (Recall, F1, AUC-ROC, Precision)
dashboard_shap.csv SHAP feature attribution values
dashboard_features.json Final 16-feature list
dashboard_label_dist.json Vulnerability label distribution
rag_evaluation_results.csv RAG pipeline evaluation scores (n=30)

Run locally with:
pip install -r requirements.txt
streamlit run app.py

---

## What this project does

This artefact implements a two-layer pipeline for identifying financially
vulnerable UK households and explaining those predictions in plain,
regulation-grounded language.

**Layer 1:** Four machine learning models (Logistic Regression, Random
Forest, XGBoost, FT-Transformer) are trained and compared on a binary
vulnerability label constructed from four FCA FG21/1 proxy indicators,
using the Bank of England NMG Household Finance Survey (March 2026
wave, n=5,963).

**Layer 2:** A Retrieval-Augmented Generation (RAG) pipeline grounds the
best-performing model's predictions in retrieved FCA Consumer Duty
(PS22/9) and FG21/1 provisions, generating a compliance-style
explanation for each household via Claude Haiku 4.5.

**Headline result: XGBoost achieved the strongest recall of all four models (0.933), correctly identifying the large majority of genuinely vulnerable households, confirmed across F1 (0.947) and AUC-ROC (0.991), and the RAG explanation layer
scored 8.60/9.00 (95.6%) on a manual three-criteria evaluation rubric.

---

## Reproducibility

Data splitting, SMOTE resampling, and the three classical models
(Logistic Regression, Random Forest, XGBoost) use a fixed random seed
(42) and reproduce consistently across runs. The FT-Transformer model
is trained via Keras/TensorFlow, whose internal weight initialisation
is not seed-controlled in this implementation, its results may vary
marginally between runs while remaining directionally consistent
(i.e. still the weakest-performing model on every metric). This is
discussed as a limitation in Chapter 3 of the dissertation.

---

## Contact

odoboo@uni.coventry.ac.uk