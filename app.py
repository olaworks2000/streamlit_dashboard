# ============================================================
# app.py: Financial Vulnerability Prediction Dashboard
# FCA Consumer Duty Compliance | Olayemi Odobo (16489222)
# MSc Data Science | 7005SCN | Coventry University
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import json
import os

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Financial Vulnerability Prediction",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# LOAD DATA
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_data
def load_model_results():
    df = pd.read_csv(os.path.join(BASE_DIR, 'dashboard_model_results.csv'))
    return df

@st.cache_data
def load_shap():
    df = pd.read_csv(os.path.join(BASE_DIR, 'dashboard_shap.csv'))
    return df

@st.cache_data
def load_rag():
    df = pd.read_csv(os.path.join(BASE_DIR, 'rag_evaluation_results.csv'))
    return df

@st.cache_data
def load_label_dist():
    with open(os.path.join(BASE_DIR, 'dashboard_label_dist.json')) as f:
        return json.load(f)

@st.cache_data
def load_features():
    with open(os.path.join(BASE_DIR, 'dashboard_features.json')) as f:
        return json.load(f)

model_results = load_model_results()
shap_df = load_shap()
rag_df = load_rag()
label_dist = load_label_dist()
features = load_features()

# ============================================================
# FEATURE PLAIN ENGLISH LABELS
# ============================================================

FEATURE_LABELS = {
    'be2afree_dk_1': 'Savings uncertainty (flag 1)',
    'be2afree_dk_2': 'Savings uncertainty (flag 2)',
    'qbe15a_10': 'Payment behaviour',
    'boe97acombined': 'Combined asset category',
    'be2a': 'Savings frequency',
    'boe65a': 'Total savings stock',
    'combboe97a': 'Combined wealth indicator',
    'boe65afree_1': 'Reported savings amount',
    'qbe17': 'Financial behaviour score',
    'boe55': 'Income expectation',
    'boe97afree_total': 'Total reported asset/savings value'
}

# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("Navigation")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Select Panel",
    [
        "Project Overview",
        "Research Overview",
        "Label Distribution",
        "Model Comparison",
        "SHAP Feature Analysis",
        "RAG Compliance Explanations",
        "RAG Evaluation"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Project Details**")
st.sidebar.markdown("Olayemi Odobo | 16489222")
st.sidebar.markdown("MSc Data Science | 7005SCN")
st.sidebar.markdown("Coventry University")
st.sidebar.markdown("Supervisor: Dr Stenford Ruvinga")
st.sidebar.markdown("---")
st.sidebar.markdown("**Dataset**")
st.sidebar.markdown("Bank of England NMG Survey")
st.sidebar.markdown("March 2026 Wave | n=5,963")
st.sidebar.markdown("**Ethics ID:** P194855")

# ============================================================
# PAGE 1: PROJECT OVERVIEW
# ============================================================

if page == "Project Overview":
    st.title("Financial Vulnerability Prediction")
    st.subheader(
        "FCA Consumer Duty Compliance | MSc Data Science Artefact"
    )
    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="Total Households",
            value="5,963",
            help="Bank of England NMG Survey, March 2026"
        )
    with col2:
        vuln_count = label_dist['Vulnerable']
        st.metric(
            label="Predicted Vulnerable",
            value=f"{vuln_count:,}",
            delta=f"{vuln_count/5963*100:.1f}% of sample"
        )
    with col3:
        st.metric(
            label="Best Model",
            value="Logistic Regression",
            delta="Recall = 0.840"
        )
    with col4:
        st.metric(
            label="RAG Evaluation Score",
            value="7.87 / 9.00",
            delta="87.4% overall"
        )

    st.info(
        "See the **Research Overview** panel for the research title, "
        "questions and pipeline architecture, and the **Label Distribution** "
        "panel for the vulnerability label breakdown."
    )

# ============================================================
# PAGE 2: RESEARCH OVERVIEW
# ============================================================

elif page == "Research Overview":
    st.markdown("### Research Overview")

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("**Research Title**")
        st.info(
            "Predicting Financial Vulnerability in UK Retail Banking: "
            "A Comparative Study of Classical Machine Learning and "
            "Transformer-Based Models with RAG-Enhanced Explainability "
            "for FCA Consumer Duty Compliance"
        )

        st.markdown("**Research Questions**")
        rqs = [
            "RQ1: Can financial vulnerability be operationalised from NMG survey data using FCA FG21/1 proxy indicators?",
            "RQ2: Which NMG variables demonstrate strongest relevance to financial vulnerability?",
            "RQ3: How do classical ML models compare to FT-Transformer for vulnerability prediction?",
            "RQ4: Can a RAG pipeline generate compliance-grade FCA Consumer Duty explanations?",
            "RQ5: Is the integrated framework viable as a RegTech prototype?"
        ]
        for rq in rqs:
            st.markdown(f"- {rq}")

    with col_b:
        st.markdown("**Pipeline Architecture**")
        st.markdown("""
        **Layer 1 - Classification Pipeline**
        - Data: NMG Household Finance Survey (565 variables)
        - Label: Binary vulnerability from 4 FCA FG21/1 proxy indicators
        - Feature selection: 565 to 9 variables (leakage-corrected, 3-stage pipeline)
        - Models: Logistic Regression, Random Forest, XGBoost, FT-Transformer
        - Evaluation: Stratified 5-fold CV, Recall-prioritised

        **Layer 2 - RAG Explainability Pipeline**
        - Knowledge base: FCA FG21/1 and Consumer Duty PS22/9 (15 chunks)
        - Retrieval: TF-IDF cosine similarity via FAISS
        - Generation: Claude Haiku 4.5 (Anthropic API)
        - Evaluation: 3-criteria rubric on 30 stratified predictions
        """)

        st.markdown("**Vulnerability Label Construction**")
        st.markdown("""
        A household is classified as **Vulnerable (1)** if it meets
        2 or more of the following FCA FG21/1 proxy indicators:

        | Indicator | Variable | Threshold |
        |---|---|---|
        | Low Savings Buffer | be2afree_1 | < monthly income |
        | High Debt-to-Income | totaldebt/combhhincome | > 40% |
        | Payment Difficulty | qbe22b | >= 3 |
        | Credit Constraint | be23 | == 1 |
        """)

# ============================================================
# PAGE 3: LABEL DISTRIBUTION
# ============================================================

elif page == "Label Distribution":
    st.markdown("### Label Distribution")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    ax1 = axes[0]
    bars = ax1.bar(
        ['Not Vulnerable (0)', 'Vulnerable (1)'],
        [label_dist['Not Vulnerable'], label_dist['Vulnerable']],
        color=['steelblue', 'crimson'],
        edgecolor='black', alpha=0.85, width=0.5
    )
    ax1.set_ylabel('Number of Households')
    ax1.set_title('Vulnerability Label Distribution\n(NMG March 2026 Wave, n=5,963)')
    ax1.set_ylim(0, 4200)
    for bar, val in zip(bars, [label_dist['Not Vulnerable'], label_dist['Vulnerable']]):
        ax1.text(
            bar.get_x() + bar.get_width()/2,
            bar.get_height() + 50,
            f'{val:,}\n({val/5963*100:.1f}%)',
            ha='center', fontsize=10, fontweight='bold'
        )

    ax2 = axes[1]
    ind_labels = [
        'Low Savings\nBuffer',
        'High DTI\n(>40%)',
        'Payment\nDifficulty',
        'Credit\nConstraint'
    ]
    ind_counts = [3886, 341, 2376, 1295]
    colors = ['#2196F3', '#FF5722', '#4CAF50', '#FF9800']
    bars2 = ax2.bar(
        ind_labels, ind_counts,
        color=colors, edgecolor='black', alpha=0.85
    )
    ax2.set_ylabel('Number of Households')
    ax2.set_title('FCA FG21/1 Proxy Indicator Prevalence')
    ax2.set_ylim(0, 4800)
    for bar, val in zip(bars2, ind_counts):
        ax2.text(
            bar.get_x() + bar.get_width()/2,
            bar.get_height() + 50,
            f'{val:,}',
            ha='center', fontsize=10, fontweight='bold'
        )

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# ============================================================
# PAGE 4: MODEL COMPARISON
# ============================================================

elif page == "Model Comparison":
    st.title("Model Comparison Results")
    st.markdown(
        "Comparative evaluation of all four models under "
        "stratified 5-fold cross-validation. "
        "Primary metric: **Recall** (minimises missed vulnerable households "
        "under FCA Consumer Duty)."
    )
    st.markdown("---")

    # Results table
    st.markdown("### Table - Model Performance (Mean +/- Std, 5-Fold CV)")
    display_df = pd.DataFrame({
        'Model': model_results['Model'],
        'Recall': model_results.apply(
            lambda r: f"{r['Recall_mean']:.3f} +/- {r['Recall_std']:.3f}", axis=1),
        'F1-Score': model_results.apply(
            lambda r: f"{r['F1_mean']:.3f} +/- {r['F1_std']:.3f}", axis=1),
        'AUC-ROC': model_results.apply(
            lambda r: f"{r['AUC_mean']:.3f} +/- {r['AUC_std']:.3f}", axis=1),
        'Precision': model_results.apply(
            lambda r: f"{r['Precision_mean']:.3f} +/- {r['Precision_std']:.3f}", axis=1),
    })
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    st.markdown("---")

    # Bar charts
    st.markdown("### Performance Comparison Charts")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    colors = ['#E65100', '#2E7D32', '#1565C0', '#6A1B9A']
    model_names = model_results['Model'].tolist()

    ax1 = axes[0]
    bars = ax1.bar(
        model_names,
        model_results['Recall_mean'],
        yerr=model_results['Recall_std'],
        capsize=5, color=colors,
        edgecolor='black', alpha=0.85
    )
    ax1.set_ylabel('Recall (mean +/- std)')
    ax1.set_title('Model Comparison: Recall\nAcross 5-Fold Stratified CV')
    ax1.set_ylim(0, 1.1)
    ax1.set_xticklabels(model_names, rotation=15, ha='right')
    for bar, val in zip(bars, model_results['Recall_mean']):
        ax1.text(
            bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.03,
            f'{val:.3f}',
            ha='center', fontsize=10, fontweight='bold'
        )

    ax2 = axes[1]
    bars2 = ax2.bar(
        model_names,
        model_results['F1_mean'],
        yerr=model_results['F1_std'],
        capsize=5, color=colors,
        edgecolor='black', alpha=0.85
    )
    ax2.set_ylabel('F1-Score (mean +/- std)')
    ax2.set_title('Model Comparison: F1-Score\nAcross 5-Fold Stratified CV')
    ax2.set_ylim(0, 1.1)
    ax2.set_xticklabels(model_names, rotation=15, ha='right')
    for bar, val in zip(bars2, model_results['F1_mean']):
        ax2.text(
            bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.03,
            f'{val:.3f}',
            ha='center', fontsize=10, fontweight='bold'
        )

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("---")

    # Per-fold detail
    st.markdown("### Per-Fold Recall Scores")
    import ast

    fold_data = {}
    for _, row in model_results.iterrows():
        folds = row['Recall_folds']
        if isinstance(folds, str):
            folds = ast.literal_eval(folds)
        fold_data[row['Model']] = folds

    fold_df = pd.DataFrame(fold_data, index=[f'Fold {i+1}' for i in range(5)])
    st.dataframe(fold_df.round(3), use_container_width=True)

    st.markdown("---")
    st.markdown("### Wilcoxon Signed-Rank Test (F1-Score)")
    st.markdown("""
    | Comparison | W-statistic | p-value | Result |
    |---|---|---|---|
    | Logistic Regression vs Random Forest | 3.000 | 0.3125 | Not significant |
    | Logistic Regression vs XGBoost | 0.000 | 0.0625 | Not significant* |
    | Logistic Regression vs FT-Transformer | 0.000 | 0.0625 | Not significant* |

    *With n=5 folds, the minimum achievable p-value is 0.0625, a mathematical
    floor rather than evidence against a real performance difference. The
    comparison against Random Forest is not floored (p=0.3125) and is
    genuinely not significant at this sample size.
    """)

    st.markdown("---")
    st.markdown("### Consumer Duty Interpretation")
    st.success(
        "**Logistic Regression** correctly identifies 84.0% of vulnerable households "
        "(Recall = 0.840), missing 409 of 2,562 vulnerable "
        "households across all 5 folds. XGBoost, retained as the explainability "
        "backbone for its precision and tree-based SHAP compatibility, achieves "
        "the highest precision (0.746) of the four models."
    )
    st.error(
        "**FT-Transformer** recalls only 0.721, missing 714 "
        "vulnerable households, the weakest of the four models on every metric. "
        "Under FCA Consumer Duty, each false negative "
        "represents a household that would not receive the proactive support "
        "to which it is entitled."
    )

# ============================================================
# PAGE 5: SHAP FEATURE ANALYSIS
# ============================================================

elif page == "SHAP Feature Analysis":
    st.title("SHAP Feature Attribution Analysis")
    st.markdown(
        "SHAP (SHapley Additive exPlanations) TreeExplainer applied to "
        "the final XGBoost model trained on the full resampled dataset. "
        "Values represent the average contribution of each feature to "
        "vulnerability predictions across all 5,963 households."
    )
    st.markdown("---")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("### Feature Importance Table")
        shap_display = shap_df.copy()
        shap_display['Plain English'] = shap_display['Feature'].map(
            FEATURE_LABELS
        )
        shap_display['FCA Mandatory'] = shap_display['Feature'].isin([
            'boe65a', 'boe55'
        ]).map({True: 'Yes', False: 'No'})
        shap_display = shap_display.rename(
            columns={'Mean |SHAP|': 'Mean |SHAP|'}
        )
        shap_display['Rank'] = range(1, len(shap_display) + 1)
        st.dataframe(
            shap_display[['Rank', 'Feature', 'Plain English',
                          'Mean |SHAP|', 'FCA Mandatory']].round(3),
            use_container_width=True,
            hide_index=True
        )

    with col2:
        st.markdown("### Mean Absolute SHAP Values")
        fig, ax = plt.subplots(figsize=(8, 7))
        mandatory = ['boe65a', 'boe55']
        plot_shap = shap_df.sort_values('Mean |SHAP|', ascending=True)
        colors_shap = [
            '#1565C0' if f in mandatory else '#42A5F5'
            for f in plot_shap['Feature']
        ]
        ax.barh(
            plot_shap['Feature'],
            plot_shap['Mean |SHAP|'],
            color=colors_shap,
            edgecolor='black', alpha=0.85
        )
        ax.set_xlabel('Mean Absolute SHAP Value')
        ax.set_title(
            'XGBoost Feature Importance\n'
            '(Dark Blue = FCA FG21/1 Mandatory Features)'
        )
        for i, (val, feat) in enumerate(zip(
            plot_shap['Mean |SHAP|'], plot_shap['Feature']
        )):
            ax.text(val + 0.01, i, f'{val:.3f}', va='center', fontsize=8)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.markdown("---")
    st.markdown("### Key Findings from SHAP Analysis")

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.markdown("**Top Feature**")
        st.success(
            "be2afree_dk_1: Savings Uncertainty\n\n"
            "Mean |SHAP| = 0.774\n\n"
            "A flag for not knowing one's savings amount is the strongest "
            "single predictor of vulnerability, suggesting financial "
            "disengagement is itself a meaningful signal."
        )
    with col_b:
        st.markdown("**Second Feature**")
        st.warning(
            "boe97afree_total: Total Reported Savings/Assets\n\n"
            "Mean |SHAP| = 0.540\n\n"
            "Total reported asset and savings value is the second "
            "strongest predictor, consistent with the savings-buffer "
            "dimension of FG21/1."
        )
    with col_c:
        st.markdown("**Feature Concentration**")
        st.info(
            "The top 4 SHAP-ranked features are all savings-related "
            "variables, indicating the model's strongest signal is "
            "concentrated in the savings-buffer dimension of FG21/1 "
            "rather than spread evenly across all four proxy indicators."
        )

# ============================================================
# PAGE 6: RAG COMPLIANCE EXPLANATIONS
# ============================================================

elif page == "RAG Compliance Explanations":
    st.title("RAG Compliance Explanations")
    st.markdown(
        "Retrieval-Augmented Generation pipeline grounding XGBoost "
        "vulnerability predictions in retrieved FCA Consumer Duty "
        "(PS22/9) and FG21/1 regulatory provisions. "
        "Generated by Claude Haiku 4.5 via Anthropic API."
    )
    st.markdown("---")

    # Filter controls
    col1, col2 = st.columns([1, 2])
    with col1:
        pred_filter = st.selectbox(
            "Filter by prediction",
            ["All", "Vulnerable", "Not Vulnerable"]
        )
    with col2:
        prob_range = st.slider(
            "Filter by prediction probability",
            min_value=0.0, max_value=1.0,
            value=(0.0, 1.0), step=0.05
        )

    filtered_rag = rag_df.copy()
    if pred_filter == "Vulnerable":
        filtered_rag = filtered_rag[filtered_rag['prediction'] == 1]
    elif pred_filter == "Not Vulnerable":
        filtered_rag = filtered_rag[filtered_rag['prediction'] == 0]
    filtered_rag = filtered_rag[
        (filtered_rag['probability'] >= prob_range[0]) &
        (filtered_rag['probability'] <= prob_range[1])
    ]

    st.markdown(f"Showing **{len(filtered_rag)}** of 30 predictions")
    st.markdown("---")

    # Display explanations
    for _, row in filtered_rag.iterrows():
        pred_label = "VULNERABLE" if row['prediction'] == 1 else "NOT VULNERABLE"
        color = "red" if row['prediction'] == 1 else "blue"

        with st.expander(
            f"Household {row['household_id']} | "
            f"{pred_label} | P={row['probability']:.3f}"
        ):
            col_a, col_b = st.columns([1, 2])

            with col_a:
                st.markdown("**Prediction Details**")
                if row['prediction'] == 1:
                    st.error(f"Classification: {pred_label}")
                else:
                    st.info(f"Classification: {pred_label}")
                st.metric("Probability", f"{row['probability']:.3f}")
                if row['probability'] >= 0.80:
                    st.error("Risk Tier: HIGH")
                elif row['probability'] >= 0.50:
                    st.warning("Risk Tier: MEDIUM")
                else:
                    st.success("Risk Tier: LOW")
                st.metric(
                    "Actual Label",
                    "Vulnerable" if row['actual'] == 1 else "Not Vulnerable"
                )

                st.markdown("**Top SHAP Drivers**")
                features_data = {
                    row['top_feature_1']: row['top_feature_1_shap'],
                    row['top_feature_2']: row['top_feature_2_shap'],
                    row['top_feature_3']: row['top_feature_3_shap']
                }
                for feat, shap_val in features_data.items():
                    label = FEATURE_LABELS.get(feat, feat)
                    direction = "+" if shap_val > 0 else ""
                    st.markdown(
                        f"- **{label}**: {direction}{shap_val:.3f}"
                    )

                st.markdown("**Retrieved FCA Provisions**")
                for i, chunk_col in enumerate(
                    ['retrieved_chunk_1', 'retrieved_chunk_2',
                     'retrieved_chunk_3']
                ):
                    st.markdown(
                        f"[{i+1}] {str(row[chunk_col])[:120]}..."
                    )

            with col_b:
                st.markdown("**Generated Compliance Explanation**")
                explanation_text = "\n".join(
                    line for line in str(row['explanation']).split("\n")
                    if not line.strip().startswith("#")
                ).strip()
                st.markdown(
                    f"> {explanation_text}",
                    unsafe_allow_html=False
                )

# ============================================================
# PAGE 7: RAG EVALUATION
# ============================================================

elif page == "RAG Evaluation":
    st.title("RAG Pipeline Evaluation")
    st.markdown(
        "Three-criteria manual evaluation rubric applied to 30 "
        "stratified predictions (15 Vulnerable + 15 Not Vulnerable). "
        "Criteria: Correct Retrieval, Readability, Regulatory Relevance."
    )
    st.markdown("---")

    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Correct Retrieval", "3.00 / 3.00", "100%")
    with col2:
        st.metric("Readability", "2.93 / 3.00", "97.8%")
    with col3:
        st.metric("Regulatory Relevance", "1.93 / 3.00", "64.3%")
    with col4:
        st.metric("Overall Score", "7.87 / 9.00", "87.4%")

    st.markdown("---")

    # Score distribution chart
    st.markdown("### Score Distribution Across 30 Predictions")
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    criteria_data = {
        'Correct Retrieval': {0: 0, 1: 0, 2: 0, 3: 30},
        'Readability': {0: 0, 1: 0, 2: 2, 3: 28},
        'Regulatory Relevance': {0: 0, 1: 7, 2: 18, 3: 5}
    }
    colors_crit = ['#1565C0', '#2E7D32', '#E65100']

    for i, (criterion, scores) in enumerate(criteria_data.items()):
        ax = axes[i]
        bars = ax.bar(
            ['0\n(Fail)', '1\n(Poor)', '2\n(Adequate)', '3\n(Good)'],
            [scores[0], scores[1], scores[2], scores[3]],
            color=colors_crit[i], edgecolor='black', alpha=0.85
        )
        mean_score = sum(k*v for k, v in scores.items()) / 30
        ax.set_title(f'{criterion}\nMean: {mean_score:.2f}/3')
        ax.set_ylabel('Number of Explanations')
        ax.set_ylim(0, 33)
        for bar, val in zip(bars, scores.values()):
            if val > 0:
                ax.text(
                    bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.3,
                    str(val), ha='center',
                    fontsize=11, fontweight='bold'
                )

    plt.suptitle(
        'RAG Evaluation Rubric - Score Distribution (n=30)',
        fontsize=13, fontweight='bold'
    )
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("---")
    st.markdown("### Scores by Prediction Class")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Vulnerable Predictions (n=15)**")
        st.markdown("""
        | Criterion | Mean Score |
        |---|---|
        | Correct Retrieval | 3.00 / 3.00 |
        | Readability | 3.00 / 3.00 |
        | Regulatory Relevance | 2.33 / 3.00 |
        | **Overall** | **8.33 / 9.00** |
        """)
    with col_b:
        st.markdown("**Not Vulnerable Predictions (n=15)**")
        st.markdown("""
        | Criterion | Mean Score |
        |---|---|
        | Correct Retrieval | 3.00 / 3.00 |
        | Readability | 2.87 / 3.00 |
        | Regulatory Relevance | 1.53 / 3.00 |
        | **Overall** | **7.40 / 9.00** |
        """)

    st.markdown("---")
    st.markdown("### Key Finding")
    st.warning(
        "The regulatory relevance score was markedly lower for NOT VULNERABLE "
        "predictions (1.53 vs 2.33) and sharply asymmetric: NOT VULNERABLE "
        "predictions never scored the top mark (7 of 15 rated 'poor'), while "
        "VULNERABLE predictions never scored the bottom mark. This shows the "
        "RAG system has a consistent tendency to overstate the obligation to "
        "override NOT VULNERABLE classifications in borderline cases. This "
        "reflects the faithfulness limitation documented by Shuster et al. "
        "(2021) and reinforces the importance of human review for borderline "
        "cases in any production deployment."
    )

    st.markdown("---")
    st.markdown("### Research Question Responses")
    st.success(
        "RQ4: Can a RAG pipeline generate natural-language explanations "
        "grounded in Consumer Duty documentation? ANSWERED WITH "
        "QUALIFICATION. Overall score 7.87/9.00 (87.4%) demonstrates "
        "feasibility rather than compliance-grade reliability, given "
        "single-assessor scoring and the regulatory relevance gap on "
        "NOT VULNERABLE predictions."
    )
    st.success(
        "RQ5: Is the integrated framework viable as a RegTech prototype? "
        "ANSWERED AFFIRMATIVELY with scope limitations. The framework "
        "demonstrates proof-of-concept viability subject to human review "
        "of borderline NOT VULNERABLE cases and further production-hardening."
    )