# dashboard/app.py
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from modules.preprocessor import PreprocessingPipeline
from modules.analytics_engine import AnalyticsEngine
from modules.llm_layer import LLMLayer
from modules.risk_register import build_baseline_register, build_ai_assisted_register
from config import RISK_CATEGORIES, DATA_RAW_DIR

st.set_page_config(page_title='ARDSS — Reflective Risk Analytics', layout='wide')

def _data_hash():
    """Return mtime of the raw data file so cache busts when file changes."""
    import os
    p = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw', 'retrospective_entries.json')
    return os.path.getmtime(p)

@st.cache_data(hash_funcs={bool: lambda x: (x, _data_hash())})
def load_and_process(use_llm: bool):
    data_path = os.path.join(os.path.dirname(__file__), '..', DATA_RAW_DIR,
                             'retrospective_entries.json')
    with open(data_path) as f:
        raw_entries = json.load(f)
    pipeline = PreprocessingPipeline()
    processed = pipeline.process_corpus(raw_entries)
    pipeline.save_processed(processed, os.path.join(
        os.path.dirname(__file__), '..', 'data', 'processed', 'processed_corpus.json'))
    engine = AnalyticsEngine()
    analytics_df = engine.run_full_pipeline(processed)
    if use_llm:
        llm = LLMLayer()
        llm_results = llm.classify_corpus(analytics_df)
        return build_ai_assisted_register(analytics_df, llm_results), engine
    return build_baseline_register(analytics_df), engine

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("🧠 ARDSS")
st.sidebar.markdown("*AI-Assisted Reflective Decision Support System*")
st.sidebar.markdown("---")

view = st.sidebar.radio('📊 Select View',
    ['Overview', 'Cluster Explorer', 'Entry Inspector', 'Sentiment Timeline'])

use_llm = st.sidebar.toggle('🤖 Enable AI-Assisted Mode (GPT-4o)', value=False)

if use_llm:
    api_key = st.sidebar.text_input("OpenAI API Key", type="password",
                                    help="Required for AI-Assisted mode")
    if api_key:
        os.environ['OPENAI_API_KEY'] = api_key
    else:
        st.sidebar.warning("⚠️ Enter your API key to enable AI mode.")
        use_llm = False

st.sidebar.markdown("---")
st.sidebar.markdown("**Mode:** " + ("🤖 AI-Assisted (GPT-4o)" if use_llm else "📊 Baseline (TF-IDF Only)"))
st.sidebar.markdown("**Entries:** 30 synthetic retrospective entries")
st.sidebar.markdown("**Sprints:** 5")

# ── Load Data ─────────────────────────────────────────────────────────────────
with st.spinner("⚙️ Processing retrospective entries..."):
    register_df, engine = load_and_process(use_llm)

# ── Global disclaimer ─────────────────────────────────────────────────────────
st.caption('⚠️ Outputs are analytical hypotheses for practitioner reflection — not authoritative risk assessments.')

# ═════════════════════════════════════════════════════════════════════════════
# VIEW 1 — OVERVIEW
# ═════════════════════════════════════════════════════════════════════════════
if view == 'Overview':
    st.title("📊 Risk Overview Dashboard")
    st.markdown("High-level summary of risk category distribution and sentiment across all 30 retrospective entries.")

    cat_col = 'final_category' if use_llm else 'risk_category'
    counts = register_df[cat_col].value_counts().reindex(RISK_CATEGORIES, fill_value=0)

    # KPI cards
    cols = st.columns(5)
    colours = ['#e74c3c','#3498db','#2ecc71','#f39c12','#9b59b6']
    icons   = ['🗓️','⚙️','👥','🤝','🔗']
    for col, cat, colour, icon in zip(cols, RISK_CATEGORIES, colours, icons):
        with col:
            st.metric(f"{icon} {cat.capitalize()}", counts[cat])

    st.markdown("---")
    col_chart, col_sent = st.columns([2, 1])

    with col_chart:
        st.subheader("Risk Category Distribution")
        fig, ax = plt.subplots(figsize=(8, 4))
        bar_colors = ['#e74c3c','#3498db','#2ecc71','#f39c12','#9b59b6']
        ax.bar(counts.index, counts.values, color=bar_colors, edgecolor='white', linewidth=0.8)
        ax.set_xlabel("Risk Category", fontsize=11)
        ax.set_ylabel("Number of Entries", fontsize=11)
        ax.set_title("Entries per Risk Category (Baseline TF-IDF Clustering)", fontsize=12)
        for i, v in enumerate(counts.values):
            ax.text(i, v + 0.1, str(v), ha='center', fontweight='bold')
        ax.set_ylim(0, counts.max() + 2)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col_sent:
        st.subheader("Sentiment Breakdown")
        sentiment_counts = register_df['sentiment_label'].value_counts()
        sent_colors = {'negative': '#e74c3c', 'neutral': '#95a5a6', 'positive': '#2ecc71'}
        pie_colors = [sent_colors.get(l, '#ccc') for l in sentiment_counts.index]
        fig2, ax2 = plt.subplots(figsize=(4, 4))
        ax2.pie(sentiment_counts.values, labels=sentiment_counts.index,
                autopct='%1.0f%%', colors=pie_colors, startangle=90)
        ax2.set_title("Sentiment Distribution")
        st.pyplot(fig2)
        plt.close()

    st.markdown("---")
    st.subheader("📋 Full Risk Register")
    display_cols = ['entry_id', 'sprint', cat_col, 'sentiment_label', 'sentiment_compound']
    st.dataframe(
        register_df[display_cols].rename(columns={
            'entry_id': 'Entry ID', 'sprint': 'Sprint',
            cat_col: 'Risk Category',
            'sentiment_label': 'Sentiment', 'sentiment_compound': 'Sentiment Score'
        }),
        use_container_width=True
    )

# ═════════════════════════════════════════════════════════════════════════════
# VIEW 2 — CLUSTER EXPLORER
# ═════════════════════════════════════════════════════════════════════════════
elif view == 'Cluster Explorer':
    st.title("🔍 Cluster Explorer")
    st.markdown("Explore which keywords define each risk cluster and view all entries per category.")

    cat_col = 'final_category' if use_llm else 'risk_category'
    selected_cat = st.selectbox("Select Risk Category", RISK_CATEGORIES)
    filtered = register_df[register_df[cat_col] == selected_cat]

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Entries in this category", len(filtered))
    with col2:
        neg = len(filtered[filtered['sentiment_label'] == 'negative'])
        st.metric("Negative sentiment entries", neg)

    if not filtered.empty:
        sample_row = filtered.iloc[0]
        keywords = sample_row.get('cluster_keywords', [])
        if keywords:
            st.markdown("**Top cluster keywords:** " + "  ·  ".join([f"`{k}`" for k in keywords]))

        st.markdown("---")
        for _, row in filtered.iterrows():
            sentiment_icon = "🔴" if row['sentiment_label'] == 'negative' else ("🟢" if row['sentiment_label'] == 'positive' else "🟡")
            with st.expander(f"{sentiment_icon} {row['entry_id']} — Sprint {row['sprint']} — {row['sentiment_label'].capitalize()} sentiment ({row['sentiment_compound']})"):
                st.write(row['text'])
                if use_llm and 'confidence' in row:
                    st.markdown(f"**AI Confidence:** `{row.get('confidence','N/A')}`")
                    agreement = row.get('category_agreement', False)
                    st.markdown(f"**TF-IDF / AI Agreement:** {'✅ Yes' if agreement else '❌ No'}")

# ═════════════════════════════════════════════════════════════════════════════
# VIEW 3 — ENTRY INSPECTOR
# ═════════════════════════════════════════════════════════════════════════════
elif view == 'Entry Inspector':
    st.title("🔎 Entry Inspector")
    st.markdown("Inspect any individual retrospective entry with full analytical detail.")

    cat_col = 'final_category' if use_llm else 'risk_category'
    selected_id = st.selectbox('Select Entry ID', register_df['entry_id'].tolist())
    row = register_df[register_df['entry_id'] == selected_id].iloc[0]

    sentiment_color = {"negative": "🔴", "positive": "🟢", "neutral": "🟡"}
    st.info(f"**{row['entry_id']} | Sprint {row['sprint']}**\n\n{row['text']}")
    st.markdown("---")

    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric('🏷️ Risk Category', row[cat_col].capitalize())
    with m2:
        st.metric('💬 Sentiment',
                  f"{sentiment_color.get(row['sentiment_label'],'')} {row['sentiment_label'].capitalize()}")
    with m3:
        st.metric('📊 Sentiment Score', row['sentiment_compound'])

    keywords = row.get('cluster_keywords', [])
    if keywords:
        st.markdown("**Cluster Keywords:** " + "  ·  ".join([f"`{k}`" for k in keywords]))

    if use_llm:
        st.markdown("---")
        st.subheader("🤖 AI-Assisted Analysis (GPT-4o)")
        st.markdown(f"**Reasoning:**\n\n{row.get('reasoning', 'N/A')}")
        evidence = row.get('evidence', [])
        if isinstance(evidence, list) and evidence:
            st.markdown("**Supporting Evidence from Text:**")
            for ev in evidence:
                st.markdown(f"> _{ev}_")
        m4, m5, m6 = st.columns(3)
        with m4:
            st.metric('AI Confidence', row.get('confidence', 'N/A').upper() if row.get('confidence') else 'N/A')
        with m5:
            st.metric('AI Category', str(row.get('llm_category', 'N/A')).capitalize())
        with m6:
            agreement = row.get('category_agreement', False)
            st.metric('TF-IDF / AI Agreement', '✅ Yes' if agreement else '❌ No')

# ═════════════════════════════════════════════════════════════════════════════
# VIEW 4 — SENTIMENT TIMELINE
# ═════════════════════════════════════════════════════════════════════════════
elif view == 'Sentiment Timeline':
    st.title("📈 Sentiment Timeline")
    st.markdown("Track how team sentiment evolves across sprints — a proxy for team stress and project health.")

    sprint_sentiment = register_df.groupby('sprint')['sentiment_compound'].mean().reset_index()

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(sprint_sentiment['sprint'], sprint_sentiment['sentiment_compound'],
            marker='o', color='#3498db', linewidth=2.5, markersize=10, zorder=5)
    ax.fill_between(sprint_sentiment['sprint'], sprint_sentiment['sentiment_compound'],
                    0, alpha=0.12, color='#3498db')
    ax.axhline(y=0, color='#e74c3c', linestyle='--', alpha=0.6, label='Neutral threshold (0.0)')
    for _, r in sprint_sentiment.iterrows():
        ax.annotate(f"{r['sentiment_compound']:.3f}",
                    (r['sprint'], r['sentiment_compound']),
                    textcoords='offset points', xytext=(0, 12),
                    ha='center', fontsize=9, fontweight='bold')
    ax.set_xlabel("Sprint", fontsize=11)
    ax.set_ylabel("Average Compound Sentiment Score", fontsize=11)
    ax.set_title("Team Sentiment Trend Across Sprints", fontsize=13)
    ax.set_xticks(sprint_sentiment['sprint'])
    ax.legend()
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("---")
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Sentiment per Sprint (Stacked)")
        sentiment_pivot = register_df.groupby(
            ['sprint','sentiment_label']).size().unstack(fill_value=0)
        st.bar_chart(sentiment_pivot)

    with col_b:
        st.subheader("Sprint Sentiment Summary")
        summary = register_df.groupby('sprint').agg(
            Entries=('entry_id','count'),
            Avg_Score=('sentiment_compound', 'mean'),
            Negative=('sentiment_label', lambda x: (x=='negative').sum()),
            Positive=('sentiment_label', lambda x: (x=='positive').sum()),
        ).round(3)
        st.dataframe(summary, use_container_width=True)

    st.markdown("---")
    st.subheader("📋 All Entry Sentiment Scores")
    st.dataframe(
        register_df[['entry_id','sprint','sentiment_label','sentiment_compound']].rename(columns={
            'entry_id':'Entry ID','sprint':'Sprint',
            'sentiment_label':'Sentiment','sentiment_compound':'Score'
        }),
        use_container_width=True
    )
    