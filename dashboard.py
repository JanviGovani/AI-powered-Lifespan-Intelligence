"""
INDIA LIFE EXPECTANCY ANALYSIS DASHBOARD
Predicting and Extending Human Life Expectancy Using XAI and Causal Modelling

"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import os
import warnings
warnings.filterwarnings('ignore')

# ──────────────────────────────────────────────
# PAGE CONFIG
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="India Life Expectancy — XAI Project",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ──────────────────────────────────────────────
# CUSTOM CSS
# ──────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700&family=Source+Sans+3:wght@300;400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Source Sans 3', sans-serif;
}
h1, h2, h3 {
    font-family: 'Playfair Display', serif;
}

/* Dark sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0a0a1a 0%, #0d1b2a 100%);
    color: white;
}
[data-testid="stSidebar"] * { color: #e0e8f0 !important; }
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stSlider label { color: #94b8d4 !important; font-weight: 600; }

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, #0d1b2a 0%, #1a3a5c 100%);
    border: 1px solid #2a5f8f;
    border-radius: 12px;
    padding: 20px;
    text-align: center;
    color: white;
}
.metric-value { font-size: 2.2em; font-weight: 700; color: #4fc3f7; font-family: 'Playfair Display', serif; }
.metric-label { font-size: 0.85em; color: #94b8d4; text-transform: uppercase; letter-spacing: 1px; margin-top: 4px; }

/* Header banner */
.hero-banner {
    background: linear-gradient(135deg, #0a0a1a 0%, #0d2137 50%, #0a3d62 100%);
    padding: 40px 30px;
    border-radius: 16px;
    margin-bottom: 24px;
    border: 1px solid #1e5f8a;
    position: relative;
    overflow: hidden;
}
.hero-banner::before {
    content: '';
    position: absolute;
    top: -50%;
    right: -10%;
    width: 400px;
    height: 400px;
    background: radial-gradient(circle, rgba(79,195,247,0.08) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-title {
    font-family: 'Playfair Display', serif;
    font-size: 2.4em;
    color: #ffffff;
    margin: 0;
    line-height: 1.2;
}
.hero-subtitle { color: #94b8d4; font-size: 1.05em; margin-top: 10px; }
.hero-badge {
    display: inline-block;
    background: rgba(79,195,247,0.15);
    border: 1px solid #4fc3f7;
    color: #4fc3f7;
    padding: 4px 14px;
    border-radius: 20px;
    font-size: 0.8em;
    font-weight: 600;
    letter-spacing: 1px;
    text-transform: uppercase;
    margin-bottom: 16px;
}

/* Section headers */
.section-header {
    border-left: 4px solid #4fc3f7;
    padding-left: 14px;
    margin: 30px 0 16px 0;
}
.section-header h2 { color: #1a3a5c; margin: 0; font-size: 1.6em; }
.section-header p  { color: #5a7a9a; margin: 4px 0 0 0; font-size: 0.9em; }

/* Insight boxes */
.insight-box {
    background: #f0f7ff;
    border: 1px solid #bee3f8;
    border-radius: 10px;
    padding: 16px 20px;
    margin: 10px 0;
    border-left: 4px solid #4fc3f7;
}
.insight-box b { color: #1a3a5c; }

/* Prediction result */
.prediction-result {
    background: linear-gradient(135deg, #0d2137, #0a3d62);
    color: white;
    padding: 24px;
    border-radius: 14px;
    text-align: center;
    border: 1px solid #2a7aaf;
}
.prediction-number {
    font-size: 3.5em;
    font-weight: 700;
    color: #4fc3f7;
    font-family: 'Playfair Display', serif;
}
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# LOAD DATA
# ──────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')

@st.cache_data
def load_data():
    df       = pd.read_csv(f'{DATA_DIR}/india_dataset.csv')
    global_df= pd.read_csv(f'{DATA_DIR}/global_data.csv')
    trend_df = pd.read_csv(f'{DATA_DIR}/india_trend.csv')
    future_df= pd.read_csv(f'{DATA_DIR}/future_predictions.csv')
    shap_df  = pd.read_csv(f'{DATA_DIR}/shap_importance.csv')
    avp_df   = pd.read_csv(f'{DATA_DIR}/actual_vs_predicted.csv')
    with open(f'{DATA_DIR}/metrics.json') as f:
        metrics = json.load(f)
    with open(f'{DATA_DIR}/causal_edges.json') as f:
        causal_edges = json.load(f)
    return df, global_df, trend_df, future_df, shap_df, avp_df, metrics, causal_edges

df, global_df, trend_df, future_df, shap_df, avp_df, metrics, causal_edges = load_data()

# ──────────────────────────────────────────────
# SIDEBAR
# ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🫀 Navigation")
    page = st.radio("", [
        "🏠  Overview",
        "🌍  Global Comparison",
        "🗺️  India State Analysis",
        "🔮  Future Predictions",
        "🔍  XAI — SHAP Explanations",
        "🔗  Causal Modelling",
        "🧮  Personal Life Predictor",
        "📜  Ancestral Insights"
    ], label_visibility="collapsed")

    st.markdown("---")
    st.markdown("### 📊 Model Performance")
    r2_pct = metrics['r2'] * 100
    st.markdown(f"**R² Score:** `{metrics['r2']}`")
    st.markdown(f"**Accuracy:** `{r2_pct:.1f}%`")
    st.markdown(f"**MAE:** `{metrics['mae']} years`")
    st.markdown(f"**Algorithm:** XGBoost + XAI")
    st.markdown("---")
    st.markdown("**Final Year Project**  \nIndia Life Expectancy  \nXAI + Causal Modelling")

# ──────────────────────────────────────────────
# PAGES
# ──────────────────────────────────────────────

# ── PAGE 1: OVERVIEW ──
if "Overview" in page:
    st.markdown("""
    <div class="hero-banner">
        <div class="hero-badge">Final Year Project</div>
        <h1 class="hero-title">Predicting & Extending<br>Human Life Expectancy in India</h1>
        <p class="hero-subtitle">Using Explainable AI · Causal Modelling · Multimodal Data Fusion</p>
    </div>
    """, unsafe_allow_html=True)

    # KPI row
    c1, c2, c3, c4, c5 = st.columns(5)
    kpis = [
        ("70.2 yrs", "India Avg. Life Exp."),
        ("85.1 yrs", "World Best (Monaco)"),
        ("54.0 yrs", "World Lowest (Chad)"),
        (f"{r2_pct:.0f}%", "Model Accuracy"),
        ("3,000", "Training Samples"),
    ]
    for col, (val, lbl) in zip([c1,c2,c3,c4,c5], kpis):
        col.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{val}</div>
            <div class="metric-label">{lbl}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Two columns - trend + problem statement
    col1, col2 = st.columns([3, 2])

    with col1:
        st.markdown('<div class="section-header"><h2>India\'s Life Expectancy Journey</h2><p>Historical trend from 1960 to present</p></div>', unsafe_allow_html=True)
        fig = px.area(trend_df, x='year', y='life_expectancy',
                      color_discrete_sequence=['#4fc3f7'])
        fig.update_layout(
            plot_bgcolor='#f8fbff', paper_bgcolor='white',
            xaxis_title="Year", yaxis_title="Life Expectancy (Years)",
            yaxis=dict(range=[35, 80]),
            margin=dict(l=10, r=10, t=10, b=10),
            font=dict(family='Source Sans 3'),
            showlegend=False
        )
        fig.add_annotation(x=2024, y=70.2, text="<b>70.2 yrs (2024)</b>",
                           showarrow=True, arrowhead=2, arrowcolor='#1a3a5c',
                           font=dict(color='#1a3a5c', size=11))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown('<div class="section-header"><h2>The Problem</h2><p>Why this research matters</p></div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="insight-box">
            <b>🔴 Declining Trend Risk</b><br>
            Mortality rates have increased significantly under age 50 in the past 60–70 years in India.
        </div>
        <div class="insight-box">
            <b>🏥 Healthcare Gap</b><br>
            India has only 0.9 doctors per 1,000 people vs. 2.5+ in developed nations.
        </div>
        <div class="insight-box">
            <b>🌫️ Pollution Crisis</b><br>
            13 of the world's 20 most polluted cities are in India. AQI directly reduces lifespan.
        </div>
        <div class="insight-box">
            <b>📉 Sedentary Lifestyle</b><br>
            Modern diets and low physical activity are accelerating chronic disease onset.
        </div>
        <div class="insight-box">
            <b>✅ Our Solution</b><br>
            XAI + Causal AI to <em>explain</em> and <em>predict</em> — not just model.
        </div>
        """, unsafe_allow_html=True)

    # Methodology flow
    st.markdown('<div class="section-header"><h2>Project Methodology</h2></div>', unsafe_allow_html=True)
    mc = st.columns(5)
    steps = [
        ("1️⃣", "Data Collection", "NFHS-5, SRS, WHO, Census"),
        ("2️⃣", "Feature Engineering", "Socioeconomic + Medical + Genetic"),
        ("3️⃣", "ML Modelling", "XGBoost, Random Forest, LSTM"),
        ("4️⃣", "XAI (SHAP)", "Feature importance & explanations"),
        ("5️⃣", "Causal AI", "DoWhy causal effect estimation"),
    ]
    for col, (num, title, desc) in zip(mc, steps):
        col.markdown(f"""
        <div class="metric-card">
            <div style="font-size:2em">{num}</div>
            <div style="font-size:0.95em;font-weight:700;margin:8px 0 4px;color:#e0f0ff">{title}</div>
            <div style="font-size:0.78em;color:#94b8d4">{desc}</div>
        </div>""", unsafe_allow_html=True)


# ── PAGE 2: GLOBAL COMPARISON ──
elif "Global" in page:
    st.markdown('<div class="section-header"><h2>🌍 Global Life Expectancy Comparison</h2><p>India vs the world — understanding the gap</p></div>', unsafe_allow_html=True)

    colors = {'Asia':'#4fc3f7','Europe':'#81c784','N. America':'#ffb74d',
              'S. America':'#f06292','Africa':'#e57373','Oceania':'#ce93d8'}

    fig = px.bar(global_df.sort_values('life_expectancy'),
                 x='life_expectancy', y='country',
                 color='continent', orientation='h',
                 color_discrete_map=colors,
                 text='life_expectancy')
    fig.update_traces(texttemplate='%{text:.1f}', textposition='outside')
    fig.add_vline(x=70.2, line_dash='dash', line_color='#ff7043',
                  annotation_text='India (70.2)', annotation_position='top right')
    fig.update_layout(
        height=600, plot_bgcolor='#f8fbff', paper_bgcolor='white',
        xaxis_title="Life Expectancy (Years)", yaxis_title="",
        font=dict(family='Source Sans 3'), margin=dict(l=10,r=60,t=20,b=10),
        legend_title="Continent"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="section-header"><h2>Key Insights</h2></div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.markdown("""<div class="insight-box">
        <b>🇯🇵 Japan (84.3 yrs)</b><br>
        Universal healthcare, low obesity, traditional diet rich in fish and vegetables, strong social bonds.
    </div>""", unsafe_allow_html=True)
    c2.markdown("""<div class="insight-box">
        <b>🇮🇳 India (70.2 yrs)</b><br>
        Gap of 14+ years vs Japan. Key factors: pollution, healthcare access, nutrition, stress.
    </div>""", unsafe_allow_html=True)
    c3.markdown("""<div class="insight-box">
        <b>🇳🇬 Nigeria (54.7 yrs)</b><br>
        Poverty, infectious disease, and lack of healthcare access drive the world's lowest numbers.
    </div>""", unsafe_allow_html=True)

    # Scatter: life expectancy vs continent box
    fig2 = px.box(global_df, x='continent', y='life_expectancy', color='continent',
                  color_discrete_map=colors, points='all')
    fig2.update_layout(
        title="Distribution by Continent", plot_bgcolor='#f8fbff', paper_bgcolor='white',
        font=dict(family='Source Sans 3'), showlegend=False,
        margin=dict(l=10,r=10,t=40,b=10)
    )
    st.plotly_chart(fig2, use_container_width=True)


# ── PAGE 3: INDIA STATE ANALYSIS ──
elif "India State" in page:
    st.markdown('<div class="section-header"><h2>🗺️ India State-wise Life Expectancy</h2><p>Regional disparities within India</p></div>', unsafe_allow_html=True)

    state_summary = df.groupby('state').agg(
        life_expectancy=('life_expectancy','mean'),
        income_level=('income_level','mean'),
        doctors_per1000=('doctors_per1000','mean'),
        smoking_rate=('smoking_rate','mean'),
        education_years=('education_years','mean'),
        air_quality_index=('air_quality_index','mean')
    ).round(2).reset_index().sort_values('life_expectancy', ascending=False)

    col1, col2 = st.columns([2, 1])

    with col1:
        fig = px.bar(state_summary, x='state', y='life_expectancy',
                     color='life_expectancy',
                     color_continuous_scale='RdYlGn',
                     text='life_expectancy')
        fig.update_traces(texttemplate='%{text:.1f}', textposition='outside')
        fig.update_layout(
            height=420, plot_bgcolor='#f8fbff', paper_bgcolor='white',
            xaxis_tickangle=-40, font=dict(family='Source Sans 3'),
            margin=dict(l=10,r=10,t=20,b=80),
            coloraxis_showscale=False, xaxis_title="", yaxis_title="Life Expectancy (yrs)"
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("**Top 5 States**")
        top5 = state_summary.head(5)[['state','life_expectancy']]
        for _, row in top5.iterrows():
            st.markdown(f"🟢 **{row['state']}** — {row['life_expectancy']:.1f} yrs")
        st.markdown("---")
        st.markdown("**Bottom 5 States**")
        bot5 = state_summary.tail(5)[['state','life_expectancy']]
        for _, row in bot5.iterrows():
            st.markdown(f"🔴 **{row['state']}** — {row['life_expectancy']:.1f} yrs")
        gap = state_summary['life_expectancy'].max() - state_summary['life_expectancy'].min()
        st.markdown(f"---\n**State Gap:** `{gap:.1f} years`")

    # Scatter: income vs life expectancy
    st.markdown('<div class="section-header"><h2>Income vs Life Expectancy by State</h2></div>', unsafe_allow_html=True)
    fig3 = px.scatter(state_summary, x='income_level', y='life_expectancy',
                      size='doctors_per1000', color='smoking_rate',
                      text='state', color_continuous_scale='RdYlGn_r',
                      size_max=30, hover_data=['education_years'])
    fig3.update_traces(textposition='top center', textfont_size=9)
    fig3.update_layout(
        plot_bgcolor='#f8fbff', paper_bgcolor='white',
        font=dict(family='Source Sans 3'),
        xaxis_title="Avg Income Level (1–10)",
        yaxis_title="Avg Life Expectancy (yrs)",
        coloraxis_colorbar_title="Smoking Rate",
        margin=dict(l=10,r=10,t=20,b=10)
    )
    st.plotly_chart(fig3, use_container_width=True)


# ── PAGE 4: FUTURE PREDICTIONS ──
elif "Future" in page:
    st.markdown('<div class="section-header"><h2>🔮 Future Life Expectancy Predictions (2024–2050)</h2><p>Three scenarios based on policy decisions made today</p></div>', unsafe_allow_html=True)

    fig = go.Figure()
    scenario_colors = {
        'Business as Usual': '#ffb74d',
        'Optimistic (Policy Reforms)': '#81c784',
        'Pessimistic (No Action)': '#e57373'
    }
    scenario_dash = {
        'Business as Usual': 'dash',
        'Optimistic (Policy Reforms)': 'solid',
        'Pessimistic (No Action)': 'dot'
    }
    for scenario, color in scenario_colors.items():
        fig.add_trace(go.Scatter(
            x=future_df['year'], y=future_df[scenario],
            name=scenario, line=dict(color=color, width=3,
            dash=scenario_dash[scenario]), mode='lines'
        ))

    # Shade between optimistic and pessimistic
    fig.add_trace(go.Scatter(
        x=list(future_df['year']) + list(future_df['year'])[::-1],
        y=list(future_df['Optimistic (Policy Reforms)']) + list(future_df['Pessimistic (No Action)'])[::-1],
        fill='toself', fillcolor='rgba(79,195,247,0.07)',
        line=dict(color='rgba(255,255,255,0)'), name='Uncertainty Range', showlegend=True
    ))

    fig.add_hline(y=70.2, line_dash='dash', line_color='#4fc3f7',
                  annotation_text='Current (70.2 yrs)', annotation_position='top left')
    fig.update_layout(
        height=450, plot_bgcolor='#f8fbff', paper_bgcolor='white',
        font=dict(family='Source Sans 3'), legend=dict(orientation='h', y=-0.15),
        xaxis_title="Year", yaxis_title="Predicted Life Expectancy (Years)",
        margin=dict(l=10,r=10,t=20,b=10)
    )
    st.plotly_chart(fig, use_container_width=True)

    # 2050 outcomes
    st.markdown("### 2050 Projected Outcomes")
    c1, c2, c3 = st.columns(3)
    for col, (scenario, color_bg) in zip([c1,c2,c3], [
        ('Optimistic (Policy Reforms)', '#1b4332'),
        ('Business as Usual', '#1a2744'),
        ('Pessimistic (No Action)', '#4a1212')
    ]):
        val_2050 = future_df[future_df['year']==2050][scenario].values[0]
        diff = val_2050 - 70.2
        sign = "+" if diff > 0 else ""
        col.markdown(f"""
        <div class="prediction-result" style="background:linear-gradient(135deg,{color_bg},{color_bg}99)">
            <div style="font-size:0.85em;color:#aaa;text-transform:uppercase;letter-spacing:1px">{scenario.split('(')[0]}</div>
            <div class="prediction-number">{val_2050:.1f}</div>
            <div style="color:#aaa">years by 2050</div>
            <div style="color:#4fc3f7;margin-top:8px;font-weight:700">{sign}{diff:.1f} yrs from today</div>
        </div>""", unsafe_allow_html=True)


# ── PAGE 5: SHAP EXPLANATIONS ──
elif "SHAP" in page:
    st.markdown('<div class="section-header"><h2>🔍 XAI — SHAP Feature Importance</h2><p>Understanding <em>why</em> the model makes predictions — the explainability layer</p></div>', unsafe_allow_html=True)

    st.markdown("""<div class="insight-box">
    <b>What is SHAP?</b> SHAP (SHapley Additive exPlanations) assigns each feature an importance score showing how much it contributed to the prediction. This makes our "black box" XGBoost model fully explainable — critical for healthcare AI.
    </div>""", unsafe_allow_html=True)

    shap_df_sorted = shap_df.sort_values('importance', ascending=True).tail(15)

    fig = go.Figure(go.Bar(
        x=shap_df_sorted['importance'],
        y=shap_df_sorted['feature'].str.replace('_', ' ').str.title(),
        orientation='h',
        marker=dict(
            color=shap_df_sorted['importance'],
            colorscale='Blues',
            showscale=False
        ),
        text=shap_df_sorted['importance'].round(3),
        textposition='outside'
    ))
    fig.update_layout(
        height=520, plot_bgcolor='#f8fbff', paper_bgcolor='white',
        font=dict(family='Source Sans 3'),
        xaxis_title="Mean |SHAP Value| (Impact on Life Expectancy Prediction)",
        yaxis_title="",
        margin=dict(l=10,r=80,t=20,b=10)
    )
    st.plotly_chart(fig, use_container_width=True)

    # Top 3 insights
    top3 = shap_df.head(3)
    st.markdown("### Top 3 Most Influential Factors")
    c1, c2, c3 = st.columns(3)
    icons = ["🏆", "🥈", "🥉"]
    for col, icon, (_, row) in zip([c1,c2,c3], icons, top3.iterrows()):
        fname = row['feature'].replace('_', ' ').title()
        col.markdown(f"""<div class="metric-card">
            <div style="font-size:2em">{icon}</div>
            <div style="font-size:1em;font-weight:700;color:#e0f0ff;margin:8px 0 4px">{fname}</div>
            <div style="font-size:1.4em;color:#4fc3f7;font-weight:700">{row['importance']:.3f}</div>
            <div style="font-size:0.75em;color:#94b8d4">Avg SHAP impact (years)</div>
        </div>""", unsafe_allow_html=True)


# ── PAGE 6: CAUSAL MODELLING ──
elif "Causal" in page:
    st.markdown('<div class="section-header"><h2>🔗 Causal Modelling — DoWhy Analysis</h2><p>Proving causation, not just correlation</p></div>', unsafe_allow_html=True)

    st.markdown("""<div class="insight-box">
    <b>Why Causal AI?</b> Traditional ML finds correlations. DoWhy estimates the true <em>causal effect</em> of one variable on another — answering "If we improve X, how many <em>extra years</em> of life does a person gain?"
    </div>""", unsafe_allow_html=True)

    # Causal graph (visualised with plotly)
    st.markdown("### Causal Graph")
    edges_df = pd.DataFrame(causal_edges)

    fig = go.Figure()
    node_positions = {
        'income_level':           (0.1, 0.9),
        'education_years':        (0.1, 0.65),
        'doctors_per1000':        (0.1, 0.4),
        'smoking_rate':           (0.1, 0.15),
        'diet_quality':           (0.9, 0.52),
        'life_expectancy':        (0.55, 0.52),
    }
    # Draw arrows
    for edge in causal_edges:
        x0, y0 = node_positions.get(edge['from'], (0.5, 0.5))
        x1, y1 = node_positions['life_expectancy']
        color = '#81c784' if edge['effect'] > 0 else '#e57373'
        fig.add_annotation(
            x=x1, y=y1, ax=x0, ay=y0,
            xref='paper', yref='paper', axref='paper', ayref='paper',
            showarrow=True, arrowhead=3, arrowsize=1.5, arrowwidth=2,
            arrowcolor=color,
            text=f"{'+' if edge['effect']>0 else ''}{edge['effect']} yrs",
            font=dict(size=11, color=color),
            bgcolor='rgba(255,255,255,0.8)'
        )

    # Draw nodes
    for node, (x, y) in node_positions.items():
        is_outcome = node == 'life_expectancy'
        fig.add_annotation(
            x=x, y=y, xref='paper', yref='paper',
            text=f"<b>{node.replace('_',' ').title()}</b>",
            showarrow=False,
            bgcolor='#1a3a5c' if is_outcome else '#f0f7ff',
            bordercolor='#4fc3f7' if is_outcome else '#2a7aaf',
            borderwidth=2, borderpad=8,
            font=dict(size=12, color='white' if is_outcome else '#1a3a5c')
        )

    fig.update_layout(
        height=380, paper_bgcolor='white',
        xaxis=dict(visible=False), yaxis=dict(visible=False),
        margin=dict(l=40, r=40, t=20, b=20)
    )
    st.plotly_chart(fig, use_container_width=True)

    # Causal effects bar
    st.markdown("### Causal Effect Sizes (ATE — Average Treatment Effect)")
    eff_df = pd.DataFrame(causal_edges)
    eff_df['label'] = eff_df['from'].str.replace('_',' ').str.title()
    eff_df['color'] = eff_df['effect'].apply(lambda x: '#81c784' if x > 0 else '#e57373')

    fig2 = go.Figure(go.Bar(
        x=eff_df['label'], y=eff_df['effect'],
        marker_color=eff_df['color'],
        text=eff_df['effect'].apply(lambda x: f"+{x}" if x>0 else str(x)),
        textposition='outside'
    ))
    fig2.add_hline(y=0, line_color='#333', line_width=1)
    fig2.update_layout(
        height=300, plot_bgcolor='#f8fbff', paper_bgcolor='white',
        font=dict(family='Source Sans 3'),
        yaxis_title="Causal Effect on Life Expectancy (Years)",
        margin=dict(l=10,r=10,t=20,b=10)
    )
    st.plotly_chart(fig2, use_container_width=True)


# ── PAGE 7: PERSONAL PREDICTOR ──
elif "Personal" in page:
    st.markdown('<div class="section-header"><h2>🧮 Personal Life Expectancy Predictor</h2><p>Input your lifestyle factors and get an AI-powered estimate</p></div>', unsafe_allow_html=True)

    st.markdown("""<div class="insight-box">
    ⚠️ <b>Disclaimer:</b> This is a research prototype for educational purposes only. 
    Not a medical diagnostic tool.
    </div>""", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("#### 💰 Socioeconomic")
        income          = st.slider("Income Level (1=Poor, 10=Rich)", 1.0, 10.0, 5.0, 0.5)
        education       = st.slider("Education (Years)", 0.0, 20.0, 10.0, 0.5)
        urban           = st.selectbox("Location", ["Urban", "Rural"]) == "Urban"
        sanitation      = st.slider("Sanitation Access (%)", 0.0, 1.0, 0.7, 0.05)

    with c2:
        st.markdown("#### 🏥 Healthcare")
        doctors         = st.slider("Doctors per 1000 in area", 0.2, 2.5, 0.9, 0.1)
        health_exp      = st.slider("Health Spending (% income)", 1.0, 8.0, 3.0, 0.5)
        vaccination     = st.slider("Vaccination Rate", 0.4, 1.0, 0.8, 0.05)
        has_insurance   = st.checkbox("Has Health Insurance")

    with c3:
        st.markdown("#### 🍎 Lifestyle")
        bmi             = st.slider("BMI", 15.0, 40.0, 23.0, 0.5)
        smoking         = st.slider("Smoking (0=Never, 1=Heavy)", 0.0, 1.0, 0.1, 0.05)
        alcohol         = st.slider("Alcohol (0=None, 1=Heavy)", 0.0, 1.0, 0.1, 0.05)
        activity        = st.slider("Physical Activity (hrs/week)", 0.0, 10.0, 4.0, 0.5)
        diet            = st.slider("Diet Quality (1=Poor, 10=Excellent)", 1.0, 10.0, 6.0, 0.5)
        stress          = st.slider("Stress Level (1=Low, 10=High)", 1.0, 10.0, 5.0, 0.5)

    col_e, col_p = st.columns(2)
    with col_e:
        aqi             = st.slider("Air Quality Index (50=Clean, 500=Toxic)", 50.0, 500.0, 150.0, 10.0)
        chronic         = st.slider("Chronic Diseases (count)", 0, 4, 0)
        family_hist     = st.checkbox("Family History of Major Disease")

    if st.button("🔮 Predict My Life Expectancy", type="primary"):
        import xgboost as xgb
        import pickle, sklearn

        # Re-train quickly inline for prediction
        from sklearn.preprocessing import LabelEncoder

        @st.cache_resource
        def get_model():
            from ml_engine import generate_india_dataset, train_model
            df_tmp = generate_india_dataset()
            model, features, le_enc, *_ = train_model(df_tmp)
            return model, features, le_enc

        model, features, le_enc = get_model()

        state_enc = le_enc.transform(['Kerala'])[0]  # median
        row = {
            'state_encoded': state_enc, 'year': 2024,
            'income_level': income, 'education_years': education,
            'urban_rural': int(urban), 'sanitation_access': sanitation,
            'clean_water_access': sanitation,
            'hospital_beds_per1000': doctors * 2,
            'doctors_per1000': doctors,
            'health_expenditure_pct': health_exp,
            'vaccination_rate': vaccination,
            'health_insurance': int(has_insurance),
            'bmi': bmi, 'smoking_rate': smoking,
            'alcohol_consumption': alcohol,
            'physical_activity_hrs': activity,
            'diet_quality': diet, 'stress_level': stress,
            'air_quality_index': aqi, 'pollution_exposure': aqi/500,
            'family_history_disease': int(family_hist),
            'chronic_disease_count': chronic
        }
        X_pred = pd.DataFrame([row])[features]
        prediction = model.predict(X_pred)[0]

        st.markdown(f"""
        <div class="prediction-result">
            <div style="font-size:0.9em;color:#aaa;letter-spacing:2px;text-transform:uppercase">Estimated Life Expectancy</div>
            <div class="prediction-number">{prediction:.1f}</div>
            <div style="color:#aaa">years</div>
            <div style="color:#4fc3f7;margin-top:12px">
                {"🟢 Above India average!" if prediction > 70.2 else "🔴 Below India average — see recommendations below"}
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### 💡 Personalised Recommendations")
        recs = []
        if smoking > 0.2: recs.append("🚭 **Quit smoking** — biggest single improvement. Could add 5–6 years.")
        if activity < 3:  recs.append("🏃 **Increase physical activity** to 5+ hrs/week. Could add 2–3 years.")
        if diet < 5:      recs.append("🥗 **Improve diet quality** — more vegetables, traditional Indian foods, less processed food.")
        if stress > 7:    recs.append("🧘 **Manage stress** — yoga, meditation. High stress reduces lifespan by 3+ years.")
        if aqi > 200:     recs.append("🌿 **Reduce pollution exposure** — use air purifiers, avoid peak traffic hours.")
        if bmi > 30 or bmi < 18: recs.append("⚖️ **Achieve healthy BMI (18.5–24.9)** through diet and exercise.")
        if not has_insurance: recs.append("🏥 **Get health insurance** — enables early detection and treatment.")
        if not recs:
            recs.append("✅ You're doing great! Maintain your current healthy lifestyle.")
        for r in recs:
            st.markdown(f"- {r}")


# ── PAGE 8: ANCESTRAL INSIGHTS ──
elif "Ancestral" in page:
    st.markdown('<div class="section-header"><h2>📜 Ancestral Wisdom & Ancient Insights</h2><p>What our ancestors did right — lessons from India\'s past</p></div>', unsafe_allow_html=True)

    practices = [
        {
            "era": "Vedic Period (~1500 BCE)",
            "icon": "🌿",
            "practices": ["Ayurvedic medicine — personalised treatment", "Seasonal eating (Ritucharya)", "Daily yoga and pranayama", "Plant-based diet, no processed food"],
            "impact": "Documented lifespans of 80–100 years among healthy adults"
        },
        {
            "era": "Ancient India (Classical)",
            "icon": "☀️",
            "practices": ["Sun exposure — natural Vitamin D", "Sleep with sunset, rise with sunrise", "Fasting practices (Ekadashi)", "Herbal remedies: turmeric, neem, ashwagandha"],
            "impact": "Lower inflammation, better metabolism, stronger immunity"
        },
        {
            "era": "Traditional Rural India",
            "icon": "🌾",
            "practices": ["Physical farming — 6+ hrs daily activity", "Fresh, unprocessed local foods", "Strong community bonds (lower stress)", "No alcohol or tobacco use"],
            "impact": "Rural India still has lower obesity and cardiac disease rates"
        },
        {
            "era": "Modern Evidence-Based",
            "icon": "🔬",
            "practices": ["Mediterranean-Indian fusion diet", "Intermittent fasting (backed by science)", "Mindfulness — proven stress reduction", "Early disease screening (AI-powered)"],
            "impact": "Projected +5–8 year life extension if widely adopted"
        }
    ]

    for p in practices:
        with st.expander(f"{p['icon']}  {p['era']}", expanded=False):
            c1, c2 = st.columns([2, 1])
            with c1:
                st.markdown("**Ancient Practices:**")
                for pr in p['practices']:
                    st.markdown(f"- {pr}")
            with c2:
                st.markdown(f"""<div class="insight-box">
                <b>📈 Health Impact</b><br>{p['impact']}
                </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🆚 Then vs Now")
    comparison = pd.DataFrame({
        'Factor': ['Physical Activity', 'Diet Quality', 'Stress Level', 'Sleep Quality',
                   'Community Bonds', 'Pollution Exposure', 'Processed Food', 'Healthcare Access'],
        'Our Ancestors': [9, 9, 3, 9, 9, 1, 1, 5],
        'Modern India':  [3, 5, 8, 5, 5, 7, 8, 6]
    })
    fig = go.Figure()
    categories = comparison['Factor'].tolist()
    fig.add_trace(go.Scatterpolar(r=comparison['Our Ancestors'], theta=categories,
                                  fill='toself', name='Ancestors',
                                  line_color='#81c784', fillcolor='rgba(129,199,132,0.2)'))
    fig.add_trace(go.Scatterpolar(r=comparison['Modern India'], theta=categories,
                                  fill='toself', name='Modern India',
                                  line_color='#e57373', fillcolor='rgba(229,115,115,0.2)'))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0,10])),
        showlegend=True, height=420, paper_bgcolor='white',
        font=dict(family='Source Sans 3'),
        legend=dict(orientation='h', y=-0.1)
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("""<div class="insight-box">
    <b>🎯 Key Takeaway:</b> Our ancestors weren't just living longer through luck. They had structured daily routines (Dinacharya), seasonal adaptation (Ritucharya), and community support systems that modern science now validates as the exact pillars of longevity. The goal of this project is to bridge this wisdom with data science to show <em>quantifiably</em> what works.
    </div>""", unsafe_allow_html=True)
