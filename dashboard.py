import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

st.set_page_config(
    page_title="HAR Intelligence | Analytics",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent

# Theme
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {font-family: Inter, sans-serif;}
.stApp {background: #0b1020; color: #eef2ff;}
section[data-testid="stSidebar"] {background: #111a2e; border-right: 1px solid #26324a;}
.block-container {padding-top: 2rem; max-width: 1500px;}
.hero {padding: 28px 30px; border: 1px solid #293653; border-radius: 20px;
background: linear-gradient(120deg,#172444,#171b38 60%,#24194a); margin-bottom: 22px;}
.hero-kicker {color:#a5b4fc; letter-spacing:3px; font-size:11px; font-weight:800;}
.hero h1 {color:#f8fafc; font-size:34px; margin:8px 0 4px;}
.hero p {color:#aab7d0; margin:0;}
.metric {background:#141e33; border:1px solid #293653; padding:18px 20px; border-radius:16px;}
.metric-label {font-size:12px; color:#9aa9c4; text-transform:uppercase; letter-spacing:1px;}
.metric-value {font-size:28px; font-weight:800; color:#f8fafc; margin-top:5px;}
.metric-note {font-size:11px; color:#8b9bb8; margin-top:3px;}
.section-title {font-size:19px; font-weight:750; color:#f1f5f9; margin:20px 0 12px;}
div[data-testid="stMetric"] {background:#141e33; border:1px solid #293653; padding:15px; border-radius:14px;}
div[data-testid="stMetricLabel"] {color:#9aa9c4;}
div[data-testid="stMetricValue"] {color:#f8fafc;}
.stAlert {border-radius:12px;}
</style>
""", unsafe_allow_html=True)

GESTURES = {
    1: "Swipe Left", 2: "Swipe Right", 3: "Wave", 4: "Clap",
    6: "Arm Cross", 8: "Draw X", 9: "Circle CW",
    10: "Circle CCW", 11: "Triangle"
}

# Values previously present in the project's comparison.csv.
# Replace automatically with the CSV when it is placed beside this file.
DEFAULT_METRICS = pd.DataFrame([
    ["KNN", 0.819, 0.037, 0.815, 0.846, 0.815, 0.815],
    ["SVM", 0.860, 0.022, 0.889, 0.906, 0.889, 0.891],
    ["DecisionTree", 0.601, 0.135, 0.870, 0.879, 0.870, 0.869],
    ["RandomForest", 0.886, 0.022, 0.935, 0.948, 0.935, 0.934],
    ["NaiveBayes", 0.815, 0.051, 0.926, 0.937, 0.926, 0.926],
], columns=["Model", "CV mean", "CV std", "Accuracy", "Precision", "Recall", "F1"])

def load_csv(name, fallback=None):
    path = ROOT / name
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception:
            st.warning(f"Could not read {name}. Check its CSV format.")
    return fallback

metrics = load_csv("comparison.csv", DEFAULT_METRICS)
eval_df = load_csv("evaluation_results.csv")
log_df = load_csv("log.csv")
class_df = load_csv("class_metrics.csv")
cm_df = load_csv("confusion_matrix_data.csv")
pred_df = load_csv("evaluation_predictions.csv")

with st.sidebar:
    st.markdown("## ✦ HAR INTELLIGENCE")
    st.caption("Human Activity Recognition")
    st.divider()
    page = st.radio(
        "WORKSPACE",
        ["Overview", "Model Intelligence", "Gesture Analysis", "Evaluation Logs", "About the Pipeline"],
        label_visibility="visible"
    )
    st.divider()
    st.markdown("**WORKSPACE STATUS**")
    st.markdown("""
    <div style="background:#17243a;border:1px solid #2d3b55;border-radius:12px;padding:13px 14px;">
      <div style="color:#9fb0ca;font-size:10px;letter-spacing:1.5px;font-weight:700;">ANALYTICS MODE</div>
      <div style="color:#e8eefb;font-weight:700;margin-top:5px;">Offline evaluation</div>
      <div style="color:#91a2bd;font-size:11px;margin-top:3px;">Model metrics · Dataset insights</div>
    </div>
    """, unsafe_allow_html=True)
    st.caption("Local project results are displayed when their CSV files are available.")

st.markdown("""
<div class="hero">
  <div class="hero-kicker">AI RESEARCH WORKSPACE · HUMAN ACTIVITY RECOGNITION</div>
  <h1>Movement intelligence, visualized.</h1>
  <p>Explore gesture recognition performance, model evaluation and experiment results.</p>
</div>
""", unsafe_allow_html=True)

if page == "Overview":
    best = metrics.sort_values("Accuracy", ascending=False).iloc[0]
    cols = st.columns(4)
    cards = [
        ("GESTURE CLASSES", "9", "Recognized movement categories"),
        ("DATASET FILES", "961", "MATLAB sequence files in the project dataset"),
        ("MODELS EVALUATED", str(metrics["Model"].nunique()), "KNN · SVM · Decision Tree · RF · NB"),
        ("BEST MODEL", str(best["Model"]), f"Accuracy {best['Accuracy']:.1%}"),
    ]
    for col, (label, value, note) in zip(cols, cards):
        with col:
            st.markdown(f'<div class="metric"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">Model performance snapshot</div>', unsafe_allow_html=True)
    plot_df = metrics.melt(id_vars="Model", value_vars=["Accuracy", "Precision", "Recall", "F1"],
                           var_name="Metric", value_name="Score")
    palette = {
        "Accuracy": "#ff5c6c",
        "Precision": "#35c98b",
        "Recall": "#ffb547",
        "F1": "#4da3ff",
    }
    fig = px.bar(plot_df, x="Model", y="Score", color="Metric", barmode="group",
                 template="plotly_dark", range_y=[0, 1],
                 color_discrete_map=palette, text_auto=".0%")
    fig.update_traces(textposition="outside", cliponaxis=False,
                      marker_line_color="rgba(255,255,255,0.22)", marker_line_width=1)
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend_title_text="", margin=dict(l=18,r=18,t=35,b=55),
        font=dict(color="#eaf0ff", size=13),
        xaxis=dict(title="", tickfont=dict(size=12, color="#f1f5ff"),
                   tickangle=-12, showgrid=False, automargin=True),
        yaxis=dict(title="Score", tickformat=".0%", dtick=0.1,
                   tickfont=dict(size=12, color="#dbe5fa"),
                   gridcolor="rgba(190,205,230,0.16)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="right", x=1, font=dict(size=12))
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Model-level metrics are evaluation results; they are not live confidence scores for an individual camera prediction.")

elif page == "Model Intelligence":
    st.subheader("Model Intelligence")
    st.write("Compare supervised classifiers using the evaluation metrics recorded by the training pipeline.")
    st.dataframe(metrics, use_container_width=True, hide_index=True)
    chosen_metric = st.selectbox("Metric to rank models", ["Accuracy", "Precision", "Recall", "F1"])
    ranked = metrics.sort_values(chosen_metric, ascending=True)
    model_colors = {
        "KNN": "#4da3ff",
        "SVM": "#b18cff",
        "DecisionTree": "#ffb547",
        "RandomForest": "#35c98b",
        "NaiveBayes": "#ff5c6c",
    }
    fig = px.bar(ranked, x=chosen_metric, y="Model", orientation="h",
                 color="Model", color_discrete_map=model_colors,
                 text=chosen_metric, range_x=[0, 1], template="plotly_dark")
    fig.update_traces(texttemplate="%{text:.1%}", textposition="outside",
                      cliponaxis=False, marker_line_color="rgba(255,255,255,0.22)",
                      marker_line_width=1)
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False, margin=dict(l=18,r=65,t=20,b=35),
        font=dict(color="#eaf0ff", size=13),
        xaxis=dict(title=chosen_metric, tickformat=".0%", dtick=0.1,
                   tickfont=dict(color="#dbe5fa"), gridcolor="rgba(190,205,230,0.16)"),
        yaxis=dict(title="", tickfont=dict(color="#f1f5ff", size=13),
                   showgrid=False, automargin=True)
    )
    st.plotly_chart(fig, use_container_width=True)
    st.info("KNN distance is a sample-to-neighbour distance, not KNN accuracy. It will be shown separately only if the project exports those distances.")

elif page == "Gesture Analysis":
    st.subheader("Gesture Analysis")
    st.write("Per-class evaluation from Leave-One-Subject-Out cross-validation.")
    gesture = st.selectbox("Gesture class", list(GESTURES.values()))
    selected_model = st.selectbox("Model", ["RandomForest", "KNN", "SVM", "DecisionTree", "NaiveBayes"])

    if class_df is not None and not class_df.empty:
        row = class_df[(class_df["Gesture"] == gesture) & (class_df["Model"] == selected_model)]
        if not row.empty:
            r = row.iloc[0]
            a, b, c, d = st.columns(4)
            a.metric("Precision", f"{r['Precision']:.1%}")
            b.metric("Recall", f"{r['Recall']:.1%}")
            c.metric("F1-score", f"{r['F1']:.1%}")
            d.metric("Test samples", int(r["Support"]))

        all_models = class_df[class_df["Gesture"] == gesture].melt(
            id_vars=["Model", "Gesture", "Support"],
            value_vars=["Precision", "Recall", "F1"],
            var_name="Metric", value_name="Score")
        fig = px.bar(all_models, x="Model", y="Score", color="Metric", barmode="group",
                     text_auto=".0%", range_y=[0, 1], template="plotly_dark",
                     color_discrete_map={"Precision":"#35c98b", "Recall":"#ffb547", "F1":"#4da3ff"})
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          yaxis=dict(tickformat=".0%", dtick=.1, gridcolor="rgba(190,205,230,.16)"),
                          margin=dict(l=15,r=20,t=35,b=30), font=dict(color="#eaf0ff"))
        st.plotly_chart(fig, use_container_width=True)
        with st.expander("View per-class metric table"):
            st.dataframe(class_df[class_df["Gesture"] == gesture], use_container_width=True, hide_index=True)
    else:
        st.warning("Per-class results are not generated yet. Run evaluate.py once to create class_metrics.csv and the prediction files.")

    if cm_df is not None and not cm_df.empty:
        st.markdown("### Confusion Matrix")
        matrix_data = cm_df[cm_df["Model"] == selected_model].pivot(
            index="True", columns="Predicted", values="Count").reindex(index=list(GESTURES.values()), columns=list(GESTURES.values()))
        fig_cm = px.imshow(matrix_data, text_auto=True, aspect="auto", color_continuous_scale="Viridis",
                           labels=dict(x="Predicted gesture", y="True gesture", color="Samples"))
        fig_cm.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                             font=dict(color="#eaf0ff"), margin=dict(l=10,r=10,t=35,b=100))
        fig_cm.update_xaxes(tickangle=-35)
        st.plotly_chart(fig_cm, use_container_width=True)

    if pred_df is not None and not pred_df.empty:
        st.markdown("### Confidence distribution")
        confidence_data = pred_df[(pred_df["Model"] == selected_model) &
                                  (pred_df["True Gesture"] == gesture)].copy()
        confidence_data["Confidence"] = pd.to_numeric(confidence_data["Confidence"], errors="coerce")
        confidence_data = confidence_data.dropna(subset=["Confidence"])
        if not confidence_data.empty:
            fig_conf = px.histogram(confidence_data, x="Confidence", nbins=12,
                                    color="Predicted Gesture", barmode="overlay",
                                    template="plotly_dark", range_x=[0,1])
            fig_conf.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                   xaxis=dict(tickformat=".0%", title="Maximum predicted probability"),
                                   yaxis_title="Number of samples", font=dict(color="#eaf0ff"))
            st.plotly_chart(fig_conf, use_container_width=True)
        else:
            st.info("This model does not expose probability scores for the selected class.")
    if log_df is not None and not log_df.empty:
        with st.expander("Realtime prediction log"):
            st.dataframe(log_df, use_container_width=True, hide_index=True)

elif page == "Evaluation Logs":
    st.subheader("Evaluation & Prediction Logs")
    confusion_image = ROOT / "confusion.png"
    if confusion_image.exists():
        st.markdown("### Saved model confusion matrices")
        st.image(str(confusion_image), use_container_width=True)
    if eval_df is not None:
        st.markdown("**Evaluation results**")
        st.dataframe(eval_df, use_container_width=True, hide_index=True)
    else:
        st.info("evaluation_results.csv was not found. Add it beside dashboard.py to display the evaluation table.")
    if log_df is not None:
        st.markdown("**Realtime prediction log**")
        st.dataframe(log_df, use_container_width=True, hide_index=True)
    else:
        st.info("log.csv was not found. No live prediction history is available yet.")

else:
    st.subheader("Recognition Pipeline")
    steps = [
        ("01", "Camera input", "Capture video frames from the webcam."),
        ("02", "Pose detection", "Extract body landmarks using MediaPipe."),
        ("03", "Feature extraction", "Convert landmark sequences into numerical features."),
        ("04", "Feature scaling", "Apply the saved scaler before classification."),
        ("05", "Gesture classification", "The deployed Random Forest predicts the gesture class."),
        ("06", "Result handling", "Apply confidence threshold and display the recognized gesture."),
    ]
    for number, title, description in steps:
        with st.container(border=True):
            a, b = st.columns([1, 8])
            a.markdown(f"### :violet[{number}]")
            b.markdown(f"**{title}**  \n{description}")
    st.caption("Pipeline description follows the current realtime.py design. SVM is part of offline model comparison, not the active realtime classifier.")
