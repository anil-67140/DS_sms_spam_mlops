"""Streamlit dashboard: streamlit run app/dashboard.py"""

import altair as alt
import pandas as pd
import streamlit as st

from spamdetector.predictor import ARTIFACTS, available_models, predict

REPORTS, FIGURES = ARTIFACTS / "reports", ARTIFACTS / "figures"
METRICS = ["accuracy", "balanced_accuracy", "precision", "recall", "specificity", "f1", "mcc", "roc_auc", "pr_auc"]

st.set_page_config(page_title="SMS Spam Detector", page_icon="🛡️", layout="wide")


@st.cache_data
def table(name: str) -> pd.DataFrame:
    return pd.read_csv(REPORTS / f"{name}.csv", index_col=0).rename_axis("model")


st.title("🛡️ SMS Spam Detector")
st.caption("Naive Bayes, Logistic Regression and Linear SVM vs a fine-tuned DistilBERT")
try_tab, compare_tab, data_tab, error_tab = st.tabs(["Try it", "Model comparison", "Data insights", "Errors"])

with try_tab:
    model = st.selectbox("Model", available_models())
    if "DistilBERT" not in available_models():
        st.info("DistilBERT weights are not installed, so only the classical models are listed. See the README.")
    text = st.text_area("Message", "URGENT! You have won a £900 prize. Call 09061701461 now to claim.")
    if st.button("Check message", type="primary") and text.strip():
        result = predict([text], model)[0]
        verdict = st.error if result["label"] == "spam" else st.success
        verdict(f"{result['label'].upper()} · spam probability {result['spam_probability']:.1%}")
        st.progress(result["spam_probability"])

    st.subheader("Check many messages")
    upload = st.file_uploader("CSV file with a 'text' column", type="csv")
    if upload:
        batch = pd.read_csv(upload)
        if "text" not in batch:
            st.error("The file needs a column named 'text'.")
        elif batch.empty:
            st.warning("The file has no rows.")
        else:
            results = pd.DataFrame(predict(batch["text"].fillna("").astype(str).tolist(), model))
            scored = pd.concat([batch[["text"]], results], axis=1)
            st.dataframe(scored, hide_index=True)
            st.download_button("Download results", scored.to_csv(index=False), "scored.csv", "text/csv")

with compare_tab:
    split = st.radio("Data split", ["test", "validation"], horizontal=True)
    scores, costs = table(f"metrics_{split}"), table("speed_and_size")

    best = table("metrics_test").loc["DistilBERT"]
    cards = st.columns(4)
    for card, (label, key) in zip(
        cards, [("F1", "f1"), ("Precision", "precision"), ("Recall", "recall"), ("PR-AUC", "pr_auc")], strict=True
    ):
        card.metric(f"DistilBERT test {label}", f"{best[key]:.3f}")

    metric = st.selectbox("Metric", METRICS, index=METRICS.index("f1"))
    values = scores.reset_index()
    low = max(0.0, float(values[metric].min()) - 0.03)
    st.altair_chart(
        alt.Chart(values)
        .mark_point(filled=True, size=200)
        .encode(
            x=alt.X(f"{metric}:Q", scale=alt.Scale(domain=[low, 1.0])),
            y=alt.Y("model:N", sort="-x", title=None),
            tooltip=["model", alt.Tooltip(f"{metric}:Q", format=".4f")],
        )
        .properties(height=220),
        width="stretch",
    )
    st.dataframe(scores.style.format("{:.4f}").format("{:.0f}", subset=["false_positives", "false_negatives"]))
    st.subheader("Cost: speed and size")
    st.dataframe(costs.style.format("{:.3f}", na_rep="not run"))
    st.caption("DistilBERT was timed on a T4 GPU and the other models on CPU.")
    for figure in ["10_roc_and_pr_curves", "11_confusion_matrices", "07_distilbert_training"]:
        st.image(str(FIGURES / f"{figure}.png"))

with data_tab:
    st.subheader("How often spam signals appear (% of messages)")
    signals = pd.read_csv(REPORTS / "eda_spam_signals.csv", index_col=0)
    st.bar_chart(signals, horizontal=True, stack=False)
    for figure in [
        "01_class_balance", "02_message_structure", "04_top_words",
        "05_top_bigrams", "06_correlation", "13_important_words",
    ]:
        st.image(str(FIGURES / f"{figure}.png"))

with error_tab:
    st.subheader("Test messages DistilBERT got wrong")
    errors = pd.read_csv(REPORTS / "errors_best_model.csv")
    errors["label"] = errors["label"].map({0: "ham", 1: "spam"})
    st.dataframe(errors.rename(columns={"label": "true_label"}), hide_index=True, width="stretch")
