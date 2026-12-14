from base64 import b64encode
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
st.set_page_config(page_title="Churn predictor | Signal Three", page_icon="📶", layout="wide")



@st.cache_resource
def load_model():
    return joblib.load(ROOT / "model.joblib")


model = load_model()
profiles = {
    "Frequent caller": [14, 0, 40, 3, 7515, 103, 201, 28, 3, 1, 1, 1108.72],
    "Low usage": [2, 0, 41, 0, 628, 13, 17, 5, 4, 1, 2, 58.525],
    "Custom": [None] * 12,
}
with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
    st.html('<div class="brand"><b><i></i><i></i><i></i></b>Signal Three</div>', width="content")
    dark = st.toggle("Dark mode", value=True, key="dark_mode", label_visibility="collapsed")

theme = "dark" if dark else "light"
css = (ROOT / "style.css").read_text(encoding="utf8")
st.html(f"<style>{css.replace('THEME', theme)}</style>")
st.html("""
<h1 class="headline">Customer churn predictor</h1>
<div class="intro">We use nine months of telecom activity to predict whether a customer will leave by month 12.</div>
""")
inputs, output = st.columns([2.1, 1], gap="medium")
with inputs:
    profile = st.radio("Customer profile", list(profiles), horizontal=True,
                       label_visibility="collapsed", key="profile", width="stretch")
    # Widget keys disappear when switching profiles. Keep drafts separately.
    drafts = st.session_state.setdefault("drafts", {})
    draft = drafts.setdefault(profile, dict(zip(model.feature_names_in_, profiles[profile])))
    row = {}

    def number(field, label, low, high):
        row[field] = st.number_input(
            label, low, high, draft[field], placeholder=f"{low} – {high}",
            format="%.3f" if isinstance(low, float) else "%d", key=profile + field
        )

    def choice(field, label, options):
        labels = ["Select…", *options.values()]
        index = labels.index(options.get(draft[field], labels[0]))
        selected = st.selectbox(label, labels, index=index, key=profile + field)
        row[field] = next((k for k, v in options.items() if v == selected), None)

    account, calls, details = st.columns(3, gap="small")
    with account:
        st.html('<div class="group">Account</div>')
        choice("Tariff Plan", "Tariff plan", {1: "Pay as you go", 2: "Contractual"})
        choice("Status", "Account status", {1: "Active", 2: "Non-active"})
        choice("Complains", "Filed a complaint?", {0: "No", 1: "Yes"})
        number("Subscription Length", "Months subscribed", 3, 47)
    with calls:
        st.html('<div class="group">Calls</div>')
        number("Frequency of use", "Number of calls", 0, 255)
        number("Seconds of Use", "Total seconds", 0, 17090)
        number("Call Failure", "Call failures", 0, 36)
        number("Distinct Called Numbers", "Distinct numbers", 0, 97)
    with details:
        st.html('<div class="group">Other details</div>')
        number("Frequency of SMS", "Text messages", 0, 522)
        number("Age Group", "Age group (1–5)", 1, 5)
        number("Charge Amount", "Charge level (0–10)", 0, 10)
        number("Customer Value", "Customer value", 0.0, 2165.28)
    draft.update(row)
    submitted = st.button("Predict", type="primary", width="stretch")
    missing = sum(value is None for value in row.values())
    if submitted and missing:
        st.warning(f"Complete the remaining {missing} field{'s' if missing != 1 else ''} to predict.")

with output:
    title = "Ready to predict"
    detail = "Press Predict to see how five similar customers voted."
    if missing:
        title = "Your customer"
        detail = f"{12 - missing} of 12 fields complete. Enter your own values to run the model."
    votes = None
    # Keep the prediction through theme changes, clear it on input changes.
    signature = (profile, tuple(row.items()))
    if submitted and not missing:
        st.session_state.last_prediction = signature
    if st.session_state.get("last_prediction") != signature:
        st.session_state.pop("last_prediction", None)
    else:
        sample = pd.DataFrame([row], columns=model.feature_names_in_)
        churn = int(model.predict(sample)[0])
        votes = round(model.predict_proba(sample)[0, 1] * 5)
        title = "Likely to churn" if churn else "Likely to stay"
        detail = f"{votes} of the 5 nearest customers churned. The majority vote determines the prediction."
    bars = "".join(f'<i class="{"" if votes is None else "left" if n < votes else "stayed"}"></i>'
                   for n in range(5))
    art = b64encode((ROOT / "signal.svg").read_bytes()).decode()
    st.html(f"""
    <section class="forecast" aria-live="polite">
      <img alt="" src="data:image/svg+xml;base64,{art}">
      <div class="readout">
        <div>Month 12 outlook</div>
        <strong>{title}</strong>
        <div class="votes">{bars}</div>
        <div>{detail}</div>
      </div>
    </section>""")

with st.expander("How the model works"):
    st.write("The KNN model compares 12 inputs with 2,520 Iranian telecom records. It transforms SMS counts, scales nine numeric features and leaves three binary flags unchanged. Three or more churn votes predict churn. Votes are not calibrated probabilities.")
    st.write("On 630 held-out customers, it detected 81 of 110 churners and raised 21 false alarms. Accuracy was 92.1% and churn F1 was 0.764.")
    st.write("Use the dataset’s age group, charge level and customer value score. The permitted ranges match the observed data.")
