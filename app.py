from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Churn predictor | Signal Three", page_icon="📶")


@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).with_name("model.joblib"))


model = load_model()
st.caption("SIGNAL THREE   /   IRANIAN TELECOM")
st.title("Customer churn predictor")
st.write("Will a subscriber leave by month 12? Enter their activity from the first nine months to compare them with five similar customers.")

profiles = {
    "A · Frequent caller": [14, 0, 40, 3, 7515, 103, 201, 28, 3, 1, 1, 1108.72],
    "B · Low usage": [2, 0, 41, 0, 628, 13, 17, 5, 4, 1, 2, 58.525],
}
profile = st.radio("Start with an example, then edit any field", list(profiles), horizontal=True)
defaults = dict(zip(model.feature_names_in_, profiles[profile]))
row = {}


def number(field, label, low, high):
    row[field] = st.number_input(label, low, high, defaults[field], key=profile + field)


def choice(field, label, options):
    row[field] = st.selectbox(label, list(options), index=list(options).index(defaults[field]),
                              format_func=options.get, key=profile + field)


with st.form(profile):
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Account")
        choice("Tariff Plan", "Tariff plan", {1: "Pay as you go", 2: "Contractual"})
        choice("Status", "Account status", {1: "Active", 2: "Non-active"})
        choice("Complains", "Filed a complaint?", {0: "No", 1: "Yes"})
        number("Subscription Length", "Subscription length (months)", 3, 47)
        number("Age Group", "Age group (1–5)", 1, 5)
        number("Charge Amount", "Charge level (0–10)", 0, 10)
    with right:
        st.subheader("Usage & value")
        number("Seconds of Use", "Call duration (seconds)", 0, 17090)
        number("Frequency of use", "Number of calls", 0, 255)
        number("Call Failure", "Call failures", 0, 36)
        number("Distinct Called Numbers", "Distinct numbers called", 0, 97)
        number("Frequency of SMS", "Text messages", 0, 522)
        row["Customer Value"] = st.number_input("Customer value", 0.0, 2165.28,
            defaults["Customer Value"], format="%.3f", key=profile + "value")
    submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

if submitted:
    sample = pd.DataFrame([row], columns=model.feature_names_in_)
    churn = int(model.predict(sample)[0])
    votes = round(model.predict_proba(sample)[0, 1] * 5)
    if churn:
        st.warning("Prediction: Likely to churn")
    else:
        st.success("Prediction: Likely to stay")
    st.write(f"{votes} of the 5 nearest customers churned. The majority vote determines the prediction.")
    st.caption("Result for the last submitted values. Click Predict again after editing.")

with st.expander("About the model and inputs"):
    st.write("K-nearest neighbors uses 2,520 training records. On 630 held-out customers it detected 81 of 110 churners and raised 21 false alarms. Churn F1 was 0.764.")
    st.write("Use the dataset’s age and charge codes and its customer value score. Input limits follow the observed data. The saved pipeline transforms SMS counts and scales numeric inputs before comparing customers.")
