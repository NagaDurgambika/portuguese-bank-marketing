"""Streamlit app: which customers are likely to subscribe to a term deposit?

Run:  streamlit run app.py
"""
import joblib
import pandas as pd
import streamlit as st

import train
from features import CATEGORICAL, DATA_PATH, MODEL_PATH, load_data

ECONOMY = ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]
NUMBERS = ["age", "campaign", "pdays", "previous"] + ECONOMY
REQUIRED = CATEGORICAL + NUMBERS

st.set_page_config(page_title="Term Deposit Predictor", page_icon="🏦", layout="wide")


@st.cache_data
def get_data():
    return load_data()


@st.cache_resource(show_spinner="Loading the model...")
def get_model():
    try:
        return joblib.load(MODEL_PATH)  # only ship model files you created yourself
    except Exception:  # missing file or different library versions: rebuild from the data
        train.main()
        return joblib.load(MODEL_PATH)


def score(frame):
    return model["pipeline"].predict_proba(frame[REQUIRED])[:, 1]


def check_upload(frame):
    """Return (clean frame, error message, warnings)."""
    missing = [c for c in REQUIRED if c not in frame.columns]
    if missing:
        return None, f"Missing columns: {', '.join(missing)}", []
    if frame.empty:
        return None, "The file has no rows.", []
    frame = frame.copy()
    for col in NUMBERS:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    bad = frame[NUMBERS].isna().any(axis=1)
    if bad.any():
        return None, f"{bad.sum()} row(s) have blank or non-numeric values in number columns.", []
    notes = []
    for col in CATEGORICAL:
        unseen = sorted(set(frame[col].astype(str)) - set(data[col]))
        if unseen:
            notes.append(f"`{col}` has values the model has never seen: {', '.join(unseen[:5])}")
    return frame, None, notes


data = get_data()
model = get_model()
threshold = model["threshold"]


def pick(label, col, default=None, where=st):
    options = sorted(data[col].unique())
    index = options.index(default) if default in options else 0
    return where.selectbox(label, options, index=index)


st.title("🏦 Term Deposit Subscription Predictor")
st.caption("Portuguese bank phone marketing, 2008 to 2010. Scores help decide whom to call first.")

with st.sidebar:
    st.header("Economic conditions")
    st.caption("Used for single predictions. Defaults are the last values in the data.")
    latest = data.iloc[-1]
    economy = {}
    for col, label in zip(ECONOMY, ["Employment variation rate", "Consumer price index",
                                    "Consumer confidence index", "Euribor 3 month rate",
                                    "Number of employees (thousands)"]):
        economy[col] = st.number_input(label, value=float(latest[col]), format="%.3f")

single, batch, insights = st.tabs(["Single customer", "Batch scoring", "Insights"])

with single:
    left, middle, right = st.columns(3)
    left.subheader("Customer")
    row = {
        "age": left.number_input("Age", 17, 100, 40),
        "job": pick("Job", "job", "admin.", left),
        "marital": pick("Marital status", "marital", "married", left),
        "education": pick("Education", "education", "university.degree", left),
    }
    middle.subheader("Finances")
    row["default"] = pick("Credit in default?", "default", "no", middle)
    row["housing"] = pick("Housing loan?", "housing", "no", middle)
    row["loan"] = pick("Personal loan?", "loan", "no", middle)
    right.subheader("This campaign")
    row["contact"] = pick("Contact type", "contact", "cellular", right)
    row["month"] = right.selectbox("Month", ["mar", "apr", "may", "jun", "jul", "aug",
                                             "sep", "oct", "nov", "dec"], index=2)
    row["day_of_week"] = right.selectbox("Day", ["mon", "tue", "wed", "thu", "fri"])
    row["campaign"] = right.number_input("Contact number in this campaign", 1, 60, 1)

    st.subheader("History")
    a, b, c = st.columns(3)
    row["previous"] = a.number_input("Contacts before this campaign", 0, 10, 0)
    row["poutcome"], row["pdays"] = "nonexistent", 999
    if row["previous"] > 0:
        row["poutcome"] = b.selectbox("Previous campaign outcome", ["failure", "success"])
        if c.checkbox("Days since last contact is known"):
            row["pdays"] = c.number_input("Days since last contact", 0, 60, 6)

    if st.button("Predict", type="primary"):
        probability = float(score(pd.DataFrame([{**row, **economy}]))[0])
        x, y = st.columns(2)
        x.metric("Model score", f"{probability:.1%}")
        y.metric("Call threshold", f"{threshold:.1%}")
        st.progress(probability)
        if probability >= threshold:
            st.success("Recommended: call this customer.")
        else:
            st.info("Lower priority: below the call threshold.")
        st.caption("The score is based on historical campaigns and is not a guaranteed probability.")

with batch:
    st.write("Upload a CSV with the same column names as the training data "
             "(comma or semicolon separated). `duration` and `y` are not needed.")
    sample = DATA_PATH.parent / "sample_customers.csv"
    st.download_button("Download a sample file", sample.read_bytes(), "sample_customers.csv", "text/csv")
    upload = st.file_uploader("Customer file", type="csv")
    if upload is not None:
        try:
            raw = pd.read_csv(upload, sep=None, engine="python")
        except Exception as error:
            raw = None
            st.error(f"Could not read the file: {error}")
        if raw is not None:
            clean, problem, notes = check_upload(raw)
            if problem:
                st.error(problem)
            else:
                for note in notes:
                    st.warning(note)
                clean["score"] = score(clean)
                clean["call"] = (clean["score"] >= threshold).map({True: "yes", False: "no"})
                ranked = clean.sort_values("score", ascending=False)
                x, y = st.columns(2)
                x.metric("Customers scored", f"{len(ranked):,}")
                y.metric("Recommended to call", f"{(ranked['call'] == 'yes').sum():,}")
                st.dataframe(ranked.head(500))
                st.caption("Showing up to 500 rows. The download contains all of them.")
                st.download_button("Download ranked list", ranked.to_csv(index=False),
                                   "scored_customers.csv", "text/csv")

with insights:
    st.subheader("Subscription rate by group")
    column = st.selectbox("Group by", ["poutcome", "job", "month", "contact", "education",
                                       "marital", "default", "housing", "loan", "day_of_week"])
    rates = data.assign(rate=(data["y"] == "yes") * 100).groupby(column)["rate"].agg(["mean", "size"])
    rates.columns = ["Subscription rate %", "Customers"]
    st.bar_chart(rates["Subscription rate %"])
    st.dataframe(rates.sort_values("Subscription rate %", ascending=False).round(1))
    st.subheader("How reliable is the model?")
    st.table(pd.DataFrame({"ROC-AUC": ["0.82", "0.64"], "PR-AUC": ["0.50", "0.44"]},
                          index=["Random 20% test split", "Latest 20% by date"]))
    st.write("Performance drops on a later period. Compare the model with random calling "
             "in a pilot and retrain regularly.")
