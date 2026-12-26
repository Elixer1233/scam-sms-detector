"""Streamlit app: paste a message, get a verdict and the words that drove it."""
import joblib
import numpy as np
import streamlit as st

pipe = joblib.load("model.joblib")
vectorizer, model = pipe[0], pipe[-1]

st.title("Scam SMS Detector")
message = st.text_area("Paste a message")

if st.button("Check") and message.strip():
    if pipe.predict([message])[0]:
        st.error("Looks like spam or a scam")
    else:
        st.success("Looks normal")

    # Contribution of each word = its TF-IDF value x the model's weight for it
    weights = model.coef_[0] if hasattr(model, "coef_") else np.diff(model.feature_log_prob_, axis=0)[0]
    contrib = vectorizer.transform([message]).toarray()[0] * weights
    words = vectorizer.get_feature_names_out()
    top = [words[i] for i in np.argsort(contrib)[::-1][:5] if contrib[i] > 0]
    if top and pipe.predict([message])[0]:
        st.write("Words pushing towards spam:", ", ".join(top))

st.caption("A learning project. It can be wrong: never share OTPs or passwords.")
