import io
import urllib.request
import zipfile

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

DATA_URL = (
    "https://archive.ics.uci.edu/static/public/"
    "228/sms+spam+collection.zip"
)


@st.cache_data
def load_data():
    """Download and read the labeled SMS messages."""
    with urllib.request.urlopen(DATA_URL, timeout=30) as response:
        archive_bytes = response.read()

    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as zip_file:
        with zip_file.open("SMSSpamCollection") as file:
            data = pd.read_csv(
                file,
                sep="\t",
                names=["label", "message"],
                quoting=3,
                encoding="utf-8",
            )

    return data


@st.cache_resource
def train_model():
    """Train the classifier and measure its accuracy on held-out messages."""
    data = load_data()

    train_msgs, test_msgs, train_labels, test_labels = train_test_split(
        data["message"],
        data["label"],
        test_size=0.2,
        random_state=42,
        stratify=data["label"],
    )

    model = make_pipeline(
        TfidfVectorizer(),
        MultinomialNB(alpha=0.1),
    )
    model.fit(train_msgs, train_labels)

    predictions = model.predict(test_msgs)
    accuracy = accuracy_score(test_labels, predictions)

    return model, accuracy


st.title("Spam Message Detector")
st.write("Paste a message to check whether it looks like spam.")

try:
    model, accuracy = train_model()
except Exception as error:
    st.error(f"Could not load the data or train the model: {error}")
    st.stop()

message = st.text_area("Your message")

if st.button("Check"):
    if not message.strip():
        st.warning("Please type a message first.")
    else:
        classes = list(model.classes_)

        if "spam" not in classes:
            st.error("The trained model does not contain a spam category.")
            st.stop()

        spam_column = classes.index("spam")
        spam_score = model.predict_proba([message])[0][spam_column]

        if spam_score >= 0.5:
            st.error(f"Looks like spam (model score: {spam_score:.0%})")
        else:
            st.success(
                f"Looks normal (model score for spam: {spam_score:.0%})"
            )

st.caption(
    f"Accuracy on held-out messages: {accuracy:.1%}. "
    "This is a small example model and can still be wrong."
)
