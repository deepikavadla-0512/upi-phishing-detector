import streamlit as st
import pandas as pd
import re
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="UPI Phishing Detection",
    page_icon="🔐",
    layout="centered"
)

# -----------------------------
# Custom CSS for Professional UI
# -----------------------------
st.markdown("""
<style>
.main {
    background-color: #f4f6f9;
}
.stTextArea textarea {
    border-radius: 10px;
}
.stButton button {
    border-radius: 8px;
    height: 45px;
    width: 100%;
    font-size: 16px;
}
.result-box {
    padding: 20px;
    border-radius: 12px;
    margin-top: 20px;
}
.safe {
    background-color: #e6f4ea;
    color: #1e7e34;
}
.danger {
    background-color: #fdecea;
    color: #c82333;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------
# Feature Extraction
# -----------------------------
FEATURE_COLUMNS = [
    'msg_length', 'num_links', 'num_digits', 'keyword_count',
    'uppercase_count', 'exclamation_count', 'word_count', 'special_char_count'
]

def extract_features(message):
    text = str(message)
    links = re.findall(r'http\S+|www\S+', text)
    num_links = len(links)
    num_digits = sum(c.isdigit() for c in text)
    phishing_keywords = ['verify', 'update', 'login', 'block', 'urgent', 'click', 'link', 'bank', 'upi', 'otp']
    keyword_count = sum(word in text.lower() for word in phishing_keywords)
    uppercase_count = sum(1 for word in text.split() if word.isupper())
    exclamation_count = text.count('!')
    word_count = len(text.split())
    special_char_count = len(re.findall(r'[^a-zA-Z0-9\s]', text))

    return pd.DataFrame([{
        'msg_length': len(text),
        'num_links': num_links,
        'num_digits': num_digits,
        'keyword_count': keyword_count,
        'uppercase_count': uppercase_count,
        'exclamation_count': exclamation_count,
        'word_count': word_count,
        'special_char_count': special_char_count
    }])

# -----------------------------
# Load Dataset & Train Model
# -----------------------------
df = pd.read_csv("upi_transaction_message_dataset.csv")
df['label'] = df['label'].map({'normal': 0, 'phishing': 1})

df_features = df['message'].apply(lambda x: extract_features(x))
df_features = pd.concat(df_features.tolist(), ignore_index=True)

X = df_features
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = GaussianNB()
model.fit(X_train, y_train)

# -----------------------------
# UI Layout
# -----------------------------
st.title("🔐 UPI Transaction Phishing Detection System")
st.caption("AI-based Security System for UPI Messages")

st.markdown("---")

st.subheader("📩 Enter UPI Transaction Message")

user_input = st.text_area("Message", height=150)

if st.button("🔍 Analyze Message"):
    if user_input.strip() == "":
        st.warning("Please enter a message to analyze.")
    else:
        features = extract_features(user_input)
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0][1] * 100

        st.markdown("---")
        st.subheader("📊 Detection Result")

        if prediction == 1:
            st.markdown(f"""
            <div class="result-box danger">
                <h3>⚠️ High Risk: Phishing Message Detected</h3>
                <p>Risk Probability: <b>{probability:.2f}%</b></p>
            </div>
            """, unsafe_allow_html=True)
            st.progress(int(probability))

        else:
            safe_score = 100 - probability
            st.markdown(f"""
            <div class="result-box safe">
                <h3>✅ Safe: Normal Transaction Message</h3>
                <p>Safety Confidence: <b>{safe_score:.2f}%</b></p>
            </div>
            """, unsafe_allow_html=True)
            st.progress(int(safe_score))
