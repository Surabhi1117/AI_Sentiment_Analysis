import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import os

# Configuration
MODEL_PATH = "sentiment_model.keras"
TOKENIZER_PATH = "tokenizer.pickle"
MAX_LEN = 300

st.set_page_config(page_title="Deep Sentiment AI", page_icon="🎬", layout="centered")

# Custom CSS for Premium Look
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
        color: #ffffff;
    }
    .stTextInput > div > div > input {
        background-color: #262730;
        color: #ffffff;
        border-radius: 10px;
    }
    .stButton > button {
        background: linear-gradient(90deg, #ff4b2b 0%, #ff416c 100%);
        color: white;
        border-radius: 20px;
        border: none;
        padding: 10px 20px;
        font-weight: bold;
        transition: 0.3s;
    }
    .stButton > button:hover {
        transform: scale(1.05);
        box-shadow: 0 4px 15px rgba(255, 75, 43, 0.4);
    }
    .sentiment-box {
        padding: 20px;
        border-radius: 15px;
        text-align: center;
        margin-top: 20px;
    }
    .positive { background-color: rgba(46, 204, 113, 0.2); border: 1px solid #2ecc71; }
    .negative { background-color: rgba(231, 76, 60, 0.2); border: 1px solid #e74c3c; }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_assets():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(TOKENIZER_PATH):
        return None, None
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(TOKENIZER_PATH, 'rb') as handle:
        tokenizer = pickle.load(handle)
    return model, tokenizer

def main():
    st.title("🎬 Deep Sentiment AI")
    st.subheader("Interactive IMDB Movie Review Classifier")
    st.markdown("Enter a movie review below to analyze its sentiment using our custom-trained 3-Layer LSTM model.")

    model, tokenizer = load_assets()

    if model is None:
        st.error("Model or Tokenizer not found! Please ensure you've trained the model first.")
        return

    user_input = st.text_area("Review Text", placeholder="This movie was absolutely fantastic! The acting was superb and the plot kept me engaged until the very end...", height=150)

    if st.button("Analyze Sentiment"):
        if user_input.strip() == "":
            st.warning("Please enter some text first.")
        else:
            with st.spinner("Analyzing..."):
                # Preprocess
                sequences = tokenizer.texts_to_sequences([user_input])
                padded = pad_sequences(sequences, maxlen=MAX_LEN)
                
                # Predict
                prediction = model.predict(padded)[0][0]
                
                sentiment = "POSITIVE" if prediction > 0.5 else "NEGATIVE"
                confidence = prediction if prediction > 0.5 else 1 - prediction
                
                # Display Results
                color_class = "positive" if sentiment == "POSITIVE" else "negative"
                emoji = "✅" if sentiment == "POSITIVE" else "❌"
                
                st.markdown(f"""
                    <div class="sentiment-box {color_class}">
                        <h2 style='margin:0;'>{emoji} {sentiment}</h2>
                        <p style='margin:5px 0 0 0;'>Confidence Score: {confidence*100:.2f}%</p>
                    </div>
                """, unsafe_allow_html=True)
                
                if sentiment == "POSITIVE":
                    st.balloons()

if __name__ == "__main__":
    main()
