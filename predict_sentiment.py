import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import os

# Configuration
MODEL_PATH = "sentiment_model.keras"
TOKENIZER_PATH = "tokenizer.pickle"
MAX_LEN = 300

def load_model_and_tokenizer():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(TOKENIZER_PATH):
        print("Error: Model or Tokenizer not found. Please run custom_sentiment_model.py first.")
        return None, None
    
    print("Loading model and tokenizer...")
    model = tf.keras.models.load_model(MODEL_PATH)
    
    with open(TOKENIZER_PATH, 'rb') as handle:
        tokenizer = pickle.load(handle)
        
    return model, tokenizer

def predict_sentiment(text, model, tokenizer):
    # Preprocess the input text
    sequences = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(sequences, maxlen=MAX_LEN)
    
    # Predict
    prediction = model.predict(padded)[0][0]
    
    sentiment = "Positive" if prediction > 0.5 else "Negative"
    confidence = prediction if prediction > 0.5 else 1 - prediction
    
    return sentiment, confidence

if __name__ == "__main__":
    model, tokenizer = load_model_and_tokenizer()
    
    if model is not None:
        print("\n--- Sentiment Analysis Tool ---")
        while True:
            text = input("\nEnter a review (or type 'exit' to quit): ")
            if text.lower() == 'exit':
                break
            
            sentiment, confidence = predict_sentiment(text, model, tokenizer)
            print(f"Sentiment: {sentiment} ({confidence*100:.2f}% confidence)")
