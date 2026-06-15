import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dropout, Dense
import os
import pickle

# Configuration
DATA_PATH = "IMDB Dataset.csv"
MAX_FEATURES = 5000  # Increased from 200 for better vocabulary
EMBED_DIM = 32       # Increased from 8
MAX_LEN = 300       # Increased from 200
BATCH_SIZE = 32     
DROPOUT_RATE = 0.2  # Decreased from 0.9 to allow better learning
LSTM_UNITS = 32     

def load_and_preprocess_data():
    if not os.path.exists(DATA_PATH):
        print(f"Error: {DATA_PATH} not found. Please download it first.")
        return None, None, None
    
    print("Loading data...")
    df = pd.read_csv(DATA_PATH)
    
    # Simple mapping for sentiment
    df['sentiment'] = df['sentiment'].map({'positive': 1, 'negative': 0})
    
    print(f"Tokenizing with {MAX_FEATURES} features...")
    tokenizer = Tokenizer(num_words=MAX_FEATURES)
    tokenizer.fit_on_texts(df['review'])
    
    sequences = tokenizer.texts_to_sequences(df['review'])
    X = pad_sequences(sequences, maxlen=MAX_LEN)
    y = df['sentiment'].values
    
    return tokenizer, X, y

def build_model():
    print("Building model with 3 LSTM layers and 0.9 dropout...")
    model = Sequential([
        Embedding(input_dim=MAX_FEATURES, output_dim=EMBED_DIM, input_length=MAX_LEN),
        
        # LSTM Layer 1
        LSTM(LSTM_UNITS, return_sequences=True),
        Dropout(DROPOUT_RATE),
        
        # LSTM Layer 2
        LSTM(LSTM_UNITS, return_sequences=True),
        Dropout(DROPOUT_RATE),
        
        # LSTM Layer 3
        LSTM(LSTM_UNITS, return_sequences=False),
        Dropout(DROPOUT_RATE),
        
        # Output Layer
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

if __name__ == "__main__":
    tokenizer, X, y = load_and_preprocess_data()
    
    if X is not None:
        model = build_model()
        model.summary()
        
        print(f"Starting training with batch size {BATCH_SIZE}...")
        split = int(0.8 * len(X))
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]
        
        model.fit(X_train, y_train, epochs=5, batch_size=BATCH_SIZE, validation_data=(X_test, y_test))
        
        print("Saving model...")
        model.save("sentiment_model.keras")
        print("Model saved as sentiment_model.keras")
        
        # Save the tokenizer
        with open('tokenizer.pickle', 'wb') as handle:
            pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)
        print("Tokenizer saved as tokenizer.pickle")
