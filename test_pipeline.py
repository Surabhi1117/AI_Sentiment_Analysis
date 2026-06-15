from transformers import pipeline

try:
    classifier = pipeline("sentiment-analysis")
    result = classifier("I love this movie!")[0]
    print(f"Result: {result}")
except Exception as e:
    print(f"Error: {e}")
