import os
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer

# Example text data — replace with your own log messages if needed
corpus = [
    "how to install python",
    "python binary literals",
    "how do you express binary literals in python",
    "what is django",
    "fix server log error"
]

vectorizer = TfidfVectorizer()
vectorizer.fit(corpus)

# Create 'model' folder if it doesn’t exist
os.makedirs('model', exist_ok=True)

# Save vectorizer.pkl inside 'model' folder
with open(os.path.join('model', 'vectorizer.pkl'), 'wb') as f:
    pickle.dump(vectorizer, f)

print("✅ vectorizer.pkl created successfully in 'model/' folder.")
