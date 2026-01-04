import numpy as np
from collections import Counter
import math

# --------------------------------------------------
# 1. Documents with OCR errors (20 documents)
# Topic: Artificial Intelligence
# --------------------------------------------------

documents = [
    "artificial intelligence is transforming technol0gy",
    "machine learning is a subfield of artificial intelligence",
    "deep learn1ng uses neural networks",
    "artif1cial intelligence enables automation",
    "neural networks are used in deep learning",
    "intelligence systems can learn from data",
    "mach1ne learning improves performance over time",
    "artificial intel1igence is widely used today",
    "data science overlaps with artificial intelligence",
    "deep learning models require large datasets",
    "automation is driven by artificial intelligence",
    "neural netw0rks mimic the human brain",
    "learning algorithms analyze data patterns",
    "artificial intelligence impacts many industries",
    "machine learn1ng is used in recommendation systems",
    "intelligent systems adapt to new inputs",
    "deep learning is part of machine learning",
    "artificial intelligence research is growing",
    "neural networks are powerful models",
    "learning from data is key to intelligence"
]

# --------------------------------------------------
# 2. Query (NO OCR errors)
# --------------------------------------------------

query = "artificial intelligence learning"

# --------------------------------------------------
# 3. Function to extract q-3grams
# --------------------------------------------------

def qgrams(text, q=3):
    text = text.lower()
    text = f"#{text}#"  # padding
    return [text[i:i+q] for i in range(len(text) - q + 1)]

# --------------------------------------------------
# 4. Build vocabulary from documents + query
# --------------------------------------------------

vocab = set()

for doc in documents:
    vocab.update(qgrams(doc))

vocab.update(qgrams(query))
vocab = sorted(vocab)

# --------------------------------------------------
# 5. Vectorize text using q-grams
# --------------------------------------------------

def vectorize(text, vocab):
    grams = qgrams(text)
    counts = Counter(grams)
    return np.array([counts[g] for g in vocab])

doc_vectors = np.array([vectorize(doc, vocab) for doc in documents])
query_vector = vectorize(query, vocab)

# --------------------------------------------------
# 6. Cosine similarity function
# --------------------------------------------------

def cosine_similarity(v1, v2):
    dot = np.dot(v1, v2)
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot / (norm1 * norm2)

# --------------------------------------------------
# 7. Compute similarities
# --------------------------------------------------

similarities = []

for i, vec in enumerate(doc_vectors):
    sim = cosine_similarity(vec, query_vector)
    similarities.append((i, sim))

# Sort by similarity (descending)
similarities.sort(key=lambda x: x[1], reverse=True)

# --------------------------------------------------
# 8. Display results
# --------------------------------------------------

print("Query:", query)
print("\nTop matching documents:\n")

for idx, score in similarities:
    print(f"Doc {idx+1:02d} | Cosine similarity = {score:.4f}")
    print(f"   {documents[idx]}")
    print()
