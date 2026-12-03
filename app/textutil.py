"""DocuAgent AI — shared text helpers.

One tokeniser for the whole app (BM25, the fake test embeddings,
and the agent's keyword plan), so retrieval behaves the same
everywhere. Stopwords are removed: a question made only of stopwords
("what is the...") must not match every chunk in the corpus.
"""

import re

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "do", "does", "did",
    "what", "which", "who", "whom", "whose", "when", "where", "why",
    "how", "can", "could", "should", "would", "will", "shall", "may",
    "might", "must", "i", "you", "he", "she", "it", "we", "they", "my",
    "your", "his", "her", "its", "our", "their", "this", "that", "these",
    "those", "am", "be", "been", "being", "have", "has", "had", "having",
    "of", "at", "by", "for", "with", "about", "into", "through", "after",
    "over", "between", "out", "against", "during", "without", "before",
    "under", "around", "among", "to", "from", "up", "down", "in", "on",
    "and", "or", "but", "if", "then", "else", "while", "as",
    "so", "than", "too", "very", "just", "also", "not", "no", "yes",
    "me", "us", "him", "them", "there", "here", "please", "much", "many",
}


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens, stopwords removed."""
    return [
        t for t in re.findall(r"[a-z0-9]+", text.lower())
        if t not in STOPWORDS
    ]
