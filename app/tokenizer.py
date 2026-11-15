import re

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "has", "have", "how", "i", "if", "in", "is", "it", "its",
    "many", "of", "on", "or", "should", "that", "the", "their", "this", "to",
    "was", "what", "when", "which", "who", "will", "with", "you", "your",
}

def tokenize(text: str) -> list[str]:
    words = split_words(text)

    kept = []
    for word in words:
        if word in STOPWORDS:
            continue
        kept.append(singular(word))
    return kept

def singular(word: str) -> str:
    if len(word) <= 3:
        return word                         # too short: "is", "has"

    if word.endswith("ies"):
        return word[:-3] + "y"           # policies → policy

    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]                 # hours → hour

    return word                        # no rule matched: leave it alone





def split_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())
