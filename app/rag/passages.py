import math
import re

SENTENCE_END = re.compile(r"(?<=[.!?;])\s+|\n\s*\n|(?=[•▪])")
CITATION = re.compile(r"\[\d+\]")
MIN_WORDS = 3


def find_passage(texts: list[str], question: str, answer: str) -> str:
    """Return the sentence that shares most words with the answer and the question.

    This is a guess about what supports the answer, used only to guide the reader.
    """
    answer_words = keywords(CITATION.sub("", answer))
    question_words = keywords(question)

    def score(sentence: str) -> float:
        words = keywords(sentence)
        shared = len(words & answer_words) + 0.5 * len(words & question_words)
        # Without this, long sentences would win only for being long.
        return shared / math.sqrt(len(words) or 1)

    sentences = [
        sentence.strip()
        for text in texts
        for sentence in SENTENCE_END.split(text)
        if len(keywords(sentence)) >= MIN_WORDS
    ]
    return max(sentences or [text.strip() for text in texts], key=score)


def keywords(text: str) -> set[str]:
    """Return numbers and longer words: skips "the" or "que" in any language."""
    words = re.findall(r"\w+", text.lower())
    return {word for word in words if len(word) > 3 or word.isdigit()}
