import re
from typing import Optional

def clean_text(text: str) -> str:
    """Clean and preprocess text for sentiment analysis."""
    if not isinstance(text, str):
        return ""
    if text.lower() in ["[deleted]", "[removed]"]:
        return ""

    # Remove URLs, markdown links, emojis, and special characters
    text = re.sub(r'http\S+|www\S+', '', text)  # URLs
    text = re.sub(r'\[.*?\]\(.*?\)', '', text)  # Markdown links
    text = re.sub(r'[^\x00-\x7F]+', '', text)  # Emojis and non-ASCII
    text = re.sub(r'[^A-Za-z0-9\s]+', '', text)  # Special characters
    text = text.lower().strip()

    return text if len(text.split()) >= 2 else ""  # Keep only meaningful text
