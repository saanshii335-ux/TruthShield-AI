import re

def clean_text(text):

    if not isinstance(text, str):
        return ""

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove hashtags
    text = re.sub(r"#\w+", "", text)

    # Remove usernames
    text = re.sub(r"@\w+", "", text)

    # Remove time indicators
    text = re.sub(
        r"\b\d+\s*(second|seconds|minute|minutes|hour|hours|day|days|week|weeks|month|months|year|years)\s+ago\b",
        "",
        text,
        flags=re.IGNORECASE
    )

    # Remove emojis and symbols
    text = re.sub(r"[^\w\s.,!?-]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text