# -*- coding: utf-8 -*-

import re
import emoji


def normalize_repeated_chars(text: str) -> str:
    # يسمح بتكرارين كحد أقصى
    return re.sub(r'(.)\1{2,}', r'\1\1', text)


def preprocess(text: str) -> str:

    # Remove emojis
    text = emoji.replace_emoji(text, replace='')

    # Remove punctuation except Arabic question mark
    text = re.sub(r'[^\w\s؟]', '', text)

    # Normalize repeated characters
    text = normalize_repeated_chars(text)

    # Normalize Arabic letters
    text = re.sub(r'[إأآ]', 'ا', text)
    text = re.sub(r'ى', 'ي', text)
    text = re.sub(r'ؤ', 'و', text)
    text = re.sub(r'ئ', 'ي', text)

    # Remove tatweel
    text = re.sub(r'ـ+', '', text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    return text