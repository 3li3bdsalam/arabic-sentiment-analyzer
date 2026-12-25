from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Set, Union

import pandas as pd

try:
    from pyarabic.araby import (
        normalize_hamza,
        normalize_ligature,
        strip_tashkeel,
        strip_tatweel,
        tokenize as araby_tokenize,
    )
    PYARABIC_AVAILABLE = True
except ImportError:
    PYARABIC_AVAILABLE = False

try:
    import emoji
    EMOJI_AVAILABLE = True
except ImportError:
    EMOJI_AVAILABLE = False


STOPWORDS_FILE = Path(__file__).with_name("arabic_stopwords.txt")


def load_stopwords(path: Path = STOPWORDS_FILE) -> Set[str]:
    with path.open("r", encoding="utf-8") as file:
        return {line.strip() for line in file if line.strip()}


ARABIC_STOPWORDS = load_stopwords()

URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
HTML_TAG_RE = re.compile(r"<[^>]*>")
HTML_ENTITY_RE = re.compile(r"&(?:#\d+|#[xX][0-9a-fA-F]+|[a-zA-Z][a-zA-Z0-9]*);")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#\w+")
HASHTAG_SIGN_RE = re.compile(r"#(?=\w)")
WHITESPACE_RE = re.compile(r"\s+")

TASHKEEL_RE = re.compile("[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
TATWEEL_RE = re.compile("\u0640")
REPEATED_CHARS_RE = re.compile("([\u0621-\u064A])\\1{2,}")

_ALLOWED = (
    r"\u0600-\u06FF"
    r"\u0750-\u077F"
    r"\u08A0-\u08FF"
    r"\uFB50-\uFDFF"
    r"\uFE70-\uFEFF"
    r"a-zA-Z0-9"
    r"\s#@"
)
UNWANTED_SYMBOLS_RE = re.compile(rf"[^{_ALLOWED}]+")

EMOJI_FALLBACK_RE = re.compile(
    "["
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F700-\U0001F77F"
    "\U0001F900-\U0001F9FF"
    "\U0001FA70-\U0001FAFF"
    "\U0001F1E0-\U0001F1FF"
    "\U00002600-\U000027BF"
    "\U0001F000-\U0001F0FF"
    "\U00002190-\U000021FF"
    "\U0000FE00-\U0000FE0F"
    "\U00002B00-\U00002BFF"
    "]+",
    flags=re.UNICODE,
)

_NORMALIZE_TABLE = str.maketrans({
    "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا",
    "ى": "ي", "ئ": "ي", "ؤ": "و",
    "ک": "ك", "ی": "ي", "ﻯ": "ي", "ﻰ": "ي",
})
_TEH_MARBUTA_TABLE = str.maketrans({"ة": "ه"})
_LIGATURE_TABLE = str.maketrans({
    "\uFEF5": "لا", "\uFEF6": "لا", "\uFEF7": "لا", "\uFEF8": "لا",
    "\uFEF9": "لا", "\uFEFA": "لا", "\uFEFB": "لا", "\uFEFC": "لا",
})


def remove_urls(text: str) -> str:
    return URL_RE.sub(" ", text)


def remove_html_tags(text: str) -> str:
    text = HTML_TAG_RE.sub(" ", text)
    return HTML_ENTITY_RE.sub(" ", text)


def remove_unwanted_symbols(text: str) -> str:
    text = UNWANTED_SYMBOLS_RE.sub(" ", text)
    return WHITESPACE_RE.sub(" ", text).strip()


def remove_mentions(text: str) -> str:
    return MENTION_RE.sub(" ", text)


def remove_diacritics(text: str) -> str:
    if PYARABIC_AVAILABLE:
        return strip_tashkeel(text)
    return TASHKEEL_RE.sub("", text)


def remove_tatweel(text: str) -> str:
    if PYARABIC_AVAILABLE:
        return strip_tatweel(text)
    return TATWEEL_RE.sub("", text)


def arabic_normalize(text: str, normalize_teh_marbuta: bool = True) -> str:
    text = text.translate(_LIGATURE_TABLE)
    text = text.translate(_NORMALIZE_TABLE)
    if normalize_teh_marbuta:
        text = text.translate(_TEH_MARBUTA_TABLE)
    if PYARABIC_AVAILABLE:
        text = normalize_hamza(text)
        text = normalize_ligature(text)
    return text


def reduce_repeated_chars(text: str) -> str:
    return REPEATED_CHARS_RE.sub(r"\1", text)


def handle_emojis_and_hashtags(
    text: str,
    keep_hashtags: bool = True,
    emoji_mode: str = "remove",
) -> str:
    if not keep_hashtags:
        text = HASHTAG_RE.sub(" ", text)
    else:
        text = HASHTAG_SIGN_RE.sub("", text)

    if emoji_mode == "remove":
        if EMOJI_AVAILABLE and hasattr(emoji, "replace_emoji"):
            text = emoji.replace_emoji(text, replace="")
        else:
            text = EMOJI_FALLBACK_RE.sub("", text)
    elif emoji_mode == "convert":
        text = EMOJI_FALLBACK_RE.sub("", text) if not EMOJI_AVAILABLE else text
        if EMOJI_AVAILABLE:
            try:
                text = emoji.demojize(text, language="ar")
            except Exception:
                text = emoji.demojize(text)
    return text


def tokenize_arabic(text: str) -> List[str]:
    if PYARABIC_AVAILABLE:
        return araby_tokenize(text)
    return text.split()


def _normalize_for_match(word: str) -> str:
    word = remove_diacritics(remove_tatweel(word))
    return arabic_normalize(word)


def normalize_stopwords(stopwords: Iterable[str]) -> Set[str]:
    normalized = set(stopwords)
    normalized.update(_normalize_for_match(word) for word in stopwords)
    return normalized


STOPWORDS_NORMALIZED = normalize_stopwords(ARABIC_STOPWORDS)


def remove_stopwords(
    tokens: Sequence[str],
    custom_stopwords: Optional[Iterable[str]] = None,
    min_token_len: int = 2,
) -> List[str]:
    stopwords = STOPWORDS_NORMALIZED
    if custom_stopwords:
        extra = set(custom_stopwords) | {
            _normalize_for_match(word) for word in custom_stopwords
        }
        stopwords = stopwords | extra
    return [token for token in tokens if token not in stopwords and len(token) >= min_token_len]


def preprocess_arabic_text(
    text: str,
    remove_url: bool = True,
    remove_html: bool = True,
    remove_mentions_flag: bool = False,
    remove_symbols: bool = True,
    remove_tashkeel: bool = True,
    remove_tatweel_flag: bool = True,
    normalize: bool = True,
    normalize_teh_marbuta: bool = True,
    reduce_repeated: bool = False,
    handle_emoji_hashtag: bool = True,
    keep_hashtags: bool = True,
    emoji_mode: str = "remove",
    do_tokenize: bool = True,
    remove_stops: bool = True,
    min_token_len: int = 2,
    custom_stopwords: Optional[Iterable[str]] = None,
    return_tokens: bool = False,
) -> Union[str, List[str]]:
    if not isinstance(text, str) or not text.strip():
        return [] if (return_tokens and do_tokenize) else ""

    if remove_url:
        text = remove_urls(text)
    if remove_html:
        text = remove_html_tags(text)
    if remove_mentions_flag:
        text = remove_mentions(text)
    if handle_emoji_hashtag:
        text = handle_emojis_and_hashtags(
            text, keep_hashtags=keep_hashtags, emoji_mode=emoji_mode
        )
    if remove_symbols:
        text = remove_unwanted_symbols(text)
    if remove_tashkeel:
        text = remove_diacritics(text)
    if remove_tatweel_flag:
        text = remove_tatweel(text)
    if normalize:
        text = arabic_normalize(text, normalize_teh_marbuta=normalize_teh_marbuta)
    if reduce_repeated:
        text = reduce_repeated_chars(text)

    text = WHITESPACE_RE.sub(" ", text).strip()

    if not do_tokenize:
        return text

    tokens = tokenize_arabic(text)
    if remove_stops:
        tokens = remove_stopwords(
            tokens, custom_stopwords=custom_stopwords, min_token_len=min_token_len
        )
    return tokens if return_tokens else " ".join(tokens)


def preprocess_dataframe(
    df: pd.DataFrame,
    text_column: str = "Tweet_text",
    new_column: str = "cleaned_text",
    return_tokens_col: bool = False,
    **kwargs,
) -> pd.DataFrame:
    if text_column not in df.columns:
        raise KeyError(f"Column {text_column!r} not found. Columns: {list(df.columns)}")

    out = df.copy()
    tokens = out[text_column].apply(
        lambda value: preprocess_arabic_text(value, return_tokens=True, **kwargs)
    )
    out[new_column] = tokens.apply(
        lambda token_list: " ".join(token_list) if isinstance(token_list, list) else token_list
    )
    if return_tokens_col:
        out["tokens"] = tokens
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean Arabic tweets from a parquet file."
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=os.environ.get("TWEETS_PATH", "tweets.parquet"),
        help="Path to the parquet file (or set TWEETS_PATH).",
    )
    parser.add_argument("--column", default="Tweet_text", help="Text column name.")
    args = parser.parse_args()

    if not os.path.exists(args.path):
        raise SystemExit(f"File not found: {args.path}")

    df = pd.read_parquet(args.path)
    print("شكل البيانات الأصلي:", df.shape)
    df_cleaned = preprocess_dataframe(
        df,
        text_column=args.column,
        new_column="cleaned_text",
        return_tokens_col=True,
        keep_hashtags=True,
        emoji_mode="remove",
        remove_stops=True,
    )
    print("\nعينة قبل التنظيف:")
    print(df_cleaned[args.column].iloc[0])
    print("\nعينة بعد التنظيف:")
    print(df_cleaned["cleaned_text"].iloc[0])
    print("\nالتوكنز:")
    print(df_cleaned["tokens"].iloc[0][:15])


if __name__ == "__main__":
    main()
