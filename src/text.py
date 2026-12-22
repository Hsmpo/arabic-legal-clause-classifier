"""Arabic text processing shared by training and the app.

These are the exact Milestone 1 preprocessing steps and the Milestone 2 light
stemmer, so the app treats text the same way as the notebooks did.
"""
import re
import unicodedata

DIACS = re.compile(r'[\u064b-\u065f\u0670]')
TOKENS_RE = re.compile(r'[\u0621-\u064a]+|\d+(?:[.,]\d+)?|[A-Za-z]+')
INVISIBLE = re.compile('[\u200b-\u200f\u202a-\u202e\ufeff]')


def normalize_arabic(text: str) -> str:
    """Milestone 1 pipeline, steps 1-7."""
    x = unicodedata.normalize('NFKC', str(text))   # 1 NFKC
    x = INVISIBLE.sub('', x)                       # 2 invisible characters
    x = x.replace('ـ', '')                         # 3 tatweel
    x = DIACS.sub('', x)                           # 4 diacritics
    x = re.sub('[إأآٱ]', 'ا', x)                   # 5 alef variants
    x = x.replace('ى', 'ي')                        # 6 alif maqsura
    return re.sub(r'\s+', ' ', x).strip()          # 7 whitespace


def tokenize(text: str) -> list:
    """Milestone 1 step 8: Arabic words, numbers and Latin words."""
    return TOKENS_RE.findall(text)


def light_clean(text: str) -> str:
    """Non-destructive steps only (1, 2, 3, 7); used as AraBERT input."""
    x = unicodedata.normalize('NFKC', str(text))
    x = INVISIBLE.sub('', x).replace('ـ', '')
    return re.sub(r'\s+', ' ', x).strip()


PREFIXES = ('وال', 'بال', 'كال', 'فال', 'لل', 'ال', 'و', 'ف', 'ب', 'ل', 'ك')
SUFFIXES = ('ها', 'ان', 'ات', 'ون', 'ين', 'يه', 'ية', 'ه', 'ة', 'ي')


def light_stem(word: str) -> str:
    """Larkey-style light stemmer from Milestone 2 (Experiment 1)."""
    for p in PREFIXES:
        if word.startswith(p) and len(word) - len(p) >= 3:
            word = word[len(p):]
            break
    for s in SUFFIXES:
        if word.endswith(s) and len(word) - len(s) >= 3:
            word = word[:-len(s)]
            break
    return word


def stem_text(text: str) -> str:
    """Raw clause -> input of the A5 model (M1 normalisation + light stemming)."""
    return ' '.join(light_stem(w) for w in tokenize(normalize_arabic(text)))
