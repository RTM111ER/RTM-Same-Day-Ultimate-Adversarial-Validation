#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
RTM SAME-DAY ULTIMATE ADVERSARIAL TEST
=====================================

A dependency-aware, adversarial test suite for the 14 July 2026 RTM finding.

This program performs, in one reproducible run:

A. Exact reproduction audit
B. Exact exhaustive calendar scan of the nine locked structural templates
C. Construction-space search:
   - all canonical +/- linear forms over the declared primitive values
   - up to MAX_TERMS operand-uses
   - structural doubling allowed (coefficient magnitude <= 2)
   - algebraic rearrangements collapse to one canonical coefficient vector
D. Random-date null with the real observer fixed
E. Matched random-observer null on the real date
F. Joint random-date + random-observer null
G. Two random-observer models:
   1) uniform Hebrew-letter names
   2) broad matched numeric anchors
H. Anchor perturbation / local-optimum test
I. Source-family ablation
J. Phrase-variant sensitivity
K. Reproducibility fingerprints and machine-readable outputs

SCIENTIFIC LIMIT
----------------
No program can reconstruct unlogged historical search choices that were never recorded.
Therefore this suite reports several explicit null models instead of pretending that one
number is a universal post-selection-adjusted probability.

The strongest outputs are:
1) exact-template prevalence,
2) construction-space exceedance under the declared operation set,
3) matched-observer exceedance,
4) joint observer+date exceedance,
5) perturbation and ablation behavior.

All random tests use plus-one Monte Carlo correction:
    p_hat = (hits + 1) / (trials + 1)

GPU
---
If PyTorch with CUDA is available, the construction-space tests run on GPU.
A 5090 is useful for the million-trial construction-space sections.

Example
-------
pip install pyluach==2.3.0 numpy
# PyTorch should normally already be present on a GPU rental server.

python3 RTM_SAME_DAY_ULTIMATE_ADVERSARIAL.py \
  --date-start 1900-01-01 \
  --date-end 2100-12-31 \
  --trials 1000000 \
  --batch-size 2048 \
  --max-terms 4 \
  --replicates 3 \
  --device auto \
  --outdir ultimate_results

Quick smoke test:
python3 RTM_SAME_DAY_ULTIMATE_ADVERSARIAL.py \
  --trials 10000 \
  --replicates 1 \
  --batch-size 512 \
  --outdir smoke_results
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import platform
import random
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pyluach
from pyluach import dates as pyluach_dates

try:
    import torch
except Exception:
    torch = None


# =============================================================================
# 1. LOCKED GEMATRIA / WORDING PROTOCOL
# =============================================================================

HEBREW_GEMATRIA = {
    "א": 1, "ב": 2, "ג": 3, "ד": 4, "ה": 5, "ו": 6, "ז": 7, "ח": 8, "ט": 9,
    "י": 10, "כ": 20, "ך": 20, "ל": 30, "מ": 40, "ם": 40, "נ": 50, "ן": 50,
    "ס": 60, "ע": 70, "פ": 80, "ף": 80, "צ": 90, "ץ": 90,
    "ק": 100, "ר": 200, "ש": 300, "ת": 400,
}
HEBREW_LETTERS = np.array(list("אבגדהוזחטיכלמנסעפצקרשת"))
HEBREW_LETTER_VALUES = np.array(
    [HEBREW_GEMATRIA[ch] for ch in HEBREW_LETTERS], dtype=np.int32
)

def gematria(text: str) -> int:
    return sum(HEBREW_GEMATRIA.get(ch, 0) for ch in text)

def strip_hebrew_punctuation(text: str) -> str:
    return text.replace("״", "").replace("׳", "").replace('"', "").replace("'", "")

ONES_FEM = {
    0: "אפס", 1: "אחת", 2: "שתיים", 3: "שלוש", 4: "ארבע",
    5: "חמש", 6: "שש", 7: "שבע", 8: "שמונה", 9: "תשע",
}
ONES_MASC = {
    0: "אפס", 1: "אחד", 2: "שתיים", 3: "שלוש", 4: "ארבע",
    5: "חמש", 6: "שש", 7: "שבע", 8: "שמונה", 9: "תשע",
}
TEENS_FEM = {
    10: "עשר", 11: "אחת עשרה", 12: "שתים עשרה", 13: "שלוש עשרה",
    14: "ארבע עשרה", 15: "חמש עשרה", 16: "שש עשרה",
    17: "שבע עשרה", 18: "שמונה עשרה", 19: "תשע עשרה",
}
TENS = {
    20: "עשרים", 30: "שלושים", 40: "ארבעים", 50: "חמישים",
    60: "שישים", 70: "שבעים", 80: "שמונים", 90: "תשעים",
}
HUNDREDS = {
    100: "מאה", 200: "מאתיים", 300: "שלוש מאות", 400: "ארבע מאות",
    500: "חמש מאות", 600: "שש מאות", 700: "שבע מאות",
    800: "שמונה מאות", 900: "תשע מאות",
}
THOUSANDS = {
    1000: "אלף", 2000: "אלפיים", 3000: "שלושת אלפים",
    4000: "ארבעת אלפים", 5000: "חמשת אלפים", 6000: "ששת אלפים",
    7000: "שבעת אלפים", 8000: "שמונת אלפים", 9000: "תשעת אלפים",
}
GREGORIAN_MONTH_WITH_B = {
    1: "בינואר", 2: "בפברואר", 3: "במרץ", 4: "באפריל",
    5: "במאי", 6: "ביוני", 7: "ביולי", 8: "באוגוסט",
    9: "בספטמבר", 10: "באוקטובר", 11: "בנובמבר", 12: "בדצמבר",
}

def under_100_fem(n: int) -> str:
    if n < 0 or n >= 100:
        raise ValueError("under_100_fem expects 0..99")
    if n < 10:
        return ONES_FEM[n]
    if n < 20:
        return TEENS_FEM[n]
    t = (n // 10) * 10
    u = n % 10
    return TENS[t] if u == 0 else f"{TENS[t]} ו{ONES_FEM[u]}"

def number_to_hebrew_words(n: int) -> str:
    """
    Locked deterministic convention used in the finding.
    Supports 0..9999.
    """
    if not 0 <= n <= 9999:
        raise ValueError(f"number_to_hebrew_words supports 0..9999, got {n}")
    if n < 100:
        return under_100_fem(n)
    parts: List[str] = []
    if n >= 1000:
        tv = (n // 1000) * 1000
        parts.append(THOUSANDS[tv])
        n %= 1000
    if n >= 100:
        hv = (n // 100) * 100
        parts.append(HUNDREDS[hv])
        n %= 100
        if 0 < n < 20:
            parts.append("ו" + under_100_fem(n))
            n = 0
    if n:
        parts.append(under_100_fem(n))
    return " ".join(parts)

def number_to_digit_words(n: int, feminine_one: bool) -> str:
    if n < 0:
        raise ValueError("digit wording requires non-negative integer")
    dct = ONES_FEM if feminine_one else ONES_MASC
    return " ".join(dct[int(ch)] for ch in str(n))

def gregorian_digit_code(d: date) -> int:
    return int(f"{d.day}{d.month}")

def gregorian_full_phrase(d: date) -> str:
    return (
        f"{number_to_hebrew_words(d.day)} "
        f"{GREGORIAN_MONTH_WITH_B[d.month]} "
        f"{number_to_hebrew_words(d.year)}"
    )

def hebrew_date_phrase(d: date) -> str:
    h = pyluach_dates.GregorianDate(d.year, d.month, d.day).to_heb()
    return (
        f"{strip_hebrew_punctuation(h.hebrew_day())} "
        f"ב{strip_hebrew_punctuation(h.month_name(hebrew=True))} "
        f"{strip_hebrew_punctuation(h.hebrew_year())}"
    )


# =============================================================================
# 2. OBSERVED CASE — LOCKED
# =============================================================================

OBSERVED_DATE = date(2026, 7, 14)
QUESTION_TEXT = "מה התאריך העברי של היום"
FULL_NAME_TEXT = "ערן הרפז"
FIRST_NAME_TEXT = "ערן"
SURNAME_TEXT = "הרפז"
LOCATION_TEXT = "דירה חמישים ושמונה"

OBSERVED = {
    "apartment": 58,
    "core": 116,
    "birth_year": 1982,
    "age": 44,
    "first_name": 320,
    "surname": 292,
    "full_name": 612,
    "location_phrase": 1034,
}

EXPECTED_STRINGS = {
    "hebrew_date": "כט בתמוז תשפו",
    "full_date": "ארבע עשרה ביולי אלפיים עשרים ושש",
    "q_words": "אלף שלוש מאות חמישים ותשע",
    "d_words": "אלף מאתיים שבעים",
    "d_digits": "אחד שתיים שבע אפס",
    "gap_words": "שמונים ותשע",
    "gap_digits": "שמונה תשע",
    "name_words": "שש מאות ושתים עשרה",
    "name_digits_fem": "שש אחת שתיים",
    "name_digits_masc": "שש אחד שתיים",
}


# =============================================================================
# 3. DATA CLASSES
# =============================================================================

@dataclass
class ObserverProfile:
    apartment: int
    core: int
    birth_year: int
    age: int
    first_name: int
    surname: int
    full_name: int
    location_phrase: int
    name_words: int
    name_digits_fem: int
    name_digits_masc: int

@dataclass
class DateFeatureRow:
    ordinal: int
    year: int
    month: int
    day: int
    q: int
    qw: int
    d: int
    dw: int
    dd: int
    g: int
    f: int
    gap: int
    gapw: int
    gapd: int
    hebrew_date_text: str
    full_date_text: str


# =============================================================================
# 4. PROFILE / DATE FEATURES
# =============================================================================

def location_phrase_value(apartment: int) -> int:
    if not 0 <= apartment <= 9999:
        raise ValueError("apartment outside supported wording range")
    return gematria("דירה " + number_to_hebrew_words(apartment))

def profile_from_components(
    apartment: int,
    birth_year: int,
    age: int,
    first_name: int,
    surname: int,
) -> ObserverProfile:
    full_name = first_name + surname
    if not 0 <= full_name <= 9999:
        raise ValueError("full-name value outside supported wording range")
    return ObserverProfile(
        apartment=apartment,
        core=2 * apartment,
        birth_year=birth_year,
        age=age,
        first_name=first_name,
        surname=surname,
        full_name=full_name,
        location_phrase=location_phrase_value(apartment),
        name_words=gematria(number_to_hebrew_words(full_name)),
        name_digits_fem=gematria(number_to_digit_words(full_name, feminine_one=True)),
        name_digits_masc=gematria(number_to_digit_words(full_name, feminine_one=False)),
    )

def observed_profile() -> ObserverProfile:
    p = profile_from_components(
        apartment=OBSERVED["apartment"],
        birth_year=OBSERVED["birth_year"],
        age=OBSERVED["age"],
        first_name=OBSERVED["first_name"],
        surname=OBSERVED["surname"],
    )
    # Hard audit against text values.
    assert gematria(FULL_NAME_TEXT) == p.full_name == 612
    assert gematria(FIRST_NAME_TEXT) == p.first_name == 320
    assert gematria(SURNAME_TEXT) == p.surname == 292
    assert gematria(LOCATION_TEXT) == p.location_phrase == 1034
    assert p.core == 116
    return p

Q_VALUE = gematria(QUESTION_TEXT)
Q_WORDS_TEXT = number_to_hebrew_words(Q_VALUE)
Q_WORDS_VALUE = gematria(Q_WORDS_TEXT)

def compute_date_feature(d: date) -> DateFeatureRow:
    htext = hebrew_date_phrase(d)
    dval = gematria(htext)
    dwords_text = number_to_hebrew_words(dval)
    ddigits_text = number_to_digit_words(dval, feminine_one=False)
    gap = Q_VALUE - dval
    if gap >= 0:
        gapw = gematria(number_to_hebrew_words(gap))
        gapd = gematria(number_to_digit_words(gap, feminine_one=False))
    else:
        gapw = -999999
        gapd = -999999
    ftext = gregorian_full_phrase(d)
    return DateFeatureRow(
        ordinal=d.toordinal(),
        year=d.year,
        month=d.month,
        day=d.day,
        q=Q_VALUE,
        qw=Q_WORDS_VALUE,
        d=dval,
        dw=gematria(dwords_text),
        dd=gematria(ddigits_text),
        g=gregorian_digit_code(d),
        f=gematria(ftext),
        gap=gap,
        gapw=gapw,
        gapd=gapd,
        hebrew_date_text=htext,
        full_date_text=ftext,
    )

def validate_observed_exact() -> Dict[str, object]:
    p = observed_profile()
    v = compute_date_feature(OBSERVED_DATE)

    checks = {
        "question_value": (Q_VALUE, 1359),
        "question_words_text": (Q_WORDS_TEXT, EXPECTED_STRINGS["q_words"]),
        "question_words_value": (Q_WORDS_VALUE, 2378),
        "hebrew_date_text": (v.hebrew_date_text, EXPECTED_STRINGS["hebrew_date"]),
        "hebrew_date_value": (v.d, 1270),
        "hebrew_date_words_text": (number_to_hebrew_words(v.d), EXPECTED_STRINGS["d_words"]),
        "hebrew_date_words_value": (v.dw, 1034),
        "hebrew_date_digits_text": (number_to_digit_words(v.d, False), EXPECTED_STRINGS["d_digits"]),
        "hebrew_date_digits_value": (v.dd, 1286),
        "gap": (v.gap, 89),
        "gap_words_text": (number_to_hebrew_words(v.gap), EXPECTED_STRINGS["gap_words"]),
        "gap_words_value": (v.gapw, 1222),
        "gap_digits_text": (number_to_digit_words(v.gap, False), EXPECTED_STRINGS["gap_digits"]),
        "gap_digits_value": (v.gapd, 1171),
        "date_code": (v.g, 147),
        "full_date_text": (v.full_date_text, EXPECTED_STRINGS["full_date"]),
        "full_date_value": (v.f, 2303),
        "full_name": (p.full_name, 612),
        "first_name": (p.first_name, 320),
        "surname": (p.surname, 292),
        "location_phrase": (p.location_phrase, 1034),
        "name_words": (p.name_words, 2378),
        "name_digits_fem": (p.name_digits_fem, 1769),
        "name_digits_masc": (p.name_digits_masc, 1373),
    }
    failed = {k: {"actual": a, "expected": e} for k, (a, e) in checks.items() if a != e}
    if failed:
        raise AssertionError("Observed exact audit failed:\n" + json.dumps(failed, ensure_ascii=False, indent=2))
    return {"status": "PASS", "checks": checks}


# =============================================================================
# 5. NINE LOCKED STRUCTURAL TEMPLATES
# =============================================================================

TEMPLATE_NAMES = [
    "T1_DATE_WORDS_TO_LOCATION",
    "T2_QUESTION_WORDS_TO_FULL_NAME_WORDS",
    "T3_QWORDS_MINUS_DDIGITS_MINUS_DWORDS_TO_APARTMENT",
    "T4_GREGORIAN_MINUS_QUESTION_HEBREW_GAP_TO_APARTMENT",
    "T5_GAP_TWO_RENDERINGS_TO_LOCATION",
    "T6_NAME_DIGITS_FEM_Q_CORE_TO_DOUBLE_DATE_CODE",
    "T7_NAME_DIGITS_MASC_HEBREW_GREGORIAN_TO_AGE",
    "T8_THREE_IDENTITY_RESIDUALS_TO_FIRST_NAME",
    "T9_FULL_DATE_BIRTH_DATECODE_CORE_TO_APARTMENT",
]

def template_bools_scalar(v: DateFeatureRow, p: ObserverProfile) -> List[bool]:
    return [
        v.dw == p.location_phrase,
        v.qw == p.name_words,
        v.qw - v.dd - v.dw == p.apartment,
        v.g - (v.q - v.d) == p.apartment,
        v.gap >= 0 and v.gapw + v.gapd - v.q == p.location_phrase,
        p.name_digits_fem - v.q - p.core == 2 * v.g,
        v.g - (p.name_digits_masc - v.d) == p.age,
        ((p.name_words - v.q) + (p.name_digits_fem - v.q) + (p.name_digits_masc - v.q))
        - v.d + v.g == p.first_name,
        v.f - p.birth_year - v.g - p.core == p.apartment,
    ]

def template_score_scalar(v: DateFeatureRow, p: ObserverProfile) -> int:
    return int(sum(template_bools_scalar(v, p)))

def template_bools_vectorized(date_arr: Dict[str, np.ndarray], prof: Dict[str, np.ndarray]) -> np.ndarray:
    q = date_arr["q"]
    qw = date_arr["qw"]
    d = date_arr["d"]
    dw = date_arr["dw"]
    dd = date_arr["dd"]
    g = date_arr["g"]
    f = date_arr["f"]
    gap = date_arr["gap"]
    gapw = date_arr["gapw"]
    gapd = date_arr["gapd"]

    apartment = prof["apartment"]
    core = prof["core"]
    birth_year = prof["birth_year"]
    age = prof["age"]
    first_name = prof["first_name"]
    location_phrase = prof["location_phrase"]
    name_words = prof["name_words"]
    name_digits_fem = prof["name_digits_fem"]
    name_digits_masc = prof["name_digits_masc"]

    return np.stack([
        dw == location_phrase,
        qw == name_words,
        qw - dd - dw == apartment,
        g - (q - d) == apartment,
        (gap >= 0) & (gapw + gapd - q == location_phrase),
        name_digits_fem - q - core == 2 * g,
        g - (name_digits_masc - d) == age,
        ((name_words - q) + (name_digits_fem - q) + (name_digits_masc - q))
        - d + g == first_name,
        f - birth_year - g - core == apartment,
    ], axis=1)


# =============================================================================
# 6. DATE CACHE
# =============================================================================

DATE_NUMERIC_FIELDS = [
    "ordinal", "year", "month", "day", "q", "qw", "d", "dw", "dd",
    "g", "f", "gap", "gapw", "gapd",
]

def parse_iso_date(s: str) -> date:
    y, m, d = map(int, s.split("-"))
    return date(y, m, d)

def date_range(start: date, end: date) -> Iterable[date]:
    cur = start
    while cur <= end:
        yield cur
        cur += timedelta(days=1)

def build_date_cache(start: date, end: date, cache_path: Path) -> Dict[str, np.ndarray]:
    expected_n = (end - start).days + 1
    if cache_path.exists():
        loaded = np.load(cache_path, allow_pickle=False)
        if (
            int(loaded["start_ordinal"]) == start.toordinal()
            and int(loaded["end_ordinal"]) == end.toordinal()
        ):
            print(f"[cache] loading {expected_n:,} date rows from {cache_path}")
            return {k: loaded[k] for k in loaded.files if k not in {"start_ordinal", "end_ordinal"}}

    print(f"[cache] building {expected_n:,} date rows...")
    arrays = {k: np.empty(expected_n, dtype=np.int32) for k in DATE_NUMERIC_FIELDS}
    for i, d in enumerate(date_range(start, end)):
        row = compute_date_feature(d)
        for k in DATE_NUMERIC_FIELDS:
            arrays[k][i] = getattr(row, k)
        if (i + 1) % 25000 == 0:
            print(f"[cache] {i+1:,}/{expected_n:,}")
    np.savez_compressed(
        cache_path,
        start_ordinal=np.array(start.toordinal(), dtype=np.int32),
        end_ordinal=np.array(end.toordinal(), dtype=np.int32),
        **arrays,
    )
    return arrays

def select_date_arrays(cache: Dict[str, np.ndarray], idx: np.ndarray) -> Dict[str, np.ndarray]:
    return {k: cache[k][idx] for k in DATE_NUMERIC_FIELDS}


# =============================================================================
# 7. RANDOM OBSERVER NULL MODELS
# =============================================================================

MAX_WORD_LOOKUP = 9999

def precompute_number_transforms(max_n: int = MAX_WORD_LOOKUP) -> Dict[str, np.ndarray]:
    words = np.zeros(max_n + 1, dtype=np.int32)
    dig_f = np.zeros(max_n + 1, dtype=np.int32)
    dig_m = np.zeros(max_n + 1, dtype=np.int32)
    location = np.zeros(max_n + 1, dtype=np.int32)
    for n in range(max_n + 1):
        words[n] = gematria(number_to_hebrew_words(n))
        dig_f[n] = gematria(number_to_digit_words(n, True))
        dig_m[n] = gematria(number_to_digit_words(n, False))
        location[n] = gematria("דירה " + number_to_hebrew_words(n))
    return {"words": words, "dig_f": dig_f, "dig_m": dig_m, "location": location}

def profile_arrays_from_components(
    apartment: np.ndarray,
    age: np.ndarray,
    first_name: np.ndarray,
    surname: np.ndarray,
    trial_year: np.ndarray,
    lookup: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    full_name = first_name + surname
    if full_name.max(initial=0) > MAX_WORD_LOOKUP:
        raise ValueError("generated full-name value exceeds lookup range")
    birth_year = trial_year - age
    return {
        "apartment": apartment.astype(np.int32),
        "core": (2 * apartment).astype(np.int32),
        "birth_year": birth_year.astype(np.int32),
        "age": age.astype(np.int32),
        "first_name": first_name.astype(np.int32),
        "surname": surname.astype(np.int32),
        "full_name": full_name.astype(np.int32),
        "location_phrase": lookup["location"][apartment].astype(np.int32),
        "name_words": lookup["words"][full_name].astype(np.int32),
        "name_digits_fem": lookup["dig_f"][full_name].astype(np.int32),
        "name_digits_masc": lookup["dig_m"][full_name].astype(np.int32),
    }

def generate_random_profiles(
    n: int,
    trial_year: np.ndarray,
    rng: np.random.Generator,
    lookup: Dict[str, np.ndarray],
    mode: str,
) -> Dict[str, np.ndarray]:
    apartment = rng.integers(1, 201, size=n, dtype=np.int32)
    age = rng.integers(18, 91, size=n, dtype=np.int32)

    if mode == "uniform_hebrew":
        # Same character-length structure as observed: 3-letter first name + 4-letter surname.
        first_idx = rng.integers(0, len(HEBREW_LETTER_VALUES), size=(n, 3))
        surname_idx = rng.integers(0, len(HEBREW_LETTER_VALUES), size=(n, 4))
        first_name = HEBREW_LETTER_VALUES[first_idx].sum(axis=1).astype(np.int32)
        surname = HEBREW_LETTER_VALUES[surname_idx].sum(axis=1).astype(np.int32)
    elif mode == "numeric_matched":
        # Broad, transparent numerical ranges. Not claimed to be an empirical name distribution.
        first_name = rng.integers(50, 651, size=n, dtype=np.int32)
        surname = rng.integers(50, 851, size=n, dtype=np.int32)
    else:
        raise ValueError(f"unknown observer null mode: {mode}")

    return profile_arrays_from_components(
        apartment=apartment,
        age=age,
        first_name=first_name,
        surname=surname,
        trial_year=trial_year,
        lookup=lookup,
    )

def observed_profile_arrays(n: int, trial_year: np.ndarray, keep_birth_fixed: bool = True) -> Dict[str, np.ndarray]:
    p = observed_profile()
    birth = np.full(n, p.birth_year, dtype=np.int32) if keep_birth_fixed else trial_year - p.age
    return {
        "apartment": np.full(n, p.apartment, dtype=np.int32),
        "core": np.full(n, p.core, dtype=np.int32),
        "birth_year": birth,
        "age": np.full(n, p.age, dtype=np.int32),
        "first_name": np.full(n, p.first_name, dtype=np.int32),
        "surname": np.full(n, p.surname, dtype=np.int32),
        "full_name": np.full(n, p.full_name, dtype=np.int32),
        "location_phrase": np.full(n, p.location_phrase, dtype=np.int32),
        "name_words": np.full(n, p.name_words, dtype=np.int32),
        "name_digits_fem": np.full(n, p.name_digits_fem, dtype=np.int32),
        "name_digits_masc": np.full(n, p.name_digits_masc, dtype=np.int32),
    }


# =============================================================================
# 8. CONSTRUCTION SPACE
# =============================================================================

SOURCE_NAMES = [
    "Q", "Q_WORDS",
    "HEBREW_DATE", "HEBREW_DATE_WORDS", "HEBREW_DATE_DIGITS",
    "GREGORIAN_DATE_CODE", "FULL_GREGORIAN_DATE_WORDS",
    "Q_MINUS_HEBREW_DATE", "GAP_WORDS", "GAP_DIGITS",
    "FULL_NAME_WORDS", "FULL_NAME_DIGITS_FEM", "FULL_NAME_DIGITS_MASC",
    "BIRTH_YEAR", "CORE_2X_APARTMENT",
]

FAMILY_NAMES = [
    "QUESTION",
    "HEBREW_DATE",
    "GREGORIAN_DATE",
    "QUESTION_HEBREW_GAP",
    "IDENTITY_REPRESENTATION",
    "BIOGRAPHICAL_CONSTANT",
]
SOURCE_FAMILY = np.array([
    0, 0,
    1, 1, 1,
    2, 2,
    3, 3, 3,
    4, 4, 4,
    5, 5,
], dtype=np.int8)

TARGET_NAMES = [
    "APARTMENT",
    "LOCATION_PHRASE",
    "AGE",
    "FIRST_NAME",
    "FULL_NAME",
]

def generate_canonical_coefficients(n_sources: int, max_terms: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Enumerate all unique canonical linear forms:
        sum_i coeff_i * source_i
    where:
        coeff_i in {-2,-1,0,1,2}
        sum(abs(coeff_i)) <= max_terms
        nonzero expression
    Coefficient magnitude 2 represents structural doubling of the same source.
    Algebraic rearrangements collapse automatically to one coefficient vector.
    """
    if max_terms < 1 or max_terms > 4:
        raise ValueError("This implementation supports max_terms 1..4")

    coeffs = set()

    def rec(pos: int, remaining: int, current: List[int]) -> None:
        if pos == n_sources:
            if any(current):
                coeffs.add(tuple(current))
            return
        # zero
        current.append(0)
        rec(pos + 1, remaining, current)
        current.pop()
        # ±1 / ±2 if budget permits
        for mag in (1, 2):
            if mag <= remaining:
                for sign in (-1, 1):
                    current.append(sign * mag)
                    rec(pos + 1, remaining - mag, current)
                    current.pop()

    rec(0, max_terms, [])
    arr = np.array(sorted(coeffs), dtype=np.int8)

    complexity = np.abs(arr).sum(axis=1).astype(np.int8)
    family_masks = np.zeros(arr.shape[0], dtype=np.int16)
    for j in range(n_sources):
        nz = arr[:, j] != 0
        family_masks[nz] |= (1 << int(SOURCE_FAMILY[j]))

    # Strict cross-source construction search: require at least two semantic source families.
    family_count = np.array([int(int(m).bit_count()) for m in family_masks], dtype=np.int8)
    keep = family_count >= 2
    arr = arr[keep]
    complexity = complexity[keep]
    family_masks = family_masks[keep]

    print(
        f"[construction] canonical templates={len(arr):,} "
        f"(max_terms={max_terms}, >=2 source families)"
    )
    return arr, complexity, family_masks

def source_matrix(date_arr: Dict[str, np.ndarray], prof: Dict[str, np.ndarray]) -> np.ndarray:
    return np.stack([
        date_arr["q"], date_arr["qw"],
        date_arr["d"], date_arr["dw"], date_arr["dd"],
        date_arr["g"], date_arr["f"],
        date_arr["gap"], date_arr["gapw"], date_arr["gapd"],
        prof["name_words"], prof["name_digits_fem"], prof["name_digits_masc"],
        prof["birth_year"], prof["core"],
    ], axis=1).astype(np.float32)

def target_matrix(prof: Dict[str, np.ndarray]) -> np.ndarray:
    return np.stack([
        prof["apartment"],
        prof["location_phrase"],
        prof["age"],
        prof["first_name"],
        prof["full_name"],
    ], axis=1).astype(np.float32)


# =============================================================================
# 9. GPU / CPU CONSTRUCTION SEARCH ENGINE
# =============================================================================

@dataclass
class ConstructionThreshold:
    distinct_targets: int
    total_family_routes: int
    total_canonical_hits: int
    identity_equivalence: int

def resolve_device(requested: str) -> str:
    if requested == "cpu":
        return "cpu"
    if torch is None:
        print("[device] PyTorch not available -> CPU")
        return "cpu"
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but CUDA is unavailable")
        return "cuda"
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    raise ValueError(requested)

class ConstructionSearchEngine:
    def __init__(
        self,
        coeffs: np.ndarray,
        complexities: np.ndarray,
        family_masks: np.ndarray,
        device: str,
    ):
        self.coeffs_np = coeffs
        self.complexities = complexities
        self.family_masks = family_masks
        self.unique_masks = np.array(sorted(set(map(int, family_masks.tolist()))), dtype=np.int16)
        mask_to_group = {int(m): i for i, m in enumerate(self.unique_masks)}
        self.mask_group_np = np.array([mask_to_group[int(m)] for m in family_masks], dtype=np.int64)
        self.device = device

        if device == "cuda":
            assert torch is not None
            torch.set_float32_matmul_precision("high")
            self.coeff_t = torch.as_tensor(coeffs.astype(np.float32), device="cuda").T.contiguous()
            self.mask_group_t = torch.as_tensor(self.mask_group_np, dtype=torch.long, device="cuda")
            self.n_mask_groups = len(self.unique_masks)
            print(f"[device] CUDA: {torch.cuda.get_device_name(0)}")
            print(f"[device] coefficient matrix on GPU: {tuple(self.coeff_t.shape)}")
        else:
            self.coeff_t = None
            self.mask_group_t = None
            self.n_mask_groups = len(self.unique_masks)
            print("[device] CPU construction search")

    def metrics(self, sources: np.ndarray, targets: np.ndarray) -> Dict[str, np.ndarray]:
        if self.device == "cuda":
            return self._metrics_cuda(sources, targets)
        return self._metrics_cpu(sources, targets)

    def _metrics_cuda(self, sources: np.ndarray, targets: np.ndarray) -> Dict[str, np.ndarray]:
        assert torch is not None
        with torch.no_grad():
            s = torch.as_tensor(sources, dtype=torch.float32, device="cuda")
            t = torch.as_tensor(targets, dtype=torch.float32, device="cuda")
            results = s @ self.coeff_t  # [B, T]

            B = results.shape[0]
            K = t.shape[1]
            hit_counts = torch.zeros((B, K), dtype=torch.int32, device="cuda")
            route_counts = torch.zeros((B, K), dtype=torch.int16, device="cuda")

            expanded_group_idx = self.mask_group_t.unsqueeze(0).expand(B, -1)

            for j in range(K):
                eq = results.eq(t[:, j:j+1])
                hit_counts[:, j] = eq.sum(dim=1, dtype=torch.int32)

                # Collapse all canonical equations sharing the same semantic family mask
                # into one route for route-diversity accounting.
                route_presence = torch.zeros(
                    (B, self.n_mask_groups), dtype=torch.int8, device="cuda"
                )
                route_presence.scatter_reduce_(
                    1,
                    expanded_group_idx,
                    eq.to(torch.int8),
                    reduce="amax",
                    include_self=True,
                )
                route_counts[:, j] = route_presence.sum(dim=1, dtype=torch.int16)

            distinct_targets = (hit_counts > 0).sum(dim=1, dtype=torch.int16)
            total_hits = hit_counts.sum(dim=1, dtype=torch.int32)
            total_routes = route_counts.sum(dim=1, dtype=torch.int16)

            return {
                "distinct_targets": distinct_targets.cpu().numpy(),
                "total_canonical_hits": total_hits.cpu().numpy(),
                "total_family_routes": total_routes.cpu().numpy(),
                "hit_counts_by_target": hit_counts.cpu().numpy(),
                "route_counts_by_target": route_counts.cpu().numpy(),
            }

    def _metrics_cpu(self, sources: np.ndarray, targets: np.ndarray) -> Dict[str, np.ndarray]:
        results = sources.astype(np.int64) @ self.coeffs_np.astype(np.int64).T
        B, K = targets.shape
        hit_counts = np.zeros((B, K), dtype=np.int32)
        route_counts = np.zeros((B, K), dtype=np.int16)
        for j in range(K):
            eq = results == targets[:, j:j+1].astype(np.int64)
            hit_counts[:, j] = eq.sum(axis=1)
            for gi in range(self.n_mask_groups):
                cols = self.mask_group_np == gi
                route_counts[:, j] += eq[:, cols].any(axis=1).astype(np.int16)
        return {
            "distinct_targets": (hit_counts > 0).sum(axis=1).astype(np.int16),
            "total_canonical_hits": hit_counts.sum(axis=1).astype(np.int32),
            "total_family_routes": route_counts.sum(axis=1).astype(np.int16),
            "hit_counts_by_target": hit_counts,
            "route_counts_by_target": route_counts,
        }

    def observed_threshold(
        self,
        v: DateFeatureRow,
        p: ObserverProfile,
    ) -> Tuple[ConstructionThreshold, Dict[str, object]]:
        date_arr = {
            k: np.array([getattr(v, k)], dtype=np.int32)
            for k in DATE_NUMERIC_FIELDS
        }
        prof = {
            "apartment": np.array([p.apartment], dtype=np.int32),
            "core": np.array([p.core], dtype=np.int32),
            "birth_year": np.array([p.birth_year], dtype=np.int32),
            "age": np.array([p.age], dtype=np.int32),
            "first_name": np.array([p.first_name], dtype=np.int32),
            "surname": np.array([p.surname], dtype=np.int32),
            "full_name": np.array([p.full_name], dtype=np.int32),
            "location_phrase": np.array([p.location_phrase], dtype=np.int32),
            "name_words": np.array([p.name_words], dtype=np.int32),
            "name_digits_fem": np.array([p.name_digits_fem], dtype=np.int32),
            "name_digits_masc": np.array([p.name_digits_masc], dtype=np.int32),
        }
        m = self.metrics(source_matrix(date_arr, prof), target_matrix(prof))
        identity_equiv = int(v.qw == p.name_words)
        threshold = ConstructionThreshold(
            distinct_targets=int(m["distinct_targets"][0]),
            total_family_routes=int(m["total_family_routes"][0]),
            total_canonical_hits=int(m["total_canonical_hits"][0]),
            identity_equivalence=identity_equiv,
        )
        details = {
            "threshold": asdict(threshold),
            "target_names": TARGET_NAMES,
            "hit_counts_by_target": m["hit_counts_by_target"][0].tolist(),
            "route_counts_by_target": m["route_counts_by_target"][0].tolist(),
        }
        return threshold, details


# =============================================================================
# 10. NULL SIMULATION
# =============================================================================

@dataclass
class NullCounters:
    trials: int = 0
    hits_template_9: int = 0
    hits_construction: int = 0
    hits_joint: int = 0
    hits_identity_equivalence: int = 0

def plus_one_p(hits: int, trials: int) -> float:
    return (hits + 1) / (trials + 1)

def wilson_interval(hits: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    phat = hits / n
    denom = 1 + z*z/n
    center = (phat + z*z/(2*n)) / denom
    margin = z * math.sqrt(phat*(1-phat)/n + z*z/(4*n*n)) / denom
    return max(0.0, center-margin), min(1.0, center+margin)

def summarize_null(name: str, c: NullCounters) -> Dict[str, object]:
    lo, hi = wilson_interval(c.hits_joint, c.trials)
    return {
        "name": name,
        "trials": c.trials,
        "hits_template_score_9": c.hits_template_9,
        "p_plus_one_template_score_9": plus_one_p(c.hits_template_9, c.trials),
        "hits_construction_at_least_observed": c.hits_construction,
        "p_plus_one_construction": plus_one_p(c.hits_construction, c.trials),
        "hits_identity_equivalence": c.hits_identity_equivalence,
        "p_plus_one_identity_equivalence": plus_one_p(c.hits_identity_equivalence, c.trials),
        "hits_joint_all_thresholds": c.hits_joint,
        "p_plus_one_joint": plus_one_p(c.hits_joint, c.trials),
        "joint_wilson_95pct": [lo, hi],
    }

def run_null_model(
    *,
    name: str,
    cache: Dict[str, np.ndarray],
    engine: ConstructionSearchEngine,
    threshold: ConstructionThreshold,
    lookup: Dict[str, np.ndarray],
    trials: int,
    batch_size: int,
    seed: int,
    observer_mode: str,
    date_mode: str,
    fixed_date_idx: int,
    keep_real_birth_fixed: bool,
    top_k: int = 20,
) -> Dict[str, object]:
    """
    observer_mode:
      observed
      uniform_hebrew
      numeric_matched

    date_mode:
      fixed_observed
      random
    """
    rng = np.random.default_rng(seed)
    counters = NullCounters()
    template_hist = np.zeros(10, dtype=np.int64)
    distinct_hist = np.zeros(len(TARGET_NAMES) + 1, dtype=np.int64)
    max_routes_possible = len(TARGET_NAMES) * len(engine.unique_masks)
    route_hist = np.zeros(max_routes_possible + 1, dtype=np.int64)

    top_examples: List[Tuple[Tuple[int, int, int, int], Dict[str, object]]] = []

    n_dates = len(cache["ordinal"])
    done = 0
    t0 = time.time()

    while done < trials:
        b = min(batch_size, trials - done)

        if date_mode == "fixed_observed":
            idx = np.full(b, fixed_date_idx, dtype=np.int64)
        elif date_mode == "random":
            idx = rng.integers(0, n_dates, size=b, dtype=np.int64)
        else:
            raise ValueError(date_mode)

        date_arr = select_date_arrays(cache, idx)

        if observer_mode == "observed":
            prof = observed_profile_arrays(
                b,
                trial_year=date_arr["year"],
                keep_birth_fixed=keep_real_birth_fixed,
            )
        else:
            prof = generate_random_profiles(
                b,
                trial_year=date_arr["year"],
                rng=rng,
                lookup=lookup,
                mode=observer_mode,
            )

        tb = template_bools_vectorized(date_arr, prof)
        tscore = tb.sum(axis=1).astype(np.int16)
        identity_equiv = tb[:, 1].astype(np.int8)

        cm = engine.metrics(source_matrix(date_arr, prof), target_matrix(prof))
        distinct = cm["distinct_targets"]
        routes = cm["total_family_routes"]
        hits = cm["total_canonical_hits"]

        construction_extreme = (
            (distinct >= threshold.distinct_targets)
            & (routes >= threshold.total_family_routes)
            & (hits >= threshold.total_canonical_hits)
        )
        joint_extreme = (
            (tscore >= 9)
            & construction_extreme
            & (identity_equiv >= threshold.identity_equivalence)
        )

        counters.trials += b
        counters.hits_template_9 += int((tscore >= 9).sum())
        counters.hits_construction += int(construction_extreme.sum())
        counters.hits_joint += int(joint_extreme.sum())
        counters.hits_identity_equivalence += int((identity_equiv >= 1).sum())

        template_hist += np.bincount(tscore, minlength=10)[:10]
        distinct_hist += np.bincount(distinct, minlength=len(distinct_hist))[:len(distinct_hist)]
        route_hist += np.bincount(routes, minlength=len(route_hist))[:len(route_hist)]

        # Keep a few strongest null examples for audit.
        # Lexicographic strength: template score, distinct targets, routes, canonical hits.
        for i in range(b):
            strength = (int(tscore[i]), int(distinct[i]), int(routes[i]), int(hits[i]))
            if len(top_examples) < top_k or strength > top_examples[0][0]:
                example = {
                    "strength": strength,
                    "date": date.fromordinal(int(date_arr["ordinal"][i])).isoformat(),
                    "template_score": int(tscore[i]),
                    "template_bitmask": "".join("1" if x else "0" for x in tb[i]),
                    "distinct_targets": int(distinct[i]),
                    "total_family_routes": int(routes[i]),
                    "total_canonical_hits": int(hits[i]),
                    "profile": {k: int(prof[k][i]) for k in [
                        "apartment", "core", "birth_year", "age",
                        "first_name", "surname", "full_name", "location_phrase"
                    ]},
                }
                top_examples.append((strength, example))
                top_examples.sort(key=lambda x: x[0])
                if len(top_examples) > top_k:
                    top_examples.pop(0)

        done += b
        if done % max(batch_size, 100000) < batch_size or done == trials:
            elapsed = time.time() - t0
            rate = done / max(elapsed, 1e-9)
            print(
                f"[{name}] {done:,}/{trials:,} "
                f"({rate:,.0f} trials/s) joint_hits={counters.hits_joint}"
            )

    summary = summarize_null(name, counters)
    summary.update({
        "seed": seed,
        "observer_mode": observer_mode,
        "date_mode": date_mode,
        "template_score_histogram": template_hist.tolist(),
        "distinct_target_histogram": distinct_hist.tolist(),
        "route_histogram": route_hist.tolist(),
        "top_examples": [x[1] for x in sorted(top_examples, key=lambda x: x[0], reverse=True)],
    })
    return summary


# =============================================================================
# 11. EXACT EXHAUSTIVE DATE SCAN
# =============================================================================

def exact_date_scan(
    cache: Dict[str, np.ndarray],
    p: ObserverProfile,
    out_csv: Path,
) -> Dict[str, object]:
    n = len(cache["ordinal"])
    prof = {
        "apartment": np.full(n, p.apartment, dtype=np.int32),
        "core": np.full(n, p.core, dtype=np.int32),
        "birth_year": np.full(n, p.birth_year, dtype=np.int32),
        "age": np.full(n, p.age, dtype=np.int32),
        "first_name": np.full(n, p.first_name, dtype=np.int32),
        "surname": np.full(n, p.surname, dtype=np.int32),
        "full_name": np.full(n, p.full_name, dtype=np.int32),
        "location_phrase": np.full(n, p.location_phrase, dtype=np.int32),
        "name_words": np.full(n, p.name_words, dtype=np.int32),
        "name_digits_fem": np.full(n, p.name_digits_fem, dtype=np.int32),
        "name_digits_masc": np.full(n, p.name_digits_masc, dtype=np.int32),
    }
    tb = template_bools_vectorized(cache, prof)
    scores = tb.sum(axis=1)
    hist = np.bincount(scores, minlength=10)
    max_score = int(scores.max())
    max_idx = np.flatnonzero(scores == max_score)
    score9_idx = np.flatnonzero(scores == 9)

    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["date", "score", *TEMPLATE_NAMES])
        for i in np.flatnonzero(scores >= max(7, max_score - 2)):
            d = date.fromordinal(int(cache["ordinal"][i])).isoformat()
            writer.writerow([d, int(scores[i]), *[int(x) for x in tb[i]]])

    return {
        "dates_scanned": n,
        "score_histogram": hist.tolist(),
        "max_score": max_score,
        "max_score_dates": [date.fromordinal(int(cache["ordinal"][i])).isoformat() for i in max_idx],
        "score_9_count": len(score9_idx),
        "score_9_dates": [date.fromordinal(int(cache["ordinal"][i])).isoformat() for i in score9_idx],
        "conditional_prevalence_score_9": len(score9_idx) / n,
    }


# =============================================================================
# 12. PERTURBATION
# =============================================================================

def perturbation_test(
    observed_date_row: DateFeatureRow,
    engine: ConstructionSearchEngine,
    threshold: ConstructionThreshold,
    lookup: Dict[str, np.ndarray],
    radius: int,
    out_csv: Path,
) -> Dict[str, object]:
    p0 = observed_profile()
    records = []

    components = ["apartment", "age", "first_name", "surname", "birth_year"]
    for component in components:
        for delta in range(-radius, radius + 1):
            if delta == 0:
                continue

            apartment = p0.apartment
            age = p0.age
            first_name = p0.first_name
            surname = p0.surname
            birth_year = p0.birth_year

            if component == "apartment":
                apartment += delta
                if not 1 <= apartment <= 9999:
                    continue
            elif component == "age":
                age += delta
                if not 1 <= age <= 120:
                    continue
            elif component == "first_name":
                first_name += delta
                if not 1 <= first_name <= 5000:
                    continue
            elif component == "surname":
                surname += delta
                if not 1 <= surname <= 5000:
                    continue
            elif component == "birth_year":
                birth_year += delta
                if not 1 <= birth_year <= 9999:
                    continue

            full_name = first_name + surname
            if full_name > MAX_WORD_LOOKUP:
                continue

            prof = {
                "apartment": np.array([apartment], dtype=np.int32),
                "core": np.array([2*apartment], dtype=np.int32),
                "birth_year": np.array([birth_year], dtype=np.int32),
                "age": np.array([age], dtype=np.int32),
                "first_name": np.array([first_name], dtype=np.int32),
                "surname": np.array([surname], dtype=np.int32),
                "full_name": np.array([full_name], dtype=np.int32),
                "location_phrase": np.array([lookup["location"][apartment]], dtype=np.int32),
                "name_words": np.array([lookup["words"][full_name]], dtype=np.int32),
                "name_digits_fem": np.array([lookup["dig_f"][full_name]], dtype=np.int32),
                "name_digits_masc": np.array([lookup["dig_m"][full_name]], dtype=np.int32),
            }
            date_arr = {
                k: np.array([getattr(observed_date_row, k)], dtype=np.int32)
                for k in DATE_NUMERIC_FIELDS
            }
            tb = template_bools_vectorized(date_arr, prof)
            cm = engine.metrics(source_matrix(date_arr, prof), target_matrix(prof))
            record = {
                "component": component,
                "delta": delta,
                "template_score": int(tb.sum()),
                "distinct_targets": int(cm["distinct_targets"][0]),
                "total_family_routes": int(cm["total_family_routes"][0]),
                "total_canonical_hits": int(cm["total_canonical_hits"][0]),
                "construction_ge_observed": int(
                    cm["distinct_targets"][0] >= threshold.distinct_targets
                    and cm["total_family_routes"][0] >= threshold.total_family_routes
                    and cm["total_canonical_hits"][0] >= threshold.total_canonical_hits
                ),
            }
            records.append(record)

    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    return {
        "radius": radius,
        "perturbations_tested": len(records),
        "template_score_9_count": sum(r["template_score"] == 9 for r in records),
        "construction_ge_observed_count": sum(r["construction_ge_observed"] for r in records),
        "max_template_score": max(r["template_score"] for r in records),
        "top_20": sorted(
            records,
            key=lambda r: (
                r["template_score"],
                r["distinct_targets"],
                r["total_family_routes"],
                r["total_canonical_hits"],
            ),
            reverse=True,
        )[:20],
    }


# =============================================================================
# 13. ABLATION
# =============================================================================

def ablation_test(
    coeffs: np.ndarray,
    complexities: np.ndarray,
    masks: np.ndarray,
    device: str,
    observed_date_row: DateFeatureRow,
    p: ObserverProfile,
) -> List[Dict[str, object]]:
    date_arr = {
        k: np.array([getattr(observed_date_row, k)], dtype=np.int32)
        for k in DATE_NUMERIC_FIELDS
    }
    prof = {
        "apartment": np.array([p.apartment], dtype=np.int32),
        "core": np.array([p.core], dtype=np.int32),
        "birth_year": np.array([p.birth_year], dtype=np.int32),
        "age": np.array([p.age], dtype=np.int32),
        "first_name": np.array([p.first_name], dtype=np.int32),
        "surname": np.array([p.surname], dtype=np.int32),
        "full_name": np.array([p.full_name], dtype=np.int32),
        "location_phrase": np.array([p.location_phrase], dtype=np.int32),
        "name_words": np.array([p.name_words], dtype=np.int32),
        "name_digits_fem": np.array([p.name_digits_fem], dtype=np.int32),
        "name_digits_masc": np.array([p.name_digits_masc], dtype=np.int32),
    }
    s = source_matrix(date_arr, prof)
    t = target_matrix(prof)

    rows = []
    for fam_idx, fam_name in enumerate(FAMILY_NAMES):
        fam_bit = 1 << fam_idx
        keep = (masks & fam_bit) == 0
        sub_engine = ConstructionSearchEngine(coeffs[keep], complexities[keep], masks[keep], device)
        m = sub_engine.metrics(s, t)
        rows.append({
            "removed_family": fam_name,
            "templates_remaining": int(keep.sum()),
            "distinct_targets": int(m["distinct_targets"][0]),
            "total_family_routes": int(m["total_family_routes"][0]),
            "total_canonical_hits": int(m["total_canonical_hits"][0]),
            "hit_counts_by_target": m["hit_counts_by_target"][0].tolist(),
            "route_counts_by_target": m["route_counts_by_target"][0].tolist(),
        })
        del sub_engine
        if torch is not None and device == "cuda":
            torch.cuda.empty_cache()
    return rows


# =============================================================================
# 14. PHRASE VARIANT SENSITIVITY
# =============================================================================

QUESTION_VARIANTS = [
    "מה התאריך העברי של היום",
    "מהו התאריך העברי של היום",
    "מה התאריך העברי היום",
    "מה התאריך העברי להיום",
]
LOCATION_VARIANTS = [
    "דירה חמישים ושמונה",
    "דירה מספר חמישים ושמונה",
    "מספר הדירה חמישים ושמונה",
]
NAME_FULL_WORD_VARIANTS = [
    "שש מאות ושתים עשרה",
    "שש מאות ושתיים עשרה",
]

def phrase_variant_sensitivity(observed_date_row: DateFeatureRow, p: ObserverProfile) -> List[Dict[str, object]]:
    rows = []
    for qtext, loctext, namewordtext in itertools.product(
        QUESTION_VARIANTS, LOCATION_VARIANTS, NAME_FULL_WORD_VARIANTS
    ):
        q = gematria(qtext)
        qw = gematria(number_to_hebrew_words(q))
        location = gematria(loctext)
        name_words = gematria(namewordtext)

        # Recompute gap-dependent transforms under the alternative question value.
        gap = q - observed_date_row.d
        if gap >= 0:
            gapw = gematria(number_to_hebrew_words(gap))
            gapd = gematria(number_to_digit_words(gap, False))
        else:
            gapw = gapd = -999999

        date_arr = {
            "q": np.array([q], dtype=np.int32),
            "qw": np.array([qw], dtype=np.int32),
            "d": np.array([observed_date_row.d], dtype=np.int32),
            "dw": np.array([observed_date_row.dw], dtype=np.int32),
            "dd": np.array([observed_date_row.dd], dtype=np.int32),
            "g": np.array([observed_date_row.g], dtype=np.int32),
            "f": np.array([observed_date_row.f], dtype=np.int32),
            "gap": np.array([gap], dtype=np.int32),
            "gapw": np.array([gapw], dtype=np.int32),
            "gapd": np.array([gapd], dtype=np.int32),
        }
        prof = {
            "apartment": np.array([p.apartment], dtype=np.int32),
            "core": np.array([p.core], dtype=np.int32),
            "birth_year": np.array([p.birth_year], dtype=np.int32),
            "age": np.array([p.age], dtype=np.int32),
            "first_name": np.array([p.first_name], dtype=np.int32),
            "surname": np.array([p.surname], dtype=np.int32),
            "full_name": np.array([p.full_name], dtype=np.int32),
            "location_phrase": np.array([location], dtype=np.int32),
            "name_words": np.array([name_words], dtype=np.int32),
            "name_digits_fem": np.array([p.name_digits_fem], dtype=np.int32),
            "name_digits_masc": np.array([p.name_digits_masc], dtype=np.int32),
        }
        tb = template_bools_vectorized(date_arr, prof)[0]
        rows.append({
            "question_text": qtext,
            "question_value": q,
            "location_text": loctext,
            "location_value": location,
            "full_name_number_words_text": namewordtext,
            "full_name_number_words_value": name_words,
            "template_score": int(tb.sum()),
            "bitmask": "".join("1" if x else "0" for x in tb),
            "is_primary_locked_combination": int(
                qtext == QUESTION_TEXT
                and loctext == LOCATION_TEXT
                and namewordtext == EXPECTED_STRINGS["name_words"]
            ),
        })
    return rows


# =============================================================================
# 15. OUTPUT / FINGERPRINT
# =============================================================================

def write_json(path: Path, obj: object) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    keys = []
    seen = set()
    for row in rows:
        for k in row:
            if k not in seen:
                seen.add(k)
                keys.append(k)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def protocol_hash(args: argparse.Namespace) -> str:
    payload = {
        "observed_date": OBSERVED_DATE.isoformat(),
        "question": QUESTION_TEXT,
        "full_name": FULL_NAME_TEXT,
        "first_name": FIRST_NAME_TEXT,
        "surname": SURNAME_TEXT,
        "location": LOCATION_TEXT,
        "observed": OBSERVED,
        "template_names": TEMPLATE_NAMES,
        "source_names": SOURCE_NAMES,
        "source_families": SOURCE_FAMILY.tolist(),
        "target_names": TARGET_NAMES,
        "max_terms": args.max_terms,
        "observer_null_models": ["uniform_hebrew", "numeric_matched"],
        "date_range": [args.date_start.isoformat(), args.date_end.isoformat()],
        "seed": args.seed,
    }
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


# =============================================================================
# 16. MAIN
# =============================================================================

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date-start", type=parse_iso_date, default=date(1900, 1, 1))
    parser.add_argument("--date-end", type=parse_iso_date, default=date(2100, 12, 31))
    parser.add_argument("--trials", type=int, default=1_000_000)
    parser.add_argument("--replicates", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--max-terms", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--perturb-radius", type=int, default=500)
    parser.add_argument("--outdir", type=Path, default=Path("rtm_ultimate_results"))
    parser.add_argument("--skip-ablation", action="store_true")
    parser.add_argument("--skip-perturbation", action="store_true")
    args = parser.parse_args()

    if args.date_end < args.date_start:
        raise ValueError("date-end before date-start")
    if not (args.date_start <= OBSERVED_DATE <= args.date_end):
        raise ValueError("date range must include the observed date 2026-07-14")

    args.outdir.mkdir(parents=True, exist_ok=True)
    run_started = time.time()

    print("=" * 90)
    print("RTM SAME-DAY ULTIMATE ADVERSARIAL TEST")
    print("=" * 90)

    device = resolve_device(args.device)
    print(f"[config] device={device}")
    print(f"[config] trials/model/replicate={args.trials:,}")
    print(f"[config] replicates={args.replicates}")
    print(f"[config] max_terms={args.max_terms}")

    # A. Exact reproduction
    exact_audit = validate_observed_exact()
    write_json(args.outdir / "01_exact_reproduction_audit.json", exact_audit)
    print("[A] exact reproduction: PASS")

    p_obs = observed_profile()
    v_obs = compute_date_feature(OBSERVED_DATE)
    observed_template_bools = template_bools_scalar(v_obs, p_obs)
    if not all(observed_template_bools):
        raise AssertionError(f"Observed 9-template audit failed: {observed_template_bools}")
    write_json(
        args.outdir / "02_observed_templates.json",
        {
            "score": sum(observed_template_bools),
            "bitmask": "".join("1" if x else "0" for x in observed_template_bools),
            "templates": [
                {"name": n, "pass": bool(b)}
                for n, b in zip(TEMPLATE_NAMES, observed_template_bools)
            ],
        },
    )
    print("[B] observed structural templates: 9/9 PASS")

    # Date cache
    cache_path = args.outdir / (
        f"date_cache_{args.date_start.isoformat()}_{args.date_end.isoformat()}.npz"
    )
    cache = build_date_cache(args.date_start, args.date_end, cache_path)
    observed_idx = OBSERVED_DATE.toordinal() - args.date_start.toordinal()

    # Exact exhaustive date scan
    exact_scan = exact_date_scan(cache, p_obs, args.outdir / "03_exact_date_scan_top.csv")
    write_json(args.outdir / "03_exact_date_scan_summary.json", exact_scan)
    print(
        f"[C] exact date scan: score9={exact_scan['score_9_count']} "
        f"/ {exact_scan['dates_scanned']:,}"
    )

    # Construction space
    coeffs, complexities, masks = generate_canonical_coefficients(
        len(SOURCE_NAMES), args.max_terms
    )
    np.savez_compressed(
        args.outdir / "construction_space.npz",
        coefficients=coeffs,
        complexities=complexities,
        family_masks=masks,
        source_names=np.array(SOURCE_NAMES),
        source_family=SOURCE_FAMILY,
    )
    engine = ConstructionSearchEngine(coeffs, complexities, masks, device)
    threshold, observed_construction = engine.observed_threshold(v_obs, p_obs)
    write_json(args.outdir / "04_observed_construction_threshold.json", observed_construction)
    print(f"[D] observed construction threshold: {asdict(threshold)}")

    # Number transform lookup
    print("[lookup] precomputing number transforms 0..9999")
    lookup = precompute_number_transforms()

    # Null models, multiple independent seeds
    all_null_summaries = []
    null_specs = [
        {
            "name": "REAL_OBSERVER_RANDOM_DATE",
            "observer_mode": "observed",
            "date_mode": "random",
            "keep_real_birth_fixed": True,
        },
        {
            "name": "RANDOM_OBSERVER_UNIFORM_HEBREW_FIXED_DATE",
            "observer_mode": "uniform_hebrew",
            "date_mode": "fixed_observed",
            "keep_real_birth_fixed": False,
        },
        {
            "name": "RANDOM_OBSERVER_NUMERIC_MATCHED_FIXED_DATE",
            "observer_mode": "numeric_matched",
            "date_mode": "fixed_observed",
            "keep_real_birth_fixed": False,
        },
        {
            "name": "JOINT_RANDOM_DATE_OBSERVER_UNIFORM_HEBREW",
            "observer_mode": "uniform_hebrew",
            "date_mode": "random",
            "keep_real_birth_fixed": False,
        },
        {
            "name": "JOINT_RANDOM_DATE_OBSERVER_NUMERIC_MATCHED",
            "observer_mode": "numeric_matched",
            "date_mode": "random",
            "keep_real_birth_fixed": False,
        },
    ]

    for rep in range(args.replicates):
        rep_seed = args.seed + rep * 1_000_003
        for spec in null_specs:
            name = f"{spec['name']}_REP{rep+1}"
            summary = run_null_model(
                name=name,
                cache=cache,
                engine=engine,
                threshold=threshold,
                lookup=lookup,
                trials=args.trials,
                batch_size=args.batch_size,
                seed=rep_seed,
                observer_mode=spec["observer_mode"],
                date_mode=spec["date_mode"],
                fixed_date_idx=observed_idx,
                keep_real_birth_fixed=spec["keep_real_birth_fixed"],
            )
            all_null_summaries.append(summary)
            write_json(args.outdir / f"05_null_{name}.json", summary)

    # Aggregate null models by base model
    aggregate = {}
    for spec in null_specs:
        base = spec["name"]
        reps = [x for x in all_null_summaries if x["name"].startswith(base + "_REP")]
        total_trials = sum(x["trials"] for x in reps)
        agg = {
            "replicates": len(reps),
            "total_trials": total_trials,
        }
        for key in [
            "hits_template_score_9",
            "hits_construction_at_least_observed",
            "hits_identity_equivalence",
            "hits_joint_all_thresholds",
        ]:
            hits = sum(x[key] for x in reps)
            agg[key] = hits
            agg["p_plus_one_" + key] = plus_one_p(hits, total_trials)
        aggregate[base] = agg
    write_json(args.outdir / "06_null_aggregate.json", aggregate)

    # Perturbation
    perturb_summary = None
    if not args.skip_perturbation:
        print("[G] perturbation test")
        perturb_summary = perturbation_test(
            v_obs,
            engine,
            threshold,
            lookup,
            radius=args.perturb_radius,
            out_csv=args.outdir / "07_perturbation_full.csv",
        )
        write_json(args.outdir / "07_perturbation_summary.json", perturb_summary)

    # Ablation
    ablation_rows = None
    if not args.skip_ablation:
        print("[H] source-family ablation")
        ablation_rows = ablation_test(
            coeffs, complexities, masks, device, v_obs, p_obs
        )
        write_json(args.outdir / "08_ablation.json", ablation_rows)

    # Phrase sensitivity
    phrase_rows = phrase_variant_sensitivity(v_obs, p_obs)
    write_csv(args.outdir / "09_phrase_variant_sensitivity.csv", phrase_rows)
    phrase_summary = {
        "variants_tested": len(phrase_rows),
        "primary_locked_score": next(r["template_score"] for r in phrase_rows if r["is_primary_locked_combination"]),
        "score_9_count": sum(r["template_score"] == 9 for r in phrase_rows),
        "top_variants": sorted(phrase_rows, key=lambda r: r["template_score"], reverse=True)[:10],
    }
    write_json(args.outdir / "09_phrase_variant_summary.json", phrase_summary)

    # Fingerprint / final report
    script_path = Path(__file__).resolve()
    final = {
        "status": "COMPLETE",
        "observed_date": OBSERVED_DATE.isoformat(),
        "exact_reproduction": "PASS",
        "observed_template_score": 9,
        "exact_date_scan": exact_scan,
        "observed_construction_threshold": observed_construction,
        "null_aggregate": aggregate,
        "perturbation_summary": perturb_summary,
        "ablation": ablation_rows,
        "phrase_variant_summary": phrase_summary,
        "protocol_sha256": protocol_hash(args),
        "script_sha256": sha256_file(script_path),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pyluach": getattr(pyluach, "__version__", "unknown"),
            "torch": getattr(torch, "__version__", None) if torch is not None else None,
            "cuda_available": bool(torch is not None and torch.cuda.is_available()),
            "cuda_device": (
                torch.cuda.get_device_name(0)
                if torch is not None and torch.cuda.is_available()
                else None
            ),
        },
        "runtime_seconds": time.time() - run_started,
        "interpretation_limits": [
            "The suite corrects algebraic rearrangements in the construction search by canonical coefficient vectors.",
            "The suite gives the null model broad arithmetic freedom over the declared primitive values.",
            "It does not reconstruct unlogged historical formulas or phrasings that may have been tried before discovery.",
            "Therefore no single output should be described as a universal probability of the finding.",
            "The joint Monte Carlo rates are empirical exceedance rates under the explicitly declared null models.",
        ],
    }
    write_json(args.outdir / "FINAL_ULTIMATE_REPORT.json", final)

    print("=" * 90)
    print("COMPLETE")
    print(f"Results: {args.outdir.resolve()}")
    print(f"Protocol SHA256: {final['protocol_sha256']}")
    print(f"Script SHA256:   {final['script_sha256']}")
    print(f"Runtime: {final['runtime_seconds']:.1f} s")
    print("=" * 90)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
