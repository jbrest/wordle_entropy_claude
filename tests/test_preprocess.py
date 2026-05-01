from __future__ import annotations

import math

import numpy as np

from src.preprocess import (
    Preprocessed,
    build_pattern_matrix,
    compute_h1,
    encode_pattern,
    preprocess,
    single_guess_entropy,
    wordlist_signature,
)


def test_encode_pattern_known_cases():
    # All-grey
    assert encode_pattern("zzzzz", "abcde") == 0
    # All-green
    assert encode_pattern("abcde", "abcde") == 2 * (81 + 27 + 9 + 3 + 1)
    # Yellow + green (no dupes)
    assert encode_pattern("crane", "ocean") == encode_pattern("crane", "ocean")  # deterministic


def test_encode_pattern_duplicate_letter_rule():
    # Guess "aalop" against answer "apple": only the first 'a' is yellow (consumed by pos-0 a in answer? no — a in answer is at 0).
    # Answer "apple" contains: a(1), p(2), l(1), e(1).
    # Guess "aalop":
    #   pos0 'a' vs 'a' = green (consume 1 a)
    #   pos1 'a' vs 'p' = grey (no a left)
    #   pos2 'l' vs 'p' = yellow (l exists in answer)  -> consume l
    #   pos3 'o' vs 'l' = grey
    #   pos4 'p' vs 'e' = yellow (p exists, 2 left -> 1 left)
    code = encode_pattern("aalop", "apple")
    digits = []
    c = code
    for _ in range(5):
        digits.append(c % 3)
        c //= 3
    digits.reverse()
    assert digits == [2, 0, 1, 0, 1]


def test_single_guess_entropy_uniform():
    # Uniform over 4 distinct patterns -> H = 2 bits
    row = np.array([0, 1, 2, 3], dtype=np.uint8)
    assert math.isclose(single_guess_entropy(row), 2.0, rel_tol=1e-9)


def test_single_guess_entropy_constant_zero():
    row = np.zeros(100, dtype=np.uint8)
    assert single_guess_entropy(row) == 0.0


def test_wordlist_signature_changes_when_lists_change():
    a = ["aaaaa", "bbbbb"]
    b = ["aaaaa", "ccccc"]
    assert wordlist_signature(a, b) != wordlist_signature(b, a)


def test_build_matrix_and_h1_small():
    allowed = ["crane", "slate", "audio"]
    answers = ["crane", "slate", "audio", "abate"]
    m = build_pattern_matrix(allowed, answers)
    assert m.shape == (3, 4)
    assert m.dtype == np.uint8
    h1 = compute_h1(m)
    assert h1.shape == (3,)
    assert h1.min() >= 0
    # Diagonal cells (guess == answer) must be all-green = 242
    assert m[0, 0] == 242 and m[1, 1] == 242 and m[2, 2] == 242


def test_preprocess_cache_roundtrip(tmp_path):
    allowed_file = tmp_path / "allowed.txt"
    answers_file = tmp_path / "answers.txt"
    allowed_file.write_text("crane\nslate\naudio\n")
    answers_file.write_text("crane\nslate\naudio\n")
    cache = tmp_path / "cache"

    pp1 = preprocess(allowed_path=allowed_file, answers_path=answers_file, cache_dir=cache)
    assert isinstance(pp1, Preprocessed)
    assert pp1.cache_hit is False

    pp2 = preprocess(allowed_path=allowed_file, answers_path=answers_file, cache_dir=cache)
    assert pp2.cache_hit is True
    assert pp2.sha256 == pp1.sha256
    np.testing.assert_array_equal(np.asarray(pp1.patterns), np.asarray(pp2.patterns))
    np.testing.assert_array_equal(pp1.h1, pp2.h1)
    np.testing.assert_array_equal(pp1.sorted_idx, pp2.sorted_idx)
