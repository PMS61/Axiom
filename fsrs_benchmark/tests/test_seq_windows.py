"""Tests for seq/windows.py (Task 1 of the transformer kill test): hand-computed windows on the sibwin toy stream,
a brute-force comparison on random streams, past-only and block-rule checks on real user 8002."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fsrs_benchmark.srsb import features_x as X
from fsrs_benchmark.srsb import run_gbdt as R
from fsrs_benchmark.srsb.seq import events as E
from fsrs_benchmark.srsb.seq import windows as W
from fsrs_benchmark.tests.test_fx_siblings import _raw_toy

DATA = Path(__file__).resolve().parents[2] / "data" / "anki10k"


def _toy():
    """The sibwin toy stream (10 events, positions 0..9 = p1..p10). Notes and decks by card:
    c1 n10 d100, c2 n10 d100, c3 n11 d200, c4 n12 d100, c5 (not in the side table) n99 d999."""
    st = R.review_stream(_raw_toy(), X.MAX_CARD_REVIEWS)
    card = st["card_id"].to_numpy(np.int64)
    note = np.array([{1: 10, 2: 10, 3: 11, 4: 12, 5: 99}[c] for c in card], np.int64)
    deck = np.array([{1: 100, 2: 100, 3: 200, 4: 100, 5: 999}[c] for c in card], np.int64)
    return st, card, note, deck


def _row(a):
    """Window row as a list, padding (-1) at the end removed."""
    return [int(v) for v in a if v >= 0]


def test_toy_clock():
    st, card, note, deck = _toy()
    prev = W.prev_same(card)
    clk = np.empty(10)
    W._clock_loop(np.maximum(prev, 0), st["elapsed_seconds"].to_numpy(float), st["day_offset"].to_numpy(float),
                  st["is_first"].to_numpy(bool), clk)
    np.testing.assert_array_equal(clk, [0, 0, 0, 86400, 86400, 86400, 86400, 172800, 172800, 172800])


def test_toy_windows_by_hand():
    st, card, note, deck = _toy()
    w = W.window_arrays(card, note, deck, st["is_first"].to_numpy(bool),
                        st["elapsed_seconds"].to_numpy(float), st["day_offset"].to_numpy(float))
    idx = w["idx"]
    assert idx.shape == (10, W.N_WIN) and idx.dtype == np.int32
    card_b, note_b, deck_b, user_b = idx[:, :16], idx[:, 16:24], idx[:, 24:40], idx[:, 40:]
    # card window: same card, most recent first
    assert _row(card_b[3]) == [0]                      # p4: p1
    assert _row(card_b[8]) == [3, 0]                   # p9: p4, p1
    assert _row(card_b[9]) == [8, 3, 0]                # p10: p9, p4, p1
    assert _row(card_b[0]) == [] and _row(card_b[4]) == []
    # note window: other cards of the same note
    assert _row(note_b[2]) == [0]                      # p3 (c2): p1 (c1)
    assert _row(note_b[3]) == [2]                      # p4 (c1): p3 (c2), p1 skipped (same card)
    assert _row(note_b[6]) == [3, 0]                   # p7 (c2): p4, p1; p3 skipped
    assert _row(note_b[8]) == [6, 2]                   # p9 (c1): p7, p3
    assert _row(note_b[9]) == [6, 2]                   # p10 (c1): p7, p3
    assert _row(note_b[7]) == []                       # p8 (c3, n11): p2 is the same card
    # deck window: other cards of the same deck
    assert _row(deck_b[3]) == [2]                      # p4: p3
    assert _row(deck_b[5]) == [3, 2, 0]                # p6 (c4): p4, p3, p1
    assert _row(deck_b[6]) == [5, 3, 0]                # p7 (c2): p6, p4, p1 (p3 same card)
    assert _row(deck_b[8]) == [6, 5, 2]                # p9 (c1): p7, p6, p3 (p4, p1 same card)
    assert _row(deck_b[9]) == [6, 5, 2]                # p10
    assert _row(deck_b[7]) == []                       # p8 (c3, d200): p2 is the same card
    # user window: any card, most recent first, padded
    assert _row(user_b[4]) == [3, 2, 1, 0]             # p5: p4, p3, p2, p1
    assert _row(user_b[9]) == [8, 7, 6, 5, 4, 3, 2, 1, 0]


def test_random_matches_brute_force():
    rng = np.random.default_rng(1)
    n = 400
    card = rng.integers(0, 12, n).astype(np.int64)
    note = rng.integers(0, 4, n).astype(np.int64)
    deck = rng.integers(0, 3, n).astype(np.int64)
    first = ~pd.Series(card).duplicated().to_numpy()
    es = np.where(first, -1.0, rng.integers(0, 10 ** 6, n).astype(float))
    day = np.sort(rng.integers(0, 300, n)).astype(float)
    w = W.window_arrays(card, note, deck, first, es, day)
    idx = w["idx"]
    specs = [(card, 0, 16, lambda j, i: card[j] == card[i]),
             (note, 16, 8, lambda j, i: card[j] != card[i]),
             (deck, 24, 16, lambda j, i: card[j] != card[i]),
             (np.zeros(n, np.int64), 40, 32, lambda j, i: True)]
    for code, off, k, ok in specs:
        for i in range(n):
            want = [j for j in range(i - 1, -1, -1) if code[j] == code[i] and ok(j, i)][:k]
            got = _row(idx[i, off:off + k])
            assert got == want, (i, off, got, want)
            assert all(v == -1 for v in idx[i, off + len(want):off + k])
    # a note code < 0 means no note window
    w2 = W.window_arrays(card, np.full(n, -1), deck, first, es, day)
    assert (w2["idx"][:, 16:24] == -1).all()


def test_past_only_and_block_rules_on_real_user_8002(tmp_path):
    if not (DATA / "revlogs" / "user_id=8002").exists():
        pytest.skip("local data for user 8002 not present")
    d = W.user_windows(8002, DATA, tmp_path / "seq_cache")
    idx, card, note, deck = d["idx"], d["card"], d["note"], d["deck"]
    n = len(d["y"])
    assert idx.shape == (n, W.N_WIN) and len(d["clk"]) == n
    assert ((idx == -1) | ((idx >= 0) & (idx < np.arange(n)[:, None]))).all()
    for i in range(n):
        c = idx[i, 0:16]
        assert (card[c[c >= 0]] == card[i]).all()
        for sl in (slice(16, 24), slice(24, 40)):
            o = idx[i, sl]
            o = o[o >= 0]
            assert (card[o] != card[i]).all()
        # user window: the last 32 events before i, any card, most recent first
        assert _row(idx[i, 40:72]) == list(range(i - 1, max(i - 33, -1), -1))


def _cards_codes(uid):
    st = R.review_stream(pd.read_parquet(DATA / "revlogs" / f"user_id={uid}"), X.MAX_CARD_REVIEWS)
    cards = E._read_opt(DATA / "cards" / f"user_id={uid}", "card_id")
    return st, cards


def test_assert_non_first_has_earlier_same_card():
    card = np.array([1, 2, 1])
    first = np.array([True, True, False])
    W.window_arrays(card, np.zeros(3, np.int64), np.zeros(3, np.int64), first, np.zeros(3), np.zeros(3))
    bad = np.array([True, True, False])
    with pytest.raises(ValueError):
        W.window_arrays(np.array([1, 2, 3]), np.zeros(3, np.int64), np.zeros(3, np.int64), bad,
                        np.zeros(3), np.zeros(3))


@pytest.mark.parametrize("uid", [2216, 2208])
def test_unknown_rows_have_no_note_or_deck_window(uid, tmp_path):
    if not (DATA / "revlogs" / f"user_id={uid}").exists() or not (DATA / "cards" / f"user_id={uid}").exists():
        pytest.skip(f"local data for user {uid} not present")
    d = W.user_windows(uid, DATA, tmp_path / "seq_cache")
    st, cards = _cards_codes(uid)
    card = st["card_id"].to_numpy(np.int64)
    known = np.isin(card, cards["card_id"].to_numpy(np.int64))
    unk = ~known
    assert unk.any() or uid == 2208
    idx = d["idx"]
    assert (d["note"][unk] == -1).all() and (d["deck"][unk] == -1).all()
    assert (idx[unk, 16:40] == -1).all()
    # unknown rows never appear in another row's note or deck window
    blk = idx[:, 16:40]
    hit = blk[blk >= 0]
    assert not unk[hit].any()


def test_brute_force_on_real_user_8002_first_2000(tmp_path):
    if not (DATA / "revlogs" / "user_id=8002").exists():
        pytest.skip("local data for user 8002 not present")
    d = W.user_windows(8002, DATA, tmp_path / "seq_cache")
    card, note, deck, idx = d["card"], d["note"], d["deck"], d["idx"]
    n = min(2000, len(idx))
    specs = [(card, 0, 16, True), (note, 16, 8, False), (deck, 24, 16, False), (None, 40, 32, None)]
    for i in range(n):
        for code, off, k, same in specs:
            if code is None:
                want = list(range(i - 1, max(i - k - 1, -1), -1))
            else:
                want = [j for j in range(i - 1, -1, -1)
                        if code[j] == code[i] and code[i] >= 0 and (card[j] == card[i]) == same][:k]
            assert _row(idx[i, off:off + k]) == want, (i, off)
