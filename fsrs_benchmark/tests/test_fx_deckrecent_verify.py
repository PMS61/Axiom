"""Verifier tests for the "deckrecent" group (plan Phase 2, task 2.7). Own 12-row toy: two decks, a note shared by two
cards on day 0 and later on single days, a same-card same-day review, a card missing from the side table (c5), each
deck's first row, a deck gap across an unknown row. Plus: past-only on toy and real user 8002 with its cards side table,
a check that the leak helper actually receives the side table, row-t independence (row t's y never enters its own
deck_ewm20), a sequential dict-based reference on user 8002, earlier group keys, timing on user 2060 (longest local
train user in 2001-2300), NaN shares / ranges on 8002. Reads only users 2060 and 8002."""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fsrs_benchmark.srsb import features_x as X
from fsrs_benchmark.srsb import run_gbdt as R

NAN = np.nan
REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "anki10k"

RATIOS_HASH_AT_3E79318 = "808280db2707297c"
CARDDEPTH_HASH_AT_C07A987 = "dfd4b914cecbbf94"
TOD_HASH_AT_E046CBE = "5ad243849c1f6480"

# (card_id, day_offset, rating, state, duration, elapsed_seconds, elapsed_days); stream order = rows
_ROWS = [
    (1, 0, 3, 0, 1000, -1, -1),       # q1  c1 first, deck 100, note 10
    (3, 0, 1, 0, 1000, -1, -1),       # q2  c3 first, deck 200, note 11
    (2, 0, 3, 0, 1000, -1, -1),       # q3  c2 first, deck 100, note 10 (c1 reviewed earlier today)
    (4, 0, 3, 0, 1000, -1, -1),       # q4  c4 first, deck 200, note 11 (c3 reviewed earlier today)
    (1, 0, 1, 1, 1000, 0, 0),         # q5  c1 same-day second review, deck 100 (c2 reviewed earlier today)
    (5, 1, 3, 0, 1000, -1, -1),       # q6  c5 NOT in the side table
    (3, 1, 3, 1, 1000, 86400, 1),     # q7  c3 second, deck 200, note 11 (no other note-11 card today yet)
    (2, 1, 4, 1, 1000, 86400, 1),     # q8  c2 second, deck 100, note 10
    (6, 1, 3, 0, 1000, -1, -1),       # q9  c6 first, deck 100, note 12
    (1, 2, 3, 1, 1000, 172800, 2),    # q10 c1 second, deck 100, note 10
    (4, 2, 2, 1, 1000, 172800, 2),    # q11 c4 second, deck 200, note 11
    (3, 2, 1, 1, 1000, 86400, 1),     # q12 c3 second, deck 200, note 11 (c4 reviewed earlier today)
]
_SIDE = pd.DataFrame({"card_id": [1, 2, 3, 4, 6], "note_id": [10, 10, 11, 11, 12],
                      "deck_id": [100, 100, 200, 200, 100]})


def _raw_toy():
    return pd.DataFrame(_ROWS, columns=["card_id", "day_offset", "rating", "state", "duration",
                                        "elapsed_seconds", "elapsed_days"])


def _toy_stream():
    return R.review_stream(_raw_toy(), max_card_reviews=X.MAX_CARD_REVIEWS)


# Columns: deck_ewm20, deck_new_today, note_reviews_today, deck_days_since.
# Deck 100 y sequence (q1 q3 q5 q8 q9 q10) = 1 1 0 1 1 1, EWM alpha 0.1 seeded by the first y:
#   before q1 NaN; before q3 1; before q5 1; after q5 0.9; before q8 0.9; after q8 0.91; before q9 0.91;
#   after q9 0.919; before q10 0.919.
# Deck 200 y sequence (q2 q4 q7 q11 q12) = 0 1 1 1 0:
#   before q2 NaN; before q4 0; after q4 0.1; before q7 0.1; after q7 0.19; before q11 0.19; after q11 0.271;
#   before q12 0.271.
# deck_new_today (first reviews of this deck today, earlier): q3 -> q1 = 1; q4 -> q2 = 1; q5 -> q1, q3 = 2.
#   q6 (unknown card) NaN. Others 0 (q8's deck-100 day-1 first reviews: none, q6 belongs to no deck).
# note_reviews_today (other cards of the note today, earlier): q3 -> c1 at q1 = 1; q4 -> c3 at q2 = 1;
#   q5 -> c2 at q3 = 1 (own c1 at q1 excluded); q12 -> c4 at q11 = 1. Everything else 0.
# deck_days_since (day minus the deck's previous known row's day): q4 0; q5 0; q7 1 (q4 day 0); q8 1 (q5 day 0);
#   q9 0 (q8 day 1); q10 1 (q9 day 1); q11 1 (q7 day 1); q12 0 (q11 day 2).
#   First row of each deck NaN (q1, q2). q6 unknown -> NaN, and it does not count as the previous row of deck 100.
TOY_EXPECTED = np.array([
    [NAN, 0, 0, NAN],                 # q1
    [NAN, 0, 0, NAN],                 # q2
    [1.0, 1, 1, 0],                   # q3
    [0.0, 1, 1, 0],                   # q4
    [1.0, 2, 1, 0],                   # q5
    [NAN, NAN, NAN, NAN],             # q6 card 5 not in the side table
    [0.1, 0, 0, 1],                   # q7
    [0.9, 0, 0, 1],                   # q8
    [0.91, 0, 0, 0],                  # q9
    [0.919, 0, 0, 1],                 # q10
    [0.19, 0, 0, 1],                  # q11
    [0.271, 0, 1, 0],                 # q12
], dtype=float)


def test_toy_hand_values():
    stream = _toy_stream()
    assert list(stream.index) == list(range(1, 13))
    out = X._deckrecent(stream, _SIDE, None)
    assert list(out.columns) == X.DECK_COLS and out.index.equals(stream.index)
    np.testing.assert_allclose(out.to_numpy(), TOY_EXPECTED, rtol=1e-12, atol=1e-12, equal_nan=True)


def test_no_side_table_all_nan():
    out = X._deckrecent(_toy_stream(), None, None)
    assert out.shape == (12, 4) and out.isna().all().all()


def test_toy_past_only():
    X.assert_past_only(lambda s, c, d: X._deckrecent(s, _SIDE, d), _toy_stream())


def test_leak_helper_passes_side_table():
    """assert_past_only must hand the cards side table to the group, else the note/deck features are untested."""
    seen = []

    def spy(stream, cards, decks):
        seen.append(cards is not None)
        return X._deckrecent(stream, cards, decks)
    X.assert_past_only(spy, _toy_stream(), _SIDE, None)
    assert seen and all(seen)


def test_leak_helper_catches_current_row_leak():
    def leaky(stream, cards, decks):
        out = X._deckrecent(stream, _SIDE, decks)
        out["peek_next_y"] = stream["y"].shift(-1).to_numpy(float)
        return out
    with pytest.raises(AssertionError):
        X.assert_past_only(leaky, _toy_stream())


def test_toy_row_t_outcome_independent():
    """Flipping row t's rating (its y and its duration) must not change row t's features, for every row."""
    raw = _raw_toy()
    base = X._deckrecent(R.review_stream(raw, X.MAX_CARD_REVIEWS), _SIDE, None)
    for pos in range(len(raw)):
        r2 = raw.copy()
        r2.loc[pos, "rating"] = 1 if r2.loc[pos, "rating"] >= 2 else 3
        r2.loc[pos, "duration"] = r2.loc[pos, "duration"] + 5555
        out = X._deckrecent(R.review_stream(r2, X.MAX_CARD_REVIEWS), _SIDE, None)
        np.testing.assert_array_equal(base.iloc[pos].to_numpy(), out.iloc[pos].to_numpy(),
                                      err_msg=f"row {pos + 1} changed when its own outcome changed")


def test_toy_positive_control_earlier_outcome_moves_later_row():
    """Flipping q1's outcome must change q10's deck_ewm20 (same deck, later)."""
    raw = _raw_toy()
    base = X._deckrecent(R.review_stream(raw, X.MAX_CARD_REVIEWS), _SIDE, None)
    r2 = raw.copy()
    r2.loc[0, "rating"] = 1
    out = X._deckrecent(R.review_stream(r2, X.MAX_CARD_REVIEWS), _SIDE, None)
    assert base.loc[10, "deck_ewm20"] != out.loc[10, "deck_ewm20"]


def _load_8002():
    raw = pd.read_parquet(DATA / "revlogs" / "user_id=8002" / "data.parquet")
    cards = pd.read_parquet(DATA / "cards" / "user_id=8002" / "data.parquet")
    return R.review_stream(raw, X.MAX_CARD_REVIEWS), cards


def _brute(stream, cards):
    """Sequential dict-based reference, independent of the group's cumcount / EWM kernel code."""
    side = {int(c): (int(n), int(d)) for c, n, d in zip(cards["card_id"], cards["note_id"], cards["deck_id"])
            if pd.notna(n) and pd.notna(d)}
    ewm, first_day, last_day = {}, {}, {}
    new_today, note_today, card_today = {}, {}, {}
    out = []
    for c, day, y, first in zip(stream["card_id"].astype(int), stream["day_offset"].astype(int),
                                stream["y"].astype(int), stream["is_first"].astype(bool)):
        if c not in side:
            out.append([NAN] * 4)
            continue
        note, deck = side[c]
        e = ewm.get(deck, NAN)
        ds = (day - last_day[deck]) if deck in last_day else NAN
        nt = note_today.get((note, day), 0) - card_today.get((c, day), 0)
        nw = new_today.get((deck, day), 0)
        out.append([e, nw, nt, ds])
        ewm[deck] = y if deck not in ewm else 0.1 * y + 0.9 * ewm[deck]
        last_day[deck] = day
        note_today[(note, day)] = note_today.get((note, day), 0) + 1
        card_today[(c, day)] = card_today.get((c, day), 0) + 1
        if first:
            new_today[(deck, day)] = new_today.get((deck, day), 0) + 1
    return np.array(out, dtype=float)


def test_toy_matches_brute_force():
    stream = _toy_stream()
    np.testing.assert_allclose(X._deckrecent(stream, _SIDE, None).to_numpy(), _brute(stream, _SIDE),
                               rtol=1e-12, equal_nan=True)


def test_real_user_8002_past_only_with_cards():
    stream, cards = _load_8002()
    X.assert_past_only(X._deckrecent, stream, cards, None)


def test_real_user_8002_matches_brute_force_and_row_t_independent():
    stream, cards = _load_8002()
    base = X._deckrecent(stream, cards, None)
    np.testing.assert_allclose(base.to_numpy(), _brute(stream, cards), rtol=1e-10, equal_nan=True)
    labels = list(stream.index)
    rng = np.random.default_rng(0)
    for pos in sorted(rng.choice(len(labels), size=25, replace=False)):
        th = labels[pos]
        s2 = stream.copy()
        s2.loc[th, "rating"] = s2.loc[th, "rating"] % 4 + 1
        s2.loc[th, "y"] = int(s2.loc[th, "rating"] >= 2)
        s2.loc[th, "duration"] = s2.loc[th, "duration"] + 999
        out = X._deckrecent(s2, cards, None)
        np.testing.assert_array_equal(base.loc[th].to_numpy(), out.loc[th].to_numpy(),
                                      err_msg=f"review_th {th} changed when its own outcome changed")


def test_earlier_group_keys_unchanged():
    assert X.group_code_hash("ratios") == RATIOS_HASH_AT_3E79318
    assert X.group_code_hash("carddepth") == CARDDEPTH_HASH_AT_C07A987
    assert X.group_code_hash("tod") == TOD_HASH_AT_E046CBE


def test_8002_nan_shares_and_ranges(capsys):
    stream, cards = _load_8002()
    out = X._deckrecent(stream, cards, None)
    known = stream["card_id"].isin(cards["card_id"]).to_numpy()
    unknown = int((~known).sum())
    with capsys.disabled():
        print(f"\nuser 8002 rows={len(out)} card missing from side table={unknown}")
        for c in X.DECK_COLS:
            print(f"  {c}: NaN={int(out[c].isna().sum())} ({out[c].isna().mean():.4f}) "
                  f"min={out[c].min():.4f} max={out[c].max():.4f} mean={out[c].mean():.4f}")
    assert out.loc[~known].isna().all().all()                       # unknown cards: all NaN
    assert (out.loc[known, "deck_new_today"] >= 0).all() and (out.loc[known, "note_reviews_today"] >= 0).all()
    ew = out.loc[known, "deck_ewm20"].dropna()
    assert ((ew >= 0) & (ew <= 1)).all()                            # EWM of 0/1 values stays in [0, 1]
    assert (out.loc[known, "deck_days_since"].dropna() >= 0).all()


@pytest.mark.skipif(not (DATA / "revlogs" / "user_id=2060" / "data.parquet").is_file(),
                    reason="local data for user 2060 not present")
def test_timing_longest_train_user_2060(tmp_path):
    # 2060 has the most revlog rows (587,551) among local train users 2001-2300 (pyarrow metadata)
    t0 = time.perf_counter()
    X.user_group_table(2060, "deckrecent", data_dir=DATA, cache_dir=tmp_path / "cache")
    elapsed = time.perf_counter() - t0
    print(f"\nuser 2060 deckrecent user_group_table (cold cache dir): {elapsed:.2f}s")
    assert elapsed < 10.0
