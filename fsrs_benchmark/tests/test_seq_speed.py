"""Tests for seq/speed.py (Task 6): the live features against events.events_from_raw on user 8002, the stream filter
rules, the timing loop, and the speed CLI. Real data: local user 8002 only (a 400-row prefix for timing)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fsrs_benchmark.srsb.seq import events as E
from fsrs_benchmark.srsb.seq import model_a as A
from fsrs_benchmark.srsb.seq import run as RUN
from fsrs_benchmark.srsb.seq import speed as S

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "anki10k"
needs_data = pytest.mark.skipif(not (DATA / "revlogs" / "user_id=8002").exists(),
                                reason="local anki10k data for user 8002 not present")


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return tmp_path_factory.mktemp("seq_cache_speed")


def test_filter_rules_and_first_flag_on_synthetic_rows():
    lf = S.LiveFeatures(max_card_reviews=3)
    # (card_id, rating, elapsed_days, day_offset, state, duration ms, elapsed_seconds)
    first = (7, 3, 0, 0, 0, 5000, -1)            # negative elapsed seconds on a first review
    assert lf.accept(first)
    assert not lf.accept((7, 0, 0, 0, 0, 5000, -1))            # rating 0 is dropped
    pre = lf.pre_row(first)
    assert pre[2] == 1.0 and pre[0] == 0.0 and pre[1] == 0.0 and np.isfinite(pre).all()
    lf.post_row(first)
    again = (7, 4, 0, 0, 2, 0, 86400)            # same day, one day after the first review in seconds
    pre = lf.pre_row(again)
    assert pre[2] == 0.0 and pre[3] == 1.0       # not first, elapsed_days 0 means same day
    assert pre[0] == pytest.approx(np.log1p(1.0))            # 86400 s = one day
    assert pre[4 + 2] == 1.0 and pre[4:9].sum() == 1.0      # state 2, one-hot
    post = lf.post_row(again)
    assert post[3] == 1.0 and post[4] == 1.0 and post[5] == pytest.approx(0.0)  # duration 0 -> log 0
    # the cap: card 7 has 2 kept reviews; max is 3, so one more is kept, then the cap stops it
    assert lf.accept((7, 2, 0, 0, 0, 1000, 1000))
    lf.post_row((7, 2, 0, 0, 0, 1000, 1000))
    assert not lf.accept((7, 2, 0, 0, 0, 1000, 1000))
    # a capped duration: 60 s or more sets the flag and log(1 + 60)
    long_row = (9, 1, 0, 0, 0, 90000, 0)
    out = lf.post_row(long_row)
    assert out[6] == 1.0 and out[5] == pytest.approx(np.log1p(60.0)) and out[0] == 1.0


@needs_data
def test_live_features_match_events_on_user_8002(cache):
    ev = E.user_events(8002, DATA, cache)
    raw = pd.read_parquet(DATA / "revlogs" / "user_id=8002")
    cfg, _ = E._ctx(DATA)
    lf = S.LiveFeatures(cfg.max_seq_len * 2)
    pre, post = [], []
    for row in S.rows_from_raw(raw):
        if not lf.accept(row):
            continue
        pre.append(lf.pre_row(row))
        post.append(lf.post_row(row))
    assert len(pre) == len(ev["y"])
    assert np.allclose(np.stack(pre), ev["pre"], rtol=0, atol=1e-6)
    assert np.allclose(np.stack(post), ev["post"], rtol=0, atol=1e-6)


@needs_data
def test_time_per_review_is_positive_and_finite(cache):
    raw = pd.read_parquet(DATA / "revlogs" / "user_id=8002").iloc[:400]
    rows = S.rows_from_raw(raw)
    model = A.StreamModel(64, 16, 0, 64)
    ms = S.time_per_review(model, rows, max_card_reviews=128, n_cards=raw["card_id"].nunique(), n_warm=50)
    assert np.isfinite(ms) and ms > 0
    assert ms < 100.0                            # sanity only: a small model is far below this


@needs_data
def test_speed_cli_prints_params_and_ms(tmp_path, capsys):
    model = RUN.build_model("a", "S", {})
    path = tmp_path / "m.pt"
    RUN.save_model(model, path, {"kind": "a", "size": "S", "switches": {}})
    rc = S.main(["--model_path", str(path), "--users", "8002", "--data", str(DATA),
                 "--max_rows", "400", "--n_warm", "50"])
    assert rc == 0
    out = capsys.readouterr().out
    assert f"{RUN.n_params(model)} params" in out
    assert "ms/review" in out and "user 8002" in out


def test_speed_cli_refuses_leak_users(tmp_path):
    model = RUN.build_model("b", "S", {})
    path = tmp_path / "m.pt"
    RUN.save_model(model, path, {"kind": "b", "size": "S", "switches": {}})
    with pytest.raises(ValueError):
        S.main(["--model_path", str(path), "--users", "1500", "--data", str(tmp_path)])
