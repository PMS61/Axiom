"""Parallel cache builder: same arrays as serial user_events, refuses forbidden users, reports failures."""
from pathlib import Path

import numpy as np
import pytest

from fsrs_benchmark.srsb.seq import build_cache as B
from fsrs_benchmark.srsb.seq import events as E

DATA = Path("data/anki10k")
USERS = [2308, 2188]
pytestmark = pytest.mark.skipif(not all((DATA / "revlogs" / f"user_id={u}").exists() for u in USERS),
                                reason="local users not on disk")


def test_parallel_build_matches_serial(tmp_path):
    res = B.build(USERS, DATA, tmp_path / "par", workers=2, log=lambda s: None)
    assert res["built"] == sorted(USERS) and res["failed"] == {}
    for u in USERS:
        assert (tmp_path / "par" / f"u{u}.npz").exists()
        par = E.user_events(u, DATA, tmp_path / "par")      # cache hit
        ser = E.user_events(u, DATA, None)                   # fresh, no cache
        assert set(par) == set(ser)
        for k in ser:
            np.testing.assert_array_equal(par[k], ser[k], err_msg=k)


def test_refuses_test_and_final_users(tmp_path):
    with pytest.raises(ValueError):
        B.build([5], DATA, tmp_path, workers=1)
    with pytest.raises(ValueError):
        B.build([9001], DATA, tmp_path, workers=1)
    assert not any(tmp_path.glob("*.npz"))


def test_missing_user_is_reported_not_fatal(tmp_path):
    res = B.build([2308, 8999], tmp_path / "nodata", tmp_path / "c", workers=1, log=lambda s: None)
    assert sorted(res["failed"]) == [2308, 8999] and res["built"] == []


def test_has_cache_and_run_skips_raw_data(tmp_path):
    """After a build, run.py needs no raw data for cached users: a data dir without revlogs still works."""
    import shutil
    cache = tmp_path / "c"
    B.build([2308], DATA, cache, workers=1, log=lambda s: None)
    assert E.has_cache(2308, DATA, cache)
    assert not E.has_cache(2188, DATA, cache)
    assert not E.has_cache(2308, DATA, None)
    with pytest.raises(ValueError):
        E.has_cache(10, DATA, cache)
    # a stale meta (different data dir) is not a hit
    assert not E.has_cache(2308, tmp_path / "other", cache)


def test_cli_skips_cached_users_without_raw_data(tmp_path, capsys):
    """A second CLI run over an already-built cache needs no raw data and builds nothing."""
    import shutil
    d = tmp_path / "d"
    (d / "revlogs").mkdir(parents=True)
    shutil.copytree(DATA / "revlogs" / "user_id=2308", d / "revlogs" / "user_id=2308")
    assert B.main(["--users", "2308", "--data", str(d), "--cache_dir", str(tmp_path / "c"), "--workers", "1"]) == 0
    shutil.rmtree(d / "revlogs" / "user_id=2308")
    assert B.main(["--users", "2308", "--data", str(d), "--cache_dir", str(tmp_path / "c"), "--workers", "1"]) == 0
    assert "1 users already cached, 0 to build" in capsys.readouterr().out
