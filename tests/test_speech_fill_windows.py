import random
import pytest
from legamer.dataset.speech_fill_windows import FillPolicy, plan_windows

NS = 1_000_000_000

def cov(end, eid="e"):
    return [{"episode_id": eid, "start_ns": 0, "end_ns": end}]

def test_default_60_seconds_four_stable_and_seeded():
    a = plan_windows(cov(60*NS), [], "s", 1)
    assert len(a) == 4 and a == plan_windows(cov(60*NS), [], "s", 1)
    assert a != plan_windows(cov(60*NS), [], "s", 2)
    assert all(2*NS <= x["end_ns"]-x["start_ns"] <= 5*NS for x in a)
    assert sum(x["end_ns"]-x["start_ns"] for x in a) <= 15*NS

def test_short_boundaries_and_multiple_gaps():
    assert len(plan_windows(cov(20*NS), [], "s", 1)) == 2
    assert plan_windows(cov(19*NS), [], "s", 1) == []
    rows = plan_windows([{"episode_id":"a","start_ns":0,"end_ns":20*NS},
                         {"episode_id":"b","start_ns":40*NS,"end_ns":60*NS}], [], "s", 1)
    assert {r["gap_start_ns"] for r in rows} == {0, 40*NS}

def test_blocked_excluded_and_tiny_hole_has_no_piece():
    rows = plan_windows(cov(60*NS), [(25*NS, 27*NS)], "s", 1)
    assert all(not (x["start_ns"] < 27*NS and x["end_ns"] > 25*NS) for x in rows)
    rows = plan_windows([{"episode_id":"a","start_ns":0,"end_ns":30*NS},
                         {"episode_id":"b","start_ns":30*NS+50_000_000,"end_ns":60*NS}], [], "s", 1)
    assert rows and all(not (30*NS <= p["start_ns"] < 30*NS+50_000_000) for r in rows for p in r["pieces"])

def test_large_hole_splits_and_malformed_rejected():
    rows = plan_windows([{"episode_id":"a","start_ns":0,"end_ns":30*NS},
                         {"episode_id":"b","start_ns":31*NS,"end_ns":61*NS}], [], "s", 1)
    assert {r["gap_start_ns"] for r in rows} == {0, 31*NS}
    with pytest.raises(ValueError):
        plan_windows([{"episode_id":"a","start_ns":0,"end_ns":2*NS}, {"episode_id":"b","start_ns":NS,"end_ns":3*NS}], [], "s", 1)

def test_exclusions_cross_recording_pieces_and_block_gap_join():
    ms = 1_000_000
    coverage = [
        dict(episode_id=name, start_ns=start * ms, end_ns=end * ms)
        for name, start, end in [('a', 0, 30_000), ('b', 30_050, 60_000),
                                 ('c', 60_050, 90_000), ('d', 90_050, 120_000)]
    ]
    blocked = [(start * ms, end * ms) for start, end in
               [(120_000, 121_000), (60_020, 60_030), (25_000, 32_000), (30_000, 34_000)]]
    rows = plan_windows(list(reversed(coverage)), blocked, 'split', 19)
    assert {(row['gap_start_ns'], row['gap_end_ns']) for row in rows} == {
        (0, 25_000 * ms), (34_000 * ms, 60_000 * ms), (60_050 * ms, 120_000 * ms),
    }
    bounds = {piece['episode_id']: (piece['start_ns'], piece['end_ns']) for piece in coverage}
    for row in rows:
        for piece in row['pieces']:
            start, end = bounds[piece['episode_id']]
            assert start <= piece['start_ns'] < piece['end_ns'] <= end
            assert all(piece['end_ns'] <= lo or hi <= piece['start_ns'] for lo, hi in blocked)


def test_no_global_rng_mutation():
    random.seed(123); before = random.getstate()
    plan_windows(cov(60*NS), [], "s", 1)
    assert random.getstate() == before

def test_geometry_bounds_and_exact_fraction_cap_across_lengths_and_seeds():
    for seconds in (20, 21, 30, 60, 3600):
        for seed in (0, 19, 77):
            rows = plan_windows(cov(seconds*NS), [], "geometry", seed)
            assert rows
            assert sum(r["end_ns"]-r["start_ns"] for r in rows) <= seconds*NS//4
            assert 3*NS <= rows[0]["start_ns"] <= 6*NS
            assert 3*NS <= seconds*NS-rows[-1]["end_ns"] <= 6*NS
            for left, right in zip(rows, rows[1:]):
                assert 8*NS <= right["start_ns"]-left["end_ns"] <= 15*NS
            assert all(2*NS <= r["end_ns"]-r["start_ns"] <= 5*NS for r in rows)
