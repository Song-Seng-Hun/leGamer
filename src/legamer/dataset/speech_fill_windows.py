"""Pure, deterministic planning of short speech-fill windows."""
from dataclasses import dataclass, asdict
import hashlib
import math
from fractions import Fraction
from typing import Any

MAX_NS = 2**63


@dataclass(frozen=True)
class FillPolicy:
    min_silence_ms: int = 20_000
    edge_min_ms: int = 3_000
    edge_max_ms: int = 6_000
    slot_min_ms: int = 2_000
    slot_max_ms: int = 5_000
    rest_min_ms: int = 8_000
    rest_max_ms: int = 15_000
    max_fill_fraction: float = 0.25
    coverage_join_ms: int = 100

    def __post_init__(self):
        ints = (self.min_silence_ms, self.edge_min_ms, self.edge_max_ms,
                self.slot_min_ms, self.slot_max_ms, self.rest_min_ms,
                self.rest_max_ms, self.coverage_join_ms)
        if any(type(v) is not int or v <= 0 for v in (self.min_silence_ms, self.slot_min_ms, self.rest_min_ms)):
            raise ValueError("required durations must be positive integers")
        if any(type(v) is not int or v < 0 for v in ints):
            raise ValueError("policy durations must be non-negative integers")
        if self.edge_min_ms > self.edge_max_ms or self.slot_min_ms > self.slot_max_ms or self.rest_min_ms > self.rest_max_ms:
            raise ValueError("policy bounds are reversed")
        if type(self.max_fill_fraction) not in (int, float) or not math.isfinite(self.max_fill_fraction) or not 0 <= self.max_fill_fraction <= 1:
            raise ValueError("max_fill_fraction must be in [0, 1]")


def _interval(item, names):
    try:
        a, b = item[names[0]], item[names[1]]
    except (KeyError, TypeError, IndexError):
        raise ValueError("invalid interval")
    if type(a) is not int or type(b) is not int or not (0 <= a < b < MAX_NS):
        raise ValueError("invalid interval bounds")
    return a, b


def _rng(seed, *parts):
    raw = repr((seed,) + parts).encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")


def _pick(seed, key, lo, hi):
    if hi < lo:
        raise ValueError("invalid random bounds")
    return lo + (_rng(seed, key) % (hi - lo + 1))


def _speech_cap(observed, fraction):
    f = Fraction(str(fraction))
    return observed * f.numerator // f.denominator


def _feasible(d, observed, n, p):
    cap = _speech_cap(observed, p.max_fill_fraction)
    lo = max(p.slot_min_ms * 1_000_000 * n, d - p.edge_max_ms * 2_000_000 - p.rest_max_ms * 1_000_000 * (n - 1))
    hi = min(p.slot_max_ms * 1_000_000 * n, cap, d - p.edge_min_ms * 2_000_000 - p.rest_min_ms * 1_000_000 * (n - 1))
    return lo <= hi


def _partition(total, bounds, seed, key):
    tail_lo = sum(lo for lo, _ in bounds)
    tail_hi = sum(hi for _, hi in bounds)
    if not bounds or not tail_lo <= total <= tail_hi:
        raise ValueError("partition does not fit")
    result = []
    remaining = total
    for i, (lo, hi) in enumerate(bounds):
        tail_lo -= lo
        tail_hi -= hi
        a, b = max(lo, remaining - tail_hi), min(hi, remaining - tail_lo)
        value = _pick(seed, (key, i), a, b)
        result.append(value); remaining -= value
    return result


def plan_windows(coverage, blocked, session_epoch, seed, policy=None):
    p = policy or FillPolicy()
    if type(session_epoch) is not str or not session_epoch:
        raise ValueError("session_epoch must be non-empty string")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    cov = []
    seen = set()
    for row in coverage:
        if not isinstance(row, dict) or "episode_id" not in row or type(row["episode_id"]) is not str or not row["episode_id"]:
            raise ValueError("invalid coverage row")
        a, b = _interval(row, ("start_ns", "end_ns"))
        if a < b and (a, b) in seen:
            raise ValueError("overlapping coverage")
        cov.append((a, b, row["episode_id"]))
        seen.add((a, b))
    cov.sort()
    for x, y in zip(cov, cov[1:]):
        if y[0] < x[1]:
            raise ValueError("overlapping coverage")
    bl = sorted(_interval(x, (0, 1)) for x in blocked)
    merged = []
    for a, b in bl:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    pieces = []
    block = 0
    for a, b, eid in cov:
        while block < len(merged) and merged[block][1] <= a:
            block += 1
        cur = a
        while block < len(merged) and merged[block][0] < b:
            x, y = merged[block]
            if x > cur:
                pieces.append((cur, x, eid))
            cur = y
            if cur >= b:
                break  # This exclusion can also cover the next recording piece.
            block += 1
        if cur < b:
            pieces.append((cur, b, eid))
    out = []
    join = p.coverage_join_ms * 1_000_000
    i = 0
    block = 0
    while i < len(pieces):
        cluster = [pieces[i]]; i += 1
        while i < len(pieces):
            left_end, right_start = cluster[-1][1], pieces[i][0]
            gap = right_start - left_end
            while block < len(merged) and merged[block][1] <= left_end:
                block += 1
            crosses_block = block < len(merged) and merged[block][0] < right_start
            if gap <= join and not crosses_block:
                cluster.append(pieces[i]); i += 1
            else: break
        start, end = cluster[0][0], cluster[-1][1]
        observed = sum(b-a for a,b,_ in cluster)
        d = end - start
        if observed < p.min_silence_ms * 1_000_000: continue
        max_n = min(d // (p.slot_min_ms * 1_000_000), _speech_cap(observed, p.max_fill_fraction) // (p.slot_min_ms * 1_000_000))
        n = next((k for k in range(1, max_n + 1) if _feasible(d, observed, k, p)), None)
        if n is None: continue
        ns = 1_000_000
        cap = _speech_cap(observed, p.max_fill_fraction)
        lo_t = max(p.slot_min_ms * ns * n, d - p.edge_max_ms * 2 * ns - p.rest_max_ms * ns * (n - 1))
        hi_t = min(p.slot_max_ms * ns * n, cap, d - p.edge_min_ms * 2 * ns - p.rest_min_ms * ns * (n - 1))
        policy_key = tuple(sorted(asdict(p).items()))
        target = _pick(seed, (session_epoch, start, end, policy_key, "total"), lo_t, hi_t)
        slots = _partition(target, [(p.slot_min_ms*ns, p.slot_max_ms*ns)]*n, seed, (session_epoch,start,"slots"))
        margins = _partition(d-target, [(p.edge_min_ms*ns,p.edge_max_ms*ns)]*2 + [(p.rest_min_ms*ns,p.rest_max_ms*ns)]*(n-1), seed, (session_epoch,start,"margins"))
        edges = margins[:2]; rests = margins[2:]
        pos = start + edges[0]
        first_piece = 0
        for k, dur in enumerate(slots):
            a, b = pos, pos + dur
            # Ordered, nonoverlapping coverage lets expired pieces stay skipped.
            while first_piece < len(cluster) and cluster[first_piece][1] <= a:
                first_piece += 1
            slot_pieces = []
            index = first_piece
            while index < len(cluster) and cluster[index][0] < b:
                x, y, eid = cluster[index]
                slot_pieces.append({"episode_id": eid, "start_ns": max(a, x), "end_ns": min(b, y)})
                index += 1
            cid = hashlib.sha256(repr((seed, session_epoch, start, end, k, a, b)).encode()).hexdigest()[:16]
            out.append({"candidate_id": cid, "session_epoch": session_epoch, "gap_start_ns": start, "gap_end_ns": end,
                        "start_ns": a, "end_ns": b, "pieces": slot_pieces})
            pos = b + (rests[k] if k < len(rests) else 0)
    return out
