"""Shared action deadline arithmetic and deterministic latency replay."""
from collections import deque
from dataclasses import dataclass

from .frame_stack import FRAME_PERIOD_NS


LIVE_LEAD_MS = 15
OBSERVATION_DEADMAN_MS = 400


def resolve_plan_lead_ms(timing_policy, plan_lead_ms):
    if timing_policy not in ('strict', 'live_suffix'):
        raise ValueError('unknown timing policy')
    if plan_lead_ms is None:
        return 35 if timing_policy == 'strict' else LIVE_LEAD_MS
    if type(plan_lead_ms) is not int or not 0 < plan_lead_ms < 50:
        raise ValueError('plan_lead_ms must be integer1..49')
    return plan_lead_ms


def first_due_index(anchor_ns, now_ns, lead_ns):
    return max(0, (now_ns + lead_ns - anchor_ns + FRAME_PERIOD_NS - 1) // FRAME_PERIOD_NS)


@dataclass(frozen=True)
class LatencyReplay:
    """Fixed-duration replay, not a measured latency distribution.

    Busy time is model start to next read eligibility. Arrival time is model
    start to actuator eligibility check and can differ from model busy time.
    Forecast-ready time is the model's final first-slot check. When omitted,
    the fixed replay assumes no phase drift between that check and admission.
    """
    model_busy_ms: int
    actuator_arrival_ms: int
    plan_lead_ms: int = LIVE_LEAD_MS
    deadman_ms: int = OBSERVATION_DEADMAN_MS
    runtime_horizon: int | None = None
    forecast_ready_ms: int | None = None

    def __post_init__(self):
        if any(type(v) is not int or not 0 < v <= OBSERVATION_DEADMAN_MS
               for v in (self.model_busy_ms, self.actuator_arrival_ms)):
            raise ValueError('latency replay requires model busy and actuator arrival in 1..400ms')
        if self.forecast_ready_ms is not None and (
                type(self.forecast_ready_ms) is not int
                or not 0 <= self.forecast_ready_ms <= min(self.model_busy_ms, self.actuator_arrival_ms)):
            raise ValueError('forecast-ready time must be between model start and both model busy and actuator arrival times')
        object.__setattr__(self, 'plan_lead_ms', resolve_plan_lead_ms('live_suffix', self.plan_lead_ms))
        if type(self.deadman_ms) is not int or self.deadman_ms <= 0:
            raise ValueError('positive replay observation age limit required')
        if self.runtime_horizon is not None and (type(self.runtime_horizon) is not int or not 1 <= self.runtime_horizon <= 8):
            raise ValueError('replay runtime horizon must be in 1..8')

    def select(self, observations, horizon):
        """Yield consumed tick and first eligible action, keeping dropped plans as context."""
        for tick, _, _, phase, _ in self.arrivals(observations, horizon):
            yield tick, phase

    def execution_windows(self, observations, horizon, *, motion_for_tick=None):
        """Return each consumed observation's [first, stop) action slots.

        Dropped proposals keep the preceding queue. The live executor ticks
        old due actions before an accepted replacement, so ties survive.
        With recorded proxy motions, replay also rejects a new suffix with XY
        motion when old queued movement changed the observed cursor/carry.
        Other actuator admission checks are outside this replay.
        """
        return self.windows_for_arrivals(self.arrivals(observations, horizon), horizon,
                                         motion_for_tick=motion_for_tick)

    def windows_for_arrivals(self, arrivals, horizon, *, motion_for_tick=None):
        """Apply actuator admission and replacement to the selected reads."""
        if motion_for_tick is not None:
            arrivals = self._admit_motion(arrivals, horizon, motion_for_tick)
        arrivals = list(arrivals)
        cutoff = None
        for index in range(len(arrivals) - 1, -1, -1):
            tick, anchor, arrival, first, boundary = arrivals[index]
            stop = horizon
            if cutoff is not None:
                # Execution rounds the anchor up to a whole millisecond.
                cutoff_ms = cutoff // 1_000_000
                stop = min(horizon, max(first, (cutoff_ms * 1_000_000 - anchor) // FRAME_PERIOD_NS + 1))
            arrivals[index] = (tick, first, stop)
            if first < horizon:
                cutoff = arrival if cutoff is None else min(cutoff, arrival)
            if boundary:
                cutoff = anchor - 1 if cutoff is None else min(cutoff, anchor - 1)
        return arrivals

    @staticmethod
    def _admit_motion(arrivals, horizon, motion_for_tick):
        from .action_v2 import quantize_motion

        # The origin cancels in stamp comparisons. History covers observations
        # older than an earlier receipt when actuator delay exceeds model busy time.
        initial = (0, 0, 0., 0.)
        current = observed = initial
        history = deque()
        pending = deque()
        for tick, anchor, arrival, first, boundary in arrivals:
            if boundary:
                current = observed = initial
                history.clear()
                pending.clear()
            while pending and pending[0][0] <= arrival:
                due, motion = pending.popleft()
                delta, carry = quantize_motion(motion, current[2:])
                current = (current[0] + delta[0], current[1] + delta[1], *carry)
                history.append((due, current))
            while history and history[0][0] <= anchor:
                _, observed = history.popleft()
            if first < horizon:
                motions = [(slot, xy) for slot, xy in enumerate(motion_for_tick(tick))
                           if slot >= first and xy != (0., 0.)]
                if motions and current != observed:
                    first = horizon  # An admission drop leaves the old queue intact.
                else:
                    rounded_anchor = ((anchor + 999_999) // 1_000_000) * 1_000_000
                    pending = deque((rounded_anchor + slot * FRAME_PERIOD_NS, xy) for slot, xy in motions)
            yield tick, anchor, arrival, first, boundary

    def arrivals(self, observations, horizon, *, unavailable_ticks=()):
        """Select latest publications, then skip reads with unavailable state."""
        unavailable_ticks = frozenset(unavailable_ticks)
        if self.runtime_horizon is not None and horizon != self.runtime_horizon:
            raise ValueError('training horizon differs from replay runtime horizon')
        lead = self.plan_lead_ms * 1_000_000
        deadman = self.deadman_ms * 1_000_000
        busy = self.model_busy_ms * 1_000_000
        transit = self.actuator_arrival_ms * 1_000_000
        ready = None if self.forecast_ready_ms is None else self.forecast_ready_ms * 1_000_000
        free = 0
        has_observation = state_gap = False
        index = 0
        while index < len(observations):
            tick, available, capture, boundary = observations[index]
            start = available if boundary else max(free, available)
            while index + 1 < len(observations):
                next_tick, next_available, next_capture, next_boundary = observations[index + 1]
                if next_boundary or next_available > start:
                    break
                index += 1
                tick, available, capture = next_tick, next_available, next_capture
            index += 1
            if tick in unavailable_ticks:
                # The live model marks the publication seen without forecasting.
                state_gap = has_observation
                free = start
                continue
            arrival = start + transit
            phase = first_due_index(available, arrival, lead)
            stale = arrival - capture >= deadman
            if ready is not None and phase < horizon and phase != first_due_index(available, start + ready, lead):
                phase = horizon  # Runtime discards the whole forecast when its first slot changed.
            yield tick, available, arrival, horizon if stale else min(phase, horizon), boundary or state_gap
            has_observation, state_gap = True, False
            free = start + busy
