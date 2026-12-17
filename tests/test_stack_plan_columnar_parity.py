"""Cold training plan checks against the original scalar frame selector."""

import numpy as np
import pyarrow as pa
import pytest

from legamer.core.frame_stack import FRAME_PERIOD_NS, FrameTimeIndex, select_frame_stack
from legamer.dataset.frame_stack_cache import (
    _FrameColumns, _MISSING, _ROW, _columnar_selections,
)


@pytest.mark.parametrize('latest', [False, True])
@pytest.mark.parametrize('publications', [False, True])
def test_columnar_plan_matches_duplicate_ids_and_future_capture(latest, publications):
    period = FRAME_PERIOD_NS
    times = np.array([2*period, 3*period, 4*period, 5*period, 6*period, 7*period], dtype=np.int64)
    table = pa.table({'frame_id':['a','a','a','future','b','b'],
                      'capture_ns':[x for x in (2*period,3*period,4*period,7*period,6*period,7*period)],
                      'available_ns':times,'target_version':['t']*6})
    rows = _FrameColumns(table)
    index = FrameTimeIndex.from_validated_rows('fixture',rows,times,np.zeros(len(times),dtype=np.intp))
    found = _columnar_selections(index,table,len(times),period,publications,latest)
    expected = bytearray()
    for i in range(len(times)):
        at = int(times[i]) if publications else (i+1)*period
        try:
            frames, requested, targets, pad = select_frame_stack(index,at,latest_tail=latest)
        except ValueError:
            expected.extend(_ROW.pack(_MISSING,0,0,0,0,0,0))
        else:
            expected.extend(_ROW.pack(*(row.frame_seq for row in frames), requested[0],targets[0],
                                      sum(flag<<j for j,flag in enumerate(pad))))
    assert found.tobytes() == expected
    index.times = times[[0, 2, 1, 3, 4, 5]]
    assert _columnar_selections(index,table,len(times),period,publications,latest) is None
