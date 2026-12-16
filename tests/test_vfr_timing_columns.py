"""Columnar VFR checks must agree with the row-based replay contract."""
import pyarrow as pa
import pytest

from legamer.dataset.replay import _ArrowRows, _validate_vfr_timing


@pytest.mark.parametrize('column,value', [
    ('capture_ns', 10_000), ('pts', 0), ('time_base_num', 0), ('time_base_den', 20),
])
def test_vfr_columns_reject_same_corruption_across_chunks(column, value):
    good = [
        dict(capture_ns=10_000, pts=0, time_base_num=1, time_base_den=1_000_000),
        dict(capture_ns=60_010_001, pts=60_000, time_base_num=1, time_base_den=1_000_000),
    ]
    _validate_vfr_timing(_ArrowRows(pa.concat_tables([pa.Table.from_pylist([r]) for r in good])))
    rows = [good[0], dict(good[1], **{column: value})]
    bad = pa.concat_tables([pa.Table.from_pylist([r]) for r in rows])
    for representation in (rows, _ArrowRows(bad)):
        with pytest.raises(ValueError, match='VFR index/capture timestamp mismatch'):
            _validate_vfr_timing(representation)


def test_vfr_columns_preserve_python_integer_arithmetic():
    lo, hi = -2**63, 2**63-1
    rows = [
        dict(capture_ns=lo, pts=0, time_base_num=1, time_base_den=1_000_000),
        dict(capture_ns=hi, pts=(hi-lo)//1000, time_base_num=1, time_base_den=1_000_000),
    ]
    _validate_vfr_timing(rows)
    _validate_vfr_timing(_ArrowRows(pa.Table.from_pylist(rows)))
