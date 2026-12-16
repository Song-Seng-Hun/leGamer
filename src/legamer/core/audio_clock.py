"""Integer conversions between a PCM sample index and its host clock."""

NS_PER_SECOND = 1_000_000_000


def sample_index_at(timestamp_ns, origin_ns, sample_rate):
    """Floor to a sample index, with time before the first sample clamped to zero."""
    return max(0, (timestamp_ns - origin_ns) * sample_rate // NS_PER_SECOND)


def sample_timestamp_ns(sample_index, origin_ns, sample_rate):
    """Floor a sample's offset to nanoseconds on the same host clock."""
    return origin_ns + sample_index * NS_PER_SECOND // sample_rate
