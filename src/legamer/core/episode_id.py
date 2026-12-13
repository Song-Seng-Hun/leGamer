"""Episode identifiers that can be embedded in dataset filenames."""
import re


def validate_episode_id(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', value):
        raise ValueError('unsafe episode ID')
    return value
