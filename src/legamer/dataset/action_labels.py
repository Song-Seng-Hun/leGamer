"""Decode supervised Action payloads from recorded signal rows."""
from ..core.action import decode_label
from ..core.action_registry import ACTION_WIRE_FORMAT


def decode_training_label(payload, action_format):
    if action_format != ACTION_WIRE_FORMAT:
        raise ValueError('training labels require Action format')
    if not isinstance(payload, str) or not payload:
        raise ValueError('supervised action label requires JSON text')
    return decode_label(payload)
