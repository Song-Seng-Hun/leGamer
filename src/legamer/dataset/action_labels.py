"""Decode supervised action payloads from recorded signal rows."""

import json

from ..core.codec import ActionStep


def decode_training_label(payload, action_format):
    """Return the action step and its v2 metadata, if present."""
    if not isinstance(payload, str) or not payload:
        raise ValueError('supervised action label requires JSON text')
    if action_format == 'action-v2':
        from ..core.action_v2 import decode_label

        return decode_label(payload)
    if action_format != 'action-v1':
        raise ValueError('unknown training action format')

    obj = json.loads(payload)
    if not isinstance(obj, dict) or not isinstance(obj.get('commands'), list):
        raise ValueError('v1 action label requires a commands array')
    obj['commands'] = tuple(obj['commands'])
    return ActionStep(**obj), None
