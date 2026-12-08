"""Autonomous-by-default instruction slot with mid-task override and auto-release.

Torch/PyQt-free runtime state holder:
- Default state is IDLE (empty goal text) so System 1 keeps playing autonomously.
- External instructions (`user` > `sys2` > `self`) override immediately with source tags.
- Explicit completion or TTL expiration clears the slot back to IDLE without stalling.
"""
from dataclasses import dataclass

SOURCE_PRIORITY = {'self': 1, 'sys2': 2, 'user': 3}
SOURCE_TAG = {'self': '[SELF]', 'sys2': '[SYS2]', 'user': '[USER]'}


@dataclass(frozen=True)
class ActiveInstruction:
    text: str
    source: str
    issued_ns: int
    expires_ns: int | None = None

    def formatted(self):
        from ..core.deployment import format_goal
        return format_goal(self.text,self.source)[0]


class InstructionSlot:
    """Single-slot non-blocking instruction buffer for Autonomous + Override System 1."""

    def __init__(self, *, default_ttl_ns=15_000_000_000):
        if default_ttl_ns is not None and (type(default_ttl_ns) is not int or default_ttl_ns <= 0):
            raise ValueError('default_ttl_ns must be None or a positive integer')
        self.default_ttl_ns = default_ttl_ns
        self._active: ActiveInstruction | None = None
        self.version=0

    @property
    def active(self):
        return self._active

    @property
    def is_autonomous(self):
        return self._active is None

    def inject(self, text, *, source='sys2', now_ns, ttl_ns='default'):
        """Inject an instruction if its priority is >= the currently active instruction."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError('instruction text must be a non-empty string')
        if source not in SOURCE_PRIORITY:
            raise ValueError(f'unknown instruction source: {source}')
        if type(now_ns) is not int or now_ns < 0:
            raise ValueError('now_ns must be a non-negative integer')
        self.poll(now_ns)
        if self._active is not None and SOURCE_PRIORITY[source] < SOURCE_PRIORITY[self._active.source]:
            return False
        effective_ttl = self.default_ttl_ns if ttl_ns == 'default' else ttl_ns
        if effective_ttl is not None and (type(effective_ttl) is not int or effective_ttl <= 0):
            raise ValueError('ttl_ns must be None or a positive integer')
        expires = None if effective_ttl is None else now_ns + effective_ttl
        from ..core.deployment import format_goal
        formatted,_=format_goal(text,source)
        self._active = ActiveInstruction(text=formatted.split("]",1)[1].strip(), source=source, issued_ns=now_ns, expires_ns=expires)
        self.version+=1
        return True

    def set_user(self,text,*,ttl_s=15.,now_ns=None):
        """Live voice/user entry; preserve the existing priority and expiry owner."""
        import math,time
        if not math.isfinite(ttl_s) or ttl_s<=0:raise ValueError('positive TTL required')
        return self.inject(text,source='user',now_ns=time.monotonic_ns() if now_ns is None else now_ns,ttl_ns=max(1,round(ttl_s*1e9)))

    def complete(self):
        """Release the current instruction and return to autonomous IDLE mode."""
        was_active = self._active is not None
        self._active = None
        if was_active:self.version+=1
        return was_active

    def poll(self, now_ns):
        """Expire elapsed instructions and return the current goal_text ('' when autonomous)."""
        if type(now_ns) is not int or now_ns < 0:
            raise ValueError('now_ns must be a non-negative integer')
        if self._active is not None and self._active.expires_ns is not None and now_ns >= self._active.expires_ns:
            self._active = None
            self.version+=1
        return '' if self._active is None else self._active.formatted()

    def snapshot(self,now_ns):
        text=self.poll(now_ns)
        return dict(goal_text=text,goal_source=self._active.source if self._active else None,
                    instruction_version=self.version,instruction_expires_ns=self._active.expires_ns if self._active else None)
