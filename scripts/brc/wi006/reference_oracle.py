"""Independent WI006 mathematical oracle. The Rust crate is canonical.

This pure synthetic recurrence has no model, filesystem, network, process or GPU
interfaces. It is NOT a Qwen/Gated DeltaNet/attention implementation.
"""
from __future__ import annotations

from math import isfinite


def evaluate(token, passes, gate=None, previous=None):
    """Return (logits, pass_outputs, next_state) by closed-form projection math.

    None disables controller; 0.0 activates a zero controller. previous
    contains one four-scalar history tuple per pass (not cross-pass state).
    """
    if type(passes) is not int or not 1 <= passes <= 3:
        raise ValueError("pass count outside 1..3")
    if len(token) != 2 or any(not isfinite(v) for v in token):
        raise ValueError("invalid synthetic token")
    if gate is not None and not isfinite(gate):
        raise ValueError("invalid gate")
    if previous is not None and (
        len(previous) != passes
        or any(len(s) != 4 or not all(isfinite(v) for v in s) for s in previous)
    ):
        raise ValueError("incomplete or invalid previous-pass states")

    h = (token[0] + 1.0, token[1] - 1.0)
    message = (0.0, 0.0)
    outputs, states = [], []
    for k in range(passes):
        local = previous[k] if previous is not None else (0.0, 0.0, 0.0, 0.0)
        g = (0.0, 0.0) if gate is None else (gate * message[0], gate * message[1])
        a, b = h[0] + g[0], h[1] + g[1]
        bonus = sum(local) / 8.0
        out = (a + b + bonus, a - b + bonus)
        outputs.append(out)
        states.append((out[0], out[1], out[0] + 0.25, out[1] - 0.25))
        message = out
    last = outputs[-1]
    return (h[0] + last[0], h[1] + last[1]), tuple(outputs), tuple(states)


def evaluate_sequence(tokens, passes, gate=None):
    previous = None
    out = []
    for token in tokens:
        result, _, previous = evaluate(token, passes, gate, previous)
        out.append(result)
    return tuple(out)


def independent_single_pass(token):
    a = token[0] + 1.0
    b = token[1] - 1.0
    return (2 * a + b, a)
