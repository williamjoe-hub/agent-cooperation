"""Use an extra joint route only where the original plan misses its last order."""
from coord import connect
from dynamics import step


def improve(k, state, plan, extra):
    if not extra or not plan:
        return plan
    quota = max(len(row[1]) for row in extra)
    z = state
    count = 0
    for a, b in plan[:400]:
        z, reward = step(k, z, a, b)
        count += reward
    if count >= quota:
        return plan
    new = connect(k, state, extra)
    # Every extra route is trimmed exactly to its final delivery.
    return new if new and len(new) <= 400 else plan
