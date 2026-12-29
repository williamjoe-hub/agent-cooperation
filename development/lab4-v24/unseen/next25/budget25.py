"""Group temporary planning allocations in one batch and charge cleanup to that batch."""
import gc

def call(batch,agent,observations):
    saved=gc.get_threshold()
    if not saved[0] or not gc.isenabled():return batch(agent,observations)
    # More room for ephemeral beam nodes. Preserve any larger caller limit.
    gc.set_threshold(max(24000,saved[0]),saved[1],saved[2])
    try:
        return batch(agent,observations)
    finally:
        try:
            # Keep collection in the decision being timed. Do not leave the next
            # caller with the old threshold and an over-full young generation.
            a,b,c=gc.get_count()
            if a>=max(1,saved[0]//3):
                generation=0 if b<saved[1] else 1 if c<saved[2] else 2
                gc.collect(generation)
        finally:
            gc.set_threshold(*saved)

