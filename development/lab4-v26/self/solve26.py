"""Compact completion tables with deterministic first-edge reconstruction."""
import numpy as np


def levels(order, ptr):
    """Yield progress groups in descending order and unroll their edge indices."""
    count = np.bincount(order)
    seq = np.argsort(order, kind='stable')
    offset = 0
    for length in count:
        if length:
            rows = seq[offset:offset + length]
            offset += length
            start = ptr[rows]
            size = ptr[rows + 1] - start
            valid = size != 0
            if not valid.all():
                rows, start, size = rows[valid], start[valid], size[valid]
            if len(rows):
                low = np.cumsum(size, dtype=np.int32) - size
                span = int(low[-1] + size[-1])
                index = np.arange(span, dtype=np.int32)
                index += np.repeat(start - low, size)
                yield rows, low, index


def group(rows, low, dst, flip, duration, block):
    # A contiguous one-dimensional reduction covers both player orders.
    # When the second cook acted first, a simultaneous next event is illegal.
    destinations = np.concatenate((dst + flip, dst + 1 - flip))
    price = np.concatenate((duration, duration + (duration == 0).astype(np.int16) * 900))
    starts = np.concatenate((low, low + len(duration)))
    return rows, destinations, price, starts


def fill(table, layer, ready, infinity):
    active = table[layer]
    both = table[layer - 1:layer + 1].reshape(-1)
    for rows, destination, price, starts in ready:
        v = np.minimum.reduceat(both[destination] + price, starts)
        np.minimum(v, infinity, out=v)
        active[rows] = v.reshape(2, -1).T
    return int(active.min()) > 400


def solve_layout(states, edges, ptr, progress, cap=31):
    n = len(states)
    q = np.fromiter((progress(z) for z in states), dtype=np.int32, count=n)
    data = np.empty(n + 1, dtype=np.int32)
    data[:n] = ptr
    data[n] = len(edges)
    ready = []
    for rows, low, index in levels(q.max() - q, data):
        arc = edges[index]
        dst = (arc[:, 1] - n * arc[:, 2] + n) * 2
        ready.append(group(rows, low, dst, arc[:, 4], arc[:, 3].astype(np.int16), n))
    table = np.full((cap + 1, n, 2), 10000, dtype=np.int16)
    table[0] = 0
    for i in range(1, cap + 1):
        if fill(table, i, ready, 10000):
            break
    return table[:i + 1], data


def prepare_order(net):
    n = len(net.states)
    ptr = np.frombuffer(net.pointer, dtype=np.int32)
    links = np.frombuffer(net.links, dtype=np.int32)
    rank = np.frombuffer(net.rank, dtype=np.uint8)
    net.table = np.full((32, n, 2), 9999, dtype=np.int16)
    net.table[0] = 0
    net.solved = 0
    net.levels = []
    for rows, low, sequence in levels(rank.max() - rank, ptr):
        arc = links[sequence]
        dst = ((arc >> 8) - n * ((arc >> 7) & 1) + n) * 2
        duration = (arc & 63).astype(np.int16)
        flip = (arc >> 6) & 1
        net.levels.append(group(rows, low, dst, flip, duration, n))

