"""Resolve immutable per-layout tables only after a visible board matches."""
from functools import lru_cache
import numpy as np
from drive19 import weights

class LayoutIndex:
    def __init__(self, path, tag, reader):
        self.path = path
        self.reader = reader
        self.labels = {}
        with np.load(path, allow_pickle=False) as archive:
            for name in archive.files:
                if not name.startswith(tag):
                    continue
                obj = archive[name]
                key = int(obj) if not obj.ndim else tuple(map(tuple, obj))
                self.labels[key] = name[len(tag):]

    def get(self, key, default=None):
        tag = self.labels.get(key)
        if tag is None:
            return default
        return self.reader(self.path, tag)

@lru_cache(2)
def _service(path, tag):
    idx = int(tag)
    with np.load(path, allow_pickle=False) as f:
        book = {}
        for name in f.files:
            if name.startswith("k%d_" % idx):
                book[name.split("_")[1]] = (f[name], f["a"+name[1:]])
        book["evidence"] = ((f["obs"+tag], f["chance"+tag]), f["coef"+tag])
    return idx, book

@lru_cache(4)
def _policy(path, tag):
    with np.load(path, allow_pickle=False) as f:
        books = {}
        for group in (1, 2):
            suffix = "%s_%d" % (tag, group)
            if "keys"+suffix in f:
                books[group] = (f["keys"+suffix], f["moves"+suffix])
        coef = f["coef"+tag] if "coef"+tag in f else None
        nets = (weights(f["net"+tag]),) if "net"+tag in f else None
    return tag, coef, nets, books

@lru_cache(2)
def service(path):
    return LayoutIndex(path, "map", _service)

@lru_cache(2)
def policy(path):
    return LayoutIndex(path, "layout", _policy)
