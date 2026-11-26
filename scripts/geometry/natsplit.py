"""Split helper. With SPLIT_DIR set, scripts take train / val / test from split_<ds>.json (the split of
REPRODUCIBILITY.md §1.2: whole recordings held out in Bird, UrbanSound8K fold 1 in City, an unseen machine type in
Machine, the official FMA split in Music, a per-speaker split in Speech).
Index arrays are returned in a fixed shuffled order (rng(0)) so prefix subsamples stay random.
Machine has no val split: when a caller needs val, 15% of train (seed 0) is held out.
"""
import json, os, re
import numpy as np

D = os.environ.get("SPLIT_DIR")
_cache = {}


def stem(s):
    s = re.sub(r"\.(wav|mp3)$", "", str(s))
    return "/".join(s.split("/")[-4:]) if "mimii_raw" in s else s.split("/")[-1]


def labels(ids_sorted, ds):
    if ds not in _cache:
        _cache[ds] = json.load(open(f"{D}/split_{ds}.json"))
    sp = _cache[ds]
    lab = np.array([sp.get(stem(i), sp.get(str(i), "x")) for i in ids_sorted])
    assert (lab != "x").mean() > .99, (ds, float((lab == "x").mean()))
    return lab


def split(ids_sorted, ds, need_va=False):
    lab = labels(ids_sorted, ds)
    g = np.random.default_rng(0)
    itr, iva, ite = (g.permutation(np.where(lab == k)[0]) for k in ("tr", "va", "te"))
    if need_va and len(iva) == 0:
        k = int(round(.15 * len(itr)))
        iva, itr = itr[:k], itr[k:]
    return itr, iva, ite
