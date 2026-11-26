"""Frozen and adapted accuracy for one (dataset, model, condition) from the stored Gram matrices.

Gram K = E E^T over the domain's clips (uncentred). Features are recovered as U Lambda^1/2 from the top eigenpairs
(eigenvalues above 1e-6 lambda_max), equal to E up to an orthogonal rotation; centring and PCA whitening use the
training rows only, so the probe is rotation-invariant. Probe: C chosen by 5-fold stratified CV on train over 15
log-spaced values in [1e-4, 1e3] (balanced accuracy), extended by two decades at a grid edge; refit on train and
scored on test. The CV seed equals the adaptation seed. The frozen encoder goes through the same Gram route.
Gain = adapted - frozen accuracy of variant "white_e3", averaged over seeds.
"""
import argparse, json, os, sys, time
import numpy as np
from scipy.linalg import eigh
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_task import variants, cv_path, stem  # noqa: E402
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold


def from_gram(K, d):
    n = K.shape[0]; m = min(n, d + 50)
    w, U = eigh(K.astype(np.float64), subset_by_index=[n - m, n - 1])
    w, U = w[::-1], U[:, ::-1]
    r = int((w > w[0] * 1e-6).sum())
    return U[:, :r] * np.sqrt(w[:r]), r, w


def probe(F, y, itr, ite, seed, which):
    V = variants(F, itr, seed); out = {}
    folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(itr, y[itr]))
    for nm in which:
        X = V[nm]; grid = list(np.logspace(-4, 3, 15)); sc, _ = cv_path(X[itr], y[itr], folds, grid); j = int(np.argmax(sc))
        if j in (0, len(grid) - 1):
            ext = list(np.logspace(-6, -4, 4)[:-1]) if j == 0 else list(np.logspace(3, 5, 4)[1:]); sc2, _ = cv_path(X[itr], y[itr], folds, ext)
            grid, sc = (ext + grid, np.r_[sc2, sc]) if j == 0 else (grid + ext, np.r_[sc, sc2]); j = int(np.argmax(sc))
        lr = LogisticRegression(C=grid[j], max_iter=5000).fit(X[itr], y[itr]); pr = lr.predict(X[ite])
        out[nm] = dict(C=grid[j], at_edge=j in (0, len(grid) - 1), bacc=float(balanced_accuracy_score(y[ite], pr)), acc=float((pr == y[ite]).mean()))
    return out


def main():
    ap = argparse.ArgumentParser()
    for k in ["dataset", "model", "cond", "gram_dir", "emb", "order", "split", "out"]: ap.add_argument("--" + k.replace("_", "-"))
    ap.add_argument("--seeds", default="0,1,2,3,4"); ap.add_argument("--eig-dir", default=""); ap.add_argument("--variants", default="raw,white_e3")
    a = ap.parse_args(); which = a.variants.split(",")
    z = np.load(a.emb, allow_pickle=True)
    lut = {stem(c): (e, l) for c, e, l in zip(z["clip_ids"], z["embeddings"], z["labels"])}
    order = [s for s in json.load(open(a.order)) if s in lut]
    Ef = np.stack([lut[s][0] for s in order]).astype(np.float64); y = np.array([lut[s][1] for s in order]); d = Ef.shape[1]
    sp = json.load(open(a.split)); lab = np.array([sp[s] for s in order]); itr, ite = np.where(lab == "tr")[0], np.where(lab == "te")[0]
    base = dict(dataset=a.dataset, model=a.model, cond=a.cond, d=d, n=len(order), n_train=len(itr), n_test=len(ite))
    # frozen through the same Gram route (check)
    t0 = time.time(); Ff, rf, _ = from_gram(Ef @ Ef.T, d)
    res = probe(Ff, y, itr, ite, 0, which)
    for nm, r in res.items():
        with open(a.out, "a") as f: f.write(json.dumps(dict(base, side="frozen_gram", seed=0, variant=nm, rank=rf, **r, secs=round(time.time() - t0, 1))) + "\n")
    for s in map(int, a.seeds.split(",")):
        t0 = time.time()
        if a.eig_dir:   # precomputed eigenpairs: F = U sqrt(lam)
            p = f"{a.eig_dir}/{a.dataset}_{a.cond}_{a.model}_seed{s}.npz"
            if not os.path.exists(p): print("missing", p); continue
            e = np.load(p); F = e["U"].astype(np.float64) * np.sqrt(e["lam"]); r = int(e["rank"])
            if F.shape[0] != len(order): print("size mismatch", F.shape, len(order)); continue
            chk = dict(rank=r, rank_le_d=bool(r <= d), offdiag_mean_over_diag=float(e["offdiag_over_diag"]), gram_rel_resid=float(e["rel_resid"]))
        else:
            p = f"{a.gram_dir}/{a.dataset}_{a.cond}_{a.model}_seed{s}.npz"
            if not os.path.exists(p): print("missing", p); continue
            K = np.load(p)["gram"]
            if K.shape[0] != len(order): print("size mismatch", K.shape, len(order)); continue
            F, r, w = from_gram(K, d)
            chk = dict(rank=r, rank_le_d=bool(r <= d), offdiag_mean_over_diag=float(K.mean() / np.diag(K).mean()), lam_d1_over_lam1=float(w[d] / w[0]) if len(w) > d else None)
        res = probe(F, y, itr, ite, s, which)
        for nm, rr in res.items():
            row = dict(base, side="adapted", seed=s, variant=nm, **chk, **rr, secs=round(time.time() - t0, 1))
            with open(a.out, "a") as f: f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
