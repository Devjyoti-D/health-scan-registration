"""Label efficiency: how good is the model when only a few training subjects have tracker data?

    python scripts/label_efficiency.py --n 5 10 20 [--methods sup pseudo ssl] [--epochs 10]

For each n, the tracked subjects are the first n of a fixed random order of the 40 training subjects
(nested: the 10-subject set contains the 5-subject set). The other 40 - n subjects count as untracked:
their frames may be used, their tracker data may not.

  sup     supervised on the n tracked subjects only
  pseudo  + the untracked scans labelled by the classic estimator, calibrated on the n tracked subjects
  ssl     self-supervised frame-gap pretraining on all 40 subjects' frames, then fine-tuned on the n

Model selection uses the validation subjects, as in train_deep.py. Predictions go to
results/cache/preds/le_<method>_n<n>/ and are scored by evaluate_all.py.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from usrec.classic import ClassicEstimator  # noqa: E402
from usrec.data import calibration  # noqa: E402
from usrec.deep import SEED, TrainConfig, build_model, predict_scan, pretrain_gap, train  # noqa: E402
from usrec.evaluate import evaluate_scan  # noqa: E402
from usrec.experiment import results_cache, save_pred, scans_by_split  # noqa: E402
from usrec.geometry import matrix_to_params  # noqa: E402

_EST = None


def _init(est):
    global _EST
    _EST = est


def _pseudo_one(args):
    scan, T_scale_ds = args
    return scan.key, matrix_to_params(_EST.predict(scan, T_scale_ds))


def tracked_order(subjects: list[str]) -> list[str]:
    return list(np.random.default_rng(SEED).permutation(sorted(subjects)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[5, 10, 20])
    ap.add_argument("--methods", nargs="+", default=["sup", "pseudo", "ssl"])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--windows", type=int, default=60000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--classic-k", type=int, default=2)
    ap.add_argument("--factor", type=int, default=4, help="frame cache for the CNN (the classic method always uses ds2)")
    args = ap.parse_args()

    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    T_scale, T_rigid = calibration()
    T_scale_ds = T_scale.copy()
    T_scale_ds[0, 0] *= 2
    T_scale_ds[1, 1] *= 2
    sp = scans_by_split(args.factor)
    sp2 = {s.key: s for s in scans_by_split(2)["train"]}     # ds2 copies for the classic pseudo-labeller
    order = tracked_order(sorted({s.subject for s in sp["train"]}))
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"rank": range(1, len(order) + 1), "subject": order}).to_csv(
        ROOT / "results" / "tables" / "label_efficiency_order.csv", index=False)
    sel = sp["val"][::3]

    def ev(net, scans, mu, sd, K, d):
        g = [evaluate_scan(s.tforms(), predict_scan(net, s, mu, sd, K, d), T_scale, T_rigid, step=8)["GPE"] for s in scans]
        return {"val_GPE": float(np.mean(g))}

    ssl_path = None
    if "ssl" in args.methods:
        ssl_dir = results_cache() / "models" / "ssl_gap"
        ssl_path = ssl_dir / "ssl_gap.pt"
        if not ssl_path.exists():
            print("self-supervised pretraining on all training frames (no tracker data)", flush=True)
            pretrain_gap(sp["train"], TrainConfig(epochs=args.epochs, windows_per_epoch=args.windows,
                                                  workers=args.workers), ssl_dir)

    for n in args.n:
        tracked = set(order[:n])
        lab = [s for s in sp["train"] if s.subject in tracked]
        unlab = [s for s in sp["train"] if s.subject not in tracked]
        for method in args.methods:
            tag = f"le_{method}_n{n}"
            out = results_cache() / "models" / tag
            cfg = TrainConfig(epochs=args.epochs, windows_per_epoch=args.windows, workers=args.workers)
            scans, targets = lab, None
            if method == "pseudo":
                est = ClassicEstimator(k=args.classic_k).fit([sp2[s.key] for s in lab], T_rigid, T_scale_ds)   # tracked subjects only
                with ProcessPoolExecutor(6, initializer=_init, initargs=(est,)) as ex:
                    targets = dict(ex.map(_pseudo_one, [(sp2[s.key], T_scale_ds) for s in unlab], chunksize=4))
                scans = lab + unlab
            if method == "ssl":
                cfg.init_weights = str(ssl_path)
            print(f"{tag}: {len(lab)} tracked scans ({n} subjects), {len(scans)} training scans", flush=True)
            if not (out / "best.pt").exists():
                _, hist = train(scans, sel, T_scale, T_rigid, cfg, out, ev, targets=targets)
                pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
            net = build_model(cfg.K, cfg.width).to(dev)
            net.load_state_dict(torch.load(out / "best.pt", map_location=dev))
            mu, sd = np.load(out / "param_stats.npy")
            for s in sp["val"] + sp["test"]:
                save_pred(tag, s.key, predict_scan(net, s, mu, sd, cfg.K, dev))


if __name__ == "__main__":
    main()
