"""Train the CNN motion estimator on the training subjects and predict val + test.

    python scripts/train_deep.py --tag deep_k4 [--epochs 12] [--windows 60000] [--K 4]
    python scripts/train_deep.py --tag seq_l32 --arch seq --K 32 --batch 12 --windows 15000 --pred-stride 8
    python scripts/train_deep.py --tag cf0_k4_e30 --epochs 30 --fold 0      # cross-fitting, see bias_correct.py
    python scripts/train_deep.py --tag deep_k4 --predict-only     # reuse results/cache/models/<tag>/best.pt

Model selection: after every epoch the model is scored (GPE) on every 3rd validation scan (24 of 72);
the best epoch is kept. Test subjects (040-049) are never looked at here except for the final prediction.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from usrec.data import calibration  # noqa: E402
from usrec.deep import TrainConfig, make_net, predict_scan, train  # noqa: E402
from usrec.evaluate import evaluate_scan  # noqa: E402
from usrec.experiment import results_cache, save_pred, scans_by_split  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="deep_k4")
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--windows", type=int, default=60000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--multi", type=float, default=0.5, help="weight of the combined-step loss")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--factor", type=int, default=4, help="frame cache: ds4 (120 x 160) fits in RAM, ds2 does not")
    ap.add_argument("--train-subjects", type=int, default=40, help="use only the first n training subjects")
    ap.add_argument("--arch", default="cnn", choices=["cnn", "seq"], help="seq = pair CNN + transformer (src/usrec/seq.py)")
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--pred-stride", type=int, default=1, help="window stride at prediction time (seq: use K // 4)")
    ap.add_argument("--fold", type=int, default=None, help="cross-fitting: leave out training fold F (of --folds)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--predict-only", action="store_true")
    args = ap.parse_args()

    import torch
    T_scale, T_rigid = calibration()
    sp = scans_by_split(args.factor)
    subs = sorted({s.subject for s in sp["train"]})[: args.train_subjects]
    held_out = []
    if args.fold is not None:
        # subjects are dealt to folds in sorted order (000, 005, ... go to fold 0 etc.), so folds are fixed
        held = set(subs[args.fold::args.folds])
        held_out = [s for s in sp["train"] if s.subject in held]
        subs = [x for x in subs if x not in held]
    train_scans = [s for s in sp["train"] if s.subject in subs]
    sel_scans = sp["val"][::3]
    out = results_cache() / "models" / args.tag
    cfg = TrainConfig(K=args.K, width=args.width, epochs=args.epochs, windows_per_epoch=args.windows, lr=args.lr,
                      multi_step_weight=args.multi, workers=args.workers,
                      batch=args.batch, arch=args.arch)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"{args.tag}: {len(train_scans)} training scans from {len(subs)} subjects, {dev}", flush=True)

    def ev(net, scans, mu, sd, K, d):
        g = [evaluate_scan(s.tforms(), predict_scan(net, s, mu, sd, K, d, stride=args.pred_stride), T_scale, T_rigid, step=8)["GPE"] for s in scans]
        return {"val_GPE": float(np.mean(g))}

    if not args.predict_only:
        _, hist = train(train_scans, sel_scans, T_scale, T_rigid, cfg, out, ev)
        pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
        (out / "config.json").write_text(json.dumps({**vars(args), "train_scans": len(train_scans)}, indent=1))

    net = make_net(cfg).to(dev)
    net.load_state_dict(torch.load(out / "best.pt", map_location=dev))
    mu, sd = np.load(out / "param_stats.npy")
    todo = held_out + sp["val"] + sp["test"]          # held_out = out-of-fold training scans (cross-fitting only)
    for s in todo:
        save_pred(args.tag, s.key, predict_scan(net, s, mu, sd, cfg.K, dev, stride=args.pred_stride))
    print(f"predictions saved for {len(todo)} scans ({len(held_out)} out-of-fold)", flush=True)


if __name__ == "__main__":
    main()
