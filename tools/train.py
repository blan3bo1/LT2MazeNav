"""Train the camera-pose network on Studio renders.

    .venv/bin/python tools/train.py --data data/renders --epochs 20
"""
import argparse, math, random, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lt2nav.dataset import RenderSet, read_labels  # noqa: E402
from lt2nav.model import PoseNet  # noqa: E402
from lt2nav.cells import load_cells, YAW_BINS  # noqa: E402


def soft_ce(logits, target):
    return -(target * F.log_softmax(logits, -1)).sum(-1)


def evaluate(model, dl, dev, centers):
    model.eval()
    errs, yerrs, acc_in, bacc = [], [], [], []
    C = torch.tensor(centers, dtype=torch.float32, device=dev)
    ybin = (torch.arange(YAW_BINS, device=dev) + 0.5) * 2 * math.pi / YAW_BINS - math.pi
    with torch.no_grad():
        for x, t in dl:
            x = x.to(dev)
            o = model(x)
            inside = t["inside"].to(dev) > 0.5
            acc_in.append(((o["inside"] > 0) == inside).float().cpu())
            if inside.any():
                p = F.softmax(o["cell"][inside], -1)
                top = p.argmax(-1)
                d = torch.cdist(C[top], C)  # local soft-argmax within 24 studs of top cell
                w = p * (d < 24)
                est = (w @ C) / w.sum(-1, keepdim=True)
                gt = t["pos"].to(dev)[inside][:, [0, 2]]
                errs.append((est - gt).norm(dim=-1).cpu())
                py = F.softmax(o["yaw"][inside], -1)
                yest = torch.atan2((py * ybin.sin()).sum(-1), (py * ybin.cos()).sum(-1))
                dy = torch.atan2(torch.sin(yest - t["yaw_rad"].to(dev)[inside]), torch.cos(yest - t["yaw_rad"].to(dev)[inside]))
                yerrs.append(dy.abs().cpu())
                bacc.append(((o["bev"][inside] > 0) == (t["bev"].to(dev)[inside] > 0.5)).float().mean((1, 2)).cpu())
    e = torch.cat(errs).numpy(); ye = np.degrees(torch.cat(yerrs).numpy())
    model.train()
    return {"pos_med": float(np.median(e)), "pos_p90": float(np.percentile(e, 90)), "pos_lt10": float((e < 10).mean()),
            "yaw_med": float(np.median(ye)), "yaw_p90": float(np.percentile(ye, 90)), "inside_acc": float(torch.cat(acc_in).mean()),
            "bev_acc": float(torch.cat(bacc).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["data/renders"])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--arch", default="resnet34")
    ap.add_argument("--out", default="models/posenet.pt")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--bev_w", type=float, default=4.0)
    ap.add_argument("--pct_start", type=float, default=0.05)
    args = ap.parse_args()

    rows = []
    for d in args.data:              # "dir*3": repeat that set's samples (oversample a small targeted set)
        d, _, k = d.partition("*")
        rows += read_labels(d) * int(k or 1)
    random.Random(0).shuffle(rows)
    nval = max(200, len(rows) // 25)
    val, tr = rows[:nval], rows[nval:]
    print(f"{len(tr)} train / {len(val)} val", flush=True)
    key, centers = load_cells()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = PoseNet(len(centers), arch=args.arch).to(dev)
    if args.resume:
        missing = model.load_state_dict(torch.load(args.resume, map_location="cpu", weights_only=False)["model"], strict=False)
        print("resumed; new/missing params:", missing.missing_keys, flush=True)
    dl = DataLoader(RenderSet(tr, True), batch_size=args.bs, shuffle=True, num_workers=args.workers, drop_last=True, persistent_workers=True)
    dlv = DataLoader(RenderSet(val, False), batch_size=args.bs, shuffle=False, num_workers=4)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=args.pct_start)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    best = 1e9
    for ep in range(args.epochs):
        t0 = time.time(); tot = 0; n = 0
        for x, t in dl:
            x = x.to(dev); t = {k: v.to(dev) for k, v in t.items()}
            o = model(x)
            ins = t["inside"]
            l_in = F.binary_cross_entropy_with_logits(o["inside"], ins)
            m = ins > 0.5
            if m.any():
                l_cell = soft_ce(o["cell"][m], t["cell"][m]).mean()
                l_yaw = soft_ce(o["yaw"][m], t["yaw"][m]).mean()
                l_pitch = F.smooth_l1_loss(o["pitch"][m], t["pitch"][m], beta=0.05)
                l_h = F.smooth_l1_loss(o["height"][m], t["height"][m], beta=0.1)
                l_bev = F.binary_cross_entropy_with_logits(o["bev"][m], t["bev"][m])
            else:
                l_cell = l_yaw = l_pitch = l_h = l_bev = torch.zeros((), device=dev)
            loss = l_cell + l_yaw + 4 * l_pitch + l_h + 0.5 * l_in + args.bev_w * l_bev
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            tot += loss.item(); n += 1
            if n % 100 == 0:
                print(f"  ep {ep} it {n}/{len(dl)} loss {tot / n:.3f} ({(time.time() - t0) / n:.2f}s/it)", flush=True)
        ev = evaluate(model, dlv, dev, centers)
        print(f"epoch {ep}: loss {tot / max(n, 1):.3f} val {ev} [{time.time() - t0:.0f}s]", flush=True)
        ckpt = {"model": model.state_dict(), "arch": args.arch, "n_cells": len(centers), "val": ev, "epoch": ep}
        torch.save(ckpt, args.out.replace(".pt", "_last.pt"))
        score = ev["pos_med"] + 0.5 * ev["yaw_med"]
        if score < best:
            best = score
            torch.save(ckpt, args.out)
            print(f"  saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
