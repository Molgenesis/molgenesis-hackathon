"""Train compact site classifiers. Checkpoint selection and calibration use validation only."""
import argparse
import copy
from pathlib import Path
import time

from molgenesis.motifs.library import OUTPUT
from molgenesis.motifs.benchmark import load_index, blocked, write_csv
from molgenesis.motifs.site_net import SiteNet, logits, normalize_sparse, sparse_channels
import numpy as np
from scipy.optimize import minimize_scalar
import torch
from torch.nn import functional as F


def sample_measurements(x):
    """Draw single frames and short, ordered height series without assuming known absolute z."""
    mode = torch.randint(0, 4, (len(x),))
    template = torch.tensor([[0]*5, [0, 0, 1, 2, 2], list(range(5)), list(range(5))])[mode]
    stride = 1 + (torch.rand(len(x)) * torch.tensor([1, 5, 3, 3])[mode]).long()
    span = stride * template[:, -1]
    start = (torch.rand(len(x)) * torch.minimum(16-span, torch.full_like(span, 9))).long()
    index = start[:, None] + template * stride[:, None]
    return normalize_sparse(x[torch.arange(len(x))[:, None], index])


def jitter_site(x):
    """Approximate a common registration error across planes during training only."""
    transform = torch.eye(2, 3).expand(len(x), -1, -1).clone()
    # A pooled site spans 28 original pixels. Keep one quarter of examples unshifted.
    displacement = (torch.rand(len(x), 2)*4 - 2) * (torch.rand(len(x), 1) > .25)
    transform[:, :, 2] = displacement * (2/28)
    grid = F.affine_grid(transform, x.shape, align_corners=False)
    return F.grid_sample(x, grid, padding_mode="border", align_corners=False)


def train(c, features, name, args):
    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    extended = name.startswith("extended")
    sparse = name.endswith("sparse")
    use = ~blocked(c)
    if not extended:
        use &= c["source"] == "MolGenesis_site_run"
    train = use & (c["split"] == "train")
    val = use & (c["split"] == "val") & (c["variant"] == "base")
    labels = np.unique(c["site_group"][train])
    if len(labels) != (18 if extended else 8) or set(c["site_group"][val]) != set(labels):
        raise ValueError("Both train and validation must cover every class")
    keys = ["raw_pool", "delta_pool"] if name.endswith("combined") else ["raw_pool"]
    x = torch.from_numpy(np.column_stack([features[k] for k in keys])).reshape(len(train), -1, 7, 7)
    y = torch.from_numpy(np.searchsorted(labels, c["site_group"]).astype(np.int64))
    a, b = x[train], y[train]
    va, vb = x[val], y[val]
    channels = 5 if sparse else a.shape[1]
    model = SiteNet(channels, len(labels)).to(memory_format=torch.channels_last)
    if sparse:
        schedules = [[0], [4], [0, 5, 10], [0, 1, 2, 3, 4]]
        va = torch.cat([sparse_channels(va[:, planes]) for planes in schedules])
        vb = vb.repeat(len(schedules))
    else:
        model.center.copy_(a.mean((0, 2, 3), keepdim=True))
        model.scale.copy_(a.std((0, 2, 3), keepdim=True).clamp(min=.001))
    freq = torch.bincount(b)
    sample_weight = freq[b].float().pow(-.55 if extended else 0)
    batch = 192
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, .003, epochs=args.epochs,
                                                   steps_per_epoch=(len(a)+batch-1)//batch, pct_start=.15)
    best = None
    curve = []
    for epoch in range(1, args.epochs+1):
        model.train()
        order = (torch.multinomial(sample_weight, len(a), replacement=True)
                 if extended else torch.randperm(len(a)))
        for ids in order.split(batch):
            inputs = a[ids]
            if sparse:
                inputs = sample_measurements(inputs)
            if name == "eight_jitter":
                inputs = jitter_site(inputs)
            flip = torch.rand(len(ids)) < .5
            inputs[flip] = inputs[flip].flip(2)
            inputs = inputs * (1 + .035*torch.randn(len(ids), 1, 1, 1))
            pred = model(inputs.contiguous(memory_format=torch.channels_last))
            loss = F.cross_entropy(pred, b[ids], label_smoothing=.01)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            schedule.step()
        scores = logits(model, va)
        pred = scores.argmax(1)
        acc = float((pred == vb).float().mean())
        macro = float((torch.bincount(vb[pred == vb], minlength=len(labels))/torch.bincount(vb)).mean())
        metric = .5*(macro+acc) if extended else acc
        curve.append(dict(epoch=epoch, accuracy=acc, macro_recall=macro, selection_score=metric))
        if best is None or metric > best[0]:
            best = metric, epoch, copy.deepcopy(model.state_dict()), scores
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f"{name} epoch {epoch} val {acc:.2%} macro {macro:.2%} {time.perf_counter()-t0:.1f}s", flush=True)
    _, epoch, state, scores = best
    temp = float(minimize_scalar(lambda t: float(F.cross_entropy(scores.double()/t, vb)),
                                 bounds=(.2, 5.), method="bounded").x)
    p = (scores/temp).softmax(1).topk(2).values
    gap = float(torch.quantile(p[:, 0]-p[:, 1], .2))
    dest = args.folder / "site_net"
    dest.mkdir(exist_ok=True, parents=True)
    write_csv(dest / (name+"_curve.csv"), curve)
    tmp = dest / (name+".tmp")
    torch.save(dict(state=state, channels=channels, labels=labels.tolist(), epoch=epoch, seed=args.seed,
                    train_size=len(a), temperature=temp, review_gap=gap), tmp)
    tmp.replace(dest / (name+".pt"))
    print(f"Selected {name} epoch {epoch} T={temp:.3f} gap={gap:.4f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUTPUT)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261217)
    names = ("eight_raw", "eight_combined", "extended_raw", "extended_combined", "eight_sparse", "eight_jitter")
    parser.add_argument("--models", nargs="+", choices=names, default=names)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    cols, data = load_index(args.folder)
    for name in args.models:
        train(cols, data, name, args)
