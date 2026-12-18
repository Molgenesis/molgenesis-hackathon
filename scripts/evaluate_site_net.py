"""Evaluate the frozen portable models, with separate height, group and scaffold diagnostics."""
import argparse
from pathlib import Path
import numpy as np
from molgenesis.motifs.library import OUTPUT
from molgenesis.motifs.benchmark import load_index, blocked, write_csv
from molgenesis.motifs.site_net import load_model, logits, sparse_channels
import torch

SCHEDULES = {"one_near": [0], "one_mid": [4], "one_far": [8], "three": [0,5,10],
             "three_near": [0,1,2], "five_near": [0,1,2,3,4], "five_mid": [4,5,6,7,8]}


def summarize(truth, pred, order, p, mask, threshold):
    y = truth[mask]
    correct = y == pred[mask]
    classes = np.unique(y)
    gap = p[mask, order[mask, 0]] - p[mask, order[mask, 1]]
    kept = gap >= threshold
    return dict(n=len(y), correct=correct.sum(), accuracy=correct.mean(),
                macro_recall=np.mean([correct[y == label].mean() for label in classes]),
                top_two=(order[mask,:2] == y[:, None]).any(axis=1).mean(),
                coverage=kept.mean(), retained_accuracy=correct[kept].mean() if kept.any() else "",
                nll=-np.log(p[mask, y].clip(min=1e-12)).mean())


def main(args):
    torch.set_num_threads(args.threads)
    c, features = load_index(args.folder)
    dest = args.folder / "site_net"
    scores, groups, predictions = [], [], []
    for name in ("eight_raw", "eight_jitter", "eight_combined", "extended_raw", "extended_combined", "eight_sparse"):
        model, meta = load_model(dest / (name+".pt"))
        classes = np.array(meta["labels"])
        eligible = (c["split"] != "train") & ~blocked(c)
        if name.startswith("eight"):
            eligible &= c["source"] == "MolGenesis_site_run"
        cols = {k: v[eligible] for k, v in c.items()}
        y = np.searchsorted(classes, cols["site_group"])
        if not np.array_equal(classes[y], cols["site_group"]):
            raise ValueError(f"Unknown label for {name}")
        keys = ["raw_pool", "delta_pool"] if name.endswith("combined") else ["raw_pool"]
        x = torch.from_numpy(np.column_stack([features[k][eligible] for k in keys])).reshape(len(y),-1,7,7)
        schedules = SCHEDULES if name == "eight_sparse" else {"all": None}
        for schedule, indices in schedules.items():
            inputs = sparse_channels(x[:, indices]) if indices is not None else x
            p = (logits(model, inputs)/meta["temperature"]).softmax(1).numpy()
            order = np.argsort(-p, axis=1, kind="stable")
            pred = order[:, 0]
            base = cols["variant"] == "base"
            for i in np.flatnonzero(base):
                first, second = order[i,:2]
                predictions.append(dict(model=name, schedule=schedule, split=cols["split"][i],
                                        sample_id=cols["sample_id"][i], truth=classes[y[i]],
                                        predicted=classes[first], second=classes[second],
                                        gap=float(p[i,first]-p[i,second])))
            for split in ("val", "test", "challenge"):
                use = cols["split"] == split
                subsets = {"base": base, "rotamer": cols["variant"] == "rot180",
                           "tip": ~base & (cols["variant"] != "rot180"),
                           "recessed": base & (cols["site_z_A"] < -.8)}
                subsets.update({core: base & (cols["core"] == core) for core in np.unique(cols["core"][use])})
                key = dict(model=name, schedule=schedule, split=split)
                for subset, mask in subsets.items():
                    keep = use & mask
                    if not keep.any():
                        continue
                    metrics = summarize(y, pred, order, p, keep, meta["review_gap"])
                    scores.append(dict(**key, subset=subset, **metrics))
                    if split == "test" and subset == "base":
                        print(name, schedule, f"accuracy {metrics['accuracy']:.2%}, macro {metrics['macro_recall']:.2%}")
                for label in np.unique(y[use & base]):
                    mask = use & base & (y == label)
                    wrong = pred[mask & (y != pred)]
                    groups.append(dict(**key, group=classes[label], n=mask.sum(), correct=(pred[mask]==label).sum(),
                                       recall=(pred[mask]==label).mean(),
                                       errors="|".join(f"{classes[h]}:{(wrong==h).sum()}" for h in np.unique(wrong))))
    write_csv(dest / "scores.csv", scores)
    write_csv(dest / "groups.csv", groups)
    write_csv(dest / "predictions.csv", predictions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUTPUT)
    parser.add_argument("--threads", type=int, default=4)
    main(parser.parse_args())
