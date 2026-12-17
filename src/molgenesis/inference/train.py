import numpy as np
import torch
import torch.nn.functional as F

from .metrics import peak_f1


def train_epoch(model, loader, opt):
    """One pass over the loader; returns mean loss per sample."""
    model.train()
    tot, n = 0.0, 0
    for x, y in loader:
        # disks are sparse: weight atom pixels up so "all background" is not a good answer
        loss = F.binary_cross_entropy_with_logits(model(x), y, weight=1 + 9 * y)
        opt.zero_grad(); loss.backward(); opt.step()
        tot += loss.item() * len(x); n += len(x)
    return tot / n


@torch.no_grad()
def val_f1(model, loader):
    """Mean atom-level F1 over a batch-size-1 loader."""
    model.eval()
    return float(np.mean([peak_f1(torch.sigmoid(model(x))[0, 0].numpy(), y[0, 0].numpy())[2]
                          for x, y in loader]))
