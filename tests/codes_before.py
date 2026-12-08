"""The coder of v0.21.0 (screen_stats.py lines 168-276 at the tag: encode, encode_many, _codes, decode, dense_codes,
residual_energy, variance_explained), copied unchanged but for the one rename noted below, for the tests that show the
refit replayed from CUDA graphs, side by side on lanes, returns the same numbers as the steps launched one kernel at a
time. Rename: ``_codes`` is ``codes`` here."""
import math
from typing import List, Sequence, Tuple

import torch
from torch import Tensor


REFIT_STEPS = 100
CODE_CHUNK = 65536


def encode(v: Tensor, p: Tensor, active: int, steps: int = REFIT_STEPS,
           chunk: int = CODE_CHUNK) -> Tuple[Tensor, Tensor]:
    """(index long [n, a], value float32 [n, a]) of every row of ``v`` against the prototypes ``p`` [K, C] (length 1):
    c = max(0, p v); the ``active`` largest kept; their coefficients refitted by non-negative least squares on the kept
    prototypes: the closed form for one or two; else ``steps`` steps of ACCELERATED projected gradient (the momentum of
    Nesterov's method, step 1 / the largest row sum of absolute values of the kept Gram matrix; a token's momentum
    restarts whenever its last step turned uphill), started at the clipped projections. A token's small Gram matrix is read from the K x K Gram matrix of the prototypes (no row of
    the prototypes is gathered a token), and the rows are coded ``chunk`` at a time (the same numbers as all at once).
    A bucket is active on a row when its value is above 0."""
    a = min(int(active), p.shape[0])
    pf = p.float()
    gpp = pf @ pf.T                                                # [K, K]
    idx_parts, val_parts = [], []
    for s in range(0, max(1, v.shape[0]), int(chunk)):
        i, x = _encode_rows(v[s:s + int(chunk)], pf, gpp, a, int(steps))
        idx_parts.append(i)
        val_parts.append(x)
    return torch.cat(idx_parts), torch.cat(val_parts)


def _encode_rows(v: Tensor, pf: Tensor, gpp: Tensor, a: int, steps: int) -> Tuple[Tensor, Tensor]:
    return codes(v.float() @ pf.T, gpp, a, steps)


def encode_many(v: Tensor, ps: Sequence[Tensor], active: int, steps: int = REFIT_STEPS,
                chunk: int = CODE_CHUNK) -> List[Tuple[Tensor, Tensor]]:
    """``encode`` against several dictionaries at once: one product of each chunk of rows with all their prototypes
    (one pass over the rows), then each dictionary's codes from its own columns."""
    k = ps[0].shape[0]
    a = min(int(active), k)
    pall = torch.cat([p.float() for p in ps])
    gpps = [p.float() @ p.float().T for p in ps]
    parts: List[List[Tuple[Tensor, Tensor]]] = [[] for _ in ps]
    for s in range(0, max(1, v.shape[0]), int(chunk)):
        b = v[s:s + int(chunk)].float() @ pall.T
        for j, g in enumerate(gpps):
            parts[j].append(codes(b[:, j * k:(j + 1) * k], g, a, int(steps)))
    return [(torch.cat([i for i, _ in pj]), torch.cat([x for _, x in pj])) for pj in parts]


def codes(b_all: Tensor, gpp: Tensor, a: int, steps: int) -> Tuple[Tensor, Tensor]:
    c = b_all.clamp_min(0.0)
    val, idx = torch.topk(c, a, dim=1)
    b = torch.gather(b_all, 1, idx)
    if a == 1:
        return idx, b.clamp_min(0.0)
    g = gpp[idx[:, :, None], idx[:, None, :]]                       # [n, a, a]
    if a == 2:
        g12 = g[:, 0, 1]
        det = 1.0 - g12 * g12
        safe = det > 1e-6
        x1 = torch.where(safe, (b[:, 0] - g12 * b[:, 1]) / torch.where(safe, det, torch.ones_like(det)),
                         torch.zeros_like(det))
        x2 = torch.where(safe, (b[:, 1] - g12 * b[:, 0]) / torch.where(safe, det, torch.ones_like(det)),
                         torch.zeros_like(det))
        both = safe & (x1 >= 0) & (x2 >= 0)
        s1, s2 = b[:, 0].clamp_min(0.0), b[:, 1].clamp_min(0.0)
        first = s1 >= s2
        v1 = torch.where(both, x1, torch.where(first, s1, torch.zeros_like(s1)))
        v2 = torch.where(both, x2, torch.where(first, torch.zeros_like(s2), s2))
        return idx, torch.stack([v1, v2], 1)
    step = 1.0 / g.abs().sum(2).amax(1).clamp_min(1e-12)           # [n]
    x = val.clone()
    z = x.clone()
    t = torch.ones(x.shape[0], 1, dtype=x.dtype, device=x.device)
    for _ in range(int(steps)):
        grad = (g @ z.unsqueeze(2)).squeeze(2) - b
        x_new = (z - step[:, None] * grad).clamp_min(0.0)
        # the momentum restarts for a token whenever (z - x_new) . (x_new - x) > 0 (the step turned uphill)
        restart = ((z - x_new) * (x_new - x)).sum(1, keepdim=True) > 0
        t = torch.where(restart, torch.ones_like(t), t)
        t_new = (1.0 + torch.sqrt(1.0 + 4.0 * t * t)) / 2.0
        z = x_new + ((t - 1.0) / t_new) * (x_new - x)
        x, t = x_new, t_new
    return idx, x


def decode(idx: Tensor, val: Tensor, p: Tensor, chunk: int = CODE_CHUNK) -> Tensor:
    """The rows rebuilt from their codes through dense codes [n, K] @ p, ``chunk`` rows at a time."""
    k = p.shape[0]
    pf = p.float()
    return torch.cat([dense_codes(idx[s:s + chunk], val[s:s + chunk], k) @ pf
                      for s in range(0, max(1, idx.shape[0]), int(chunk))])


def dense_codes(idx: Tensor, val: Tensor, k: int) -> Tensor:
    out = torch.zeros(idx.shape[0], int(k), dtype=torch.float32, device=idx.device)
    return out.scatter_(1, idx, val.float())


def residual_energy(v: Tensor, p: Tensor, active: int, chunk: int = 65536) -> float:
    """sum over rows of || v - decode(encode(v)) ||^2 (float64 sum)."""
    tot = 0.0
    for s in range(0, v.shape[0], chunk):
        x = v[s:s + chunk]
        idx, val = encode(x, p, active)
        tot += float(((x - decode(idx, val, p)) ** 2).double().sum())
    return tot


def variance_explained(v: Tensor, p: Tensor, active: int) -> float:
    """1 - the rows' squared residual / their squared size (float64 sums)."""
    size = float((v.double() ** 2).sum())
    return 1.0 - residual_energy(v, p, active) / size if size > 0 else float("nan")

