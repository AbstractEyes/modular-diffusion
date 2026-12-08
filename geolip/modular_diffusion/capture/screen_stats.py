"""The statistics of the response screen's reads (``experiments.response_screen_reads``): the one pass rule against a
control, grouped folds, scalings learned on training rows, ridge paths, the sparse non-negative dictionary, the
Gaussian reference of the same mean and covariance, the one-to-one matching of prototypes, the logistic model fitted
by damped Newton steps in factored form, and small tallies (entropies, sign tests, z statistics).

    passes(c, m)              a read passes its control of m draws when 20 (1 + c) <= m + 1, c = the draws at or above
                              the observed value (ties count): c = 0 at 20 draws, c <= 4 at 99, c <= 49 at 1,000
    grouped_folds(...)        k folds of the pictures, drawn once from a generator seeded by crc32 of a tag
    Scaling.fit(x)            a channel's mean and deviation from the given rows only (float64 sums)
    ridge_path(x, y, lams)    the ridge maps of a list of penalties from one eigen-decomposition of the smaller Gram
    fit_dictionary(v, K, a)   K prototypes of length 1 with at most a non-negative active codes a token
    gaussian_tokens(...)      tokens of a Gaussian of a given mean and covariance (a float64 Cholesky factor)
    match_cosine(p, q)        the best one-to-one assignment of two sets of prototypes on cosine
    fit_logistic(...)         one L2 logistic model a target column, each fitted on its own by damped Newton steps

Every random choice comes from a CPU generator seeded by the crc32 of a readable tag (``capture.taps.seeded``); the
same tags give the same numbers on the CPU, bit for bit. Matrix products run in float32 and are summed in float64
where a matrix is solved (``gram``); solves are float64 unless said.
"""
from __future__ import annotations

import math
import threading
from collections import OrderedDict
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor

from .taps import seeded

ALPHA_DENOMINATOR = 20          # 1 / 0.05


# ------------------------------------------------------------------ the one pass rule
def at_or_above(observed: float, draws: Sequence[float]) -> int:
    """The number of draws at or above the observed value (ties count; a draw that is not a number counts as above)."""
    obs = float(observed)
    return int(sum(1 for d in draws if not (float(d) < obs)))


def passes(c: int, m: int) -> bool:
    """THE rule for every pass-or-fail against a control of ``m`` draws: 20 (1 + c) <= m + 1."""
    return ALPHA_DENOMINATOR * (1 + int(c)) <= int(m) + 1


def against(observed: float, draws: Sequence[float]) -> dict:
    """{observed, draws, at_or_above, m, passes, largest_draw} of an observed value against its control's draws. An
    observed value that is not a number never passes."""
    draws = [float(d) for d in draws]
    obs = float(observed)
    c = at_or_above(obs, draws)
    ok = passes(c, len(draws)) and math.isfinite(obs)
    return {"observed": obs, "draws": draws, "at_or_above": c, "m": len(draws), "passes": bool(ok),
            "largest_draw": max(draws) if draws else None}


# ------------------------------------------------------------------ folds and learned preprocessing
def grouped_folds(pictures: Sequence[int], k: int, tag: str) -> Dict[int, int]:
    """{picture: fold}: the distinct pictures (in the order given, duplicates dropped) dealt into ``k`` folds after one
    permutation drawn from ``seeded(tag)``."""
    order = list(dict.fromkeys(int(p) for p in pictures))
    if len(order) < int(k):
        raise ValueError(f"{len(order)} pictures cannot fill {k} folds")
    perm = torch.randperm(len(order), generator=seeded(tag)).tolist()
    return {order[j]: i % int(k) for i, j in enumerate(perm)}


def fold_of_rows(pic: Tensor, folds: Dict[int, int]) -> Tensor:
    """long [n]: the fold of each row's picture."""
    table = torch.full((int(pic.max()) + 1 if pic.numel() else 1,), -1, dtype=torch.long)
    for p, f in folds.items():
        if p < table.numel():
            table[p] = f
    out = table[pic.long().cpu()]
    if bool((out < 0).any()):
        raise ValueError("a row's picture has no fold")
    return out.to(pic.device)


class Scaling:
    """A channel's mean and deviation learned from the rows given to ``fit`` (float64 sums); a channel whose deviation
    is below 1e-12 of the largest is scaled by 1. ``apply`` centers and scales other rows by them (float32)."""

    def __init__(self, mean: Tensor, std: Tensor):
        self.mean, self.std = mean.float(), std.float()

    @staticmethod
    def fit(x: Tensor, center: bool = True) -> "Scaling":
        x64 = x.double()
        n = max(1, x.shape[0])
        mean = x64.sum(0) / n if center else torch.zeros(x.shape[1], dtype=torch.float64, device=x.device)
        var = ((x64 - mean) ** 2).sum(0) / n
        std = var.sqrt()
        floor = float(std.max()) * 1e-12 if std.numel() else 0.0
        std = torch.where(std > floor, std, torch.ones_like(std))
        return Scaling(mean, std)

    def apply(self, x: Tensor) -> Tensor:
        return (x.float() - self.mean.to(x.device)) / self.std.to(x.device)

    def tensors(self, prefix: str) -> Dict[str, Tensor]:
        return {f"{prefix}mean": self.mean.cpu(), f"{prefix}std": self.std.cpu()}


# ------------------------------------------------------------------ products and ridge
def gram(x: Tensor, y: Optional[Tensor] = None, chunk: int = 16384) -> Tensor:
    """x^T y (x^T x when y is None) in float64 from float32 products of row chunks, summed in float64."""
    y_ = x if y is None else y
    out = torch.zeros(x.shape[1], y_.shape[1], dtype=torch.float64, device=x.device)
    for s in range(0, x.shape[0], int(chunk)):
        out += (x[s:s + chunk].float().T @ y_[s:s + chunk].float()).double()
    return out


def penalty_grid(x: Tensor, count: int = 9) -> List[float]:
    """``count`` penalties a decade apart centered on the mean squared row norm of ``x`` (n x d)."""
    m = float((x.double() ** 2).sum(1).mean()) if x.numel() else 1.0
    m = m if m > 0 else 1.0
    half = (int(count) - 1) / 2
    return [m * 10.0 ** (i - half) for i in range(int(count))]


class RidgePath:
    """The ridge maps W(lam) = (x^T x + lam I)^-1 x^T y for many penalties from ONE eigen-decomposition of the smaller
    Gram matrix (x^T x when rows >= columns, else x x^T: the dual form). x and y are taken as given (center them first).
    ``weights(lam)`` float64 [d, q]; ``predict(x_new, lam)`` float32 [n, q]."""

    def __init__(self, x: Tensor, y: Tensor):
        self.n, self.d = x.shape
        self.dual = self.n < self.d
        if self.dual:
            s, u = torch.linalg.eigh(gram(x.T))

            self.s, self.u = s.clamp_min(0.0), u
            self.uty = u.T @ y.double()
            self.x = x
        else:
            g = gram(x)
            s, v = torch.linalg.eigh(g)
            self.s, self.v = s.clamp_min(0.0), v
            self.vtxy = v.T @ gram(x, y)

    def weights(self, lam: float) -> Tensor:
        inv = 1.0 / (self.s + float(lam))
        if self.dual:
            alpha = self.u @ (inv[:, None] * self.uty)
            return self.x.double().T @ alpha
        return self.v @ (inv[:, None] * self.vtxy)

    def predict(self, x_new: Tensor, lam: float) -> Tensor:
        return (x_new.double() @ self.weights(lam)).float()


def ridge(x: Tensor, y: Tensor, lam: float) -> Tensor:
    """The float64 ridge map [d, q] of one penalty."""
    return RidgePath(x, y).weights(lam)


# ------------------------------------------------------------------ the dictionary
def unit_view(y: Tensor, scaling: Scaling, floor: float = 1e-6) -> Tuple[Tensor, Tensor]:
    """(view float32 [m, C], kept bool [n]): the rows centered and scaled by ``scaling``, then set to length 1; a row
    whose scaled norm is below ``floor`` is left out (kept False)."""
    z = scaling.apply(y)
    nrm = z.norm(dim=1)
    kept = nrm >= float(floor)
    return z[kept] / nrm[kept, None], kept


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
    with _side_by_side(v.device):                                  # the chunks' refits side by side (``_lanes``)
        for s in range(0, max(1, v.shape[0]), int(chunk)):
            i, x = _encode_rows(v[s:s + int(chunk)], pf, gpp, a, int(steps))
            idx_parts.append(i)
            val_parts.append(x)
    return torch.cat(idx_parts), torch.cat(val_parts)


def _encode_rows(v: Tensor, pf: Tensor, gpp: Tensor, a: int, steps: int) -> Tuple[Tensor, Tensor]:
    return _codes(v.float() @ pf.T, gpp, a, steps)


def encode_many(v: Tensor, ps: Sequence[Tensor], active: int, steps: int = REFIT_STEPS,
                chunk: int = CODE_CHUNK) -> List[Tuple[Tensor, Tensor]]:
    """``encode`` against several dictionaries at once: one product of each chunk of rows with all their prototypes
    (one pass over the rows), then each dictionary's codes from its own columns."""
    k = ps[0].shape[0]
    a = min(int(active), k)
    pall = torch.cat([p.float() for p in ps])
    gpps = [p.float() @ p.float().T for p in ps]
    parts: List[List[Tuple[Tensor, Tensor]]] = [[] for _ in ps]
    with _side_by_side(v.device):                                  # the refits side by side (``_lanes``)
        for s in range(0, max(1, v.shape[0]), int(chunk)):
            b = v[s:s + int(chunk)].float() @ pall.T
            for j, g in enumerate(gpps):
                parts[j].append(_codes(b[:, j * k:(j + 1) * k], g, a, int(steps)))
    return [(torch.cat([i for i, _ in pj]), torch.cat([x for _, x in pj])) for pj in parts]


def _codes(b_all: Tensor, gpp: Tensor, a: int, steps: int) -> Tuple[Tensor, Tensor]:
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
    return idx, _refit(g, b, val, step, int(steps))


REFIT_GRAPHS = True     # on a CUDA device, replay the refit's steps from a CUDA graph (``_refit``)
REFIT_LANES = 4         # the CUDA streams a coding pass runs its independent refits on, side by side (``_side_by_side``)


def _refit(g: Tensor, b: Tensor, val: Tensor, step: Tensor, steps: int) -> Tensor:
    """The refit of ``_codes`` (float32 [n, a]): ``steps`` steps of accelerated projected gradient from ``val`` on the
    small Gram matrices ``g`` [n, a, a] and products ``b`` [n, a], step sizes ``step`` [n] (``_refit_steps``). On a CUDA
    device, with ``REFIT_GRAPHS``, the steps are replayed from a CUDA graph captured once for each shape
    (``_RefitGraph``): the same kernels in the same order on copies of the same inputs, so the same numbers, without
    a launch from the host for each kernel. Inside a coding pass (``encode``, ``encode_many``) the replay goes to the
    pass's next lane, a stream of its own, where it runs beside the pass's other refits, each on its own graph and
    buffers; the pass waits for its lanes before it uses a result. Outside a pass the graph is kept for each stream, so
    two streams never share a graph's buffers. A device's graphs and lanes belong to the first host thread that uses
    them (``_mine``). Inside another capture, for no rows, on any other device, and on any other thread, the steps
    run as written."""
    if (REFIT_GRAPHS and g.is_cuda and g.shape[0] > 0 and not torch.cuda.is_current_stream_capturing()
            and _mine(g.device)):
        lanes = _OPEN_PASS.get(g.device)
        lane = lanes.take() if lanes is not None else None
        where = (("lane", lane[0]) if lane is not None
                 else ("stream", torch.cuda.current_stream(g.device).cuda_stream))
        key = (tuple(g.shape), g.dtype, g.device, int(steps), where)
        graph = _REFIT_GRAPHS.get(key)
        if graph is None:
            _make_room()
            graph = _REFIT_GRAPHS[key] = _RefitGraph(g, b, val, step, int(steps))
        else:
            _REFIT_GRAPHS.move_to_end(key)                  # the most recently used is released last
        if lane is None:
            return graph(g, b, val, step)
        here = torch.cuda.current_stream(g.device)
        stream = lane[1]
        stream.wait_stream(here)                            # the lane starts after the inputs are made
        with torch.cuda.stream(stream):
            out = graph(g, b, val, step)
        for t in (g, b, val, step):                         # read on the lane: kept until the lane is done with them
            t.record_stream(stream)
        out.record_stream(here)                             # made on the lane, used by the pass after it waits
        return out
    return _refit_steps(g, b, val, step, int(steps))


class _Lanes:
    """The lanes of one coding pass on one device: ``REFIT_LANES`` streams taken in turn, and the ones it used."""

    def __init__(self, dev: torch.device):
        want = max(1, int(REFIT_LANES))
        have = _LANE_STREAMS.setdefault(dev, [])
        while len(have) < want:                             # REFIT_LANES may have been raised since the last pass
            have.append(torch.cuda.Stream(device=dev))
        self.streams = have[:want]
        self.next = 0
        self.used = set()

    def take(self) -> Tuple[int, "torch.cuda.Stream"]:
        i = self.next
        self.next = (i + 1) % len(self.streams)
        self.used.add(i)
        return i, self.streams[i]


class _side_by_side:
    """A coding pass on ``dev``: inside it each refit replay goes to the next lane (``_refit``). On leaving any pass,
    an inner one too, the current stream waits for every lane used so far, so whatever follows the pass sees every
    result; the outermost pass closes the lanes. A pass on the processor, inside a capture, or without graphs or lanes
    changes nothing."""

    def __init__(self, dev):
        self.dev = torch.device(dev)
        self.lanes = None
        self.outermost = False

    def __enter__(self):
        if (REFIT_GRAPHS and int(REFIT_LANES) > 1 and self.dev.type == "cuda"
                and not torch.cuda.is_current_stream_capturing()):
            if self.dev.index is None:
                self.dev = torch.device("cuda", torch.cuda.current_device())
            if not _mine(self.dev):                         # another thread's pass: its refits run the steps
                return self
            self.lanes = _OPEN_PASS.get(self.dev)
            if self.lanes is None:
                self.lanes = _OPEN_PASS[self.dev] = _Lanes(self.dev)
                self.outermost = True
        return self

    def __exit__(self, *exc) -> bool:
        if self.lanes is not None:
            here = torch.cuda.current_stream(self.dev)
            for i in sorted(self.lanes.used):
                here.wait_stream(self.lanes.streams[i])
            if self.outermost:
                del _OPEN_PASS[self.dev]
        return False


_OPEN_PASS: Dict[torch.device, _Lanes] = {}
_LANE_STREAMS: Dict[torch.device, list] = {}
_OWNERS: Dict[torch.device, int] = {}


def _mine(dev: torch.device) -> bool:
    """Whether the calling host thread may use the graphs and lanes of ``dev``: the first thread that uses them owns
    them (a graph's buffers and a pass's lanes are the state of one host caller); any other thread runs the steps as
    written, with the same numbers, only slower. ``clear_refit_graphs`` releases the ownership."""
    me = threading.get_ident()
    return _OWNERS.setdefault(dev, me) == me


def _refit_steps(g: Tensor, b: Tensor, val: Tensor, step: Tensor, steps: int) -> Tensor:
    """The steps of the refit as v0.21.0 ran them inside ``_codes``, unchanged."""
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
    return x


class _RefitGraph:
    """``_refit_steps`` captured once as a CUDA graph for one shape, dtype, device and number of steps. Its inputs are
    contiguous buffers of the shapes ``_codes`` makes (the outputs of topk, gather and the Gram gather are contiguous,
    so the eager steps run on the same layouts); a call copies the inputs in, replays the graph on the current stream
    and returns a copy of the result (the next replay writes over the graph's own)."""

    def __init__(self, g: Tensor, b: Tensor, val: Tensor, step: Tensor, steps: int):
        dev = g.device
        self.steps = int(steps)
        with torch.cuda.device(dev):                        # made and captured on the inputs' own device
            self.inputs = tuple(torch.empty(t.shape, dtype=t.dtype, device=dev) for t in (g, b, val, step))
            here = torch.cuda.current_stream(dev)
            side = torch.cuda.Stream(device=dev)
            side.wait_stream(here)
            for given in (g, b, val, step):                 # read on the side stream: kept until it is done with them
                given.record_stream(side)
            with torch.cuda.stream(side):                   # the warm-up a capture needs (the library's handles)
                for mine, given in zip(self.inputs, (g, b, val, step)):
                    mine.copy_(given)
                _refit_steps(*self.inputs, self.steps)
            here.wait_stream(side)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.out = _refit_steps(*self.inputs, self.steps)

    def __call__(self, g: Tensor, b: Tensor, val: Tensor, step: Tensor) -> Tensor:
        for mine, given in zip(self.inputs, (g, b, val, step)):
            mine.copy_(given)
        self.graph.replay()
        return self.out.clone()


REFIT_GRAPH_MAX = 64    # the most refit graphs kept at once; the least recently used is released first (``_make_room``)
_REFIT_GRAPHS: "OrderedDict[tuple, _RefitGraph]" = OrderedDict()


def _make_room() -> None:
    """Before a new capture, while ``REFIT_GRAPH_MAX`` or more graphs are kept: each graph to be released is released
    only after its device has finished its work (so no replay of it is still running), least recently used first."""
    while len(_REFIT_GRAPHS) >= max(1, int(REFIT_GRAPH_MAX)):
        key = next(iter(_REFIT_GRAPHS))
        torch.cuda.synchronize(key[2])
        del _REFIT_GRAPHS[key]


def clear_refit_graphs() -> int:
    """Releases every captured refit graph (their buffers and memory pools) once their devices have finished their
    work, and the devices' ownership (``_mine``); returns how many graphs there were."""
    n = len(_REFIT_GRAPHS)
    for dev in {key[2] for key in _REFIT_GRAPHS}:
        torch.cuda.synchronize(dev)
    _REFIT_GRAPHS.clear()
    _OWNERS.clear()
    return n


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
    """sum over rows of || v - decode(encode(v)) ||^2 (float64 sum): ``chunk`` rows at a time, each chunk's sum added
    in order. When ``chunk`` is at most ``CODE_CHUNK`` (the default) every chunk is coded in one pass (``encode`` with
    the same chunks, so the same calls, their refits side by side on a card); a larger chunk is coded on its own."""
    tot = 0.0
    if 0 < int(chunk) <= CODE_CHUNK and v.shape[0] > 0:
        idx, val = encode(v, p, active, chunk=int(chunk))
        for s in range(0, v.shape[0], int(chunk)):
            x = v[s:s + int(chunk)]
            tot += float(((x - decode(idx[s:s + int(chunk)], val[s:s + int(chunk)], p)) ** 2).double().sum())
        return tot
    for s in range(0, v.shape[0], chunk):
        x = v[s:s + chunk]
        idx, val = encode(x, p, active)
        tot += float(((x - decode(idx, val, p)) ** 2).double().sum())
    return tot


def variance_explained(v: Tensor, p: Tensor, active: int) -> float:
    """1 - the rows' squared residual / their squared size (float64 sums)."""
    size = float((v.double() ** 2).sum())
    return 1.0 - residual_energy(v, p, active) / size if size > 0 else float("nan")


def _sqdist(v: Tensor, rows: Tensor) -> Tensor:
    """float64 [m, n] on the CPU: the squared distance of every row of ``v`` to each of ``rows`` [m, C]."""
    return ((v.float() * v.float()).sum(1)[None] - 2 * rows.float() @ v.float().T +
            (rows.float() * rows.float()).sum(1)[:, None]).clamp_min(0.0).double().cpu()


def _start(v: Tensor, k: int, g: torch.Generator) -> Tensor:
    """K rows by GREEDY squared-distance sampling: the first uniformly; then at each step 2 + floor(ln K) candidate
    rows drawn (with replacement) in proportion to their squared distance from the rows taken so far, and the one
    that leaves the smallest summed squared distance is taken; from the CPU generator ``g``."""
    n = v.shape[0]
    tries = 2 + int(math.log(int(k))) if int(k) > 1 else 1
    first = int(torch.randint(n, (1,), generator=g))
    chosen = [first]
    d2 = _sqdist(v, v[first:first + 1])[0]
    for _ in range(1, int(k)):
        w = d2.clamp_min(0.0)
        if float(w.sum()) <= 0:
            cand = torch.randint(n, (tries,), generator=g)
        else:
            cand = torch.multinomial(w / w.sum(), tries, replacement=True, generator=g)
        dc = torch.minimum(d2[None], _sqdist(v, v[cand.to(v.device)]))       # [tries, n]
        best = int(torch.argmin(dc.sum(1)))
        chosen.append(int(cand[best]))
        d2 = dc[best]
    return v[torch.tensor(chosen, device=v.device)].clone()


STARTS = 4


def fit_dictionary(v: Tensor, k: int, active: int, tag: str, rounds: int = 50, starts: int = STARTS,
                   record: Optional[list] = None, swap: bool = True, together: bool = True) -> Tensor:
    """float32 [K, C] prototypes of length 1 for the rows ``v`` (length 1): ``starts`` fits, each from its own start
    (greedy squared-distance seeding from ``seeded(f"{tag}/start{s}")``, ``_start``) followed by ``rounds`` rounds of
    codes and prototypes; with ``together`` the starts' rounds run side by side (one pass over the rows a round for
    all of them, ``_rounds_many``), else one after another (``fit_one``): the same arithmetic. The fit with the
    smallest squared residual ON THE ROWS IT WAS FITTED ON is kept (a tie: the lower start index), then, with
    ``swap``, improved by ``swap_step`` on the same rows. ``record``, when a list, receives the squared residual of
    every start in order and, with ``swap``, the residual after the swaps. The same tag gives the same dictionary."""
    if v.shape[0] < int(k):
        raise ValueError(f"{v.shape[0]} rows cannot start {k} prototypes")
    n_st = max(1, int(starts))
    if together:
        ps = _rounds_many(v, [_start(v, k, seeded(f"{tag}/start{s}")) for s in range(n_st)], active, rounds)
        res = [residual_energy(v, p, active) for p in ps]
    else:
        ps = [fit_one(v, k, active, f"{tag}/start{s}", rounds) for s in range(n_st)]
        res = [residual_energy(v, p, active) for p in ps]
    i = min(range(n_st), key=lambda s: (res[s], s))            # the lower start index wins a tie
    best = ps[i]
    swaps = 0
    if swap:
        best, swaps = swap_step(v, best, active)
    if record is not None:
        record.extend(res)
        if swap:
            record.append(residual_energy(v, best, active))
    return best


def fit_one(v: Tensor, k: int, active: int, tag: str, rounds: int = 50) -> Tensor:
    """One fit from one start: K rows by ``_start`` from ``seeded(tag)``, then ``rounds`` rounds of codes
    (``encode``) and prototypes (least squares of the rows on their codes, a ridge of 1e-6 on the K x K Gram, each
    prototype set to length 1); a prototype no row uses is drawn again from DISTINCT rows of the largest residuals
    (ties by index)."""
    g = seeded(tag)
    return _rounds(v, _start(v, k, g), active, rounds)


def _rounds(v: Tensor, p: Tensor, active: int, rounds: int) -> Tensor:
    return _rounds_many(v, [p], active, rounds)[0]


def _prototype_update(v: Tensor, c: Tensor, cc: Tensor, cv: Tensor, p: Tensor) -> Tensor:
    """New prototypes from the codes c [n, K], their Gram cc and products cv = c^T v (least squares with a ridge of
    1e-6, each set to length 1); one no row uses is drawn again from distinct rows of the largest residuals."""
    k = p.shape[0]
    eye = torch.eye(int(k), dtype=torch.float64, device=v.device)
    used = (c > 0).any(0)
    new = torch.linalg.solve(cc + 1e-6 * eye, cv).float()
    nrm = new.norm(dim=1)
    ok = used & (nrm > 1e-12)
    new = torch.where(ok[:, None], new / nrm.clamp_min(1e-12)[:, None], p)
    if not bool(ok.all()):
        res = ((v - c @ new) ** 2).sum(1)
        order = torch.sort(res.cpu(), descending=True, stable=True).indices
        for j, i in enumerate(torch.nonzero(~ok).reshape(-1).tolist()):
            new[i] = v[int(order[j])]
    return new


def _rounds_many(v: Tensor, ps: List[Tensor], active: int, rounds: int) -> List[Tensor]:
    """The rounds of several dictionaries side by side: each round codes the rows against all of them in one pass
    (``encode_many``) and takes every dictionary's c^T v from one product of the joined codes."""
    k = ps[0].shape[0]
    for _ in range(int(rounds)):
        codes = encode_many(v, ps, active)
        cs = [dense_codes(i, x, k) for i, x in codes]
        joined = torch.cat(cs, 1) if len(cs) > 1 else cs[0]
        cv = gram(joined, v)
        ps = [_prototype_update(v, c, gram(c), cv[j * k:(j + 1) * k], p) for j, (c, p) in enumerate(zip(cs, ps))]
    return ps


SWAP_ROUNDS = 5


def swap_step(v: Tensor, p: Tensor, active: int, tries: Optional[int] = None,
              rounds: int = SWAP_ROUNDS) -> Tuple[Tensor, int]:
    """(prototypes, swaps kept): after the rounds, at most K tries: the least useful prototype (the smallest total
    squared code over the rows, ties by index) is drawn again at the row of the largest squared residual among the rows
    whose cosine with every prototype is under 0.99 (ties by index), ``rounds`` more rounds are run, and the result is
    kept only if the squared residual on these rows has fallen. After a try that is not kept, the next try draws the
    same prototype at the next such row (the rows are ranked again after every kept swap), so no try repeats one."""
    k = p.shape[0]
    tries = k if tries is None else int(tries)
    cur = residual_energy(v, p, active)
    kept, j, ranked, worst = 0, 0, None, None
    for _ in range(tries):
        if ranked is None:
            idx, val = encode(v, p, active)
            cost = torch.zeros(k, dtype=torch.float64, device=v.device).index_add_(
                0, idx.reshape(-1), (val.double() ** 2).reshape(-1))
            worst = int(torch.argsort(cost.cpu(), stable=True)[0])
            res = ((v - decode(idx, val, p)) ** 2).sum(1)
            far = (v.float() @ p.float().T).amax(1) < 0.99
            res = torch.where(far, res, torch.full_like(res, -1.0))
            order = torch.sort(res.cpu(), descending=True, stable=True).indices
            ranked = order[:int(far.sum())]
            j = 0
        if j >= ranked.numel():
            break
        trial = p.clone()
        trial[worst] = v[int(ranked[j])]
        trial = _rounds(v, trial, active, rounds)
        r = residual_energy(v, trial, active)
        if r < cur:
            p, cur, kept, ranked = trial, r, kept + 1, None
        else:
            j += 1
    return p, kept


def principal_directions(v: Tensor) -> Tensor:
    """float64 [C, C]: the eigenvectors of the rows' second moment, largest first."""
    s, u = torch.linalg.eigh(gram(v))
    return u.flip(1)


def principal_explained(v: Tensor, u: Tensor, r: int) -> float:
    """1 - the squared residual of the rows projected on the first ``r`` columns of ``u`` / their squared size."""
    ur = u[:, :int(r)].float()
    proj = v.float() @ ur
    size = float((v.double() ** 2).sum())
    return 1.0 - (size - float((proj.double() ** 2).sum())) / size if size > 0 else float("nan")


def usage(idx: Tensor, val: Tensor, k: int) -> Tensor:
    """float64 [K]: how many rows each bucket is active on."""
    act = (val > 0)
    out = torch.zeros(int(k), dtype=torch.float64, device=idx.device)
    return out.index_add_(0, idx[act], torch.ones(int(act.sum()), dtype=torch.float64, device=idx.device))


def balance(counts: Tensor) -> dict:
    """{"entropy_over_log_k", "smallest_share"} of the buckets' shares of use."""
    k = counts.numel()
    tot = float(counts.sum())
    if tot <= 0 or k < 2:
        return {"entropy_over_log_k": None, "smallest_share": None}
    share = counts.double() / tot
    nz = share[share > 0]
    return {"entropy_over_log_k": float(-(nz * nz.log()).sum() / math.log(k)), "smallest_share": float(share.min())}


def coactivation_lift(idx: Tensor, val: Tensor, k: int) -> Tensor:
    """float64 [K, K]: log((n_ij + 0.5) / (n p_i p_j + 0.5)), how much more often two buckets are active together than
    independence gives (n rows, p_i a bucket's rate, n_ij the rows where both are active)."""
    a = dense_codes(idx, val, k) > 0
    af = a.double()
    n = max(1, a.shape[0])
    nij = af.T @ af
    p = af.sum(0) / n
    return torch.log((nij + 0.5) / (n * p[:, None] * p[None, :] + 0.5))


def lift_agreement(l1: Tensor, l2: Tensor) -> Optional[float]:
    """The correlation over pairs i < j of two lift matrices (None when fewer than three pairs or no spread)."""
    k = l1.shape[0]
    iu = torch.triu_indices(k, k, 1)
    a, b = l1[iu[0], iu[1]].double(), l2[iu[0], iu[1]].double()
    if a.numel() < 3:
        return None
    a, b = a - a.mean(), b - b.mean()
    den = float(a.norm() * b.norm())
    return float((a * b).sum()) / den if den > 0 else None


# ------------------------------------------------------------------ the Gaussian reference
class Gaussian:
    """A Gaussian of the rows' mean and covariance (float64 sums; a float64 Cholesky factor, with a ridge of 1e-10 of
    the mean variance added, then ten times more, until it factors)."""

    def __init__(self, x: Tensor):
        x64 = x.double()
        n = max(2, x.shape[0])
        self.mean = x64.mean(0)
        xc = x - self.mean.float()
        cov = gram(xc) / (n - 1)
        scale = float(torch.diagonal(cov).mean()) or 1.0
        eye = torch.eye(cov.shape[0], dtype=torch.float64, device=x.device)
        jitter = 0.0
        for _ in range(12):
            l, info = torch.linalg.cholesky_ex(cov + jitter * eye)
            if int(info) == 0:
                break
            jitter = 1e-10 * scale if jitter == 0 else jitter * 10
        else:
            raise RuntimeError("the covariance did not factor")
        self.factor, self.jitter = l, jitter

    def draw(self, n: int, tag: str, chunk: int = 65536) -> Tensor:
        """float32 [n, C] rows from ``seeded(tag)`` (normal numbers drawn on the CPU, products in float32)."""
        g = seeded(tag)
        c = self.factor.shape[0]
        lf = self.factor.float()
        out = []
        for s in range(0, int(n), chunk):
            z = torch.randn(min(chunk, int(n) - s), c, generator=g).to(lf.device)
            out.append(z @ lf.T + self.mean.float())
        return torch.cat(out) if out else torch.zeros(0, c, device=lf.device)


# ------------------------------------------------------------------ matching
def assignment(cost: List[List[float]]) -> List[int]:
    """The column assigned to each row minimizing the summed cost of a square matrix (the Hungarian method)."""
    n = len(cost)
    inf = float("inf")
    u, v = [0.0] * (n + 1), [0.0] * (n + 1)
    p, way = [0] * (n + 1), [0] * (n + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], inf, 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    out = [0] * n
    for j in range(1, n + 1):
        if p[j]:
            out[p[j] - 1] = j - 1
    return out


def match_cosine(a: Tensor, b: Tensor) -> dict:
    """The best one-to-one assignment of the rows of ``a`` [K, C] to rows of ``b`` [K', C] on cosine (the smaller set
    is matched entirely): {"mean": the mean matched cosine, "cosines": each matched pair's, "pairs": [(i, j)]}."""
    an = a.double() / a.double().norm(dim=1, keepdim=True).clamp_min(1e-30)
    bn = b.double() / b.double().norm(dim=1, keepdim=True).clamp_min(1e-30)
    cos = (an @ bn.T).cpu()
    ka, kb = cos.shape
    n = max(ka, kb)
    sq = torch.zeros(n, n, dtype=torch.float64)
    sq[:ka, :kb] = cos
    cols = assignment((-sq).tolist())
    pairs = [(i, cols[i]) for i in range(n) if i < ka and cols[i] < kb]
    vals = [float(cos[i, j]) for i, j in pairs]
    return {"mean": sum(vals) / len(vals) if vals else None, "cosines": vals, "pairs": pairs}


# ------------------------------------------------------------------ the logistic model
def _loss(logits: Tensor, y: Tensor, wt: Tensor, wp: Optional[Tensor], lam: float, free: int) -> Tensor:
    """float64 [B]: the mean cross entropy over rows plus lam / 2 the squared weights (the first ``free`` token
    weights, the intercept, are not penalized)."""
    ce = torch.nn.functional.binary_cross_entropy_with_logits(logits.double(), y.double(), reduction="none").mean(0)
    pen = (wt[:, free:] ** 2).sum(1)
    if wp is not None:
        pen = pen + (wp ** 2).sum(1)
    return ce + 0.5 * float(lam) * pen


class Logistic:
    """One L2 logistic model per target column, in factored form: logits = x_tok w_tok + (x_pic w_pic)[the row's
    picture]. ``wt`` float64 [B, dt], ``wp`` float64 [B, dp] or None. ``probabilities`` float32 [n, B]."""

    def __init__(self, wt: Tensor, wp: Optional[Tensor], steps: List[int], route: str):
        self.wt, self.wp, self.steps, self.route = wt, wp, steps, route

    def logits(self, xt: Tensor, xp: Optional[Tensor], pic: Optional[Tensor]) -> Tensor:
        out = xt.float() @ self.wt.float().T
        if self.wp is not None:
            out = out + (xp.float() @ self.wp.float().T)[pic]
        return out

    def probabilities(self, xt, xp, pic) -> Tensor:
        return torch.sigmoid(self.logits(xt, xp, pic))


def newton_system(xt: Tensor, xp: Optional[Tensor], pic: Optional[Tensor], d: Tensor, lam: float, free: int,
                  n: int) -> Tuple[Tensor, Optional[Tensor], Optional[Tensor], Optional[Tensor]]:
    """The blocks of one target's Newton matrix (float64; products float32): H_tt, H_tp, the picture weights D_p and
    nothing else (H_pp = x_pic^T diag(D_p) x_pic + lam I is applied, never built, by the routes that need not)."""
    dt = xt.shape[1]
    w = (d / n).float()
    htt = gram(xt * w[:, None], xt)
    pen = torch.full((dt,), float(lam), dtype=torch.float64, device=xt.device)
    pen[:free] = 0.0
    htt = htt + torch.diag(pen)
    if xp is None:
        return htt, None, None, None
    npic = xp.shape[0]
    m = torch.zeros(npic, dt, dtype=torch.float32, device=xt.device).index_add_(0, pic, xt * w[:, None])
    htp = gram(m, xp)
    dpic = torch.zeros(npic, dtype=torch.float64, device=xt.device).index_add_(0, pic, w.double())
    return htt, htp, dpic, None


def solve_newton(xt, xp, pic, d, g_t, g_p, lam, free, n, route: str) -> Tuple[Tensor, Optional[Tensor]]:
    """(step_tok, step_pic) solving the Newton system of one target. Routes: ``float64`` (the whole matrix built and
    solved in float64), ``float32`` (built from the same blocks and solved in float32), ``pictures`` (float64 through
    the pictures: the picture block inverted by the matrix inversion lemma with an n_pic x n_pic system, then the token
    block's Schur complement)."""
    htt, htp, dpic, _ = newton_system(xt, xp, pic, d, lam, free, n)
    if xp is None:
        if route == "float32":
            return torch.linalg.solve(htt.float(), g_t.float()).double(), None
        return torch.linalg.solve(htt, g_t), None
    xp64 = xp.double()
    if route in ("float64", "float32"):
        hpp = (xp64 * dpic[:, None]).T @ xp64 + float(lam) * torch.eye(xp.shape[1], dtype=torch.float64,
                                                                         device=xp.device)
        top = torch.cat([htt, htp], 1)
        bot = torch.cat([htp.T, hpp], 1)
        h = torch.cat([top, bot], 0)
        g = torch.cat([g_t, g_p])
        s = torch.linalg.solve(h.float(), g.float()).double() if route == "float32" else torch.linalg.solve(h, g)
        return s[:htt.shape[0]], s[htt.shape[0]:]
    if route != "pictures":
        raise ValueError(f"unknown route {route!r}")
    lam = float(lam)
    dh = dpic.clamp_min(0.0).sqrt()
    k = xp64 @ xp64.T
    inner = lam * torch.eye(k.shape[0], dtype=torch.float64, device=k.device) + dh[:, None] * k * dh[None, :]
    chol = torch.linalg.cholesky(inner)

    def hpp_inv(m: Tensor) -> Tensor:                    # m [dp, r]
        t = dh[:, None] * (xp64 @ m)
        t = torch.cholesky_solve(t, chol)
        return (m - xp64.T @ (dh[:, None] * t)) / lam

    a_inv_bt = hpp_inv(htp.T)                            # [dp, dt]
    schur = htt - htp @ a_inv_bt
    rhs = g_t - htp @ hpp_inv(g_p[:, None]).reshape(-1)
    st = torch.linalg.solve(schur, rhs)
    sp = hpp_inv((g_p - htp.T @ st)[:, None]).reshape(-1)
    return st, sp


def choose_route(dt: int, dp: int, npic: int, device: torch.device) -> str:
    """``pictures`` when there are more picture predictors than pictures; else ``float64`` for a system of at most
    1,024 unknowns or on the CPU; else ``float32``."""
    if dp > npic:
        return "pictures"
    if dt + dp <= 1024 or device.type == "cpu":
        return "float64"
    return "float32"


def fit_logistic(xt: Tensor, y: Tensor, lam: float, xp: Optional[Tensor] = None, pic: Optional[Tensor] = None,
                 free: int = 1, steps: int = 30, tol: float = 1e-7, route: str = "auto") -> Logistic:
    """One L2 logistic model per column of ``y`` [n, B] (values 0 / 1), EACH FITTED ON ITS OWN by damped Newton steps
    (at most ``steps``; a step is halved, up to 20 times, until the column's loss does not rise; stopped when the
    relative change of its loss is below ``tol``). ``xt`` [n, dt] the token predictors (the first ``free`` columns, an
    intercept, unpenalized), ``xp`` [n_pic, dp] the picture predictors (constant over a picture) with ``pic`` [n] each
    row's picture. Products float32; the loss, the gradient and the steps float64. No column shares a step."""
    n, b = y.shape
    dt = xt.shape[1]
    dp = xp.shape[1] if xp is not None else 0
    if route == "auto":
        route = choose_route(dt, dp, xp.shape[0] if xp is not None else 0, xt.device)
    wt = torch.zeros(b, dt, dtype=torch.float64, device=xt.device)
    wp = torch.zeros(b, dp, dtype=torch.float64, device=xt.device) if xp is not None else None
    model = Logistic(wt, wp, [0] * b, route)
    yf = y.float()
    for j in range(b):
        wtj = wt[j:j + 1].clone()
        wpj = wp[j:j + 1].clone() if wp is not None else None
        yj = yf[:, j:j + 1]

        def logit(a, c):
            out = xt.float() @ a.float().T
            if c is not None:
                out = out + (xp.float() @ c.float().T)[pic]
            return out

        lg = logit(wtj, wpj)
        loss = _loss(lg, yj, wtj, wpj, lam, free)
        k = 0
        for k in range(1, int(steps) + 1):
            pr = torch.sigmoid(lg.double())
            r = (pr - yj.double())[:, 0]
            gt = gram(xt, r[:, None].float()).reshape(-1) / n
            pen = wtj[0].clone()
            pen[:free] = 0.0
            gt = gt + float(lam) * pen
            gp = None
            if xp is not None:
                rp = torch.zeros(xp.shape[0], dtype=torch.float64, device=xt.device).index_add_(0, pic, r)
                gp = (xp.double().T @ rp) / n + float(lam) * wpj[0]
            d = (pr * (1 - pr))[:, 0]
            st, sp = solve_newton(xt, xp, pic, d, gt, gp, lam, free, n, route)
            t = 1.0
            for _ in range(20):
                a = wtj - t * st[None]
                c = (wpj - t * sp[None]) if xp is not None else None
                lg2 = logit(a, c)
                new = _loss(lg2, yj, a, c, lam, free)
                if float(new) <= float(loss):
                    break
                t *= 0.5
            else:
                break
            change = abs(float(loss) - float(new)) / max(abs(float(loss)), 1e-30)
            wtj, wpj, lg, loss = a, c, lg2, new
            if change < float(tol):
                break
        wt[j] = wtj[0]
        if wp is not None:
            wp[j] = wpj[0]
        model.steps[j] = k
    return model


def cross_entropy(prob: Tensor, y: Tensor, eps: float = 1e-7) -> Tensor:
    """float64 [B]: the mean cross entropy of each column."""
    p = prob.double().clamp(eps, 1 - eps)
    yy = y.double()
    return -(yy * p.log() + (1 - yy) * (1 - p).log()).mean(0)


def best_f1_threshold(prob: Tensor, y: Tensor) -> Tuple[float, float]:
    """(threshold, F1) of one column: the threshold among the probabilities that gives the largest F1 (ties: the
    larger threshold)."""
    p = prob.double().cpu()
    t = y.bool().cpu()
    pos = int(t.sum())
    if pos == 0 or p.numel() == 0:
        return 1.0, 0.0
    order = torch.sort(p, descending=True, stable=True).indices
    ps, ts = p[order], t[order].double()
    tp = ts.cumsum(0)
    k = torch.arange(1, p.numel() + 1, dtype=torch.float64)
    f1 = 2 * tp / (k + pos)
    last = torch.ones_like(ps, dtype=torch.bool)
    last[:-1] = ps[:-1] != ps[1:]                    # a threshold is taken where the next probability is smaller
    f1 = torch.where(last, f1, torch.full_like(f1, -1.0))
    i = int(torch.argmax(f1))
    return float(ps[i]), float(f1[i])


def precision_recall(pred: Tensor, truth: Tensor) -> dict:
    tp = float((pred & truth).sum())
    fp = float((pred & ~truth).sum())
    fn = float((~pred & truth).sum())
    pr = tp / (tp + fp) if tp + fp > 0 else None
    rc = tp / (tp + fn) if tp + fn > 0 else None
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn > 0 else None
    return {"precision": pr, "recall": rc, "f1": f1}


# ------------------------------------------------------------------ small tallies
def entropy(counts: Tensor) -> float:
    c = counts.double()
    tot = float(c.sum())
    if tot <= 0:
        return 0.0
    p = c[c > 0] / tot
    return float(-(p * p.log()).sum())


def purity(joint: Tensor) -> Optional[float]:
    """1 - H(label given the bucket) / H(label) of a joint count table [K, labels], the buckets weighted by use (H(label)
    from the table's own label totals)."""
    tot = float(joint.sum())
    h = entropy(joint.sum(0))
    if tot <= 0 or h <= 0:
        return None
    cond = sum(float(joint[i].sum()) / tot * entropy(joint[i]) for i in range(joint.shape[0]))
    return 1.0 - cond / h


def sign_test(successes: int, n: int) -> Optional[float]:
    """The exact one-sided probability of at least ``successes`` of ``n`` under a fair coin."""
    if n <= 0:
        return None
    return sum(math.comb(n, k) for k in range(int(successes), n + 1)) / 2.0 ** n


def two_sample_z(u: Tensor, present: Tensor) -> Tensor:
    """float64 [V, K]: the two-sample z (unequal variances) of the columns of ``u`` [P, K] between the pictures where
    ``present`` [P, V] holds and those where it does not (0 where a side has fewer than two pictures or no spread)."""
    u = u.double()
    w = present.double()
    n1 = w.sum(0)[:, None]
    n0 = (1 - w).sum(0)[:, None]
    s1 = w.T @ u
    q1 = w.T @ (u * u)
    st, qt = u.sum(0)[None], (u * u).sum(0)[None]
    s0, q0 = st - s1, qt - q1
    m1 = s1 / n1.clamp_min(1)
    m0 = s0 / n0.clamp_min(1)
    v1 = (q1 - n1 * m1 * m1) / (n1 - 1).clamp_min(1)
    v0 = (q0 - n0 * m0 * m0) / (n0 - 1).clamp_min(1)
    se = (v1.clamp_min(0) / n1.clamp_min(1) + v0.clamp_min(0) / n0.clamp_min(1)).sqrt()
    ok = (n1 >= 2) & (n0 >= 2) & (se > 0)
    return torch.where(ok, (m1 - m0) / se.clamp_min(1e-300), torch.zeros_like(se))


def one_sample_z(v: Tensor, valid: Tensor) -> Tensor:
    """float64 [..., K]: the one-sample z over pictures (dimension 0) of ``v`` where ``valid`` holds (0 where fewer
    than two pictures or no spread)."""
    w = valid.double()
    v = torch.where(valid, v.double(), torch.zeros_like(v.double()))
    n = w.sum(0)
    m = v.sum(0) / n.clamp_min(1)
    var = ((v - m) ** 2 * w).sum(0) / (n - 1).clamp_min(1)
    se = (var / n.clamp_min(1)).sqrt()
    ok = (n >= 2) & (se > 0)
    return torch.where(ok, m / se.clamp_min(1e-300), torch.zeros_like(m))
