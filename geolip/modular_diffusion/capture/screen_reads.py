"""The reads of the response screen, on tensors in memory (the job that loads a capture, locks the choices and writes
the results is ``experiments.response_screen_reads``). Every function that CHOOSES (a penalty, a number of
directions, a dictionary's size) takes rows of the fit half only and chooses by grouped folds of its pictures; every
function that READS takes the choices as given and never chooses.

A TOKEN SET is a dict of tensors over n tokens: ``y`` [n, C] the target, optionally ``x`` [n, Cin] the module's input
and ``patch`` [n, P] the noisy latent under the token; ``level`` (an index into the levels), ``pos`` (y W + x),
``cell`` (the place cell) and ``pic`` (an index into the half's pictures), all long [n]; and the sizes ``L``, ``npos``,
``ncell``, ``npic``, ``H``, ``W``.

Read (a), the nested steps (each fitted on the fit half, scored on the read half; held-out R^2 = 1 - the read half's
squared error / its squared distance from the fit half's mean, summed over all coordinates):

    0 mean     the fit half's mean
    1 level    the mean at each level
    2 place    the mean at each (level, position)
    3 stream   one ridge map a level from the module's input (each channel centered and scaled) to the residual
    4 text     one ridge a level from a picture's text vector to the mean residual of its tokens at that level, every
               token of the picture given the picture's prediction (scored on the tokens)

Beside step 4: the same BY PLACE CELL (one ridge a level and cell) and POOLED over levels (one ridge for all levels:
an effect that flips sign between levels cancels there). A penalty is chosen from nine values a decade apart around
the design's mean squared row norm, which after the scaling is its number of channels.

THE CONTROLS of read (a): step 1, the level labels permuted within a picture; step 2, a cyclic shift of the grid a
picture; step 3, the input exchanged between pictures (a picture's token of rank j at a level takes the input of the
donor picture's token of rank j at that level: the reservoir holds the same number of tokens a (picture, level), but
not the same places, so the donor's token is at another place; where every place is held, as at the output, the
donor's token is at the same place); step 4, the text vectors exchanged between pictures. At a module the input of
step 3 enters CENTERED by its own (level, place) mean (learned on the training pictures; the donor token by the mean
at its own place): uncentered, the control's donor input breaks the zero sum of the step-2 residual at each place and
the control's held-out score falls below the model's with no effect present, so the bar passes too often; the
uncentered form is
kept beside it as a sensitivity row. Each control refits only
its own step, on the true steps before it, with the chosen penalties.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor

from . import screen_stats as S
from .taps import derangement, seeded

LEVEL_STEPS = ("mean", "level", "place", "stream", "text")
PENALTIES = 9


def penalty_values(d: int, count: int = PENALTIES) -> List[float]:
    """``count`` penalties a decade apart around ``d`` (the mean squared row norm of a design scaled channel by
    channel)."""
    half = (int(count) - 1) / 2
    return [max(1, int(d)) * 10.0 ** (i - half) for i in range(int(count))]


def _gmean(y: Tensor, g: Tensor, groups: int) -> Tensor:
    s = torch.zeros(int(groups), y.shape[1], dtype=torch.float64, device=y.device).index_add_(0, g, y.double())
    n = torch.zeros(int(groups), dtype=torch.float64, device=y.device).index_add_(
        0, g, torch.ones(g.shape[0], dtype=torch.float64, device=y.device))
    return (s / n.clamp_min(1)[:, None]).float()


def _sse(r: Tensor) -> float:
    return float((r.double() ** 2).sum())


def subset(ts: dict, mask: Tensor) -> dict:
    out = {}
    for k, v in ts.items():
        out[k] = v[mask] if isinstance(v, Tensor) and v.dim() >= 1 and v.shape[0] == mask.shape[0] else v
    return out


def derange(n: int, tag: str) -> Tensor:
    """long [n]: a permutation that moves every item (the identity for fewer than two)."""
    if n < 2:
        return torch.arange(max(0, n))
    return torch.tensor(derangement(n, tag), dtype=torch.long)


def permute_levels(ts: dict, tag: str) -> Tensor:
    """long [n]: each picture's level labels permuted among the levels by its own permutation."""
    g = seeded(tag)
    table = torch.argsort(torch.rand(ts["npic"], ts["L"], generator=g), dim=1)
    return table.to(ts["level"].device)[ts["pic"], ts["level"]]


def shift_places(ts: dict, tag: str) -> Tuple[Tensor, Tensor]:
    """(pos, cell) after a cyclic shift of the token grid by (dy, dx) drawn a picture."""
    g = seeded(tag)
    h, w = ts["H"], ts["W"]
    dy = torch.randint(h, (ts["npic"],), generator=g).to(ts["pos"].device)
    dx = torch.randint(w, (ts["npic"],), generator=g).to(ts["pos"].device)
    y, x = ts["pos"] // w, ts["pos"] % w
    y2, x2 = (y + dy[ts["pic"]]) % h, (x + dx[ts["pic"]]) % w
    return y2 * w + x2, cell_of(y2, x2, h, w, ts["cells_side"])


def cell_of(y: Tensor, x: Tensor, h: int, w: int, side: int = 4) -> Tensor:
    """The place cell of a token: a side x side grid of cells over the h x w grid (fewer cells when the grid is
    smaller than ``side``)."""
    cy, cx = min(int(side), h), min(int(side), w)
    return (y * cy // h) * cx + (x * cx // w)


def donor_ranks(ts: dict, donors: Tensor) -> Tensor:
    """long [n]: for each token, the token of rank j at the same level in the donor picture (``donors[pic]``), j its
    own rank among its picture's tokens at that level (-1 where the donor has no such token)."""
    key = ts["pic"] * ts["L"] + ts["level"]
    order = torch.sort(key, stable=True).indices
    sk = key[order]
    first = torch.ones_like(sk, dtype=torch.bool)
    first[1:] = sk[1:] != sk[:-1]
    start = torch.cummax(torch.where(first, torch.arange(sk.numel(), device=sk.device),
                                     torch.zeros_like(sk)), 0).values
    rank = torch.empty_like(key)
    rank[order] = torch.arange(sk.numel(), device=sk.device) - start
    width = int(rank.max()) + 1 if rank.numel() else 1
    table = torch.full((ts["npic"] * ts["L"], width), -1, dtype=torch.long, device=key.device)
    table[key, rank] = torch.arange(key.numel(), device=key.device)
    dkey = donors.to(key.device)[ts["pic"]] * ts["L"] + ts["level"]
    return table[dkey, rank]


# ------------------------------------------------------------------ read (a): the parts of a step
class Maps:
    """One ridge map a group (a level, or a (level, cell)): {group: (scaling, W float64 [d, C], target mean)}."""

    def __init__(self):
        self.maps: Dict[object, tuple] = {}

    def put(self, key, x: Tensor, y: Tensor, lam: float) -> None:
        sc = S.Scaling.fit(x)
        ym = y.double().mean(0)
        self.maps[key] = (sc, S.ridge(sc.apply(x), (y.double() - ym).float(), lam), ym)

    def predict(self, key, x: Tensor) -> Optional[Tensor]:
        if key not in self.maps:
            return None
        sc, w, ym = self.maps[key]
        return (sc.apply(x).double() @ w + ym).float()


def fit_means(y: Tensor, level: Tensor, pos: Tensor, ts: dict, use_level=True, use_place=True) -> dict:
    m0 = y.double().mean(0).float()
    out = {"m0": m0, "m1": None, "m2": None}
    res = y - m0
    if use_level:
        out["m1"] = _gmean(res, level, ts["L"])
        res = res - out["m1"][level]
    if use_place:
        if use_level:
            out["m2"] = _gmean(res, level * ts["npos"] + pos, ts["L"] * ts["npos"])
        else:
            out["m2"] = _gmean(res, pos, ts["npos"])
    return out


def apply_means(m: dict, y: Tensor, level: Tensor, pos: Tensor, ts: dict, upto: int = 2) -> List[Tensor]:
    """The residuals after step 0, 1 and 2 (a step left out repeats the residual before it)."""
    res = y - m["m0"]
    out = [res]
    if upto >= 1:
        if m["m1"] is not None:
            res = res - m["m1"][level]
        out.append(res)
    if upto >= 2:
        if m["m2"] is not None:
            res = res - (m["m2"][level * ts["npos"] + pos] if m["m1"] is not None else m["m2"][pos])
        out.append(res)
    return out


def fit_stream(x: Tensor, res: Tensor, level: Tensor, lams: Dict[int, float]) -> Maps:
    mp = Maps()
    for l, lam in lams.items():
        m = level == int(l)
        if int(m.sum()) >= 2:
            mp.put(int(l), x[m], res[m], lam)
    return mp


def apply_stream(mp: Maps, x: Tensor, level: Tensor) -> Tensor:
    out = torch.zeros(x.shape[0], next(iter(mp.maps.values()))[1].shape[1] if mp.maps else 0, device=x.device)
    for l in mp.maps:
        m = level == int(l)
        if bool(m.any()):
            out[m] = mp.predict(l, x[m])
    return out


def picture_targets(res: Tensor, pic: Tensor, keep: Tensor, npic: int) -> Tuple[Tensor, Tensor]:
    """(the mean residual of each picture's tokens among ``keep``, the pictures that have one)."""
    g = pic[keep]
    s = torch.zeros(npic, res.shape[1], dtype=torch.float64, device=res.device).index_add_(0, g, res[keep].double())
    n = torch.zeros(npic, dtype=torch.float64, device=res.device).index_add_(
        0, g, torch.ones(g.shape[0], dtype=torch.float64, device=res.device))
    have = n > 0
    return (s[have] / n[have, None]).float(), torch.nonzero(have).reshape(-1)


def text_groups(ts: dict, mode: str) -> List[Tuple[object, Tensor]]:
    """(key, token mask) of the text step's groups: a level (``picture``), a (level, cell) (``cell``) or all levels
    together (``pooled``, the samples a (picture, level))."""
    if mode == "picture":
        return [(l, ts["level"] == l) for l in range(ts["L"])]
    if mode == "cell":
        return [((l, c), (ts["level"] == l) & (ts["cell"] == c)) for l in range(ts["L"]) for c in range(ts["ncell"])]
    if mode == "pooled":
        return [("all", torch.ones_like(ts["level"], dtype=torch.bool))]
    raise ValueError(mode)


def _text_samples(ts: dict, res: Tensor, text: Tensor, key, mask: Tensor, mode: str):
    """(design rows, targets, the sample of each token in ``mask``) of one text group."""
    if mode == "pooled":
        sample = ts["pic"] * ts["L"] + ts["level"]
        t, have = picture_targets(res, sample, mask, ts["npic"] * ts["L"])
        x = text[have // ts["L"]]
        return x, t, have, sample
    t, have = picture_targets(res, ts["pic"], mask, ts["npic"])
    return text[have], t, have, ts["pic"]


def fit_text(ts: dict, res: Tensor, text: Tensor, lams: Dict[object, float], mode: str) -> Maps:
    mp = Maps()
    for key, mask in text_groups(ts, mode):
        k = _key(key)
        if k not in lams or not bool(mask.any()):
            continue
        x, t, _, _ = _text_samples(ts, res, text, key, mask, mode)
        if x.shape[0] >= 2:
            mp.put(k, x, t, lams[k])
    return mp


def apply_text(mp: Maps, ts: dict, text: Tensor, mode: str, width: int) -> Tensor:
    out = torch.zeros(ts["level"].shape[0], width, device=ts["level"].device)
    for key, mask in text_groups(ts, mode):
        k = _key(key)
        if k in mp.maps and bool(mask.any()):
            pics = ts["pic"][mask]
            out[mask] = mp.predict(k, text[pics])
    return out


def _key(key) -> str:
    return key if isinstance(key, str) else ("/".join(str(x) for x in key) if isinstance(key, tuple) else str(key))


# ------------------------------------------------------------------ read (a): the choice (fit half only)
def input_place_means(x: Tensor, level: Tensor, pos: Tensor, ts: dict) -> Tensor:
    """float32 [L npos, C]: the module input's mean at each (level, place) of the given (training) tokens; a cell with
    fewer than 2 of them takes the level's mean over places."""
    g = level * ts["npos"] + pos
    groups = ts["L"] * ts["npos"]
    n = torch.zeros(groups, dtype=torch.float64, device=x.device).index_add_(
        0, g, torch.ones(g.shape[0], dtype=torch.float64, device=x.device))
    cell = _gmean(x, g, groups)
    lev = _gmean(x, level, ts["L"])
    fallback = lev.repeat_interleave(ts["npos"], 0)
    return torch.where((n >= 2)[:, None], cell, fallback)


def centered_input(ts: dict, table: Tensor) -> Tensor:
    """The module input of every token less the mean at ITS OWN (level, place) (``input_place_means``)."""
    return ts["x"] - table[ts["level"] * ts["npos"] + ts["pos"]]


def _center(ts: dict, table: Tensor) -> dict:
    out = dict(ts)
    out["x"] = centered_input(ts, table)
    return out


def _stream_fold_errors(ts: dict, folds: Tensor, nfold: int, grid: Sequence[float], center: bool) -> Dict[int, list]:
    count = len(grid)
    sse_s = {l: [0.0] * count for l in range(ts["L"])}
    for f in range(int(nfold)):
        tr, va = folds != f, folds == f
        F, V = subset(ts, tr), subset(ts, va)
        if center:                                         # learned on the training pictures of this fold only
            table = input_place_means(F["x"], F["level"], F["pos"], ts)
            F, V = _center(F, table), _center(V, table)
        m = fit_means(F["y"], F["level"], F["pos"], ts)
        rf = apply_means(m, F["y"], F["level"], F["pos"], ts)[-1]
        rv = apply_means(m, V["y"], V["level"], V["pos"], ts)[-1]
        for l in range(ts["L"]):
            a, b = F["level"] == l, V["level"] == l
            if int(a.sum()) < 2 or not bool(b.any()):
                continue
            sc = S.Scaling.fit(F["x"][a])
            ym = rf[a].double().mean(0)
            path = S.RidgePath(sc.apply(F["x"][a]), (rf[a].double() - ym).float())
            xv = sc.apply(V["x"][b])
            for i, lam in enumerate(grid):
                sse_s[l][i] += _sse(rv[b] - (path.predict(xv, lam).double() + ym).float())
    return sse_s


def a_choose(ts: dict, text: Tensor, folds: Tensor, nfold: int, count: int = PENALTIES,
             with_stream: bool = True, center: bool = False) -> dict:
    """The penalties of read (a) by the grouped folds (``folds`` long [n], the fold of each token's picture): one a
    level for the stream step, one a level for the text step (with the stream step at its chosen penalties), one a
    (level, cell) for the text step by place cell and one for the pooled text row. -> {"stream", "text", "cell",
    "pooled"}: {group key: penalty}, and the fold errors. With ``center`` (a module, where each picture's reservoir
    holds its own places) the stream step's input enters centered by its (level, place) mean learned inside each
    training fold; the uncentered form's penalties are chosen too (``stream_original``) for its sensitivity row."""
    grid_s = penalty_values(ts["x"].shape[1], count) if with_stream else []
    grid_t = penalty_values(text.shape[1], count)
    sse_s = _stream_fold_errors(ts, folds, nfold, grid_s, center) if with_stream else {}
    sse_o = _stream_fold_errors(ts, folds, nfold, grid_s, False) if with_stream and center else {}
    lam_s = {l: grid_s[min(range(count), key=lambda i: v[i])] for l, v in sse_s.items()} if with_stream else {}
    lam_o = {l: grid_s[min(range(count), key=lambda i: v[i])] for l, v in sse_o.items()}
    sse_t = {mode: {} for mode in ("picture", "cell", "pooled")}
    for f in range(int(nfold)):
        tr, va = folds != f, folds == f
        F, V = subset(ts, tr), subset(ts, va)
        if with_stream and center:
            table = input_place_means(F["x"], F["level"], F["pos"], ts)
            F, V = _center(F, table), _center(V, table)
        m = fit_means(F["y"], F["level"], F["pos"], ts)
        rf = apply_means(m, F["y"], F["level"], F["pos"], ts)[-1]
        rv = apply_means(m, V["y"], V["level"], V["pos"], ts)[-1]
        if with_stream:
            st = fit_stream(F["x"], rf, F["level"], lam_s)
            rf = rf - apply_stream(st, F["x"], F["level"])
            rv = rv - apply_stream(st, V["x"], V["level"])
        for mode in ("picture", "cell", "pooled"):
            gv = dict((_key(k), mk) for k, mk in text_groups(V, mode))
            for key, mask in text_groups(F, mode):
                k = _key(key)
                if not bool(mask.any()) or k not in gv or not bool(gv[k].any()):
                    continue
                x, t, _, _ = _text_samples(F, rf, text, key, mask, mode)
                if x.shape[0] < 2:
                    continue
                sc = S.Scaling.fit(x)
                ym = t.double().mean(0)
                path = S.RidgePath(sc.apply(x), (t.double() - ym).float())
                vm = gv[k]
                xv = sc.apply(text[V["pic"][vm]])
                acc = sse_t[mode].setdefault(k, [0.0] * count)
                for i, lam in enumerate(grid_t):
                    acc[i] += _sse(rv[vm] - (path.predict(xv, lam).double() + ym).float())
    out = {"stream": {str(l): v for l, v in lam_s.items()}, "grid_stream": grid_s, "grid_text": grid_t,
           "fold_error_stream": {str(l): v for l, v in sse_s.items()}, "stream_centered": bool(with_stream and center)}
    if lam_o:
        out["stream_original"] = {str(l): v for l, v in lam_o.items()}
    for mode, name in (("picture", "text"), ("cell", "cell"), ("pooled", "pooled")):
        out[name] = {k: grid_t[min(range(count), key=lambda i: v[i])] for k, v in sse_t[mode].items()}
    return out


def _lams(d: Dict[str, float]) -> Dict[int, float]:
    return {int(k): float(v) for k, v in d.items()}


# ------------------------------------------------------------------ read (a): the read (choices given)
class Chain:
    """Read (a)'s model on the fit half with the chosen penalties; ``blocks`` the steps kept ("level", "place",
    "stream", "text"); the text step as ``mode`` (picture, cell or pooled)."""

    def __init__(self, ts: dict, text: Tensor, choice: dict, blocks=("level", "place", "stream", "text"),
                 mode: str = "picture"):
        self.ts, self.blocks, self.mode = ts, tuple(blocks), mode
        self.means = fit_means(ts["y"], ts["level"], ts["pos"], ts, "level" in blocks, "place" in blocks)
        res = apply_means(self.means, ts["y"], ts["level"], ts["pos"], ts)[-1]
        self.stream = None
        if "stream" in blocks:
            self.stream = fit_stream(ts["x"], res, ts["level"], _lams(choice["stream"]))
            res = res - apply_stream(self.stream, ts["x"], ts["level"])
        self.text = None
        if "text" in blocks:
            name = {"picture": "text", "cell": "cell", "pooled": "pooled"}[mode]
            self.text = fit_text(ts, res, text, choice[name], mode)

    def scores(self, ts: dict, text: Tensor) -> dict:
        """{"sst", "sse": [after each step 0 .. 4]} on a token set (a step left out repeats the error before it)."""
        y = ts["y"]
        sst = _sse(y - self.ts["y"].double().mean(0).float())
        res = apply_means(self.means, y, ts["level"], ts["pos"], ts)
        sse = [_sse(r) for r in res]
        r = res[-1]
        if self.stream is not None:
            r = r - apply_stream(self.stream, ts["x"], ts["level"])
        sse.append(_sse(r))
        if self.text is not None:
            r = r - apply_text(self.text, ts, text, self.mode, y.shape[1])
        sse.append(_sse(r))
        return {"sst": sst, "sse": sse}


def r2(sc: dict) -> List[float]:
    return [1.0 - e / sc["sst"] if sc["sst"] > 0 else float("nan") for e in sc["sse"]]


def a_read(fit: dict, read: dict, text_fit: Tensor, text_read: Tensor, choice: dict, draws: int, tag: str,
           with_stream: bool = True) -> dict:
    """Read (a) on the read half with the locked penalties: the held-out R^2 after each step, each step's gain with its
    control (``draws`` draws, the one pass rule), the text step by place cell and pooled, the drop-one table. THE
    STREAM CONTROL'S LIMIT (stated in the result): at a module the donor token has the same level and the same RANK in
    the donor's reservoir, not the same place, since each picture's reservoir holds its own places (at the output,
    where every place is held, the same place); the target is the residual about the (level, place) means and the map
    is linear, so a place's typical input carries no covariance with it in the population; in a finite sample the
    model and its control differ (the own token's residual sums to zero at its place, the donor's input comes from another place),
    so at a module the input enters CENTERED by its own (level, place) mean (learned on the fit half; the donor token
    by the mean at ITS place) when the choice holds ``stream_original``; the uncentered form is reported beside it as
    a sensitivity row (``stream_original_form``)."""
    center = with_stream and bool(choice.get("stream_centered"))
    raw_fit, raw_read = fit, read
    if center:
        table = input_place_means(fit["x"], fit["level"], fit["pos"], fit)
        fit, read = _center(fit, table), _center(read, table)
    blocks = ("level", "place", "stream", "text") if with_stream else ("level", "place", "text")
    full = Chain(fit, text_fit, choice, blocks)
    sc = full.scores(read, text_read)
    rr = r2(sc)
    gains = [rr[i] - rr[i - 1] for i in range(1, len(rr))]
    out = {"r2": dict(zip(LEVEL_STEPS, rr)), "gain": dict(zip(LEVEL_STEPS[1:], gains)), "sst": sc["sst"],
           "tokens_fit": int(fit["y"].shape[0]), "tokens_read": int(read["y"].shape[0])}
    if not with_stream:
        out["note_stream"] = "no stream step (no module input)"
    rows = {}
    for mode in ("cell", "pooled"):
        ch = Chain(fit, text_fit, choice, blocks, mode=mode)
        r = r2(ch.scores(read, text_read))
        rows[mode] = {"r2_after_text": r[-1], "gain_of_text": r[-1] - r[-2]}
    out["text_by_cell"], out["text_pooled"] = rows["cell"], rows["pooled"]
    # drop-one on the full model
    drop = {}
    for b in blocks:
        kept = tuple(x for x in blocks if x != b)
        r = r2(Chain(fit, text_fit, choice, kept).scores(read, text_read))
        drop[b] = {"r2_without": r[-1], "fall": rr[-1] - r[-1]}
    out["drop_one"] = drop
    out["controls"] = a_controls(fit, read, text_fit, text_read, choice, draws, tag, blocks, out["gain"])
    if with_stream:
        out["note_stream_control"] = ("the stream step's control: the donor token has the same level and the same rank "
                                      "in the donor picture's reservoir; at a module that is another place (each "
                                      "picture's reservoir holds its own places), at the output the same place")
        out["stream_centered"] = center
    if center:
        orig = dict(choice, stream=choice["stream_original"], stream_centered=False)
        ch = Chain(raw_fit, text_fit, orig, ("level", "place", "stream"))
        ro = r2(ch.scores(raw_read, text_read))
        g = ro[3] - ro[2]
        ctl = a_controls(raw_fit, raw_read, text_fit, text_read, orig, draws, tag + "/original",
                         ("level", "place", "stream"), {"level": 0.0, "place": 0.0, "stream": g},
                         only=("stream",))
        out["stream_original_form"] = {"gain": g, "control": ctl["stream"],
                                       "label": "the original form; its control is anti-conservative"}
        out["note_stream_centering"] = ("at a module the stream step's input enters centered by its own (level, place) "
                                        "mean learned on the fit half (a cell with fewer than 2 tokens: the level's "
                                        "mean); the donor token is centered at its own place")
    out["note_order"] = "a step's gain is what it adds after the steps before it, in this order; not a ranking"
    return out


def a_controls(fit, read, text_fit, text_read, choice, draws, tag, blocks, gains, only=None) -> dict:
    """Each step's gain against its control: the step refitted on the true steps before it with its predictor
    permuted (in both halves, each by its own draw)."""
    out = {}
    width = fit["y"].shape[1]
    m = fit_means(fit["y"], fit["level"], fit["pos"], fit)
    base_f = apply_means(m, fit["y"], fit["level"], fit["pos"], fit)
    base_r = apply_means(m, read["y"], read["level"], read["pos"], read)
    sst = _sse(read["y"] - fit["y"].double().mean(0).float())
    st_f = st_r = None
    if "stream" in blocks:
        st = fit_stream(fit["x"], base_f[2], fit["level"], _lams(choice["stream"]))
        st_f, st_r = apply_stream(st, fit["x"], fit["level"]), apply_stream(st, read["x"], read["level"])
    steps = ["level", "place"] + (["stream"] if "stream" in blocks else []) + (["text"] if "text" in blocks else [])
    if only is not None:
        steps = [s for s in steps if s in only]
    for name in steps:
        vals = []
        for d in range(int(draws)):
            tf, tr = f"{tag}/{name}/{d}/fit", f"{tag}/{name}/{d}/read"
            if name == "level":
                lf, lr = permute_levels(fit, tf), permute_levels(read, tr)
                res_f, res_r = base_f[0], base_r[0]
                mm = _gmean(res_f, lf, fit["L"])
                before, after = _sse(res_r), _sse(res_r - mm[lr])
            elif name == "place":
                pf, _ = shift_places(fit, tf)
                pr, _ = shift_places(read, tr)
                res_f, res_r = base_f[1], base_r[1]
                mm = _gmean(res_f, fit["level"] * fit["npos"] + pf, fit["L"] * fit["npos"])
                before, after = _sse(res_r), _sse(res_r - mm[read["level"] * read["npos"] + pr])
            elif name == "stream":
                xf = _donor_inputs(fit, fit["x"], tf)
                xr = _donor_inputs(read, read["x"], tr)
                res_f, res_r = base_f[2], base_r[2]
                stp = fit_stream(xf, res_f, fit["level"], _lams(choice["stream"]))
                before, after = _sse(res_r), _sse(res_r - apply_stream(stp, xr, read["level"]))
            else:
                res_f = base_f[2] - (st_f if st_f is not None else 0)
                res_r = base_r[2] - (st_r if st_r is not None else 0)
                pf = derange(fit["npic"], tf)
                pr = derange(read["npic"], tr)
                tp = fit_text(fit, res_f, text_fit[pf], choice["text"], "picture")
                before = _sse(res_r)
                after = _sse(res_r - apply_text(tp, read, text_read[pr], "picture", width))
            vals.append((before - after) / sst if sst > 0 else float("nan"))
        out[name] = S.against(gains[name], vals)
    return out


def _donor_inputs(ts: dict, x: Tensor, tag: str) -> Tensor:
    donors = derange(ts["npic"], tag)
    j = donor_ranks(ts, donors)
    out = x.clone()
    ok = j >= 0
    out[ok] = x[j[ok]]
    return out


# ------------------------------------------------------------------ read (b): the dictionaries
def view_of(y: Tensor, scaling: S.Scaling) -> Tuple[Tensor, Tensor]:
    return S.unit_view(y, scaling)


def b_fold_dictionary(v_train: Tensor, k: int, a: int, tag: str, rounds: int) -> Tensor:
    """A fold's dictionary, from its training rows' view only."""
    return S.fit_dictionary(v_train, k, a, tag, rounds)


SIZE_RULES = ("frozen", "excess")
STATISTICS = ("mean_cosine", "use_weighted_cosine")


def _mean_se(v: Sequence[float]) -> Tuple[float, float]:
    """(mean, standard error) over the values, in the form of ``b_choose``'s own statistics: not a number when any
    value is not a number."""
    good = [x for x in v if math.isfinite(x)]
    mean = sum(good) / len(good) if len(good) == len(v) and good else float("nan")
    se = (sum((x - mean) ** 2 for x in good) / (len(good) - 1) / len(good)) ** 0.5 if len(good) > 1 else 0.0
    return mean, se


def _smallest_within_se(stats: Dict[str, dict]) -> Tuple[str, float, str]:
    """(the best size, the bar, the chosen size) of ``{"KxA": {"mean", "se"}}``: the smallest size (K first, then the
    active count) whose mean is at least the best mean minus that best one's standard error."""
    finite = {k: s for k, s in stats.items() if math.isfinite(s["mean"])}
    if not finite:
        raise ValueError("no configuration of the grid could be fitted on these rows")
    best = max(finite, key=lambda k: finite[k]["mean"])
    bar = finite[best]["mean"] - finite[best]["se"]
    order = sorted(finite, key=lambda k: (int(k.split("x")[0]), int(k.split("x")[1])))
    return best, bar, next(k for k in order if finite[k]["mean"] >= bar)


def b_fold_replicates(y: Tensor, folds: Tensor, nfold: int, grid: Sequence[Tuple[int, int]], tag: str,
                      rounds: int, fold_nulls: int) -> Dict[str, List[List[float]]]:
    """{"KxA": [one list a fold of ``fold_nulls`` numbers]}: for each fold, a Gaussian of THAT FOLD'S TRAINING ROWS
    only (their raw mean and covariance); each replicate drawn as a training part and a validation part of the fold's
    own sizes, its scaling learned on its training part, both parts as unit views by it; at each size a dictionary
    fitted on the training part with ``rounds`` rounds (the same depth as the data's fold fits) and its variance
    explained on the validation part."""
    out: Dict[str, List[List[float]]] = {f"{k}x{a}": [[] for _ in range(int(nfold))] for k, a in grid}
    for f in range(int(nfold)):
        tr, va = folds != f, folds == f
        gauss = S.Gaussian(y[tr])                         # that fold's training rows only
        for r in range(int(fold_nulls)):
            gt = gauss.draw(int(tr.sum()), f"{tag}/fold{f}/null{r}/train")
            gv = gauss.draw(int(va.sum()), f"{tag}/fold{f}/null{r}/valid")
            gsc = S.Scaling.fit(gt)
            gvt, _ = S.unit_view(gt, gsc)
            gvv, _ = S.unit_view(gv, gsc)
            for k, a in grid:
                if gvt.shape[0] < k:
                    out[f"{k}x{a}"][f].append(float("nan"))
                    continue
                gp = b_fold_dictionary(gvt, k, a, f"{tag}/fold{f}/null{r}/{k}x{a}", rounds)
                out[f"{k}x{a}"][f].append(S.variance_explained(gvv, gp, a))
    return out


def b_choose(y: Tensor, pic: Tensor, folds: Tensor, nfold: int, grid: Sequence[Tuple[int, int]], tag: str,
             rounds: int = 50, size_rule: str = "frozen", fold_nulls: int = 3) -> dict:
    """The dictionary's size by the grouped folds of the fit half: for every (K, active) of ``grid``, fitted on four
    folds (the view's scaling learned on those four, cached across the grid) and scored on the fifth: the fold
    variance explained, its mean and standard error. THE CHOICE: the SMALLEST configuration (K first, then the active
    count) whose mean is within one standard error of the grid's best mean.

    ``size_rule`` names the rule that sets ``K`` and ``active`` of the result:

        frozen   the choice above (the default; nothing else is drawn or fitted)
        excess   the same rule on the excess over a Gaussian of each fold's training rows: d(f, s) = the data's fold
                 variance explained at size s minus the mean over ``fold_nulls`` replicates of that fold's Gaussian
                 (``b_fold_replicates``, fitted with the same ``rounds``); the smallest size whose mean of d over the
                 folds is at least the best mean minus that best one's standard error. Returned beside the data's
                 numbers: every replicate's value, d by fold with its mean and standard error at each size, and the
                 size each rule picks (``sizes``).

    With the default the numerical work and every number are the plain rule's; the result names its rule
    (``size_rule``), so its bytes are not those of a result that does not name it."""
    if size_rule not in SIZE_RULES:
        raise ValueError(f"size_rule is one of {list(SIZE_RULES)}, not {size_rule!r}")
    if size_rule == "excess" and int(fold_nulls) < 1:
        raise ValueError("the excess size rule needs at least one replicate a fold (fold_nulls >= 1)")
    per = {f"{k}x{a}": [] for k, a in grid}
    for f in range(int(nfold)):
        tr, va = folds != f, folds == f
        sc = S.Scaling.fit(y[tr])                      # learned on the four training folds, cached across the grid
        vt, _ = S.unit_view(y[tr], sc)
        vv, _ = S.unit_view(y[va], sc)
        for k, a in grid:
            if vt.shape[0] < k:
                per[f"{k}x{a}"].append(float("nan"))
                continue
            p = b_fold_dictionary(vt, k, a, f"{tag}/fold{f}/{k}x{a}", rounds)
            per[f"{k}x{a}"].append(S.variance_explained(vv, p, a))
    stats = {}
    for name, v in per.items():
        good = [x for x in v if math.isfinite(x)]
        mean = sum(good) / len(good) if len(good) == len(v) and good else float("nan")
        se = (sum((x - mean) ** 2 for x in good) / (len(good) - 1) / len(good)) ** 0.5 if len(good) > 1 else 0.0
        stats[name] = {"folds": v, "mean": mean, "se": se}
    finite = {k: s for k, s in stats.items() if math.isfinite(s["mean"])}
    if not finite:
        raise ValueError("no configuration of the grid could be fitted on these rows")
    best = max(finite, key=lambda k: finite[k]["mean"])
    bar = finite[best]["mean"] - finite[best]["se"]
    order = sorted(finite, key=lambda k: (int(k.split("x")[0]), int(k.split("x")[1])))
    chosen = next(k for k in order if finite[k]["mean"] >= bar)
    k, a = (int(x) for x in chosen.split("x"))
    if size_rule == "frozen":
        return {"grid": stats, "best": best, "bar": bar, "K": k, "active": a, "size_rule": "frozen"}
    # the excess over a Gaussian of each fold's training rows
    reps = b_fold_replicates(y, folds, nfold, grid, tag, rounds, fold_nulls)
    contrast = {}
    for name, v in per.items():
        d = [v[f] - sum(reps[name][f]) / len(reps[name][f]) for f in range(int(nfold))]
        mean, se = _mean_se(d)
        contrast[name] = {"folds": d, "mean": mean, "se": se}
    best_x, bar_x, chosen_x = _smallest_within_se(contrast)
    kx, ax = (int(x) for x in chosen_x.split("x"))
    return {"grid": stats, "best": best, "bar": bar, "K": kx, "active": ax, "size_rule": "excess",
            "sizes": {"frozen": chosen, "excess": chosen_x},
            "excess": {"fold_nulls": int(fold_nulls), "replicates": reps, "contrast": contrast, "best": best_x,
                       "bar": bar_x,
                       "note": "d = the data's fold variance explained minus the mean of that fold's Gaussian "
                               "replicates; best and bar above are the plain rule's, these are the excess rule's"}}


def split_pictures(npic: int, tag: str) -> Tensor:
    """bool [npic]: a seeded cut of the pictures in two (True: the first part, floor(npic / 2) pictures)."""
    perm = torch.randperm(int(npic), generator=seeded(tag))
    first = torch.zeros(int(npic), dtype=torch.bool)
    first[perm[:int(npic) // 2]] = True
    return first


def _two_halves(v_a: Tensor, v_b: Tensor, k: int, a: int, tag: str, rounds: int) -> Optional[float]:
    if v_a.shape[0] < k or v_b.shape[0] < k:
        return None
    pa = S.fit_dictionary(v_a, k, a, f"{tag}/first", rounds)
    pb = S.fit_dictionary(v_b, k, a, f"{tag}/second", rounds)
    return S.match_cosine(pa, pb)["mean"]


def use_energy(v: Tensor, p: Tensor, a: int) -> Tensor:
    """float64 [K] on the processor: each prototype's sum, over the rows of ``v`` encoded with ``p`` at ``a`` active,
    of its squared code. The codes are moved to the processor first and summed there in the rows' order (a sum by
    index has no fixed order of addition on a card)."""
    idx, val = S.encode(v, p, a)
    idx, val = idx.cpu(), val.cpu()
    out = torch.zeros(p.shape[0], dtype=torch.float64)
    return out.index_add_(0, idx.reshape(-1), (val.double() ** 2).reshape(-1))


def use_weighted_record(match: dict, e_a: Tensor, e_b: Tensor) -> dict:
    """The cosine weighted by use of a one-to-one matching ``match`` (``screen_stats.match_cosine``'s result) of two
    dictionaries, each prototype's use ``e_a`` / ``e_b`` [K] on its OWN half: the sum over the matched pairs (i, j), in
    the matching's order, of 1/2 (eA[i] / sA + eB[j] / sB) x cosine(i, j), with sA = max(sum eA, 1e-300) and sB
    alike. A prototype with no use has weight zero. A half whose total use is zero has shares of zero, so every pair
    keeps one half of the other half's share: with one such half the value is one half of the other half's weighted
    cosine, with both it is 0.0; the value is never replaced, and the two flags say which half had none. Each half's
    total use (``use_total_first``, ``use_total_second``) is kept as it is, beside its share vector."""
    sa = e_a / e_a.sum().clamp_min(1e-300)
    sb = e_b / e_b.sum().clamp_min(1e-300)
    pairs, cos = match["pairs"], [float(c) for c in match["cosines"]]
    weights = [0.5 * (float(sa[i]) + float(sb[j])) for i, j in pairs]
    return {"mean_cosine": match["mean"], "use_weighted_cosine": sum(w * c for w, c in zip(weights, cos)),
            "pairs": [[int(i), int(j)] for i, j in pairs], "pair_cosines": cos,
            "share_first": [float(x) for x in sa], "share_second": [float(x) for x in sb],
            "use_total_first": float(e_a.sum()), "use_total_second": float(e_b.sum()),
            "zero_energy_first": bool(float(e_a.sum()) == 0.0), "zero_energy_second": bool(float(e_b.sum()) == 0.0)}


def _two_halves_weighted(v_a: Tensor, v_b: Tensor, k: int, a: int, tag: str, rounds: int) -> Optional[dict]:
    """``_two_halves`` with the cosine weighted by use beside the mean cosine: the same two fits under the same tags,
    the same matching; each half encoded with its own dictionary for the use (``use_weighted_record``)."""
    if v_a.shape[0] < k or v_b.shape[0] < k:
        return None
    pa = S.fit_dictionary(v_a, k, a, f"{tag}/first", rounds)
    pb = S.fit_dictionary(v_b, k, a, f"{tag}/second", rounds)
    return use_weighted_record(S.match_cosine(pa, pb), use_energy(v_a, pa, a), use_energy(v_b, pb, a))


ZERO_USE_RULE = ("the guard on a half with no use: when either half of the DATA has a total use of zero, the "
                 "dictionary is not eligible for the verdict whatever its comparison with the draws (a replicate's "
                 "half with no use changes nothing: its value counts as it is); the statistic itself is never "
                 "replaced. A record that could not be made (a half with fewer rows than K) is missing, not a half "
                 "with no use: its value is not a number (a draw that is not a number counts at or above the data; "
                 "data that are not a number never pass) and, for the data, eligibility is left undecided (None)")

WEIGHTED_RAW = ("zero_energy_first", "zero_energy_second", "use_total_first", "use_total_second", "share_first",
                "share_second", "pairs", "pair_cosines")


def _weighted_raw(data: Optional[dict], draws: Sequence[Optional[dict]], record: dict) -> dict:
    """The raw values behind the weighted cosine's record (``record``: ``screen_stats.against`` of the data's value
    and the draws' values), for the data and for every replicate draw in its order: the two zero-use flags, each
    half's total use, the two share vectors, the matched pairs and their cosines (``WEIGHTED_RAW``; a draw's under
    ``draws_<name>``). A record that could not be made (``None``: a half with fewer rows than K) is written as MISSING
    (``record_missing``, ``draws_record_missing``) with its fields None, never as two false zero-use flags; whether
    each value is a finite number is written beside it (``observed_finite``, ``draws_finite``)."""
    out = {"record_missing": data is None, "observed_finite": math.isfinite(float(record["observed"]))}
    for key in WEIGHTED_RAW:
        out[key] = None if data is None else data[key]
    out["draws_record_missing"] = [d is None for d in draws]
    out["draws_finite"] = [math.isfinite(float(x)) for x in record["draws"]]
    for key in WEIGHTED_RAW:
        out[f"draws_{key}"] = [None if d is None else d[key] for d in draws]
    return out


def _lift_agreement(v_a: Tensor, v_b: Tensor, p: Tensor, a: int) -> Optional[float]:
    if a < 2:
        return None
    la = S.coactivation_lift(*S.encode(v_a, p, a), p.shape[0])
    lb = S.coactivation_lift(*S.encode(v_b, p, a), p.shape[0])
    return S.lift_agreement(la, lb)


def b_read(y_fit: Tensor, y_read: Tensor, pic_read: Tensor, npic_read: int, locked: dict, null_draws: int,
           tag: str, rounds: int = 50, statistic: str = "mean_cosine") -> Tuple[dict, dict]:
    """Read (b) on the read half, read once, with the locked dictionary (``locked``: prototypes, the scaling, K,
    active): its variance explained and its two-halves stability (the read half cut in two by picture), each against
    ``null_draws`` replicates of a Gaussian of the fit half's raw mean and covariance, each replicate fitted at the
    data's locked configuration with a fit set and a read set of the data's sizes; the principal-directions reference;
    the one-active diagnostic; the balance; the co-activation's agreement between the two sub-halves. -> (result,
    kept tensors).

    ``statistic`` names the two-halves stability that ``stability`` holds and the verdict reads:

        mean_cosine           the mean matched cosine (the default; ``mean_cosine`` holds the same record)
        use_weighted_cosine   the cosine weighted by use (``use_weighted_record``), for the data and every replicate
                              from the same fits and the same matching; computed only when named. Beside it
                              ``mean_cosine`` holds the mean cosine's record of the same fits, and the guard on a
                              half with no use (``ZERO_USE_RULE``) sets ``stability_eligible``; ``buckets_exist``
                              needs it. The record keeps the raw values of the data and of every replicate draw
                              (``_weighted_raw``): flags, totals of use, share vectors, pairs and their cosines.

    With the default statistic the numerical work is the plain read's (the same fits, encodings and moves of codes);
    the result names its statistic (``stability_statistic``, and ``mean_cosine`` beside ``stability``), so its bytes
    are not those of a result that does not name it."""
    if statistic not in STATISTICS:
        raise ValueError(f"statistic is one of {list(STATISTICS)}, not {statistic!r}")
    weighted = statistic == "use_weighted_cosine"
    k, a = int(locked["K"]), int(locked["active"])
    p = locked["prototypes"]
    sc = S.Scaling(locked["mean"], locked["std"])
    vf, kept_f = S.unit_view(y_fit, sc)
    vr, kept_r = S.unit_view(y_read, sc)
    ve = S.variance_explained(vr, p, a)
    first = split_pictures(npic_read, f"{tag}/read_cut").to(pic_read.device)
    in_a = first[pic_read[kept_r]]
    va, vb = vr[in_a], vr[~in_a]
    if weighted:
        wrec = _two_halves_weighted(va, vb, k, a, f"{tag}/stability", rounds)
        stab = wrec["mean_cosine"] if wrec is not None else None
    else:
        stab = _two_halves(va, vb, k, a, f"{tag}/stability", rounds)
    # a diagnostic beside the stability: the same two halves fitted with ONE active bucket at the locked K (with one
    # active the best fit is closer to unique, so a failed stability at two or more active can be told apart from
    # prototypes that do not repeat at all); it decides nothing
    stab1 = _two_halves(va, vb, k, 1, f"{tag}/stability_one_active", rounds) if a > 1 else None
    lift = _lift_agreement(va, vb, p, a)
    u = S.principal_directions(vf)
    pca = {"K": S.principal_explained(vr, u, k), "active": S.principal_explained(vr, u, a)}
    one = None
    if a > 1:
        p1 = S.fit_dictionary(vf, k, 1, f"{tag}/one_active", rounds)
        one = S.variance_explained(vr, p1, 1)
    idx_r, val_r = S.encode(vr, p, a)
    idx_f, val_f = S.encode(vf, p, a)
    use = S.usage(idx_f, val_f, k)
    # the Gaussian reference
    gauss = S.Gaussian(y_fit)
    null_ve, null_stab, null_lift, null_starts, null_stab1 = [], [], [], [], []
    null_w, null_wrecs = [], []
    for r in range(int(null_draws)):
        gf = gauss.draw(y_fit.shape[0], f"{tag}/null{r}/fit")
        gr = gauss.draw(y_read.shape[0], f"{tag}/null{r}/read")
        gsc = S.Scaling.fit(gf)
        gvf, _ = S.unit_view(gf, gsc)
        gvr, _ = S.unit_view(gr, gsc)
        rec: list = []
        gp = S.fit_dictionary(gvf, k, a, f"{tag}/null{r}/dictionary", rounds, record=rec)
        null_starts.append(rec)
        null_ve.append(S.variance_explained(gvr, gp, a))
        cut = torch.zeros(gvr.shape[0], dtype=torch.bool, device=gvr.device)
        cut[torch.randperm(gvr.shape[0], generator=seeded(f"{tag}/null{r}/cut"))[:int(in_a.sum())].to(gvr.device)] = True
        if weighted:
            wr = _two_halves_weighted(gvr[cut], gvr[~cut], k, a, f"{tag}/null{r}/stability", rounds)
            s = wr["mean_cosine"] if wr is not None else None
            null_w.append(wr["use_weighted_cosine"] if wr is not None else float("nan"))
            null_wrecs.append(wr)                     # the whole record, or None (missing), kept as it is
        else:
            s = _two_halves(gvr[cut], gvr[~cut], k, a, f"{tag}/null{r}/stability", rounds)
        null_stab.append(s if s is not None else float("nan"))
        if a > 1:
            s1 = _two_halves(gvr[cut], gvr[~cut], k, 1, f"{tag}/null{r}/stability_one_active", rounds)
            null_stab1.append(s1 if s1 is not None else float("nan"))
        li = _lift_agreement(gvr[cut], gvr[~cut], gp, a)
        null_lift.append(li if li is not None else float("nan"))
    ve_c = S.against(ve, null_ve)
    st_c = S.against(stab if stab is not None else float("nan"), null_stab)
    extra: dict = {"stability_statistic": statistic, "mean_cosine": st_c}
    exists = bool(ve_c["passes"] and st_c["passes"])
    if weighted:
        w_c = S.against(wrec["use_weighted_cosine"] if wrec is not None else float("nan"), null_w)
        # the guard reads the DATA's flags only; a missing data record leaves eligibility undecided (None)
        eligible = None if wrec is None else not (bool(wrec["zero_energy_first"]) or bool(wrec["zero_energy_second"]))
        extra = {"stability_statistic": statistic, "mean_cosine": st_c,
                 "use_weighted_cosine": dict(w_c, **_weighted_raw(wrec, null_wrecs, w_c)),
                 "stability_eligible": eligible, "eligibility_rule": ZERO_USE_RULE}
        st_c = w_c
        exists = bool(ve_c["passes"] and w_c["passes"] and eligible is True)
    res = {"K": k, "active": a, "variance_explained": ve_c, "stability": st_c,
           "buckets_exist": exists, **extra,
           "principal_reference": dict(pca, note="the read half's variance explained by the fit half's leading K and "
                                                  "leading active-count principal directions: a scale beside the "
                                                  "number; it decides nothing (only the Gaussian reference does)"),
           "one_active_diagnostic": {"variance_explained_one_active": one, "variance_explained_chosen": ve,
                                     "label": "at the chosen K, one active bucket beside the chosen count; more active "
                                              "buckets can always rebuild more"},
           "stability_one_active_diagnostic": (
               dict(S.against(stab1 if stab1 is not None else float("nan"), null_stab1),
                    label="a diagnostic; it decides nothing: the two-halves stability with ONE active bucket at the "
                          "locked K, for the data and every Gaussian replicate")
               if a > 1 else {"observed": None, "note": "the locked size has one active bucket: the stability above "
                                                        "is this row"}),
           "coactivation_agreement": (S.against(lift, null_lift) if lift is not None else
                                      {"observed": None, "note": "not defined with one active bucket"}),
           "balance": S.balance(use), "mean_active_count": float((val_f > 0).sum(1).double().mean()),
           "tokens_left_out": {"fit": int((~kept_f).sum()), "read": int((~kept_r).sum())},
           "tokens": {"fit": int(vf.shape[0]), "read": int(vr.shape[0])},
           "gaussian_jitter": gauss.jitter, "null_start_residuals": null_starts,
           "locked_start_residuals": [float(x) for x in locked.get("start_residuals", torch.zeros(0)).tolist()]}
    kept = {"prototypes": p.cpu(), "scaling_mean": sc.mean.cpu(), "scaling_std": sc.std.cpu(),
            "fit_kept": kept_f.cpu(), "read_kept": kept_r.cpu(), "fit_codes_index": idx_f.to(torch.int32).cpu(),
            "fit_codes_value": val_f.cpu(), "read_codes_index": idx_r.to(torch.int32).cpu(),
            "read_codes_value": val_r.cpu()}
    return res, kept


# ------------------------------------------------------------------ read (c): a text side against the difference
def _directions(r: Tensor, q: int) -> Tensor:
    """float32 [D, q]: the leading q right singular directions of r [n, D], from the rows' Gram matrix."""
    k = S.gram(r.T)
    s, u = torch.linalg.eigh(k)
    s, u = s.flip(0), u.flip(1)
    q = min(int(q), int((s > s.max() * 1e-10).sum()) if s.numel() else 0)
    if q == 0:
        return torch.zeros(r.shape[1], 0, device=r.device)
    v = (r.double().T @ u[:, :q]) / s[:q].sqrt()
    return v.float()


class Kernel:
    """The dual ridge of a scaled design against targets: ``alpha(y, lam)``; predictions through a cross kernel."""

    def __init__(self, x: Tensor):
        self.k = S.gram(x.T)
        s, u = torch.linalg.eigh(self.k)
        self.s, self.u = s.clamp_min(0.0), u

    def alpha(self, y: Tensor, lam: float) -> Tensor:
        return self.u @ ((1.0 / (self.s + float(lam)))[:, None] * (self.u.T @ y.double()))


def c_sse(rv: Tensor, pred_scores: Tensor, v: Tensor, qs: Sequence[int]) -> List[float]:
    """The squared error in the FULL space of rv [n, D] predicted by scores [n, qmax] on the directions v [D, qmax],
    for each prefix q of ``qs`` (the directions are orthonormal)."""
    proj = (rv.double() @ v.double())
    base = float((rv.double() ** 2).sum())
    out = []
    for q in qs:
        q = min(int(q), v.shape[1])
        s = pred_scores[:, :q].double()
        out.append(base - 2 * float((s * proj[:, :q]).sum()) + float((s * s).sum()))
    return out


def _baseline(y: Tensor, group: Tensor) -> Tensor:
    """The mean of the rows of each group (a level), float32 [G, D]."""
    return _gmean(y, group, int(group.max()) + 1 if group.numel() else 1)


def c_fold_learning(x: Tensor, y: Tensor, group: Tensor, train: Tensor, q: int) -> Tuple[Tensor, Tensor, S.Scaling]:
    """What an inner training fold learns before read (c)'s fit, from its rows ``train`` only: the baseline (each
    group's mean), the leading q directions of the residuals about it, the design's scaling."""
    mu = _baseline(y[train], group[train])
    v = _directions(y[train] - mu[group[train]], q)
    return mu, v, S.Scaling.fit(x[train])


def c_choose(x: Tensor, y: Tensor, pic: Tensor, folds_of_pic: Tensor, nfold: int, qs: Sequence[int],
             count: int = PENALTIES, group: Optional[Tensor] = None) -> dict:
    """(q, penalty) of one design at one target by the grouped folds of the fit half (rows = samples, ``pic`` the
    picture of each sample, ``folds_of_pic`` the fold of each sample, ``group`` its level when levels are pooled):
    inside each fold the baseline (the training mean of each group), the leading directions of the training
    residuals, the design's scaling; a dual ridge to the q scores; the validation error in the full space. The pair
    with the smallest summed error is chosen."""
    grid = penalty_values(x.shape[1], count)
    qmax = max(int(q) for q in qs)
    err = [[0.0] * count for _ in qs]
    base_err = 0.0
    group = torch.zeros(y.shape[0], dtype=torch.long, device=y.device) if group is None else group
    for f in range(int(nfold)):
        tr, va = folds_of_pic != f, folds_of_pic == f
        if int(tr.sum()) < 2 or not bool(va.any()):
            continue
        mu, v, sc = c_fold_learning(x, y, group, tr, qmax)
        rt, rv = y[tr] - mu[group[tr]], y[va] - mu[group[va]]
        st = rt.double() @ v.double()
        xt, xv = sc.apply(x[tr]), sc.apply(x[va])
        ker = Kernel(xt)
        cross = S.gram(xv.T, xt.T)
        base_err += _sse(rv)
        for i, lam in enumerate(grid):
            pred = (cross @ ker.alpha(st, lam)).float()
            for j, e in enumerate(c_sse(rv, pred, v, qs)):
                err[j][i] += e
    j, i = min(((j, i) for j in range(len(qs)) for i in range(count)), key=lambda ji: err[ji[0]][ji[1]])
    return {"q": int(qs[j]), "penalty": grid[i], "grid": grid, "fold_error": err, "fold_error_baseline": base_err}


def _sample_donors(pic: Optional[Tensor], group: Tensor, n: int, tag: str) -> Tensor:
    """long [n]: the sample whose design each sample takes: a derangement of the pictures, a picture's sample at a
    level taking the donor picture's sample at that level (each sample its own picture when ``pic`` is None)."""
    if pic is None:
        return derange(n, tag)
    npic = int(pic.max()) + 1 if pic.numel() else 0
    perm = derange(npic, tag)
    where = {(int(p), int(g)): i for i, (p, g) in enumerate(zip(pic.tolist(), group.tolist()))}
    out = [where.get((int(perm[p]), int(g)), i) for i, (p, g) in enumerate(zip(pic.tolist(), group.tolist()))]
    if len(set(out)) != len(out):
        raise ValueError("the pooled rows are not every picture at every level: the exchange is not a permutation")
    return torch.tensor(out, dtype=torch.long)


def c_read(x_fit: Tensor, y_fit: Tensor, x_read: Tensor, y_read: Tensor, choice: dict, draws: int, tag: str,
           x_other: Optional[Tensor] = None, y_other: Optional[Tensor] = None, group_fit: Optional[Tensor] = None,
           group_read: Optional[Tensor] = None, pic_fit: Optional[Tensor] = None,
           pic_read: Optional[Tensor] = None) -> dict:
    """Read (c) of one design at one target with the locked (q, penalty): THE READ = held-out R^2 of the baseline plus
    the text minus that of the baseline alone, against ``draws`` draws of the design's rows exchanged between pictures
    (each half its own draw; with pooled levels, ``pic_*`` and ``group_*`` given, a picture's rows take the donor
    picture's rows of the same level), refitted at the locked choice. With ``x_other``/``y_other`` (the read half's
    twin rows at one level: the other caption's design and its stored difference): the same map applied to the other
    caption."""
    gf = torch.zeros(y_fit.shape[0], dtype=torch.long, device=y_fit.device) if group_fit is None else group_fit
    gr = torch.zeros(y_read.shape[0], dtype=torch.long, device=y_read.device) if group_read is None else group_read
    mu_g = _baseline(y_fit, gf)
    rf = y_fit - mu_g[gf]
    v = _directions(rf, int(choice["q"]))
    sf = rf.double() @ v.double()
    sc = S.Scaling.fit(x_fit)
    xf, xr = sc.apply(x_fit), sc.apply(x_read)
    ker = Kernel(xf)
    lam = float(choice["penalty"])
    cross = S.gram(xr.T, xf.T)
    rr = y_read - mu_g[gr]
    # the held-out R^2's total: the read rows' squared distance from the FIT HALF'S MEAN (one mean over all its rows)
    m_fit = y_fit.double().mean(0).float()
    sst = _sse(y_read - m_fit)
    mu = mu_g[0]

    def gain(alpha, cr, rv, total):
        pred = (cr @ alpha).float()
        e = c_sse(rv, pred, v, [v.shape[1]])[0]
        return (_sse(rv) - e) / total if total > 0 else float("nan")

    alpha = ker.alpha(sf, lam)
    observed = gain(alpha, cross, rr, sst)
    vals = []
    for d in range(int(draws)):
        pf = _sample_donors(pic_fit, gf, xf.shape[0], f"{tag}/draw{d}/fit").to(xf.device)
        pr = _sample_donors(pic_read, gr, xr.shape[0], f"{tag}/draw{d}/read").to(xf.device)
        # a design permuted against the targets = the targets permuted back against the design
        inv = torch.empty_like(pf)
        inv[pf] = torch.arange(pf.numel(), device=pf.device)
        a_p = ker.alpha(sf[inv], lam)
        vals.append(gain(a_p, cross[pr], rr, sst))
    out = {"read": S.against(observed, vals), "q": int(choice["q"]), "penalty": lam,
           "directions": int(v.shape[1]), "pictures": {"fit": int(xf.shape[0]), "read": int(xr.shape[0])}}
    out["r2_baseline"] = 1.0 - _sse(rr) / sst if sst > 0 else float("nan")
    out["r2_baseline_plus_text"] = out["r2_baseline"] + observed
    if x_other is not None and y_other is not None and x_other.shape[0]:
        ro = y_other - mu
        co = S.gram(sc.apply(x_other).T, xf.T)
        # the same R^2 on those rows: their total about the fit half's mean
        out["on_another_picture"] = {"gain": gain(alpha, co, ro, _sse(y_other - m_fit)),
                                     "rows": int(x_other.shape[0]),
                                     "note": "held-out R^2 gain on these rows, their total about the fit half's mean"}
    return out


# ------------------------------------------------------------------ read (c'): binding as geometry
def binding_l(orig: Tensor, para: Tensor, edit: Tensor) -> Tuple[List[float], int]:
    """(L for each row, rows left out): L = log(||edit - orig|| / ||para - orig||) of rows [g, ...] of three prompts'
    vectors; a row with a zero distance is left out and counted."""
    a = (edit.double() - orig.double()).reshape(edit.shape[0], -1).norm(dim=1)
    b = (para.double() - orig.double()).reshape(para.shape[0], -1).norm(dim=1)
    ok = (a > 0) & (b > 0)
    return torch.log(a[ok] / b[ok]).tolist(), int((~ok).sum())


def family_summary(ls: Dict[str, List[float]], groups: Dict[str, str], final: str = "final") -> dict:
    """{"mean_l": {family: mean L}, "final": {"families", "above_zero", "sign_test"}}."""
    mean = {f: (sum(v) / len(v) if v else None) for f, v in ls.items()}
    fin = [f for f in ls if groups.get(f) == final and mean[f] is not None]
    above = sum(1 for f in fin if mean[f] > 0)
    return {"mean_l": mean, "final": {"families": len(fin), "above_zero": above,
                                      "sign_test": S.sign_test(above, len(fin))}}


# ------------------------------------------------------------------ read (d): stages and what a caption moves
def stage_of_levels(levels: Sequence[int], edges: Tuple[int, int] = (350, 750)) -> List[int]:
    """0 clean (t < 350), 1 middle (350 <= t < 750), 2 noisy (t >= 750)."""
    return [0 if t < edges[0] else (1 if t < edges[1] else 2) for t in levels]


def joint_counts(idx: Tensor, val: Tensor, label: Tensor, k: int, labels: int) -> Tensor:
    act = val > 0
    rows = label[:, None].expand_as(idx)[act]
    out = torch.zeros(int(k), int(labels), dtype=torch.float64, device=idx.device)
    return out.index_put_((idx[act], rows), torch.ones(rows.shape[0], dtype=torch.float64, device=idx.device),
                          accumulate=True)


def d_purity(idx: Tensor, val: Tensor, ts: dict, stage_table: Tensor, k: int, draws: int, tag: str) -> dict:
    """Read (d)'s purity by stage and by level of a dictionary's codes on the read half, the buckets weighted by use,
    each against the level labels permuted within a picture (``draws`` draws); each bucket's share by stage."""
    level = ts["level"]
    st = stage_table.to(level.device)
    out = {}
    for name, lab, n in (("stage", st[level], 3), ("level", level, ts["L"])):
        obs = S.purity(joint_counts(idx, val, lab, k, n))
        vals = []
        for d in range(int(draws)):
            pl = permute_levels(ts, f"{tag}/{name}/{d}")
            pv = S.purity(joint_counts(idx, val, st[pl] if name == "stage" else pl, k, n))
            vals.append(pv if pv is not None else float("nan"))
        out[name] = S.against(obs if obs is not None else float("nan"), vals)
    j = joint_counts(idx, val, st[level], k, 3)
    tot = j.sum(1, keepdim=True).clamp_min(1)
    out["bucket_share_by_stage"] = (j / tot).tolist()
    return out


def d_moves(idx_c: Tensor, val_c: Tensor, idx_e: Tensor, val_e: Tensor, k: int, stage: Tensor) -> dict:
    """What a caption moves: the share of tokens whose active set differs between the caption's and the empty
    prompt's codes in one dictionary, and the mean cosine of the two code vectors; overall and by stage."""
    dc, de = S.dense_codes(idx_c, val_c, k), S.dense_codes(idx_e, val_e, k)
    differ = ((dc > 0) != (de > 0)).any(1)
    cos = (dc * de).sum(1) / (dc.norm(dim=1) * de.norm(dim=1)).clamp_min(1e-30)

    def summ(m):
        n = int(m.sum())
        return {"tokens": n, "share_active_set_differs": float(differ[m].double().mean()) if n else None,
                "mean_cosine": float(cos[m].double().mean()) if n else None}

    out = {"all": summ(torch.ones_like(differ))}
    for s, name in enumerate(("clean", "middle", "noisy")):
        out[name] = summ(stage == s)
    return out


# ------------------------------------------------------------------ read (e): what a sampler has
def one_hot(i: Tensor, n: int) -> Tensor:
    return torch.nn.functional.one_hot(i.long(), int(n)).float()


def e_blocks(ts: dict, level: Tensor, cell: Tensor, patch: Optional[Tensor], patch_scaling: Optional[S.Scaling],
             blocks: Sequence[str]) -> Tensor:
    """The token predictors [n, 1 + ...]: an intercept, then for each named block (level, cell, patch) its columns."""
    cols = [torch.ones(level.shape[0], 1, device=level.device)]
    if "level" in blocks:
        cols.append(one_hot(level, ts["L"]))
    if "cell" in blocks:
        cols.append(one_hot(cell, ts["ncell"]))
    if "patch" in blocks:
        cols.append(patch_scaling.apply(patch))
    return torch.cat(cols, 1)


E_STEPS = ("level", "cell", "patch")


def e_models(text_rows: Sequence[str]) -> Dict[str, Tuple[Tuple[str, ...], Optional[str]]]:
    """{model: (token blocks, text row or None)} in the order of the steps: level; + cell; + patch; + each text row."""
    out = {"level": (("level",), None), "cell": (("level", "cell"), None), "patch": (("level", "cell", "patch"), None)}
    for t in text_rows:
        out[f"text:{t}"] = (("level", "cell", "patch"), t)
    return out


def e_drop_models(text_rows: Sequence[str]) -> Dict[str, Tuple[Tuple[str, ...], Optional[str], str]]:
    """{name: (token blocks, text row, the full model whose penalty is used)}: each full model with one block left
    out (leaving out the text is the patch model)."""
    out = {}
    for t in text_rows:
        for b in E_STEPS:
            kept = tuple(x for x in E_STEPS if x != b)
            out[f"text:{t}/without:{b}"] = (kept, t, f"text:{t}")
    return out


def _design(ts, blocks, text_row, texts, patch_scaling, text_scalings, level=None, cell=None, patch=None,
            text_override=None):
    xt = e_blocks(ts, ts["level"] if level is None else level, ts["cell"] if cell is None else cell,
                  ts.get("patch") if patch is None else patch, patch_scaling, blocks)
    xp = None
    if text_row is not None:
        xp = texts[text_row] if text_override is None else text_override
        if text_scalings.get(text_row) is not None:
            xp = text_scalings[text_row].apply(xp)
    return xt, xp


def _scalings(ts: dict, texts: Dict[str, Tensor], binary: Sequence[str]):
    ps = S.Scaling.fit(ts["patch"]) if "patch" in ts and ts["patch"] is not None else None
    tsc = {name: (None if name in binary else S.Scaling.fit(x)) for name, x in texts.items()}
    return ps, tsc


def e_choose(ts: dict, targets: Tensor, texts: Dict[str, Tensor], binary: Sequence[str], folds: Tensor, nfold: int,
             penalties: Sequence[float], steps: int, tol: float, route: str) -> dict:
    """The penalty of each model of read (e) by the grouped folds (the validation cross entropy summed over buckets),
    and each bucket's frozen threshold (the threshold of the fold with the best F1 at the chosen penalty). ``texts``
    {row: [npic, d]} the picture predictors of the fit half; ``binary`` the rows used as they are (word and piece
    presence); every other block's scaling is learned on the training folds."""
    models = e_models(list(texts))
    out = {}
    for name, (blocks, trow) in models.items():
        err = [0.0] * len(penalties)
        fold_probs = {}
        for f in range(int(nfold)):
            tr, va = folds != f, folds == f
            F, V = subset(ts, tr), subset(ts, va)
            # every scaling is learned on the training folds only (the text's on their pictures)
            ps = S.Scaling.fit(F["patch"]) if "patch" in blocks else None
            tsc = {}
            if trow is not None and trow not in binary:
                tsc[trow] = S.Scaling.fit(texts[trow][torch.unique(F["pic"])])
            xt, xp = _design(F, blocks, trow, texts, ps, tsc)
            vt, vp = _design(V, blocks, trow, texts, ps, tsc)
            for i, lam in enumerate(penalties):
                m = S.fit_logistic(xt, targets[tr], lam, xp, F["pic"] if xp is not None else None, 1, steps, tol, route)
                pr = m.probabilities(vt, vp, V["pic"] if vp is not None else None)
                err[i] += float(S.cross_entropy(pr, targets[va]).sum()) * int(va.sum())
                fold_probs[(f, i)] = (pr, va)
        best = min(range(len(penalties)), key=lambda i: err[i])
        thr = []
        for b in range(targets.shape[1]):
            cands = []
            for f in range(int(nfold)):
                pr, va = fold_probs[(f, best)]
                t, f1 = S.best_f1_threshold(pr[:, b], targets[va][:, b])
                cands.append((f1, -f, t))
            thr.append(max(cands)[2])
        out[name] = {"penalty": float(penalties[best]), "fold_error": err, "thresholds": thr}
    return out


def e_share(prob: Tensor, y: Tensor, rate: Tensor, weight: Tensor) -> dict:
    """The share of the code recovered: 1 - CE(model) / CE(the bucket's fit-half rate), each bucket; their mean
    weighted by use and their plain mean."""
    ce = S.cross_entropy(prob, y)
    ce0 = S.cross_entropy(rate[None].expand_as(y), y)
    share = 1 - ce / ce0.clamp_min(1e-300)
    w = weight.double() / weight.double().sum().clamp_min(1e-300)
    return {"weighted": float((share * w).sum()), "plain": float(share.mean()), "by_bucket": share.tolist()}


def e_activesets(prob: Tensor, y: Tensor, thresholds: Tensor) -> dict:
    """The oracle-top-k recall (as many buckets taken as are truly active; it uses the true count) and the deployable
    form (each bucket's frozen threshold): precision, recall, F1, for all tokens and for tokens with two or more."""
    yb = y.bool()
    cnt = yb.sum(1)
    has = cnt > 0
    order = torch.argsort(prob, dim=1, descending=True, stable=True)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(prob.shape[1], device=prob.device).expand_as(order).contiguous())
    top = rank < cnt[:, None]
    rec = ((top & yb).sum(1).double() / cnt.clamp_min(1).double())[has]
    pred = prob >= thresholds.to(prob.device)[None]
    many = cnt >= 2
    whole = S.precision_recall(pred, yb)                       # every token: its false positives count
    rc = S.precision_recall(pred[has], yb[has])["recall"]
    pr = whole["precision"]
    f1 = 2 * pr * rc / (pr + rc) if pr is not None and rc is not None and pr + rc > 0 else None
    return {"oracle_top_k_recall": float(rec.mean()) if rec.numel() else None,
            "oracle_label": "as many buckets taken as are truly active (uses the true count at test time)",
            "deployable": {"precision": pr, "recall": rc, "f1": f1,
                           "note": "precision over every token; recall over the tokens with one or more truly "
                                   "active buckets"},
            "tokens_with_no_active_bucket": int((~has).sum()),
            "deployable_two_or_more": S.precision_recall(pred[many], yb[many]) if bool(many.any()) else None,
            "tokens": int(has.sum()), "tokens_two_or_more": int(many.sum())}


def e_read(fit: dict, read: dict, yf: Tensor, yr: Tensor, texts_fit: Dict[str, Tensor],
           texts_read: Dict[str, Tensor], binary: Sequence[str], choice: dict, draws: int, tag: str,
           steps: int, tol: float, route: str, donor_patch=None) -> dict:
    """Read (e) on the read half with the locked penalties and thresholds: the share of the code recovered after each
    step and for each text row, each step's gain against its permuted bar, the drop-one table, the active sets.
    ``donor_patch(half, token set, donors)`` gives each token's patch cut from its donor picture's rebuilt noisy
    latent at the same level and place (the step-3 control)."""
    rate = yf.double().mean(0)
    weight = yf.double().sum(0)
    ps, tsc = _scalings(fit, texts_fit, binary)
    if "patch" not in fit or fit["patch"] is None:
        raise ValueError("read (e) needs the noisy patch of every token")
    models = e_models(list(texts_fit))

    def fit_score(blocks, trow, lam, f_over=None, r_over=None):
        f_over, r_over = f_over or {}, r_over or {}
        xt, xp = _design(fit, blocks, trow, texts_fit, ps, tsc, **f_over)
        m = S.fit_logistic(xt, yf, lam, xp, fit["pic"] if xp is not None else None, 1, steps, tol, route)
        vt, vp = _design(read, blocks, trow, texts_read, ps, tsc, **r_over)
        return m.probabilities(vt, vp, read["pic"] if vp is not None else None)

    probs, shares = {}, {}
    for name, (blocks, trow) in models.items():
        probs[name] = fit_score(blocks, trow, choice[name]["penalty"])
        shares[name] = e_share(probs[name], yr, rate, weight)
    prev = {"level": None, "cell": "level", "patch": "cell"}
    for t in texts_fit:
        prev[f"text:{t}"] = "patch"
    out = {"share": {k: {"weighted": v["weighted"], "plain": v["plain"]} for k, v in shares.items()},
           "share_by_bucket": {k: v["by_bucket"] for k, v in shares.items()}, "gains": {}, "active_sets": {},
           "drop_one": {}}
    for name in models:
        p = prev[name]
        base = shares[p]["weighted"] if p else 0.0
        g = shares[name]["weighted"] - base
        blocks, trow = models[name]
        vals = []
        for d in range(int(draws)):
            tf, trd = f"{tag}/{name}/{d}/fit", f"{tag}/{name}/{d}/read"
            if name == "level":
                pr = fit_score(blocks, trow, choice[name]["penalty"], {"level": permute_levels(fit, tf)},
                               {"level": permute_levels(read, trd)})
            elif name == "cell":
                pr = fit_score(blocks, trow, choice[name]["penalty"], {"cell": shift_places(fit, tf)[1]},
                               {"cell": shift_places(read, trd)[1]})
            elif name == "patch":
                pf = donor_patch("fit", fit, derange(fit["npic"], tf))
                prr = donor_patch("read", read, derange(read["npic"], trd))
                pr = fit_score(blocks, trow, choice[name]["penalty"], {"patch": pf}, {"patch": prr})
            else:
                pf = derange(fit["npic"], tf).to(fit["pic"].device)
                prr = derange(read["npic"], trd).to(read["pic"].device)
                pr = fit_score(blocks, trow, choice[name]["penalty"], {"text_override": texts_fit[trow][pf]},
                               {"text_override": texts_read[trow][prr]})
            vals.append(e_share(pr, yr, rate, weight)["weighted"] - base)
        out["gains"][name] = S.against(g, vals)
        out["active_sets"][name] = e_activesets(probs[name], yr, torch.tensor(choice[name]["thresholds"]))
    for name, (blocks, trow, full) in e_drop_models(list(texts_fit)).items():
        pr = fit_score(blocks, trow, choice[full]["penalty"])
        out["drop_one"][name] = {"share_without": e_share(pr, yr, rate, weight)["weighted"],
                                 "fall": shares[full]["weighted"] - e_share(pr, yr, rate, weight)["weighted"]}
    return out


# ------------------------------------------------------------------ read (e): the ranges (fit half only)
def picture_level_sums(ts: dict, e: Tensor, by: str) -> Tuple[Tensor, Tensor]:
    """(sums [npic, G, K], counts [npic, G]) of the per-token numbers ``e`` [n, K] a picture and a level (``by`` =
    "level") or a place cell (``by`` = "cell")."""
    g = ts["level"] if by == "level" else ts["cell"]
    groups = ts["L"] if by == "level" else ts["ncell"]
    key = ts["pic"] * groups + g
    s = torch.zeros(ts["npic"] * groups, e.shape[1], dtype=torch.float64, device=e.device).index_add_(0, key, e.double())
    n = torch.zeros(ts["npic"] * groups, dtype=torch.float64, device=e.device).index_add_(
        0, key, torch.ones(key.shape[0], dtype=torch.float64, device=e.device))
    return s.reshape(ts["npic"], groups, -1), n.reshape(ts["npic"], groups)


def contrast_z(sums: Tensor, counts: Tensor, members: Tensor) -> Tensor:
    """float64 [X, K]: for each set x of groups (``members`` bool [X, G]), v_i(p) = the mean over the picture's tokens
    in x minus the mean over its tokens in the other groups, and its one-sample z over the pictures that have tokens
    on both sides. Works on the per-picture sums only (no token is read)."""
    m = members.double()
    sx = torch.einsum("pgk,xg->pxk", sums, m)
    nx = counts @ m.T
    st, nt = sums.sum(1)[:, None], counts.sum(1)[:, None]
    so, no = st - sx, nt - nx
    v = sx / nx.clamp_min(1)[..., None] - so / no.clamp_min(1)[..., None]
    valid = ((nx > 0) & (no > 0))[..., None].expand_as(v)
    return S.one_sample_z(v, valid)


def ranges_fit(ts: dict, y: Tensor, words: Tensor, stage_table: Tensor, draws: int, tag: str,
               which: Sequence[str] = ("words", "levels", "cells")) -> dict:
    """The ranges of each bucket from the fit half only (THE UNIT IS THE PICTURE): the residual of each token's
    indicator about its bucket's fit rate at its level and place cell; the z of each (bucket, word) between the
    pictures whose caption has the word and those whose caption has not, of each (bucket, level), (bucket, stage) and
    (bucket, cell) as a contrast within pictures; the bar of a level-type is ``draws`` permutations acting on the
    per-picture numbers (words: captions exchanged between pictures; levels and stages: the level labels permuted
    within a picture; cells: the grid shifted cyclically a picture by whole cells), each giving the largest z over
    every (bucket, x) pair; bucket i OWNS x when at most 49 of 1,000 maxima (the integer rule) are at or above its z.
    ``words`` bool [npic, V] the presence of each tested word (seen in at least the minimum of fit pictures)."""
    k = y.shape[1]
    L, nc = ts["L"], ts["ncell"]
    yd = y.double()
    lc = ts["level"] * nc + ts["cell"]
    rate_lc = _gmean(yd, lc, L * nc).double()
    e = yd - rate_lc[lc]
    out = {}
    # words
    g = seeded(f"{tag}/words")
    u_s = torch.zeros(ts["npic"], k, dtype=torch.float64, device=y.device).index_add_(0, ts["pic"], e)
    u_n = torch.zeros(ts["npic"], dtype=torch.float64, device=y.device).index_add_(
        0, ts["pic"], torch.ones(ts["pic"].shape[0], dtype=torch.float64, device=y.device))
    u = u_s / u_n.clamp_min(1)[:, None]
    if words.shape[1] and "words" in which:
        z = S.two_sample_z(u, words)                                    # [V, K]
        maxima = []
        for d in range(int(draws)):
            perm = torch.randperm(ts["npic"], generator=g).to(words.device)
            maxima.append(float(S.two_sample_z(u, words[perm]).max()))
        out["words"] = _owners(z, maxima)
    else:
        out["words"] = {"z": [], "owned": [], "maxima_top": [], "draws": 0}
    if "levels" in which:
        out.update(_level_ranges(ts, yd, stage_table, draws, tag))
    if "cells" in which:
        out["cells"] = _cell_ranges(ts, yd, draws, tag)
    out["rates"] = {"level_cell": rate_lc.tolist()}
    return out


def _level_ranges(ts: dict, yd: Tensor, stage_table: Tensor, draws: int, tag: str) -> dict:
    L, nc = ts["L"], ts["ncell"]
    out = {}
    # levels and stages: residual about the rate at the cell
    rate_c = _gmean(yd, ts["cell"], nc).double()
    e_c = yd - rate_c[ts["cell"]]
    sums, counts = picture_level_sums(ts, e_c, "level")
    dev = yd.device
    st = stage_table.to(dev)
    lev_members = torch.eye(L, dtype=torch.bool, device=dev)
    stg_members = torch.stack([st == s for s in range(3)])
    g = seeded(f"{tag}/levels")
    z_l, z_s = contrast_z(sums, counts, lev_members), contrast_z(sums, counts, stg_members)
    max_l, max_s = [], []
    for d in range(int(draws)):
        perm = torch.argsort(torch.rand(ts["npic"], L, generator=g), dim=1).to(dev)    # a permutation a picture
        ps = torch.gather(sums, 1, perm[..., None].expand_as(sums))
        pc = torch.gather(counts, 1, perm)
        max_l.append(float(contrast_z(ps, pc, lev_members).max()))
        max_s.append(float(contrast_z(ps, pc, stg_members).max()))
    out["levels"] = _owners(z_l, max_l)
    out["stages"] = _owners(z_s, max_s)
    return out


def _cell_ranges(ts: dict, yd: Tensor, draws: int, tag: str) -> dict:
    L, nc = ts["L"], ts["ncell"]
    dev = yd.device
    # place cells: residual about the rate at the level
    rate_l = _gmean(yd, ts["level"], L).double()
    e_l = yd - rate_l[ts["level"]]
    sums, counts = picture_level_sums(ts, e_l, "cell")
    cell_members = torch.eye(nc, dtype=torch.bool, device=dev)
    z_c = contrast_z(sums, counts, cell_members)
    cy, cx = min(ts["cells_side"], ts["H"]), min(ts["cells_side"], ts["W"])
    g = seeded(f"{tag}/cells")
    max_c = []
    for d in range(int(draws)):
        dy = torch.randint(cy, (ts["npic"],), generator=g)
        dx = torch.randint(cx, (ts["npic"],), generator=g)
        c = torch.arange(nc)
        src = (((c // cx)[None] + dy[:, None]) % cy) * cx + ((c % cx)[None] + dx[:, None]) % cx   # [npic, nc]
        src = src.to(dev)
        ps = torch.gather(sums, 1, src[..., None].expand_as(sums))
        pc = torch.gather(counts, 1, src)
        max_c.append(float(contrast_z(ps, pc, cell_members).max()))
    return _owners(z_c, max_c)


def _owners(z: Tensor, maxima: List[float]) -> dict:
    """Bucket i owns x when the integer rule passes for z_i(x) against the permutations' maxima."""
    zz = z.cpu()
    owned = []
    for x in range(zz.shape[0]):
        for i in range(zz.shape[1]):
            c = S.at_or_above(float(zz[x, i]), maxima)
            if S.passes(c, len(maxima)) and float(zz[x, i]) > 0:
                owned.append([x, i, float(zz[x, i]), c])
    srt = sorted(maxima, reverse=True)
    return {"z": zz.tolist(), "owned": owned, "draws": len(maxima), "maxima_top": srt[:60]}


def ranges_read(owned_words: List[List], words_read: Tensor, y_read: Tensor, pic_read: Tensor, k: int) -> dict:
    """On the read half: the coverage (the share of captions holding at least one owned word) and, by bucket, the
    precision and recall of "some owned word of the bucket is in the caption" against "the bucket is truly active"."""
    by_bucket: Dict[int, List[int]] = {}
    for w, i, _, _ in owned_words:
        by_bucket.setdefault(int(i), []).append(int(w))
    owned = sorted({int(w) for w, _, _, _ in owned_words})
    cover = float(words_read[:, owned].any(1).double().mean()) if owned and words_read.shape[0] else 0.0
    agree = {}
    yb = y_read.bool()
    for i in range(int(k)):
        ws = by_bucket.get(i)
        if not ws:
            continue
        pred_pic = words_read[:, ws].any(1)
        pred = pred_pic.to(pic_read.device)[pic_read]
        agree[str(i)] = S.precision_recall(pred, yb[:, i])
    return {"coverage": cover, "agreement": agree, "owned_words": len(owned)}
