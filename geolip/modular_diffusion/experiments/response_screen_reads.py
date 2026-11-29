"""The reads of the response screen: what a capture of ``experiments.response_screen`` shows, read offline from its
folder (local, or fetched from the Hub by the caller) into a results folder.

    python -m geolip.modular_diffusion.run response_screen_reads variant=lock capture=<capture folder> out=<folder>
    python -m geolip.modular_diffusion.run response_screen_reads variant=reads capture=<capture folder> out=<folder>
    from geolip.modular_diffusion.experiments import response_screen_reads as RR; RR.main(variant="lock", ...)

| variant | what it does                                                                                              |
|---------|-----------------------------------------------------------------------------------------------------------|
| lock    | THE FIRST STAGE: every choice, made inside the fit half by grouped folds of its pictures, written to       |
|         | <out>/lock/choices.json with its sha256 in <out>/lock/choices.sha256; no tensor of the read half is loaded |
| reads   | THE SECOND STAGE: refuses to run unless the lock is there and whole; opens the read half once and writes   |
|         | <out>/results/: one JSON and one Markdown table a read, the kept tensors, a manifest with every checksum  |
| timing  | one dictionary fit, one ridge fit and one logistic fit timed on the device on fit-half data, and the       |
|         | projected minutes of the whole job; nothing else                                                           |

THE THREE TARGETS of a module: the empty-prompt response (``empty``: the module's response under the empty prompt),
the caption response (``caption``: under the caption) and the caption difference (``diff``: the stored difference
of the two, never rebuilt). At the output: the answer under the caption (the stored empty answer plus the stored
difference, in float32), the answer under the empty prompt, the stored caption difference.

THE ROWS: the capture's two halves, each WITHOUT the rows of its manifest's ``held_rows`` (they never enter a fit nor a
score). The pictures of a half are its rows in order. 5 folds of the fit half, grouped by picture, drawn once from a
generator seeded by the crc32 of "<tag>/folds".

THE LOCK. Every choice (a dictionary's size and active count, every penalty, the directions kept, a threshold, the
words a bucket owns) is made inside the fit half; whatever is learned before a fit (a scaling, a target's mean and
leading directions) is learned inside each inner training fold, and refitted on the whole fit half only after the
choice. The choices, with the locked dictionaries' tensors and their checksums, are written to lock/choices.json; its
sha256 goes into lock/choices.sha256 and into every result. The capture's loader refuses to load any tensor of a
read-half row (or the matched screen) until the second stage has checked the lock and opened the read half
(``Capture.loads`` counts every load by half).

THE ONE PASS RULE against a control of m draws: with c the draws at or above the observed value (ties count), the
read passes when 20 (1 + c) <= m + 1 (``capture.screen_stats.passes``).

THE READS (``reads=a,b,c,cp,d,e``; each runnable alone; d and e need b's locked dictionaries):

    a   what explains the responses, added in order: the level, the place, the module's input (one ridge map a level;
        for the caption response its input under the caption, for the other two its input under the empty prompt; at
        the output the noisy 4 x 4 x 4 patch, one map a level shared over places; at a module the input centered by
        its own (level, place) mean, the uncentered form kept as a sensitivity row), the text (the teacher's own
        end-of-text state; one ridge a level over pictures; by place cell; pooled over levels); each step's gain
        against its control; the drop-one table (``capture.screen_reads``)
    b   the dictionaries of every tap and target: the size chosen by the grouped folds (the smallest within one
        standard error of the best), the read half's variance explained and two-halves stability against a Gaussian
        of the fit half's mean and covariance fitted at the same locked size; the principal-directions reference;
        the one-active diagnostic; the co-activation's agreement; the balance; every reservoir token's codes kept
    c   each text side against the caption difference, one level at a time, at the output and at the fixed module
        (whole, the twin rows): the leading q directions of the fit residuals and a dual ridge, q and the penalty
        chosen together by the grouped folds, scored in the full space; 99 permuted draws; the map applied to the
        other caption on the read half's twin rows; a pooled row over the levels of s >= 0.5; the unmerged base
        model's same designs as comparator rows when the capture holds its store (``text_lm_base``)
    cp  binding as geometry on the matched screen (nothing fitted): L = log(||r(edit) - r(original)|| /
        ||r(paraphrase) - r(original)||) by family, kind and group, the count of final families with mean L > 0 and
        its exact one-sided sign test, and the same from each text side's own vectors
    d   the noise stages: each locked dictionary's purity by stage and by level against permuted level labels; what a
        caption moves (the caption response's codes in the empty-prompt dictionary)
    e   what a sampler has: one logistic model a bucket (each fitted on its own by damped Newton steps) from the
        level, the place cell, the token's noisy patch and each text reading (words, T5 pieces, the language model's
        last token at each kept layer), the share of the code recovered after each step against its control, the
        drop-one table, the oracle-top-k recall and the deployable thresholds; the ranges (the words, levels, stages
        and cells each bucket owns, the picture as the unit, 1,000 permutations of the per-picture numbers), their
        coverage on the read half, and the phase-path check of the word list

THE TEXT SIDES (each its own row; none averaged): the teacher's end-of-text state; the language model's last token at
each kept layer; its read-out suffix tokens at each kept layer (the LAST FOUR suffix positions one after another,
4 x the layer's width, whatever number the capture stores; an error when it stores fewer); the T5 encoder's first 8 positions, zero-padded; a floor, the mean of the language model's
last-layer tokens. WORDS of a caption: split at whitespace, each NFKC, lower case, punctuation stripped, empty
results dropped, a word longer than 128 bytes dropped and counted.

RESUME: each finished unit of a stage leaves its part (lock/parts/ or results/parts/); a stopped stage continues by the
same call; a result part made under another lock is made again. ``max_units`` > 0 stops after that many new units.
The numbers repeat bit for bit on the CPU with the same ``threads``; timings live in timings.jsonl only.

Arguments (key=value): variant, capture, out, reads, taps (empty: every tap of the capture, the fixed tap first, then
the middle block, then the others), device, threads, tag, folds, draws (the controls' draws), draws_c (read c),
draws_ranges, null_draws, dict_k, dict_active, rounds, q_grid, penalties (the ridge grid's size), logistic_penalties,
newton_steps, newton_tol, newton_route (auto, float64, float32 or pictures), min_pictures (a word's or a piece's),
pooled_from (the pooled row's smallest step), cells (the place cells a side), out_patch, matched (the matched file,
for the families' kinds; empty: the manifest's), verify_capture, max_units, time_repeats.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
import unicodedata
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor

from .. import __version__
from ..capture import screen_reads as SR
from ..capture import screen_stats as S
from ..config import in_notebook, parse

EXPERIMENT = "response_screen_reads"
VARIANTS = ("lock", "reads", "timing")
READS = ("a", "b", "c", "cp", "d", "e")
CHOOSING = ("a", "b", "c", "e")
TARGETS = ("empty", "diff", "caption")
TARGET_VIEW = {"empty": "response_empty", "diff": "response_diff", "caption": "response_caption"}
INPUT_VIEW = {"empty": "input_empty", "diff": "input_empty", "caption": "input_caption"}
TARGET_NAMES = {"empty": "the empty-prompt response", "diff": "the caption difference", "caption": "the caption response"}
OUTPUT = "output"
STAGES = ("clean", "middle", "noisy")
UNSTABLE = ("timings.jsonl", "log.txt", "timing.json")
SUFFIX_LAST = 4          # the suffix design: the LAST four suffix positions (4 x the layer's width), whatever is stored
DEFAULTS = dict(variant="lock", capture="", out="", reads="a,b,c,cp,d,e", taps="", device="cpu", threads=4,
                tag="response_screen_reads", folds=5, draws=20, draws_c=99, draws_ranges=1000, null_draws=20,
                dict_k="8,16,32,64", dict_active="1,2,4,8", rounds=50, q_grid="16,32,64,128,256", penalties=9,
                logistic_penalties="1e-5,1e-4,1e-3,1e-2,1e-1,1", newton_steps=30, newton_tol=1e-7,
                newton_route="auto", min_pictures=10, pooled_from=500, cells=4, out_patch=4, matched="",
                verify_capture=1, max_units=0, time_repeats=1)
SHAPING = ("reads", "taps", "tag", "folds", "draws", "draws_c", "draws_ranges", "null_draws", "dict_k", "dict_active",
           "rounds", "q_grid", "penalties", "logistic_penalties", "newton_steps", "newton_tol", "newton_route",
           "min_pictures", "pooled_from", "cells", "out_patch")


class ReadHalfClosed(RuntimeError):
    """A tensor of the read half was asked for before the lock was checked."""


# ------------------------------------------------------------------ small helpers
def _ints(text: str) -> List[int]:
    return [int(x) for x in str(text).split(",") if x.strip()]


def _floats(text: str) -> List[float]:
    return [float(x) for x in str(text).split(",") if x.strip()]


def _names(text: str) -> List[str]:
    return [x.strip() for x in str(text).split(",") if x.strip()]


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _clean(obj):
    """JSON-safe: tensors to lists, non-finite floats to None, tuple keys to strings."""
    if isinstance(obj, Tensor):
        return _clean(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


def _write_json(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(_clean(obj), fh, indent=1, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, path)


def _read_json(path: str):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _save(tensors: Dict[str, Tensor], path: str) -> None:
    from safetensors.torch import save_file
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    save_file({k: v.detach().cpu().contiguous() for k, v in tensors.items()}, tmp)
    os.replace(tmp, path)


def _load(path: str) -> Dict[str, Tensor]:
    from safetensors.torch import load_file
    return load_file(path)


def _runs(mask: Tensor) -> List[Tuple[int, int]]:
    """The (start, end) of every run of True in a 1-D bool tensor."""
    m = mask.to(torch.int8).tolist()
    out, s = [], None
    for i, v in enumerate(m + [0]):
        if v and s is None:
            s = i
        elif not v and s is not None:
            out.append((s, i))
            s = None
    return out


def caption_words(text: str) -> Tuple[List[str], int]:
    """(the words of a caption, how many were dropped for length): split at whitespace; each NFKC, lower case,
    punctuation (Unicode categories P*) stripped; empty results dropped; a word longer than 128 bytes dropped."""
    out, dropped = [], 0
    for w in str(text).split():
        w = unicodedata.normalize("NFKC", w).lower()
        w = "".join(ch for ch in w if not unicodedata.category(ch).startswith("P"))
        if not w:
            continue
        if len(w.encode("utf-8")) > 128:
            dropped += 1
            continue
        out.append(w)
    return out, dropped


def stage_table(levels: Sequence[int]) -> Tensor:
    return torch.tensor(SR.stage_of_levels(levels), dtype=torch.long)


# ------------------------------------------------------------------ the capture, read through a counting loader
class Capture:
    """A capture's folder read through one loader that knows each row's half: a read-half row (or the matched screen)
    is refused with ``ReadHalfClosed`` until ``open_read_half``; held rows are never returned; every load is counted
    in ``loads`` {(half, store): rows}."""

    def __init__(self, folder: str, device="cpu", log=print):
        self.folder, self.log = folder, log
        self.device = torch.device(device)
        mpath = os.path.join(folder, "manifest.json")
        if not os.path.exists(mpath):
            raise FileNotFoundError(f"no manifest.json in {folder}: not a finished capture")
        self.manifest = _read_json(mpath)
        self.manifest_sha256 = sha256(mpath)
        m = self.manifest
        if m.get("experiment") != "response_screen":
            raise ValueError(f"{folder} holds a {m.get('experiment')!r} job, not a response screen")
        self.tag = str(m["args"]["tag"])
        self.levels = [int(x) for x in m["levels"]]
        self.held = {int(r) for r in m.get("held_rows", [])}
        (f0, f1), (r0, r1) = m["halves"]["fit"], m["halves"]["read"]
        self.rows = {"fit": [r for r in range(int(f0), int(f1) + 1) if r not in self.held],
                     "read": [r for r in range(int(r0), int(r1) + 1) if r not in self.held]}
        self.pic_of = {h: {r: i for i, r in enumerate(v)} for h, v in self.rows.items()}
        self.half_of = {r: h for h, v in self.rows.items() for r in v}
        order = _names(m["args"].get("taps", "")) or sorted(m["taps"])
        self.taps = [t for t in order if t in m["taps"] and "k" in m["taps"][t]]
        self.fixed_tap = str(m["fixed_tap"])
        self.opened = False
        self.loads: Counter = Counter()
        self.captions = []
        with open(os.path.join(folder, "captions.jsonl"), encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    self.captions.append(json.loads(line))
        self.caption_of_row = {int(c["row"]): int(c["index"]) for c in self.captions if c.get("source") == "row"}
        self.stores = set(m.get("stores", {}))
        self._z = {}

    # ---------------------------------------------------------- the gate
    def open_read_half(self) -> None:
        self.opened = True

    def _gate(self, half: str, what: str) -> None:
        if half == "read" and not self.opened:
            raise ReadHalfClosed(f"{what}: the read half is opened only by the second stage, after the lock")

    def caption_half(self, c: int) -> str:
        x = self.captions[int(c)]
        if x.get("source") == "row":
            return self.half_of.get(int(x["row"]), "held")
        return "matched" if x.get("source") == "matched" else "none"

    # ---------------------------------------------------------- stores
    def _store(self, store: str) -> Tuple[List[str], dict]:
        folder = os.path.join(self.folder, *store.split("/"))
        index = _read_json(os.path.join(folder, "index.json"))
        return [os.path.join(folder, n) for n in index["shards"]], index

    def has(self, store: str) -> bool:
        return store in self.stores and os.path.exists(os.path.join(self.folder, *store.split("/"), "index.json"))

    def rows_of(self, store: str, keys: Sequence[str], half: str, index_key: str = "index",
                levels: Optional[Sequence[int]] = None) -> Tuple[Tensor, Dict[str, Tensor]]:
        """(index long, {key: float32 tensor}) of a store's entries whose row is in ``half`` (and whose level is in
        ``levels``), read by slices of the shards: an entry of another half is never loaded."""
        from safetensors import safe_open
        self._gate(half, store)
        wanted = torch.tensor(sorted(self.rows[half]), dtype=torch.long)
        lv = torch.tensor(list(levels), dtype=torch.long) if levels is not None else None
        parts: Dict[str, List[Tensor]] = {k: [] for k in keys}
        ixs = []
        paths, _ = self._store(store)
        for path in paths:
            with safe_open(path, framework="pt") as fh:
                if index_key not in set(fh.keys()):
                    continue
                ix = fh.get_tensor(index_key).long()
                rows = ix if ix.dim() == 1 else ix[:, 0]
                mask = torch.isin(rows, wanted)
                if lv is not None and ix.dim() > 1:
                    mask &= torch.isin(ix[:, 1], lv)
                for s, e in _runs(mask):
                    for k in keys:
                        parts[k].append(fh.get_slice(k)[s:e].float())
                ixs.append(ix[mask])
        index = torch.cat(ixs) if ixs else torch.zeros(0, dtype=torch.long)
        self.loads[(half, store)] += int(index.shape[0])
        return index, {k: (torch.cat(v) if v else torch.zeros(0)) for k, v in parts.items()}

    def packed(self, store: str, captions: Sequence[int], keys: Sequence[str]) -> Dict[int, Dict[str, Tensor]]:
        """{caption: {key: its rows}} of a packed text store (``capture.text_side``), read by slices."""
        from safetensors import safe_open
        captions = sorted({int(c) for c in captions})
        for c in captions:
            self._gate(self.caption_half(c), store)
        paths, index = self._store(store)
        out: Dict[int, Dict[str, Tensor]] = {c: {} for c in captions}
        start = 0
        for path, cnt in zip(paths, index["counts"]):
            want = [c for c in captions if start <= c < start + int(cnt)]
            if want:
                with safe_open(path, framework="pt") as fh:
                    names = set(fh.keys())
                    lay = {}
                    for prefix in ("", "suffix."):
                        if prefix + "lengths" in names:
                            ln = fh.get_tensor(prefix + "lengths").long()
                            lay[prefix] = (ln, torch.cat([torch.zeros(1, dtype=torch.long), ln.cumsum(0)]))
                    sstart = fh.get_tensor("suffix.start").long() if "suffix.start" in names else None
                    for c in want:
                        j = c - start
                        for k in keys:
                            if k not in names:
                                continue
                            prefix = "suffix." if k.startswith("suffix.") else ""
                            ln, off = lay[prefix]
                            a, b = int(off[j]), int(off[j + 1])
                            sl = fh.get_slice(k)
                            width = sl.get_shape()[1:] if len(sl.get_shape()) > 1 else []
                            out[c][k] = sl[a:b].float() if b > a else torch.zeros([0] + list(width))
                        if sstart is not None:
                            out[c]["suffix.start"] = sstart[j:j + 1].clone()
            start += int(cnt)
        for c in captions:
            self.loads[(self.caption_half(c), store)] += 1
        return out

    def store_keys(self, store: str) -> List[str]:
        from safetensors import safe_open
        paths, _ = self._store(store)
        with safe_open(paths[0], framework="pt") as fh:
            return sorted(fh.keys())

    def teacher_eot(self, captions: Sequence[int]) -> Tensor:
        """float32 [n, D]: the teacher's text state at each caption's end-of-text place."""
        from safetensors import safe_open
        captions = [int(c) for c in captions]
        for c in captions:
            self._gate(self.caption_half(c), "text_teacher")
        paths, index = self._store("text_teacher")
        found: Dict[int, Tensor] = {}
        start = 0
        for path, cnt in zip(paths, index["counts"]):
            want = sorted({c for c in captions if start <= c < start + int(cnt)})
            if want:
                with safe_open(path, framework="pt") as fh:
                    eot = fh.get_tensor("eot").long()
                    sl = fh.get_slice("states")
                    for c in want:
                        found[c] = sl[c - start:c - start + 1].float()[0, int(eot[c - start])]
            start += int(cnt)
        for c in captions:
            self.loads[(self.caption_half(c), "text_teacher")] += 1
        return torch.stack([found[c] for c in captions]) if captions else torch.zeros(0)

    # ---------------------------------------------------------- the noise rule
    def alphas(self) -> Tensor:
        from ..capture.schedule import sd15_alphas_cumprod
        a = sd15_alphas_cumprod().double()
        want = self.manifest["schedule"]["alphas_cumprod_float64_sha256"]
        if hashlib.sha256(a.contiguous().numpy().tobytes()).hexdigest() != want:
            raise ValueError("the schedule of this package is not the capture's (its sha256 differs)")
        return a

    def z_t(self, half: str) -> Dict[Tuple[int, int], Tensor]:
        """{(row, level): z_t float32 [C, h, w]} of a half, rebuilt from the stored clean latents and the noise rule."""
        if half not in self._z:
            from .response_screen import rebuild_z_t
            ix, d = self.rows_of("latents", ["x0"], half)
            a = self.alphas()
            out = {}
            for i, r in enumerate(ix.tolist()):
                for t in self.levels:
                    out[(int(r), t)] = rebuild_z_t(d["x0"][i], int(r), t, self.tag, a)[0]
            self._z[half] = out
        return self._z[half]

    def check_z_t(self) -> List[str]:
        """The capture's z_t digests rebuilt from the stored latents (the second stage only: two of the three pairs
        may be read-half rows)."""
        faults = []
        for c in self.manifest.get("z_t_checks", []):
            r, t = int(c["row"]), int(c["level"])
            h = self.half_of.get(r)
            if h is None:
                continue
            z = self.z_t(h)[(r, t)]
            if hashlib.sha256(z.unsqueeze(0).contiguous().numpy().tobytes()).hexdigest() != c["z_t_float32_sha256"]:
                faults.append(f"z_t of row {r} at {t} does not match the capture's digest")
        return faults


# ------------------------------------------------------------------ token sets
def _frame(cap: Capture, half: str, ix: Tensor, h: int, w: int, side: int) -> dict:
    rows = ix[:, 0]
    pic = torch.tensor([cap.pic_of[half][int(r)] for r in rows.tolist()], dtype=torch.long)
    lmap = {t: i for i, t in enumerate(cap.levels)}
    level = torch.tensor([lmap[int(t)] for t in ix[:, 1].tolist()], dtype=torch.long)
    y, x = ix[:, 2], ix[:, 3]
    cy, cx = min(side, h), min(side, w)
    return {"level": level, "pos": y * w + x, "cell": SR.cell_of(y, x, h, w, side), "pic": pic, "row": rows,
            "yx": ix[:, 2:4].clone(), "L": len(cap.levels), "npos": h * w, "ncell": cy * cx, "npic": len(cap.rows[half]),
            "H": h, "W": w, "cells_side": int(side)}


def _to(ts: dict, device) -> dict:
    return {k: (v.to(device) if isinstance(v, Tensor) else v) for k, v in ts.items()}


def tap_tokens(cap: Capture, tap: str, half: str, views: Sequence[str], side: int) -> dict:
    """A token set of a tap's reservoir in a half with the named views (as stored, in float32)."""
    ix, d = cap.rows_of(f"reservoirs/{tap}", list(views), half)
    h, w = cap.manifest["taps"][tap]["grid"]
    ts = _frame(cap, half, ix, int(h), int(w), side)
    ts.update(d)
    return ts


def _patches(x: Tensor, p: int) -> Tensor:
    """[n, C, H, W] -> [n, (H / p) (W / p), C p p], flattened (channel, row, column) as the capture's noisy patches."""
    n, c, hh, ww = x.shape
    return x.reshape(n, c, hh // p, p, ww // p, p).permute(0, 2, 4, 1, 3, 5).reshape(n, (hh // p) * (ww // p), c * p * p)


def output_tokens(cap: Capture, half: str, target: str, p: int, side: int) -> dict:
    """A token set of the output: a token a p x p patch of the answer (all channels); its input the same patch of
    z_t (rebuilt). Targets: caption = the empty answer + the stored caption difference (float32), empty, diff."""
    ix, d = cap.rows_of("answers", ["empty", "caption"], half)
    if target == "caption":
        y = d["empty"] + d["caption"]
    else:
        y = d["empty"] if target == "empty" else d["caption"]
    n, c, hh, ww = y.shape
    zs = cap.z_t(half)
    z = torch.stack([zs[(int(r), int(t))] for r, t in ix.tolist()]) if n else torch.zeros(0, c, hh, ww)
    yp, xp = _patches(y, p), _patches(z, p)
    gh, gw = hh // p, ww // p
    npos = gh * gw
    yy = torch.arange(npos) // gw
    xx = torch.arange(npos) % gw
    tix = torch.stack([ix[:, 0].repeat_interleave(npos), ix[:, 1].repeat_interleave(npos), yy.repeat(n), xx.repeat(n)], 1)
    ts = _frame(cap, half, tix, gh, gw, side)
    ts["y"], ts["x"] = yp.reshape(n * npos, -1), xp.reshape(n * npos, -1)
    return ts


# ------------------------------------------------------------------ the text sides
def lm_layers(cap: Capture, store: str) -> List[int]:
    return sorted(int(k.split("_")[1]) for k in cap.store_keys(store) if k.startswith("layer_"))


def designs(cap: Capture, captions: Sequence[int]) -> Dict[str, Tensor]:
    """{design: float32 [n, d]} of the text sides for a list of captions (see the module's text); the unmerged base
    model's designs carry the prefix ``base_`` when the capture holds its store."""
    captions = [int(c) for c in captions]
    out = {"teacher_end_of_text": cap.teacher_eot(captions)}
    for store, prefix in (("text_lm", "lm"), ("text_lm_base", "base_lm")):
        if not cap.has(store):
            continue
        layers = lm_layers(cap, store)
        keys = [f"layer_{l}" for l in layers] + [f"suffix.layer_{l}" for l in layers]
        got = cap.packed(store, captions, keys)
        for l in layers:
            last, suff, mean = [], [], []
            for c in captions:
                st = got[c][f"layer_{l}"]                  # [tokens, width], [0, width] for a text with none
                width = st.shape[1]
                last.append(st[-1] if st.shape[0] else torch.zeros(width))
                if f"suffix.layer_{l}" in got[c]:
                    s0 = int(got[c]["suffix.start"][0])
                    tail = got[c][f"suffix.layer_{l}"][s0:]
                    if tail.shape[0] < SUFFIX_LAST:
                        raise ValueError(f"{store}: caption {c} holds {tail.shape[0]} suffix positions; the suffix "
                                         f"design reads the last {SUFFIX_LAST}")
                    suff.append(tail[-SUFFIX_LAST:].reshape(-1))
                mean.append(st.mean(0) if st.shape[0] else torch.zeros(width))
            out[f"{prefix}_last_token_layer_{l}"] = torch.stack(last)
            if suff:
                out[f"{prefix}_suffix_tokens_layer_{l}"] = torch.stack(suff)
            if l == layers[-1]:
                out[f"{prefix}_mean_of_tokens_layer_{l}_floor"] = torch.stack(mean)
    if cap.has("text_t5"):
        got = cap.packed("text_t5", captions, ["states"])
        rows = []
        for c in captions:
            st = got[c]["states"]
            pad = torch.zeros(8, st.shape[1])
            pad[:min(8, st.shape[0])] = st[:8]
            rows.append(pad.reshape(-1))
        out["t5_first_8_positions"] = torch.stack(rows)
    return out


def state_rows(d: Dict[str, Tensor]) -> Dict[str, Tensor]:
    """The language model's last-token designs (read e's states)."""
    return {k: v for k, v in d.items() if k.startswith("lm_last_token_layer_")}


def words_of_rows(cap: Capture, rows: Sequence[int]) -> Tuple[List[List[str]], int]:
    out, dropped = [], 0
    for r in rows:
        ws, dr = caption_words(cap.captions[cap.caption_of_row[int(r)]]["text"])
        out.append(sorted(set(ws)))
        dropped += dr
    return out, dropped


def pieces_of_rows(cap: Capture, rows: Sequence[int]) -> List[List[int]]:
    if not cap.has("text_t5"):
        return [[] for _ in rows]
    caps = [cap.caption_of_row[int(r)] for r in rows]
    got = cap.packed("text_t5", caps, ["ids", "offsets"])
    out = []
    for c in caps:
        ids, off = got[c]["ids"].long().reshape(-1), got[c]["offsets"].long().reshape(-1, 2)
        real = (off[:, 1] > off[:, 0]) if off.numel() else torch.zeros(0, dtype=torch.bool)
        out.append(sorted(set(ids[real].tolist())))
    return out


def presence(lists: Sequence[Sequence], vocab: Sequence) -> Tensor:
    pos = {v: i for i, v in enumerate(vocab)}
    out = torch.zeros(len(lists), len(vocab), dtype=torch.bool)
    for p, items in enumerate(lists):
        for it in items:
            if it in pos:
                out[p, pos[it]] = True
    return out


def vocabulary(lists: Sequence[Sequence], min_pictures: int) -> List:
    """The items seen in at least ``min_pictures`` pictures (and absent from at least one), sorted."""
    c = Counter(it for items in lists for it in set(items))
    return sorted(k for k, v in c.items() if v >= int(min_pictures) and v < len(lists))


# ------------------------------------------------------------------ the job
def main(argv=(), **overrides) -> dict:
    a = parse(DEFAULTS, argv, **overrides)
    if not a["out"] or not a["capture"]:
        raise ValueError("capture= (a finished capture's folder) and out= are required")
    if a["variant"] not in VARIANTS:
        raise ValueError(f"unknown variant {a['variant']!r}; known: {list(VARIANTS)}")
    bad = [r for r in _names(a["reads"]) if r not in READS]
    if bad:
        raise ValueError(f"reads are among {list(READS)}, not {bad}")
    torch.set_num_threads(int(a["threads"]))
    os.makedirs(a["out"], exist_ok=True)
    log_path = os.path.join(a["out"], "log.txt")

    def log(line: str) -> None:
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(line + "\n")

    job = Job(a, log)
    if a["variant"] == "timing":
        return job.timing()
    if a["variant"] == "lock":
        return job.lock()
    return job.reads()


def lock_path(out: str) -> str:
    return os.path.join(out, "lock", "choices.json")


class Job:
    def __init__(self, a: dict, log=print):
        self.a, self.log = a, log
        self.out = a["out"]
        self.dev = torch.device(a["device"])
        if a["variant"] in ("lock", "reads") and int(a["verify_capture"]):
            from .response_screen import verify
            faults = verify(a["capture"])
            if faults:
                raise ValueError(f"the capture does not match its manifest: {faults[:5]}")
        self.cap = Capture(a["capture"], a["device"], log)
        self.tag = str(a["tag"])
        self.reads_ = _names(a["reads"])
        want = _names(a["taps"])
        taps = [t for t in self.cap.taps if not want or t in want]
        first = [t for t in (self.cap.fixed_tap, "mid_block") if t in taps]
        self.taps = first + [t for t in taps if t not in first]
        self.grid = [(k, x) for k in _ints(a["dict_k"]) for x in _ints(a["dict_active"]) if x <= k]
        self.stages = stage_table(self.cap.levels)
        self._designs: Dict[str, Dict[str, Tensor]] = {}
        self._folds = None
        self.t0 = time.time()

    # ---------------------------------------------------------- shared pieces
    def folds(self) -> Dict[int, int]:
        """{fit picture index: fold}."""
        if self._folds is None:
            pics = list(range(len(self.cap.rows["fit"])))
            self._folds = S.grouped_folds(pics, int(self.a["folds"]), f"{self.tag}/folds")
        return self._folds

    def token_folds(self, ts: dict) -> Tensor:
        return S.fold_of_rows(ts["pic"].cpu(), self.folds()).to(ts["pic"].device)

    def half_designs(self, half: str) -> Dict[str, Tensor]:
        if half not in self._designs:
            caps = [self.cap.caption_of_row[r] for r in self.cap.rows[half]]
            self._designs[half] = {k: v.to(self.dev) for k, v in designs(self.cap, caps).items()}
        return self._designs[half]

    def settings(self) -> dict:
        return {k: self.a[k] for k in SHAPING}

    def units(self, stage: str) -> List[Tuple[str, str, str]]:
        """(read, place, target) of every unit of a stage in running order."""
        out = []
        for r in READS:
            if r not in self.reads_ or (stage == "lock" and r not in CHOOSING):
                continue
            if r == "b" or r == "d":
                out += [(r, t, x) for t in self.taps for x in TARGETS]
            elif r == "a":
                out += [(r, t, x) for t in [OUTPUT] + self.taps for x in TARGETS]
            elif r == "c":
                places = [OUTPUT] + ([self.cap.fixed_tap] if self.cap.has("whole") else [])
                out += [(r, p, str(lv)) for p in places for lv in self.cap.levels] + [(r, p, "pooled") for p in places]
            elif r == "e":
                out += [(r, t, x) for t in self.taps for x in ("empty", "diff")]
            elif r == "cp":
                out.append((r, "matched", "all"))
        if stage == "lock" and "e" in self.reads_ and "b" not in self.reads_:
            out = [("b", t, x) for t in self.taps for x in ("empty", "diff")] + out
        return out

    @staticmethod
    def unit_name(u: Tuple[str, str, str]) -> str:
        return f"{u[0]}__{u[1]}__{u[2]}"

    def _progress(self, i: int, n: int, seconds: List[float], name: str) -> None:
        spent = (time.time() - self.t0) / 60
        left = (sum(seconds) / len(seconds)) * (n - i) / 60 if seconds else float("nan")
        self.log(f"unit {name}: {i}/{n}; {spent:.1f} min spent; about {left:.1f} min left (by the mean unit so far)")

    def _timing_line(self, stage: str, name: str, sec: float) -> None:
        with open(os.path.join(self.out, "timings.jsonl"), "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps({"stage": stage, "unit": name, "seconds": sec, "device": str(self.dev)}) + "\n")

    # ---------------------------------------------------------- the first stage
    def lock(self) -> dict:
        folder = os.path.join(self.out, "lock")
        parts = os.path.join(folder, "parts")
        os.makedirs(parts, exist_ok=True)
        spath = os.path.join(folder, "settings.json")
        here = {"settings": self.settings(), "capture_manifest_sha256": self.cap.manifest_sha256}
        if os.path.exists(spath) and _read_json(spath) != _clean(here):
            raise ValueError(f"{folder} holds a lock made with other settings or another capture; choose another out=")
        _write_json(here, spath)
        if os.path.exists(lock_path(self.out)):
            raise ValueError(f"{lock_path(self.out)} exists: a lock is made once (remove the lock folder to make "
                             f"another)")
        units = self.units("lock")
        self.log(f"THE LOCK: {len(units)} units; fit half {len(self.cap.rows['fit'])} pictures, held rows "
                 f"{sorted(self.cap.held)} left out; package {__version__}; device {self.dev}")
        self.log(f"job size, the fits counted (both stages; variant=timing gives their minutes): {self.work()}")
        seconds, newly = [], 0
        for i, u in enumerate(units):
            name = self.unit_name(u)
            marker = os.path.join(parts, name + ".json")
            if os.path.exists(marker):
                continue
            if int(self.a["max_units"]) and newly >= int(self.a["max_units"]):
                self.log(f"stopped after {newly} units (max_units); the same call continues the lock")
                return {"experiment": EXPERIMENT, "stage": "lock", "stopped": True}
            u0 = time.time()
            part = getattr(self, f"choose_{u[0]}")(u[1], u[2], folder)
            _write_json(dict(part, unit=name), marker)
            seconds.append(time.time() - u0)
            self._timing_line("lock", name, seconds[-1])
            newly += 1
            self._progress(i + 1, len(units), seconds, name)
        choices = {"experiment": EXPERIMENT, "stage": "lock", "version": __version__,
                   "capture": {"manifest_sha256": self.cap.manifest_sha256, "held_rows": sorted(self.cap.held),
                               "fit_rows": len(self.cap.rows["fit"]), "read_rows": len(self.cap.rows["read"])},
                   "settings": self.settings(), "folds": {str(k): v for k, v in self.folds().items()},
                   "units": {}, "tensors": {}}
        for u in units:
            name = self.unit_name(u)
            choices["units"][name] = _read_json(os.path.join(parts, name + ".json"))
        tdir = os.path.join(folder, "tensors")
        if os.path.isdir(tdir):
            for root, _, names in os.walk(tdir):
                for n in sorted(names):
                    p = os.path.join(root, n)
                    choices["tensors"][os.path.relpath(p, folder).replace(os.sep, "/")] = sha256(p)
        choices["loads"] = {f"{h}/{s}": n for (h, s), n in sorted(self.cap.loads.items())}
        if any(h == "read" for h, _ in self.cap.loads):
            raise RuntimeError("a read-half tensor was loaded during the lock")
        _write_json(choices, lock_path(self.out))
        digest = sha256(lock_path(self.out))
        with open(os.path.join(folder, "choices.sha256"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(digest + "\n")
        self.log(f"the lock is written: lock/choices.json sha256 {digest}")
        return {"experiment": EXPERIMENT, "stage": "lock", "choices_sha256": digest, "loads": choices["loads"]}

    def _dict_path(self, folder: str, tap: str, target: str) -> str:
        return os.path.join(folder, "tensors", "dictionaries", tap, f"{target}.safetensors")

    def choose_b(self, tap: str, target: str, folder: str) -> dict:
        ts = _to(tap_tokens(self.cap, tap, "fit", [TARGET_VIEW[target]], int(self.a["cells"])), self.dev)
        y = ts[TARGET_VIEW[target]]
        tag = f"{self.tag}/b/{tap}/{target}"
        ch = SR.b_choose(y, ts["pic"], self.token_folds(ts), int(self.a["folds"]), self.grid, tag,
                         int(self.a["rounds"]))
        sc = S.Scaling.fit(y)
        v, _ = S.unit_view(y, sc)
        starts: list = []
        p = S.fit_dictionary(v, ch["K"], ch["active"], f"{tag}/locked", int(self.a["rounds"]), record=starts)
        path = self._dict_path(folder, tap, target)
        _save({"prototypes": p, "mean": sc.mean, "std": sc.std, "K": torch.tensor([ch["K"]]),
               "active": torch.tensor([ch["active"]]), "start_residuals": torch.tensor(starts, dtype=torch.float64)},
              path)
        return {"read": "b", "tap": tap, "target": target, "choice": ch, "tokens": int(y.shape[0]),
                "start_residuals": starts,
                "note_start_residuals": "the squared residual on the fit half of each of the starts, then after the "
                                        "swap step; the smallest start was kept"}

    def choose_a(self, place: str, target: str, folder: str) -> dict:
        ts, text = self._a_set(place, target, "fit")
        ch = SR.a_choose(ts, text, self.token_folds(ts), int(self.a["folds"]), int(self.a["penalties"]),
                         with_stream="x" in ts, center=place != OUTPUT)
        return {"read": "a", "place": place, "target": target, "choice": ch}

    def _a_set(self, place: str, target: str, half: str) -> Tuple[dict, Tensor]:
        side = int(self.a["cells"])
        if place == OUTPUT:
            ts = output_tokens(self.cap, half, target, int(self.a["out_patch"]), side)
        else:
            views = [TARGET_VIEW[target]] + ([INPUT_VIEW[target]] if INPUT_VIEW[target] in
                                             self.cap.manifest["views"] else [])
            ts = tap_tokens(self.cap, place, half, views, side)
            ts["y"] = ts.pop(TARGET_VIEW[target])
            if INPUT_VIEW[target] in ts:
                ts["x"] = ts.pop(INPUT_VIEW[target])
        text = self.half_designs(half)["teacher_end_of_text"]
        return _to(ts, self.dev), text

    def _c_samples(self, place: str, level: str, half: str):
        """(design rows index [n] (pictures), targets [n, D], group [n], other (index, design captions, targets) or
        None) of read (c) at one place and level (or the pooled levels)."""
        levels = [int(level)] if level != "pooled" else [t for t in self.cap.levels
                                                         if t >= int(self.a["pooled_from"])]
        if place == OUTPUT:
            ix, d = self.cap.rows_of("answers", ["caption"], half, levels=levels)
            y = d["caption"].reshape(ix.shape[0], -1)
            okeys = ("answers", "other_index", "other")
        else:
            ix, d = self.cap.rows_of("whole", ["caption"], half, levels=levels)
            y = d["caption"].reshape(ix.shape[0], -1)
            okeys = ("whole", "index", "other")
        pic = torch.tensor([self.cap.pic_of[half][int(r)] for r in ix[:, 0].tolist()], dtype=torch.long)
        lmap = {t: i for i, t in enumerate(levels)}
        group = torch.tensor([lmap[int(t)] for t in ix[:, 1].tolist()], dtype=torch.long)
        other = None
        if half == "read" and level != "pooled":
            oix, od = self.cap.rows_of(okeys[0], [okeys[2]], half, index_key=okeys[1], levels=levels)
            if oix.shape[0]:
                other = (oix, od[okeys[2]].reshape(oix.shape[0], -1))
        return pic, y, group, other

    def choose_c(self, place: str, level: str, folder: str) -> dict:
        pic, y, group, _ = self._c_samples(place, level, "fit")
        des = self.half_designs("fit")
        fold = torch.tensor([self.folds()[int(p)] for p in pic.tolist()], dtype=torch.long)
        out = {}
        qs = _ints(self.a["q_grid"])
        for name, x in des.items():
            out[name] = SR.c_choose(x[pic.to(self.dev)], y.to(self.dev), pic, fold.to(self.dev),
                                    int(self.a["folds"]), qs, int(self.a["penalties"]), group=group.to(self.dev))
        return {"read": "c", "place": place, "level": level, "choice": out, "samples": int(y.shape[0])}

    def _e_sets(self, tap: str, dictionary: str, half: str, folder: str):
        """(token set with patch, bucket indicators [n, K], the kept tokens, the dictionary)."""
        side = int(self.a["cells"])
        ts = tap_tokens(self.cap, tap, half, [TARGET_VIEW[dictionary], "noisy_patch"], side)
        locked = _load(self._dict_path(folder, tap, dictionary))
        p = locked["prototypes"].to(self.dev)
        sc = S.Scaling(locked["mean"], locked["std"])
        ts = _to(ts, self.dev)
        v, kept = S.unit_view(ts.pop(TARGET_VIEW[dictionary]), sc)
        ts["patch"] = ts.pop("noisy_patch")
        ts = SR.subset(ts, kept)
        idx, val = S.encode(v, p, int(locked["active"][0]))
        y = S.dense_codes(idx, val, p.shape[0]) > 0
        return ts, y.float(), kept, locked

    def _e_texts(self, half: str, vocab: dict) -> Tuple[Dict[str, Tensor], List[str]]:
        rows = self.cap.rows[half]
        texts = {}
        wl, _ = words_of_rows(self.cap, rows)
        texts["words"] = presence(wl, vocab["words"]).float().to(self.dev)
        if self.cap.has("text_t5"):
            texts["pieces"] = presence(pieces_of_rows(self.cap, rows), vocab["pieces"]).float().to(self.dev)
        for k, v in state_rows(self.half_designs(half)).items():
            texts[k] = v
        texts = {k: v for k, v in texts.items() if v.shape[1] > 0}
        return texts, [k for k in ("words", "pieces") if k in texts]

    def choose_e(self, tap: str, dictionary: str, folder: str) -> dict:
        ts, y, kept, locked = self._e_sets(tap, dictionary, "fit", folder)
        active = y.sum(0) > 0
        never = int((~active).sum())
        y = y[:, active]
        rows = self.cap.rows["fit"]
        wl, dropped = words_of_rows(self.cap, rows)
        vocab = {"words": vocabulary(wl, int(self.a["min_pictures"])),
                 "pieces": vocabulary(pieces_of_rows(self.cap, rows), int(self.a["min_pictures"]))}
        texts, binary = self._e_texts("fit", vocab)
        pens = _floats(self.a["logistic_penalties"])
        ch = SR.e_choose(ts, y, texts, binary, self.token_folds(ts), int(self.a["folds"]), pens,
                         int(self.a["newton_steps"]), float(self.a["newton_tol"]), self.a["newton_route"])
        words = presence(wl, vocab["words"]).to(self.dev)
        ranges = SR.ranges_fit(ts, y, words, self.stages, int(self.a["draws_ranges"]), f"{self.tag}/e/{tap}/{dictionary}")
        return {"read": "e", "tap": tap, "dictionary": dictionary, "choice": ch, "vocabulary": vocab,
                "words_dropped_for_length": dropped, "buckets_kept": active.nonzero().reshape(-1).tolist(),
                "buckets_never_active": never, "ranges": ranges, "tokens": int(y.shape[0])}

    # ---------------------------------------------------------- the second stage
    def check_lock(self) -> Tuple[dict, str]:
        path = lock_path(self.out)
        if not os.path.exists(path):
            raise FileNotFoundError(f"no lock at {path}: run variant=lock first (the read half is opened only after it)")
        digest = sha256(path)
        with open(os.path.join(self.out, "lock", "choices.sha256"), encoding="utf-8") as fh:
            if fh.read().strip() != digest:
                raise ValueError("lock/choices.json does not match lock/choices.sha256: the lock was changed")
        choices = _read_json(path)
        if choices["capture"]["manifest_sha256"] != self.cap.manifest_sha256:
            raise ValueError("the lock was made on another capture (its manifest's sha256 differs)")
        for rel, h in choices["tensors"].items():
            if sha256(os.path.join(self.out, "lock", *rel.split("/"))) != h:
                raise ValueError(f"lock/{rel} does not match the lock's checksum")
        if _clean(choices["settings"]) != _clean(self.settings()):
            diff = sorted(k for k in self.settings() if choices["settings"].get(k) != self.settings()[k])
            raise ValueError(f"the reads' settings differ from the lock's ({', '.join(diff)})")
        return choices, digest

    def reads(self) -> dict:
        choices, digest = self.check_lock()
        self.choices, self.digest = choices, digest
        self.cap.open_read_half()
        folder = os.path.join(self.out, "results")
        parts = os.path.join(folder, "parts")
        os.makedirs(parts, exist_ok=True)
        # the rebuilt noisy latents are checked against the capture's digests once a lock (a marker beside the stages'
        # folders), not at every call of a job that runs a unit a call
        zmark = os.path.join(self.out, "z_t_checked.json")
        if any(r in self.reads_ for r in ("a", "e")) and not (
                os.path.exists(zmark) and _read_json(zmark).get("choices_sha256") == digest):
            faults = self.cap.check_z_t()
            if faults:
                raise ValueError("; ".join(faults))
            _write_json({"choices_sha256": digest, "capture_manifest_sha256": self.cap.manifest_sha256}, zmark)
        units = self.units("reads")
        self.log(f"THE READS: {len(units)} units under the lock {digest}; read half {len(self.cap.rows['read'])} "
                 f"pictures, opened once")
        seconds, newly, ran = [], 0, []
        for i, u in enumerate(units):
            name = self.unit_name(u)
            marker = os.path.join(parts, name + ".json")
            if os.path.exists(marker) and _read_json(marker).get("choices_sha256") == digest:
                continue
            if int(self.a["max_units"]) and newly >= int(self.a["max_units"]):
                self.log(f"stopped after {newly} units (max_units); the same call continues the reads")
                return {"experiment": EXPERIMENT, "stage": "reads", "stopped": True, "ran": ran,
                        "next": name, "units_left": len(units) - i}
            ran.append(name)
            u0 = time.time()
            part = getattr(self, f"read_{u[0]}")(u[1], u[2], folder)
            _write_json(dict(part, unit=name, choices_sha256=digest), marker)
            seconds.append(time.time() - u0)
            self._timing_line("reads", name, seconds[-1])
            newly += 1
            self._progress(i + 1, len(units), seconds, name)
        return self.assemble(units, folder)

    def _choice(self, u: Tuple[str, str, str]) -> dict:
        name = self.unit_name(u)
        if name not in self.choices["units"]:
            raise KeyError(f"the lock holds no choice for {name}: lock with these reads first")
        return self.choices["units"][name]

    def read_a(self, place: str, target: str, folder: str) -> dict:
        ch = self._choice(("a", place, target))["choice"]
        fit, tf = self._a_set(place, target, "fit")
        read, tr = self._a_set(place, target, "read")
        res = SR.a_read(fit, read, tf, tr, ch, int(self.a["draws"]), f"{self.tag}/a/{place}/{target}",
                        with_stream="x" in fit)
        if place == OUTPUT:
            res["note_output"] = ("at the output a token is a 4 x 4 patch of all channels: step 1 is a level's mean "
                                  "patch, step 2 its mean field (the field-wise mean of a level)")
        return {"read": "a", "place": place, "target": target, "target_name": TARGET_NAMES[target], "result": res}

    def read_b(self, tap: str, target: str, folder: str) -> dict:
        lockdir = os.path.join(self.out, "lock")
        locked = {k: v.to(self.dev) for k, v in _load(self._dict_path(lockdir, tap, target)).items()}
        locked["K"], locked["active"] = int(locked["K"][0]), int(locked["active"][0])
        fit = _to(tap_tokens(self.cap, tap, "fit", [TARGET_VIEW[target]], int(self.a["cells"])), self.dev)
        read = _to(tap_tokens(self.cap, tap, "read", [TARGET_VIEW[target]], int(self.a["cells"])), self.dev)
        res, kept = SR.b_read(fit[TARGET_VIEW[target]], read[TARGET_VIEW[target]], read["pic"], read["npic"], locked,
                              int(self.a["null_draws"]), f"{self.tag}/b/{tap}/{target}", int(self.a["rounds"]))
        kept["fit_index"] = torch.cat([fit["row"][:, None].cpu(), torch.tensor(self.cap.levels)[fit["level"].cpu()][:, None],
                                       fit["yx"].cpu()], 1).to(torch.int32)
        kept["read_index"] = torch.cat([read["row"][:, None].cpu(),
                                        torch.tensor(self.cap.levels)[read["level"].cpu()][:, None],
                                        read["yx"].cpu()], 1).to(torch.int32)
        rel = f"tensors/b/{tap}/{target}.safetensors"
        _save(kept, os.path.join(folder, *rel.split("/")))
        res["primary_endpoint"] = bool(tap == self.cap.fixed_tap and target in ("empty", "diff"))
        return {"read": "b", "tap": tap, "target": target, "target_name": TARGET_NAMES[target], "result": res,
                "kept": rel}

    def read_c(self, place: str, level: str, folder: str) -> dict:
        ch = self._choice(("c", place, level))["choice"]
        pf, yf, gf, _ = self._c_samples(place, level, "fit")
        pr, yr, gr, other = self._c_samples(place, level, "read")
        df, dr = self.half_designs("fit"), self.half_designs("read")
        od = None
        if other is not None:
            oix = other[0]
            # a held row enters nothing: neither as the row nor as the other caption
            keep = torch.tensor([int(r) in self.cap.pic_of["read"] and int(o) in self.cap.pic_of["read"]
                                 for r, o in oix[:, [0, 2]].tolist()], dtype=torch.bool)
            other = (oix[keep], other[1][keep])
            if other[0].shape[0]:
                od = designs(self.cap, [self.cap.caption_of_row[int(r)] for r in other[0][:, 2].tolist()])
                od = {k: v.to(self.dev) for k, v in od.items()}
            else:
                other = None
        out = {}
        for name in df:
            xo = od[name] if od is not None else None
            yo = other[1].to(self.dev) if other is not None else None
            out[name] = SR.c_read(df[name][pf.to(self.dev)], yf.to(self.dev), dr[name][pr.to(self.dev)], yr.to(self.dev),
                                  ch[name], int(self.a["draws_c"]), f"{self.tag}/c/{place}/{level}/{name}",
                                  x_other=xo, y_other=yo, group_fit=gf.to(self.dev), group_read=gr.to(self.dev),
                                  pic_fit=pf if level == "pooled" else None,
                                  pic_read=pr if level == "pooled" else None)
        base = any(k.startswith("base_") for k in df)
        return {"read": "c", "place": place, "level": level, "result": out,
                "base_comparator": ("the unmerged base model's designs are the rows named base_*" if base else
                                    "the capture holds no store of the unmerged base model: no comparator rows"),
                "notes": ["held-out R^2 about the fit half's mean (one mean over all its rows); the read is the gain "
                          "of the text over the baseline (the fit half's mean at each level)",
                          "a twin pair is left out when its row or the other caption's row is held"]}

    def read_cp(self, place: str, _: str, folder: str) -> dict:
        self.cap._gate("read", "matched")
        m = self.cap.manifest.get("matched")
        if not m or not self.cap.has("matched"):
            return {"read": "cp", "result": None, "note": "the capture holds no matched screen"}
        kinds = self._kinds()
        paths, _ = self.cap._store("matched")
        fams = m["families"]
        surfaces = ["output"] + list(m.get("taps", []))
        ls = {s: {} for s in surfaces}
        out_left = {s: 0 for s in surfaces}
        for path in paths:
            t = _load(path)
            k = int(t["index"][0, 0])
            fid = fams[k]["id"]
            for s in surfaces:
                pre = "eps.diff." if s == "output" else f"{s}.response_diff."
                vals, left = SR.binding_l(t[pre + "original"], t[pre + "paraphrase"], t[pre + "edit"])
                ls[s][fid] = vals
                out_left[s] += left
        groups = {f["id"]: f["group"] for f in fams}
        res = {"teacher": {}, "left_out": out_left, "kinds": kinds}
        for s in surfaces:
            summ = SR.family_summary(ls[s], groups)
            by = {}
            for key, table in (("kind", kinds), ("group", groups)):
                agg: Dict[str, List[float]] = {}
                for f, v in summ["mean_l"].items():
                    if v is not None:
                        agg.setdefault(str(table.get(f, "unknown")), []).append(v)
                by[key] = {g: sum(v) / len(v) for g, v in agg.items()}
            res["teacher"][s] = dict(summ, by=by)
        # the text sides' own L
        prompts = {}
        for c in self.cap.captions:
            if c.get("source") == "matched":
                prompts[(c["family"], c["prompt"])] = int(c["index"])
        caps_needed = []
        for f in fams:
            caps_needed += [self.cap.caption_of_row[int(f["row"])], prompts[(f["id"], "paraphrase")],
                            prompts[(f["id"], "edit")]]
        des = designs(self.cap, caps_needed)
        text = {}
        for name, x in des.items():
            lt = {}
            for i, f in enumerate(fams):
                o, p, e = x[3 * i:3 * i + 1], x[3 * i + 1:3 * i + 2], x[3 * i + 2:3 * i + 3]
                v, _ = SR.binding_l(o, p, e)
                lt[f["id"]] = v[0] if v else None
            agree = {}
            for s in surfaces:
                tm = res["teacher"][s]["mean_l"]
                agree[s] = sum(1 for f in fams if groups[f["id"]] == "final" and lt[f["id"]] is not None
                               and tm.get(f["id"]) is not None and lt[f["id"]] > 0 and tm[f["id"]] > 0)
            text[name] = {"l": lt, "final_families_both_above_zero": agree}
        res["text_sides"] = text
        res["uncertainty"] = "by family, never by token"
        return {"read": "cp", "result": res}

    def _kinds(self) -> Dict[str, str]:
        path = self.a["matched"] or self.cap.manifest.get("pins", {}).get("matched", "")
        if path and not os.path.isabs(path):
            path = os.path.join(self.cap.folder, path)
        try:
            d = _read_json(path)
            return {str(f["id"]): str(f.get("kind", "unknown")) for f in d["families"]}
        except (OSError, ValueError, KeyError, TypeError):
            return {}

    def read_d(self, tap: str, target: str, folder: str) -> dict:
        lockdir = os.path.join(self.out, "lock")
        side = int(self.a["cells"])
        out = {}
        locked = _load(self._dict_path(lockdir, tap, target))
        p, a = locked["prototypes"].to(self.dev), int(locked["active"][0])
        sc = S.Scaling(locked["mean"], locked["std"])
        rd = _to(tap_tokens(self.cap, tap, "read", [TARGET_VIEW[target]], side), self.dev)
        v, kept = S.unit_view(rd[TARGET_VIEW[target]], sc)
        sub = SR.subset(rd, kept)
        idx, val = S.encode(v, p, a)
        out["purity"] = SR.d_purity(idx, val, sub, self.stages, p.shape[0], int(self.a["draws"]),
                                    f"{self.tag}/d/{tap}/{target}")
        out["note_purity"] = ("purity = 1 - H(label given the bucket) / H(label), the buckets weighted by use; H(label) "
                              "from the activations' own label totals")
        if target == "empty" and "response_caption" in self.cap.manifest["views"]:
            both = _to(tap_tokens(self.cap, tap, "read", ["response_caption", "response_empty"], side), self.dev)
            vc, kc = S.unit_view(both["response_caption"], sc)
            ve, ke = S.unit_view(both["response_empty"], sc)
            k2 = kc & ke
            vc2, _ = S.unit_view(both["response_caption"][k2], sc)
            ve2, _ = S.unit_view(both["response_empty"][k2], sc)
            ic, xc = S.encode(vc2, p, a)
            ie, xe = S.encode(ve2, p, a)
            stage = self.stages.to(self.dev)[both["level"][k2]]
            out["caption_moves"] = SR.d_moves(ic, xc, ie, xe, p.shape[0], stage)
        return {"read": "d", "tap": tap, "target": target, "target_name": TARGET_NAMES[target], "result": out}

    def donor_patch(self, tap: str):
        ph, pw = self.cap.manifest["taps"][tap]["patch"]

        grids = {}

        def fn(half: str, ts: dict, donors: Tensor) -> Tensor:
            if half not in grids:
                zs = self.cap.z_t(half)
                z = torch.stack([torch.stack([zs[(r, t)] for t in self.cap.levels]) for r in self.cap.rows[half]])
                n, L, c, hh, ww = z.shape
                # [picture, level, y, x, the patch flattened (channel, row, column)], as the capture's noisy patches
                grids[half] = z.reshape(n, L, c, hh // ph, ph, ww // pw, pw).permute(0, 1, 3, 5, 2, 4, 6).reshape(
                    n, L, hh // ph, ww // pw, c * ph * pw)
            g = grids[half]
            dev = ts["pic"].device
            dp = donors.to(dev)[ts["pic"]].cpu()
            yx = ts["yx"].cpu()
            return g[dp, ts["level"].cpu(), yx[:, 0], yx[:, 1]].to(self.dev)

        return fn

    def read_e(self, tap: str, dictionary: str, folder: str) -> dict:
        lockdir = os.path.join(self.out, "lock")
        ch = self._choice(("e", tap, dictionary))
        fit, yf, _, locked = self._e_sets(tap, dictionary, "fit", lockdir)
        read, yr, _, _ = self._e_sets(tap, dictionary, "read", lockdir)
        keep = torch.tensor(ch["buckets_kept"], dtype=torch.long, device=self.dev)
        yf, yr = yf[:, keep], yr[:, keep]
        tf, binary = self._e_texts("fit", ch["vocabulary"])
        tr, _ = self._e_texts("read", ch["vocabulary"])
        res = SR.e_read(fit, read, yf, yr, tf, tr, binary, ch["choice"], int(self.a["draws"]),
                        f"{self.tag}/e/{tap}/{dictionary}", int(self.a["newton_steps"]), float(self.a["newton_tol"]),
                        self.a["newton_route"], donor_patch=self.donor_patch(tap))
        wl, _ = words_of_rows(self.cap, self.cap.rows["read"])
        wr = presence(wl, ch["vocabulary"]["words"]).to(self.dev)
        owned = ch["ranges"]["words"]["owned"]
        res["ranges_read"] = SR.ranges_read(owned, wr, yr, read["pic"], yr.shape[1])
        res["owned"] = self._owned_table(ch)
        res["phase_path"] = phase_path(ch["vocabulary"]["words"], f"{self.tag}/phase_path")
        res["buckets_never_active"] = ch["buckets_never_active"]
        res["written_fields"] = "the language model's written fields are not in this capture: owed, not read"
        res["notes"] = ["one penalty a model, chosen over all its buckets by the grouped folds; its targets are the "
                        "codes of the locked dictionary (fitted on the whole fit half), so its folds choose only its own "
                        "penalty and thresholds",
                        "the cell control of the ranges shifts each picture's grid by whole cells, on per-picture sums "
                        "by cell"]
        return {"read": "e", "tap": tap, "dictionary": dictionary, "result": res}

    def _owned_table(self, ch: dict) -> dict:
        vocab = ch["vocabulary"]["words"]
        kept = ch["buckets_kept"]
        rg = ch["ranges"]
        table = {str(b): {"words": [], "levels": [], "stages": [], "cells": []} for b in kept}
        for kind, names in (("words", vocab), ("levels", self.cap.levels), ("stages", list(STAGES)),
                            ("cells", list(range(1000)))):
            for x, i, z, c in rg[kind]["owned"]:
                table[str(kept[int(i)])][kind].append({"of": names[int(x)], "z": z})
        unowned = [b for b, t in table.items() if not t["words"]]
        return {"by_bucket": table, "owning_no_word": unowned}

    # ---------------------------------------------------------- results
    def assemble(self, units, folder: str) -> dict:
        by: Dict[str, dict] = {}
        for u in units:
            name = self.unit_name(u)
            by.setdefault(u[0], {})[name] = _read_json(os.path.join(folder, "parts", name + ".json"))
        for r, parts in by.items():
            doc = {"read": r, "choices_sha256": self.digest, "capture_manifest_sha256": self.cap.manifest_sha256,
                   "version": __version__, "units": parts}
            _write_json(doc, os.path.join(folder, f"read_{r}.json"))
            with open(os.path.join(folder, f"read_{r}.md"), "w", encoding="utf-8", newline="\n") as fh:
                fh.write(markdown(r, parts))
        _write_json(verdicts(by, self.cap.fixed_tap, self.digest), os.path.join(folder, "verdicts.json"))
        files = []
        for root, _, names in os.walk(folder):
            for n in sorted(names):
                p = os.path.join(root, n)
                rel = os.path.relpath(p, folder).replace(os.sep, "/")
                if rel != "manifest.json" and not rel.startswith("parts/"):
                    files.append({"path": rel, "sha256": sha256(p), "bytes": os.path.getsize(p)})
        files.sort(key=lambda f: f["path"])
        manifest = {"experiment": EXPERIMENT, "version": __version__, "choices_sha256": self.digest,
                    "capture_manifest_sha256": self.cap.manifest_sha256, "settings": self.settings(),
                    "reads": sorted(by), "files": files, "lock": {"choices.json": self.digest},
                    "loads": {f"{h}/{s}": n for (h, s), n in sorted(self.cap.loads.items())}}
        _write_json(manifest, os.path.join(folder, "manifest.json"))
        self.log(f"results written: {len(files)} files under the lock {self.digest}")
        self.log("done")
        return manifest

    # ---------------------------------------------------------- the timing variant
    def timing(self) -> dict:
        """Dictionary fits at every K of the grid in each class of active count (``timing_sizes``), one ridge fit (the
        stream step at one level) and one logistic fit (the patch model at one penalty for every bucket) timed on the
        device on the fit half of the fixed tap, and the projected minutes of the whole job from the fits counted
        (``project_dictionary_seconds``): a reference built from timed fits, not a bound (``PROJECTION_NOTE``)."""
        tap = self.cap.fixed_tap if self.cap.fixed_tap in self.taps else self.taps[0]
        sync = torch.cuda.synchronize if self.dev.type == "cuda" else (lambda: None)
        ts = _to(tap_tokens(self.cap, tap, "fit", ["response_empty", "input_empty", "noisy_patch"],
                            int(self.a["cells"])), self.dev)
        sc = S.Scaling.fit(ts["response_empty"])
        v, kept = S.unit_view(ts["response_empty"], sc)
        reps = max(1, int(self.a["time_repeats"]))

        def timed(fn):
            fn()
            sync()
            s0 = time.perf_counter()
            for _ in range(reps):
                fn()
            sync()
            return (time.perf_counter() - s0) / reps

        holder = {}
        timed_fits = {}
        for kk, aa in timing_sizes(self.grid):
            def fit(kk=kk, aa=aa):
                holder[(kk, aa)] = S.fit_dictionary(v, kk, aa, f"{self.tag}/timing/{kk}x{aa}", int(self.a["rounds"]))
            timed_fits[(kk, aa)] = timed(fit)
        # the codes for the logistic fit: the timed fit of the largest K with the most active
        k, act = max(timed_fits, key=lambda s: (s[0], s[1]))
        holder["p"] = holder[(k, act)]
        lv = ts["level"] == 0
        t_ridge = timed(lambda: S.RidgePath(S.Scaling.fit(ts["input_empty"][lv]).apply(ts["input_empty"][lv]),
                                            ts["response_empty"][lv]).weights(1.0))
        idx, val = S.encode(v, holder["p"], act)
        y = (S.dense_codes(idx, val, k) > 0).float()
        sub = SR.subset(ts, kept)
        sub["patch"] = sub.pop("noisy_patch")
        xt = SR.e_blocks(sub, sub["level"], sub["cell"], sub["patch"], S.Scaling.fit(sub["patch"]),
                         ("level", "cell", "patch"))
        yk = y[:, y.sum(0) > 0]
        t_log = timed(lambda: S.fit_logistic(xt, yk, 1e-3, steps=int(self.a["newton_steps"]),
                                             tol=float(self.a["newton_tol"]), route=self.a["newton_route"]))
        states = state_rows(self.half_designs("fit"))
        t_log_text = t_log
        if states:
            xs = list(states.values())[-1]
            xs = S.Scaling.fit(xs).apply(xs)
            t_log_text = timed(lambda: S.fit_logistic(xt, yk, 1e-3, xs, sub["pic"], steps=int(self.a["newton_steps"]),
                                                      tol=float(self.a["newton_tol"]), route=self.a["newton_route"]))
        counts = self.work()
        per_size, dict_seconds = project_dictionary_seconds(self.grid, timed_fits, self.fits_by_size)
        t_dict = timed_fits[(k, act)]
        minutes = (dict_seconds + counts["ridge"] * t_ridge + counts["logistic"] * t_log +
                   counts["logistic_text"] * t_log_text) / 60
        result = {"experiment": EXPERIMENT, "variant": "timing", "version": __version__, "device": str(self.dev),
                  "tap": tap, "tokens": int(v.shape[0]),
                  "seconds": {"dictionary": t_dict, "ridge": t_ridge, "logistic": t_log,
                              "logistic_text": t_log_text, "dictionary_projected": dict_seconds},
                  "dictionary_size": [k, act],
                  "dictionary_seconds_timed": {f"{a}x{b}": s for (a, b), s in timed_fits.items()},
                  "dictionary_seconds_by_size": {f"{a}x{b}": s for (a, b), s in per_size.items()},
                  "fits": counts, "dictionary_fits": dict(self.fits_by_size), "projected_minutes": minutes,
                  "projection_note": PROJECTION_NOTE}
        timed_text = ", ".join(f"{a} x {b} {s:.3g} s" for (a, b), s in timed_fits.items())
        self.log(f"timing on {self.dev}: dictionary fits ({int(self.a['rounds'])} rounds, {v.shape[0]:,} tokens) "
                 f"{timed_text}; one ridge fit {t_ridge:.3g} s; one logistic fit "
                 f"({int(yk.shape[1])} buckets) {t_log:.3g} s, with a text state {t_log_text:.3g} s")
        self.log(f"the job counted: {counts['dictionary']:,} dictionary fits, {counts['ridge']:,} ridge fits, "
                 f"{counts['logistic']:,} + {counts['logistic_text']:,} logistic fits (without and with a text "
                 f"block): about {minutes:.1f} min projected, a reference and not a bound ({PROJECTION_NOTE})")
        _write_json(result, os.path.join(self.out, "timing.json"))
        return result

    def work(self) -> Dict[str, int]:
        """The fits each read takes at these settings, counted (the projection's numbers)."""
        a = self.a
        F, G, N, D = int(a["folds"]), len(self.grid), int(a["null_draws"]), int(a["draws"])
        L = len(self.cap.levels)
        nc = min(int(a["cells"]), 4) ** 2
        taps = len(self.taps)
        # read (b) a tap and target: F fold fits at every size of the grid; at the locked size the final fit, the two
        # halves and per replicate its fit and its two halves (3 + 3 N); at the locked K with ONE active the
        # reference, the two halves and per replicate its two halves (3 + 2 N; the locked size counted as having two
        # or more active)
        on_b = "b" in self.reads_
        tt = taps * len(TARGETS) if on_b else 0
        self.fits_by_size = {"per_size_of_the_grid": tt * F, "at_the_locked_size": tt * (3 + 3 * N),
                             "at_the_locked_K_with_one_active": tt * (3 + 2 * N)}
        dict_fits = (self.fits_by_size["per_size_of_the_grid"] * G + self.fits_by_size["at_the_locked_size"] +
                     self.fits_by_size["at_the_locked_K_with_one_active"])
        per_a = F * (2 * L + L * nc + 1) + (2 * L + L * nc + 1) * 6 + D * 2 * L
        ridge = (taps + 1) * len(TARGETS) * per_a if "a" in self.reads_ else 0
        ndes = 1 + (2 * 4 + 1 if self.cap.has("text_lm") else 0) * (2 if self.cap.has("text_lm_base") else 1) + \
            (1 if self.cap.has("text_t5") else 0)
        if "c" in self.reads_:
            places = 1 + (1 if self.cap.has("whole") else 0)
            ridge += places * (L + 1) * ndes * (F + 1)
        text_rows = (1 + (1 if self.cap.has("text_t5") else 0) +
                     (len(lm_layers(self.cap, "text_lm")) if self.cap.has("text_lm") else 0))
        pens = len(_floats(a["logistic_penalties"]))
        on = "e" in self.reads_
        logistic = taps * 2 * 3 * (pens * F + 1 + D) if on else 0
        logistic_text = taps * 2 * text_rows * (pens * F + 1 + 3 + D) if on else 0
        return {"dictionary": dict_fits, "ridge": ridge, "logistic": logistic, "logistic_text": logistic_text}


def phase_path(words: Sequence[str], tag: str, pairs: int = 16) -> dict:
    """For the word list: the count of word pairs and the largest ``name_kernel`` value between different words at
    ``pairs`` pairs, against ``pairs`` for a word with itself."""
    from ..multirotary import name_kernel, name_phases, phase_table
    ws = [w.encode("utf-8") for w in words if 1 <= len(w.encode("utf-8")) <= 128]
    if len(ws) < 2:
        return {"words": len(ws), "pairs_of_words": 0, "largest_between_different_words": None, "with_itself": pairs}
    table = phase_table(tag, pairs, max(len(w) for w in ws))
    ph = torch.stack([name_phases(table, w) for w in ws])
    k = name_kernel(ph[:, None, :], ph[None, :, :])
    k.fill_diagonal_(float("-inf"))
    return {"words": len(ws), "pairs_of_words": len(ws) * (len(ws) - 1) // 2,
            "largest_between_different_words": float(k.max()), "with_itself": float(pairs)}


# ------------------------------------------------------------------ the tables and the verdicts
def markdown(read: str, parts: dict) -> str:
    from ..capture.reads import table
    lines = [f"# read {read}", ""]
    rows = []
    for name, p in parts.items():
        r = p.get("result") or {}
        if read == "a":
            rows.append({"place": p["place"], "target": p["target_name"],
                         **{f"R2 after {k}": r["r2"][k] for k in SR.LEVEL_STEPS if k in r["r2"]},
                         **{f"{k} passes": r["controls"][k]["passes"] for k in SR.LEVEL_STEPS if k in r["controls"]},
                         "text by cell": r["text_by_cell"]["gain_of_text"], "text pooled": r["text_pooled"]["gain_of_text"]})
        elif read == "b":
            rows.append({"tap": p["tap"], "target": p["target_name"], "K": r["K"], "active": r["active"],
                         "variance explained": r["variance_explained"]["observed"],
                         "largest null": r["variance_explained"]["largest_draw"],
                         "stability": r["stability"]["observed"], "largest null stability": r["stability"]["largest_draw"],
                         "stability, one active (diagnostic)":
                             (r.get("stability_one_active_diagnostic") or {}).get("observed"),
                         "buckets exist": r["buckets_exist"], "principal (active)": r["principal_reference"]["active"],
                         "primary": r["primary_endpoint"]})
        elif read == "c":
            for d, x in r.items():
                rows.append({"place": p["place"], "level": p["level"], "design": d, "read": x["read"]["observed"],
                             "at or above": x["read"]["at_or_above"], "draws": x["read"]["m"],
                             "passes": x["read"]["passes"], "q": x["q"],
                             "other caption": (x.get("on_another_picture") or {}).get("gain")})
        elif read == "d":
            pu = r["purity"]
            rows.append({"tap": p["tap"], "target": p["target_name"], "stage purity": pu["stage"]["observed"],
                         "passes": pu["stage"]["passes"], "level purity": pu["level"]["observed"],
                         "level passes": pu["level"]["passes"],
                         "active set moves": (r.get("caption_moves") or {}).get("all", {}).get("share_active_set_differs")})
        elif read == "e":
            for m in sorted(r["gains"], key=lambda m: (SR.E_STEPS.index(m) if m in SR.E_STEPS else 3, m)):
                g = r["gains"][m]
                rows.append({"tap": p["tap"], "dictionary": p["dictionary"], "model": m,
                             "share": r["share"][m]["weighted"], "gain": g["observed"], "passes": g["passes"],
                             "oracle recall": r["active_sets"][m]["oracle_top_k_recall"],
                             "deployable F1": r["active_sets"][m]["deployable"]["f1"]})
        elif read == "cp" and r:
            for s, t in r["teacher"].items():
                rows.append({"surface": s, "final families": t["final"]["families"],
                             "mean L above 0": t["final"]["above_zero"], "sign test": t["final"]["sign_test"]})
    if rows:
        cols = list(dict.fromkeys(k for row in rows for k in row))
        lines.append(table(rows, cols))
    return "\n".join(lines).rstrip() + "\n"


CLOSED_FORM_ACTIVE = 2          # codes with at most this many active are closed forms; more run the iterative refit

PROJECTION_NOTE = ("one fit is timed at every K of the grid in each class of active count: with the grid's largest "
                   "active count when it is 3 or more (the codes are refitted iteratively) and with its largest active "
                   "count of at most 2 (the codes have a closed form); a size of the grid is charged the timed fit of "
                   "its own K in its own class (within a class a fit does not get cheaper when the active count rises, so "
                   "this leans high; it is a measured reference, not a bound on the wall time); the locked size is not known before the lock, so its fits are "
                   "charged at the largest timed fit of all, and its fits with one active at the largest timed "
                   "closed-form fit (at the largest of all when the grid has no closed-form size); fits on half the "
                   "rows are charged as fits on all of them")


def timing_sizes(grid) -> List[Tuple[int, int]]:
    """The (K, active) fits the timing makes: at every K of the grid, one with the grid's largest active count if it
    is above ``CLOSED_FORM_ACTIVE`` and one with its largest active count of at most ``CLOSED_FORM_ACTIVE``; a class
    the grid does not have is skipped."""
    ks = sorted({int(k) for k, _ in grid})
    acts = [int(a) for _, a in grid]
    out = []
    it = [a for a in acts if a > CLOSED_FORM_ACTIVE]
    cf = [a for a in acts if a <= CLOSED_FORM_ACTIVE]
    for k in ks:
        if cf:
            out.append((k, max(cf)))
        if it:
            out.append((k, max(it)))
    return out


def project_dictionary_seconds(grid, timed: Dict[Tuple[int, int], float], fits: Dict[str, int]):
    """(seconds charged to each size of the grid, the projected seconds of every dictionary fit): a grid size
    (K, a) is charged the timed fit of its K in its class (``timing_sizes``); ``fits["per_size_of_the_grid"]`` fits of
    every grid size, ``fits["at_the_locked_size"]`` at the largest timed seconds of all and
    ``fits["at_the_locked_K_with_one_active"]`` at the largest timed closed-form seconds (the largest of all when no
    closed-form fit was timed). ``PROJECTION_NOTE`` says it in words."""
    acts = [int(a) for _, a in grid]
    it = max([a for a in acts if a > CLOSED_FORM_ACTIVE], default=None)
    cf = max([a for a in acts if a <= CLOSED_FORM_ACTIVE], default=None)
    per = {}
    for k, a in grid:
        cls = cf if int(a) <= CLOSED_FORM_ACTIVE else it
        per[(int(k), int(a))] = float(timed[(int(k), cls)])
    largest = max(timed.values())
    closed = [s for (k, a), s in timed.items() if a <= CLOSED_FORM_ACTIVE]
    one = max(closed) if closed else largest
    total = (fits["per_size_of_the_grid"] * sum(per.values()) + fits["at_the_locked_size"] * largest +
             fits["at_the_locked_K_with_one_active"] * one)
    return per, total


STABLE_BAR_NOT_MET = ("the stable-dictionary bar was not met: repeatable individual prototypes were not shown; "
                      "compositional structure is not decided by this read")


def verdicts(by: Dict[str, dict], fixed_tap: str, digest: str) -> dict:
    """The stop rules stated before the run, worded as what was tested, read from the results. Read (b): when the
    variance bar passes and the stability bar fails at a locked size with two or more active, the row says that the
    stable-dictionary bar was not met (``STABLE_BAR_NOT_MET``), never that there are no buckets (with several active a
    correct fit need not be unique); ``buckets_exist`` itself is unchanged. Read (c)'s row counts
    the language model's own designs (its last token and its suffix tokens at each kept layer) and its floor row (a
    floor above its control is a read of the model that predicted); the unmerged base model's rows never count. The
    borderline rule (no design above its control, the best within 0.05 < (1 + c) / (draws + 1) <= 0.20) is read at
    the output only."""
    out = {"choices_sha256": digest, "verdicts": []}
    b = by.get("b", {})
    if b:
        res_b = {p["target"]: p["result"] for p in b.values() if p["tap"] == fixed_tap}
        prim = {t: x["buckets_exist"] for t, x in res_b.items()}
        e, r = prim.get("empty"), prim.get("diff")
        names = {"empty": "the empty-prompt response", "diff": "the caption difference"}
        unstable = {t for t, x in res_b.items() if not x["buckets_exist"] and x["variance_explained"]["passes"]
                    and not x["stability"]["passes"] and int(x["active"]) >= 2}
        for t in ("empty", "diff"):
            if t in unstable:
                out["verdicts"].append(f"read b at the fixed tap, {names[t]}: {STABLE_BAR_NOT_MET}")
        plain = [t for t in ("empty", "diff") if prim.get(t) is False and t not in unstable]
        if plain == ["empty", "diff"]:
            out["verdicts"].append("read b at the fixed tap: no buckets at this size for the empty-prompt response nor "
                                   "for the caption difference")
        elif plain == ["diff"] and e:
            out["verdicts"].append("read b at the fixed tap: the caption difference formed no buckets at this size")
        elif e is not None and not unstable:
            out["verdicts"].append(f"read b at the fixed tap: buckets of the empty-prompt response {'pass' if e else 'do not pass'}"
                                   f"; of the caption difference {'pass' if r else 'do not pass'}")
        elif plain:
            out["verdicts"].append(f"read b at the fixed tap, {names[plain[0]]}: no buckets at this size")
        # a target that passes and that no line above names (beside an unstable one, or beside a caption difference
        # that formed no buckets) gets its own line
        said = " | ".join(x for x in out["verdicts"] if x.startswith("read b"))
        for t in ("empty", "diff"):
            if prim.get(t) and names[t] not in said:
                out["verdicts"].append(f"read b at the fixed tap, {names[t]}: buckets pass")
    c = by.get("c", {})
    if c:
        lm = [x["read"]["passes"] for p in c.values() for d, x in (p.get("result") or {}).items()
              if d.startswith("lm_") and p["level"] != "pooled"]
        if lm and not any(lm):
            out["verdicts"].append("read c: no language-model read named in advance predicted the caption difference "
                                   "at this size")
        out_rows = [x["read"] for p in c.values() for d, x in (p.get("result") or {}).items()
                    if d.startswith("lm_") and p["level"] != "pooled" and p["place"] == "output"]
        if out_rows and not any(r["passes"] for r in out_rows):
            best = min(out_rows, key=lambda r: (1 + r["at_or_above"]) / (r["m"] + 1))
            frac = (1 + best["at_or_above"]) / (best["m"] + 1)
            if 0.05 < frac <= 0.20:
                out["verdicts"].append("read c at the output: BORDERLINE by exact ranks (no design passes; the best has "
                                       f"{best['at_or_above']} of {best['m']} draws at or above): the one extension "
                                       "stated in advance applies")
        out["note_read_c"] = ("the language model's own designs and its floor row count; the unmerged base model's "
                              "rows never count; the borderline rule is read at the output only")
    e = by.get("e", {})
    if e:
        any_step = any(g["passes"] for p in e.values() for g in p["result"]["gains"].values())
        if not any_step:
            out["verdicts"].append("read e: no predictor named in advance that a sampler has recovered the buckets' "
                                   "codes at this size")
        text = [g["passes"] for p in e.values() if p["dictionary"] == "diff"
                for m, g in p["result"]["gains"].items() if m.startswith("text:")]
        if text and not any(text):
            out["verdicts"].append("read e: no text reading named in advance recovered the difference's codes at this "
                                   "size")
    cp = by.get("cp", {})
    for p in cp.values():
        r = p.get("result")
        if r:
            t = r["teacher"].get("output", {}).get("final", {})
            if t.get("sign_test") is not None and t["sign_test"] > 0.05:
                out["verdicts"].append("read cp: the teacher's own count of final families with L > 0 is not above "
                                       "chance: the screen cannot test binding at these levels (reported, not a stop)")
    return out


def verify(results: str) -> List[str]:
    """Every file of a results folder's manifest checked against its sha256 and size: the faults found."""
    m = _read_json(os.path.join(results, "manifest.json"))
    faults = []
    for f in m["files"]:
        p = os.path.join(results, *f["path"].split("/"))
        if not os.path.exists(p):
            faults.append(f"{f['path']}: missing")
        elif os.path.getsize(p) != f["bytes"] or sha256(p) != f["sha256"]:
            faults.append(f"{f['path']}: changed")
    return faults


def report(results: str) -> str:
    """The Markdown tables of a results folder, one read after another, with its verdicts."""
    parts = []
    for r in READS:
        p = os.path.join(results, f"read_{r}.md")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as fh:
                parts.append(fh.read())
    v = os.path.join(results, "verdicts.json")
    if os.path.exists(v):
        parts.append("## verdicts\n\n" + "\n".join(f"- {x}" for x in _read_json(v)["verdicts"]) + "\n")
    return "\n".join(parts)


def summarize(root: str) -> str:
    """The report of every results folder under ``root``."""
    out = []
    for dirpath, _, names in sorted(os.walk(root)):
        if "manifest.json" in names and _read_json(os.path.join(dirpath, "manifest.json")).get("experiment") == EXPERIMENT:
            out.append(f"# results {os.path.relpath(dirpath, root)}\n\n" + report(dirpath))
    return "\n".join(out)


if __name__ == "__main__" and not in_notebook():
    main(sys.argv[1:])
