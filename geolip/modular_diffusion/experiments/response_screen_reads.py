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

THE SETTINGS OF READ (b)'s REPAIR (the defaults are the plain rules; ``capture.screen_reads.b_choose`` and ``b_read``):
``b_size_rule`` = frozen (the smallest size within one standard error of the best fold variance explained) or excess
(the same rule on the excess of the fold variance explained over a Gaussian of each fold's training rows, with
``b_fold_nulls`` replicates a fold); ``b_statistic`` = mean_cosine (the mean matched cosine of the two halves'
dictionaries) or use_weighted_cosine (the matched cosine weighted by use, with its guard on a half with no use). The
size rule sets the locked dictionaries, so it changes the buckets that reads (d) and (e) use; every result of (b), (d)
and (e) records the rule, K, active and the sha256 of the locked dictionary file, and (d) and (e) check that file
against the lock before they use it. With the defaults read (b)'s numerical work is the plain read's; its output
bytes are not, since every result names its rule and statistic and the lock carries the protocol identity.

READ (e) AT THE FIXED TAP IS COMPUTED TWICE: run A (the result) and run B (``repeat``), with the same lock, rows,
scalings, draws and tags, in the same process. Read (e)'s two statements (no step of either dictionary above its bar;
no text step of the caption-difference dictionary above its bar) are read AT THE FIXED TAP ONLY, from run A and from
run B; read (e) at the other taps is computed once (by design), reported beside it, and decides nothing. Before a
statement is read, the fixed tap's frame is checked against the lock (``Job.e_roster``): both dictionaries, the
lock's steps and text steps, run A and run B with exactly those steps, exactly the registered number of draws in
every step, and each step's recorded count, number of draws and pass agreeing with its raw draws by the pass rule;
each part stamped with its own unit and the lock's digest and protocol identity; its states layer the one the lock's
fold errors give. Read (e)'s gains and draws keep a value that is not a finite number apart by its kind (not a
number, +inf or -inf: ``e_mark_not_finite``), written beside the null the results' JSON writes for it and read back
exactly (``e_step_values``); a null whose kind is not written cannot be told apart. A frame that is missing, empty,
malformed or mismatched is INCOMPLETE: "paused: incomplete", never a stop and never a cleared one. A fixed-tap part with run A alone is kept as an observation (the resume neither recomputes run A nor
starts run B again): "paused: no second run". A statement that holds in one run and not in the other: "paused: the
stop statement split"; one that holds in both has its own consequence (the first: the selection design stops; the
second: the text reading is reported as failed, with the score-fusion form as the reading left, which stops nothing);
one that holds in neither is corroborated only when one and the same step passes in both runs, and else is held for
review. A split on a step's pass or a forecast's clause makes that item "undecided"; a clause whose inputs are absent
is "unscorable".

THE PROTOCOL IDENTITY (the three settings above and the fixed tap's second run) is written into the lock and its
digest. A lock or result part of another identity is never taken as complete: variant=lock and variant=reads refuse a
lock of another identity (or of none), before anything is written, and leave it, its results and z_t_checked.json
byte for byte where they are: another out= is chosen for the new settings. variant=reads sets a result part of another
lock aside under results/earlier/ (at a path that holds no file, decided for every such part before anything moves)
and makes it again; the parts set aside are listed in the results' manifest and never assembled.

RESUME: each finished unit of a stage leaves its part (lock/parts/ or results/parts/); a stopped stage continues by the
same call; a result part made under another lock is set aside and made again. ``max_units`` > 0 stops after that
many new units. On the CPU, with the same ``threads``, the same seeds are meant to give the same numbers (the
package's tests read a second run of a small job file by file); nothing here claims it for a card. Timings live in
timings.jsonl only, outside the result files, so that timing cannot alter the result files; that alone does not make
two runs give the same bytes. Each line of a run of read (e) there names the lock (its choices digest and protocol
identity), the unit and this execution of the job (``Job.attempt``). The pending checkpoint of a fixed-tap part (run A
written, run B not ended) carries the attempt that wrote it (``repeat.attempt``); it is removed when run B ends and
left out of every assembled file. Run B counts as started only from one start line of THAT attempt, written after its
line of run A (``run_b_start``); the resume takes a pending part's status from it and computes nothing. A start line
records that run B was reached, not that its fit ran; only a run B whose coverage check, the comparison of the two runs
and both runs' frame against the lock (the verdict's own check, ``e_frame_faults``) have passed is published and timed
"done", and a fault is timed "failed".

Arguments (key=value): variant, capture, out, reads, taps (empty: every tap of the capture, the fixed tap first, then
the middle block, then the others), device, threads, tag, folds, draws (the controls' draws: a whole number of at
least 1 given exactly, checked as given before any conversion and refused otherwise before anything runs; a job that
holds another value makes no fit of read e: its parts are "not made" and its verdict is incomplete), draws_c (read c),
draws_ranges, null_draws, dict_k, dict_active, rounds, q_grid, penalties (the ridge grid's size), logistic_penalties,
newton_steps, newton_tol, newton_route (auto, float64, float32 or pictures), min_pictures (a word's or a piece's),
pooled_from (the pooled row's smallest step), cells (the place cells a side), out_patch, matched (the matched file,
for the families' kinds; empty: the manifest's), verify_capture, max_units, time_repeats, b_size_rule, b_statistic,
b_fold_nulls.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
import sys
import time
import unicodedata
import uuid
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
                verify_capture=1, max_units=0, time_repeats=1, b_size_rule="frozen", b_statistic="mean_cosine",
                b_fold_nulls=3)
SHAPING = ("reads", "taps", "tag", "folds", "draws", "draws_c", "draws_ranges", "null_draws", "dict_k", "dict_active",
           "rounds", "q_grid", "penalties", "logistic_penalties", "newton_steps", "newton_tol", "newton_route",
           "min_pictures", "pooled_from", "cells", "out_patch", "b_size_rule", "b_statistic", "b_fold_nulls")
E_FIXED_TAP_RUNS = 2     # read (e) at the fixed tap: run A, then run B, always
SIZE_RULE_WORDS = {"frozen": "the smallest size within one standard error of the best fold variance explained",
                   "excess": "the smallest size within one standard error of the best excess of the fold variance "
                             "explained over a Gaussian of each fold's training rows"}
STATISTIC_WORDS = {"mean_cosine": "the mean matched cosine of the two halves' dictionaries",
                   "use_weighted_cosine": "the matched cosine of the two halves' dictionaries weighted by use (a "
                                          "dictionary with a half of no use on the data is not eligible)"}
E_REPEAT_STATUSES = ("done", "failed", "interrupted", "not started")
E_REPEAT_LIMITS = (
    "the lock (each model's penalty, each bucket's threshold, the ownership table and its bars) is computed once and "
    "shared by both runs: the repeat says nothing about its stability (the lock's fold errors at the best and second "
    "best penalty are printed as they are)",
    "read (e) at the other taps is computed once by design; the fixed tap's measured difference is printed beside them",
    "the other reads are not repeated",
    "both runs ran on one device in one process: their agreement is not a claim about another device",
    "two runs measure a difference; they do not attribute it to an operation")


def protocol_identity(a: dict) -> dict:
    """The settings that make a lock and its results of one protocol: read (b)'s size rule, its statistic, its fold
    replicates, and the number of runs of read (e) at the fixed tap."""
    return {"b_size_rule": str(a["b_size_rule"]), "b_statistic": str(a["b_statistic"]),
            "b_fold_nulls": int(a["b_fold_nulls"]), "e_fixed_tap_runs": E_FIXED_TAP_RUNS}


def protocol_id(p: Optional[dict]) -> str:
    """A short name of a protocol identity (the first 16 hex digits of the sha256 of its sorted JSON); "unstamped"
    for a lock or part written before the identity existed."""
    if not p:
        return "unstamped"
    return hashlib.sha256(json.dumps(p, sort_keys=True).encode("utf-8")).hexdigest()[:16]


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
def given_values(argv: Sequence[str], overrides: dict, key: str) -> list:
    """Every value of a setting AS GIVEN, in the order ``parse`` takes them (each ``key=value`` item of ``argv``, then
    the keyword), before ``parse`` converts it to the type of its default."""
    out = []
    for item in argv:
        if "=" not in item:
            continue
        k, v = item.split("=", 1)
        if k == key:
            out.append(v)
    if key in overrides:
        out.append(overrides[key])
    return out


def main(argv=(), **overrides) -> dict:
    argv = list(argv)
    # the controls' number of draws is checked AS GIVEN, before ``parse`` converts it to the default's type (which would
    # make True 1 and False 0): any value given that is not a whole number of at least 1, given exactly
    # (``exact_count``), is refused before anything runs or is written
    not_exact = [v for v in given_values(argv, overrides, "draws") if exact_count(v) is None]
    if not_exact:
        raise ValueError(f"draws= is the number of draws of every control, a whole number of at least 1 given exactly; "
                         f"not {not_exact[0]!r}: nothing was run (each value given is checked as given, before any "
                         f"conversion)")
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
        if str(a["b_size_rule"]) not in SR.SIZE_RULES:
            raise ValueError(f"b_size_rule is one of {list(SR.SIZE_RULES)}, not {a['b_size_rule']!r}")
        if str(a["b_statistic"]) not in SR.STATISTICS:
            raise ValueError(f"b_statistic is one of {list(SR.STATISTICS)}, not {a['b_statistic']!r}")
        if str(a["b_size_rule"]) == "excess" and int(a["b_fold_nulls"]) < 1:
            raise ValueError("the excess size rule needs b_fold_nulls >= 1")
        self.protocol = protocol_identity(a)
        self.protocol_id = protocol_id(self.protocol)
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
        # this execution of the job: named in its timing lines of read (e) and in a fixed-tap part while that part is
        # pending (run B not ended), never in a lock, a completed part or an assembled file
        self.attempt = uuid.uuid4().hex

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

    def _timings(self) -> str:
        return os.path.join(self.out, "timings.jsonl")

    def _run_timing(self, name: str, run: str, started: float, status: str = "done") -> None:
        """A line of timings.jsonl for one run of read (e), stamped with the lock (``choices_sha256``,
        ``protocol_id``), the unit and this execution of the job (``attempt``): its status, its seconds, the seconds
        since the job started, at the run's start (``session_seconds_elapsed_at_start``), and the seconds remaining
        then (``session_seconds_remaining_at_start``): None, because no time limit is supplied to the job; None means
        that no limit was supplied, not that time remains. The timing record lies outside the result files, so timing
        cannot alter them (which alone does not make two runs give the same result bytes)."""
        with open(self._timings(), "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps({"stage": "reads", "unit": name, "run": run, "status": status,
                                 "choices_sha256": self.digest, "protocol_id": self.protocol_id,
                                 "attempt": self.attempt, "seconds": time.time() - started,
                                 "session_seconds_elapsed_at_start": started - self.t0,
                                 "session_seconds_remaining_at_start": None, "device": str(self.dev)}) + "\n")

    # ---------------------------------------------------------- the first stage
    def refuse_another_protocol(self) -> None:
        """Raises, before anything is written or moved, when <out>/lock holds settings, a lock or a part of another
        protocol identity or of none (a lock written before the identity existed): such a lock, its results and
        z_t_checked.json are left byte for byte where they are, and another out= is chosen for these settings."""
        folder = os.path.join(self.out, "lock")
        found = []
        for rel in ("settings.json", "choices.json"):
            path = os.path.join(folder, rel)
            if os.path.exists(path):
                old = _read_json(path).get("protocol")
                if old != _clean(self.protocol):
                    found.append(f"lock/{rel} ({protocol_id(old)})")
        pdir = os.path.join(folder, "parts")
        if os.path.isdir(pdir):
            for n in sorted(os.listdir(pdir)):
                if n.endswith(".json"):
                    old = _read_json(os.path.join(pdir, n)).get("protocol")
                    if old != self.protocol_id:
                        found.append(f"lock/parts/{n} ({old or 'unstamped'})")
        if found:
            raise ValueError(f"{self.out} holds a lock of another protocol identity ({'; '.join(found[:3])}"
                             f"{'; ...' if len(found) > 3 else ''}); these settings make {self.protocol_id}: choose "
                             f"another out= for them (nothing here was moved or changed)")

    def lock(self) -> dict:
        folder = os.path.join(self.out, "lock")
        parts = os.path.join(folder, "parts")
        spath = os.path.join(folder, "settings.json")
        here = {"settings": self.settings(), "capture_manifest_sha256": self.cap.manifest_sha256,
                "protocol": self.protocol}
        # every refusal is decided before anything is written or moved
        self.refuse_another_protocol()
        if os.path.exists(spath) and _read_json(spath) != _clean(here):
            raise ValueError(f"{folder} holds a lock made with other settings or another capture; choose another out=")
        if os.path.exists(lock_path(self.out)):
            raise ValueError(f"{lock_path(self.out)} exists: a lock is made once (remove the lock folder to make "
                             f"another)")
        os.makedirs(parts, exist_ok=True)
        _write_json(here, spath)
        units = self.units("lock")
        self.log(f"THE LOCK: {len(units)} units; fit half {len(self.cap.rows['fit'])} pictures, held rows "
                 f"{sorted(self.cap.held)} left out; package {__version__}; device {self.dev}")
        self.log(f"job size, the fits counted (both stages; variant=timing gives their minutes): {self.work()}")
        seconds, newly = [], 0
        for i, u in enumerate(units):
            name = self.unit_name(u)
            marker = os.path.join(parts, name + ".json")
            if os.path.exists(marker):
                continue                    # a part of this identity (a part of another was refused above)
            if int(self.a["max_units"]) and newly >= int(self.a["max_units"]):
                self.log(f"stopped after {newly} units (max_units); the same call continues the lock")
                return {"experiment": EXPERIMENT, "stage": "lock", "stopped": True}
            u0 = time.time()
            part = getattr(self, f"choose_{u[0]}")(u[1], u[2], folder)
            _write_json(dict(part, unit=name, protocol=self.protocol_id), marker)
            seconds.append(time.time() - u0)
            self._timing_line("lock", name, seconds[-1])
            newly += 1
            self._progress(i + 1, len(units), seconds, name)
        choices = {"experiment": EXPERIMENT, "stage": "lock", "version": __version__,
                   "protocol": self.protocol, "protocol_id": self.protocol_id,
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
        return {"experiment": EXPERIMENT, "stage": "lock", "choices_sha256": digest, "loads": choices["loads"],
                "protocol": self.protocol}

    def earlier_plan(self, folder: str, units, digest: str) -> List[Tuple[str, str]]:
        """(part, where it goes) for every result part of another lock (its choices digest differs from ``digest``):
        under <folder>/earlier/<the first 16 hex of its digest, or "unstamped">/parts/, as <unit>.json or, when that
        path is taken (by a file already there or by another part of this plan), <unit>_2.json, <unit>_3.json, ...
        Every destination is decided here, for all of them, before anything is written or moved; none is a path that
        holds a file."""
        plan, taken = [], set()
        for u in units:
            name = self.unit_name(u)
            marker = os.path.join(folder, "parts", name + ".json")
            if not os.path.exists(marker):
                continue
            old = _read_json(marker)
            if old.get("choices_sha256") == digest:
                continue
            base = os.path.join(folder, "earlier", str(old.get("choices_sha256") or "unstamped")[:16], "parts", name)
            dest, n = base + ".json", 2
            while os.path.exists(dest) or dest in taken:
                dest, n = f"{base}_{n}.json", n + 1
            taken.add(dest)
            plan.append((marker, dest))
        return plan

    @staticmethod
    def _keep_earlier(marker: str, dest: str) -> None:
        """Moves a part of another lock to ``dest`` (from ``earlier_plan``), unchanged; never onto a file."""
        if os.path.exists(dest):
            raise FileExistsError(f"{dest} exists: a part set aside never replaces a file")
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        os.replace(marker, dest)

    def _dict_path(self, folder: str, tap: str, target: str) -> str:
        return os.path.join(folder, "tensors", "dictionaries", tap, f"{target}.safetensors")

    def _locked_dictionary(self, tap: str, target: str) -> Tuple[Dict[str, Tensor], dict]:
        """The locked dictionary of a tap and target, read once from its file after its sha256 is checked against
        the lock's (a file changed after the lock stops the read), with its record: the size rule that chose it, K,
        active, the file and its sha256."""
        from safetensors.torch import load as load_bytes
        lockdir = os.path.join(self.out, "lock")
        path = self._dict_path(lockdir, tap, target)
        rel = os.path.relpath(path, lockdir).replace(os.sep, "/")
        with open(path, "rb") as fh:
            data = fh.read()
        got = hashlib.sha256(data).hexdigest()
        want = self.choices["tensors"].get(rel)
        if got != want:
            raise ValueError(f"lock/{rel} changed after the lock (sha256 {got}; the lock holds {want}): the read stops")
        t = load_bytes(data)
        unit = self.choices["units"].get(self.unit_name(("b", tap, target)), {})
        rule = (unit.get("choice") or {}).get("size_rule", self.a["b_size_rule"])
        rec = {"size_rule": rule, "K": int(t["K"][0]), "active": int(t["active"][0]), "dictionary": f"lock/{rel}",
               "dictionary_sha256": got}
        return t, rec

    def choose_b(self, tap: str, target: str, folder: str) -> dict:
        ts = _to(tap_tokens(self.cap, tap, "fit", [TARGET_VIEW[target]], int(self.a["cells"])), self.dev)
        y = ts[TARGET_VIEW[target]]
        tag = f"{self.tag}/b/{tap}/{target}"
        ch = SR.b_choose(y, ts["pic"], self.token_folds(ts), int(self.a["folds"]), self.grid, tag,
                         int(self.a["rounds"]), size_rule=str(self.a["b_size_rule"]),
                         fold_nulls=int(self.a["b_fold_nulls"]))
        sc = S.Scaling.fit(y)
        v, _ = S.unit_view(y, sc)
        starts: list = []
        p = S.fit_dictionary(v, ch["K"], ch["active"], f"{tag}/locked", int(self.a["rounds"]), record=starts)
        path = self._dict_path(folder, tap, target)
        _save({"prototypes": p, "mean": sc.mean, "std": sc.std, "K": torch.tensor([ch["K"]]),
               "active": torch.tensor([ch["active"]]), "start_residuals": torch.tensor(starts, dtype=torch.float64)},
              path)
        return {"read": "b", "tap": tap, "target": target, "choice": ch, "tokens": int(y.shape[0]),
                "start_residuals": starts, "b_settings": self.b_settings(),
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

    def _e_sets(self, tap: str, dictionary: str, half: str, folder: str, locked: Optional[Dict[str, Tensor]] = None):
        """(token set with patch, bucket indicators [n, K], the kept tokens, the dictionary); ``locked``: the
        dictionary's tensors when already read (and checked), else read from ``folder``."""
        side = int(self.a["cells"])
        ts = tap_tokens(self.cap, tap, half, [TARGET_VIEW[dictionary], "noisy_patch"], side)
        if locked is None:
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
        if choices.get("protocol") != _clean(self.protocol):
            raise ValueError(f"the lock was made under another protocol identity ({protocol_id(choices.get('protocol'))}"
                             f"; these settings make {self.protocol_id}): choose another out= for these settings (the "
                             f"lock, its results and z_t_checked.json are left where they are, unchanged)")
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
        units = self.units("reads")
        # a result part of another lock is kept, never replaced: where each one goes is decided for all of them
        # before anything is written or moved
        aside = self.earlier_plan(folder, units, digest)
        os.makedirs(parts, exist_ok=True)
        for marker, dest in aside:
            self._keep_earlier(marker, dest)
        if aside:
            self.log(f"{len(aside)} result parts of another lock were set aside, unchanged, under results/earlier/")
        # the rebuilt noisy latents are checked against the capture's digests once a lock (a marker beside the stages'
        # folders), not at every call of a job that runs a unit a call
        zmark = os.path.join(self.out, "z_t_checked.json")
        if any(r in self.reads_ for r in ("a", "e")) and not (
                os.path.exists(zmark) and _read_json(zmark).get("choices_sha256") == digest):
            faults = self.cap.check_z_t()
            if faults:
                raise ValueError("; ".join(faults))
            _write_json({"choices_sha256": digest, "capture_manifest_sha256": self.cap.manifest_sha256}, zmark)
        self.log(f"THE READS: {len(units)} units under the lock {digest}; read half {len(self.cap.rows['read'])} "
                 f"pictures, opened once; this execution's timing lines of read e name it {self.attempt}")
        seconds, newly, ran = [], 0, []
        for i, u in enumerate(units):
            name = self.unit_name(u)
            marker = os.path.join(parts, name + ".json")
            if os.path.exists(marker):
                old = _read_json(marker)
                if old.get("choices_sha256") != digest:
                    raise RuntimeError(f"results/parts/{name}.json of another lock appeared during the reads; it is "
                                       f"left where it is")
                # complete, or a fixed-tap part of read (e) kept with run A alone (its run B status from the record)
                self.resume_run_b(old, name, marker)
                continue
            if int(self.a["max_units"]) and newly >= int(self.a["max_units"]):
                self.log(f"stopped after {newly} units (max_units); the same call continues the reads")
                return {"experiment": EXPERIMENT, "stage": "reads", "stopped": True, "ran": ran,
                        "next": name, "units_left": len(units) - i}
            ran.append(name)
            u0 = time.time()
            part = getattr(self, f"read_{u[0]}")(u[1], u[2], folder)
            _write_json(self._stamped(part, name), marker)
            seconds.append(time.time() - u0)
            self._timing_line("reads", name, seconds[-1])
            newly += 1
            self._progress(i + 1, len(units), seconds, name)
        return self.assemble(units, folder)

    def _stamped(self, part: dict, name: str) -> dict:
        return dict(part, unit=name, choices_sha256=self.digest, protocol=self.protocol_id)

    def resume_run_b(self, part: dict, name: str, marker: str) -> None:
        """A pending part of read (e) on disk (run A alone, run B "not started" or "interrupted"): its status taken
        again from the timing record alone, matched to the attempt the part itself carries (``repeat.attempt``;
        ``run_b_start``), and the part rewritten when the record says otherwise. Nothing is computed. A part stamped
        with another unit, lock or protocol identity is left as it is (its verdict pauses); a part with run B "done" or
        "failed", and every other part, is left as it is."""
        rep = part.get("repeat")
        if part.get("read") != "e" or not isinstance(rep, dict) or rep.get("status") not in ("not started",
                                                                                              "interrupted"):
            return
        if (part.get("unit"), part.get("choices_sha256"), part.get("protocol")) != (name, self.digest,
                                                                                  self.protocol_id):
            self.log(f"{name}: a pending part stamped with another unit, lock or protocol identity is left as it is")
            return
        status, reason = run_b_start(self._timings(), self.digest, self.protocol_id, name, rep.get("attempt"))
        if (status, reason) != (rep.get("status"), rep.get("reason")):
            rep.update(status=status, reason=reason)
            _write_json(part, marker)
            self.log(f"{name}: run B {status}, as the timing record shows it ({reason})")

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

    def b_settings(self) -> dict:
        return {"size_rule": str(self.a["b_size_rule"]), "statistic": str(self.a["b_statistic"]),
                "fold_nulls": int(self.a["b_fold_nulls"])}

    def read_b(self, tap: str, target: str, folder: str) -> dict:
        tensors, drec = self._locked_dictionary(tap, target)
        locked = {k: v.to(self.dev) for k, v in tensors.items()}
        locked["K"], locked["active"] = int(locked["K"][0]), int(locked["active"][0])
        fit = _to(tap_tokens(self.cap, tap, "fit", [TARGET_VIEW[target]], int(self.a["cells"])), self.dev)
        read = _to(tap_tokens(self.cap, tap, "read", [TARGET_VIEW[target]], int(self.a["cells"])), self.dev)
        res, kept = SR.b_read(fit[TARGET_VIEW[target]], read[TARGET_VIEW[target]], read["pic"], read["npic"], locked,
                              int(self.a["null_draws"]), f"{self.tag}/b/{tap}/{target}", int(self.a["rounds"]),
                              statistic=str(self.a["b_statistic"]))
        kept["fit_index"] = torch.cat([fit["row"][:, None].cpu(), torch.tensor(self.cap.levels)[fit["level"].cpu()][:, None],
                                       fit["yx"].cpu()], 1).to(torch.int32)
        kept["read_index"] = torch.cat([read["row"][:, None].cpu(),
                                        torch.tensor(self.cap.levels)[read["level"].cpu()][:, None],
                                        read["yx"].cpu()], 1).to(torch.int32)
        rel = f"tensors/b/{tap}/{target}.safetensors"
        _save(kept, os.path.join(folder, *rel.split("/")))
        res["primary_endpoint"] = bool(tap == self.cap.fixed_tap and target in ("empty", "diff"))
        return {"read": "b", "tap": tap, "target": target, "target_name": TARGET_NAMES[target], "result": res,
                "kept": rel, "b_settings": self.b_settings(), "dictionary_record": drec}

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
        side = int(self.a["cells"])
        out = {}
        locked, drec = self._locked_dictionary(tap, target)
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
        return {"read": "d", "tap": tap, "target": target, "target_name": TARGET_NAMES[target], "result": out,
                "dictionary_record": drec}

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

    def e_not_made(self, tap: str, dictionary: str) -> dict:
        """The part of a unit of read (e) that is NOT MADE because the registered number of draws is not exact (missing,
        a bool, a fraction, below 1 or not a number: ``exact_count``): no fit runs and nothing of read (e) is read;
        the part carries its own reason (``not_made``) and the verdict reads it as INCOMPLETE (``_e_verdicts``)."""
        given = repr(self.a["draws"]) if "draws" in self.a else "missing"
        reason = E_DRAWS_NOT_EXACT.format(given=given)
        self.log(f"read e at {tap}, {dictionary}: {reason}")
        return {"read": "e", "tap": tap, "dictionary": dictionary, "result": None, "not_made": reason,
                "computed": "not made"}

    def read_e(self, tap: str, dictionary: str, folder: str) -> dict:
        # the registered number of draws, taken from the setting itself BEFORE any work of read (e), exactly
        # (``exact_count``: nothing rounded, truncated or coerced); both runs' fits take this one checked count
        draws = exact_count(self.a.get("draws"))
        if draws is None:
            return self.e_not_made(tap, dictionary)
        lockdir = os.path.join(self.out, "lock")
        ch = self._choice(("e", tap, dictionary))
        tensors, drec = self._locked_dictionary(tap, dictionary)
        fit, yf, _, locked = self._e_sets(tap, dictionary, "fit", lockdir, tensors)
        read, yr, _, _ = self._e_sets(tap, dictionary, "read", lockdir, tensors)
        keep = torch.tensor(ch["buckets_kept"], dtype=torch.long, device=self.dev)
        yf, yr = yf[:, keep], yr[:, keep]
        tf, binary = self._e_texts("fit", ch["vocabulary"])
        tr, _ = self._e_texts("read", ch["vocabulary"])
        wl, _ = words_of_rows(self.cap, self.cap.rows["read"])
        wr = presence(wl, ch["vocabulary"]["words"]).to(self.dev)
        owned = ch["ranges"]["words"]["owned"]
        donor = self.donor_patch(tap)

        def one_run() -> dict:
            r = SR.e_read(fit, read, yf, yr, tf, tr, binary, ch["choice"], draws,
                          f"{self.tag}/e/{tap}/{dictionary}", int(self.a["newton_steps"]), float(self.a["newton_tol"]),
                          self.a["newton_route"], donor_patch=donor)
            # the coverage comes from the lock's ownership table and the read half's captions: no fit
            r["ranges_read"] = SR.ranges_read(owned, wr, yr, read["pic"], yr.shape[1])
            # a gain or a draw that is not a finite number keeps its kind beside the null the results' JSON writes
            return e_mark_not_finite(r)

        twice = tap == self.cap.fixed_tap
        name = self.unit_name(("e", tap, dictionary))
        started = time.time()
        run_a = {"status": "done", "backend": backend_flags(self.dev), "seconds": "in timings.jsonl"}
        res = one_run()
        # run A's timing line comes before its part; run B's start line must come after it (``run_b_start``)
        self._run_timing(name, "A", started)
        res["owned"] = self._owned_table(ch)
        res["phase_path"] = phase_path(ch["vocabulary"]["words"], f"{self.tag}/phase_path")
        res["buckets_never_active"] = ch["buckets_never_active"]
        res["written_fields"] = "the language model's written fields are not in this capture: owed, not read"
        res["notes"] = ["one penalty a model, chosen over all its buckets by the grouped folds; its targets are the "
                        "codes of the locked dictionary (fitted on the whole fit half), so its folds choose only its own "
                        "penalty and thresholds",
                        "the cell control of the ranges shifts each picture's grid by whole cells, on per-picture sums "
                        "by cell"]
        part = {"read": "e", "tap": tap, "dictionary": dictionary, "result": res, "dictionary_record": drec,
                "run_a": run_a, "computed": "twice: run A is the result, run B the repeat" if twice else
                "once (by design)"}
        if not twice:
            return part
        states = states_model(ch["choice"])
        # the pending checkpoint carries the attempt that writes it (``attempt``) until run B ends
        part["repeat"] = {"status": "not started", "reason": E_NOT_STARTED, "result": None, "states_model": states,
                          "lock_fold_errors": lock_fold_errors(ch["choice"]), "attempt": self.attempt}
        if states is None:
            part["repeat"]["states_model_note"] = STATES_UNSCORABLE
        marker = os.path.join(folder, "parts", name + ".json")
        # THE WRITE ORDER: (1) the pending checkpoint: run A's part, run B "not started", with this attempt; (2) run B's
        # start line in the timing record, after run A's line; (3) the part rewritten (atomically) as "interrupted",
        # only once the record shows that start; (4) run B; (5) run B's end: the part written complete, without the
        # attempt ("done" only once run B's coverage check, the comparison of the two runs and both runs' locked frame
        # have passed, else "failed"), and then the timing line of that end. A stop between any two leaves run A as an
        # observation, never a complete part, and the resume takes its status again from the timing record and the
        # part's own attempt (``resume_run_b``)
        _write_json(self._stamped(part, name), marker)
        started = time.time()
        run_b = {"backend": backend_flags(self.dev), "seconds": "in timings.jsonl"}
        self._run_timing(name, "B", started, "started")
        status, reason = run_b_start(self._timings(), self.digest, self.protocol_id, name, self.attempt)
        if status != "interrupted":
            raise RuntimeError(f"read e at {tap}, {dictionary}: the timing record does not show the start of run B "
                               f"({reason}); run A is kept, run B not started")
        part["repeat"].update(status=status, reason=reason)
        _write_json(self._stamped(part, name), marker)

        def end(status: str, reason: str, **more) -> dict:
            # run B's end: the part complete and without the attempt, written before the timing line of that end
            part["repeat"].update(run_b, status=status, reason=reason, **more)
            part["repeat"].pop("attempt", None)
            _write_json(self._stamped(part, name), marker)
            self._run_timing(name, "B", started, status)
            return part

        try:
            res_b = one_run()
        except Exception as err:                                      # noqa: BLE001 (any failure of run B is kept)
            self.log(f"read e at {tap}, {dictionary}: run B failed ({type(err).__name__}); run A is kept")
            return end("failed", f"{type(err).__name__}: {err}")
        cov_a, cov_b = res["ranges_read"]["coverage"], res_b["ranges_read"]["coverage"]
        if struct_bits(cov_a) != struct_bits(cov_b):
            end("failed", f"the coverage differs between the runs ({cov_a!r}, {cov_b!r}); it involves no fit: a fault "
                          f"of the run")
            raise RuntimeError(f"read e at {tap}, {dictionary}: the coverage differs between run A and run B")
        try:
            comparison = compare_e_runs(res, res_b, dictionary, states)
        except ValueError as err:                                     # other steps or draws in run B: a fault of the run
            end("failed", f"the two runs cannot be compared ({err}): a fault of the run")
            raise RuntimeError(f"read e at {tap}, {dictionary}: {err}") from err
        # the LOCKED frame of both runs, before run B is published or timed as done, by the verdict's own check
        # (``e_frame_faults``): each run's gains and shares hold exactly the lock's steps, every step exactly the
        # checked number of draws, and its recorded count at or above, number of draws and pass are the pass rule's on
        # its raw draws. Two runs can agree with each other and both be short of the lock. No fit and no retry
        frame = [f"run {run}: {x}" for run, r in (("A", res), ("B", res_b))
                 for x in e_frame_faults(r, list(ch["choice"]), draws)]
        if frame:
            shown = "; ".join(frame[:4]) + (f"; and {len(frame) - 4} more" if len(frame) > 4 else "")
            end("failed", f"the frame of the runs is not the lock's ({shown}): a fault of the run")
            raise RuntimeError(f"read e at {tap}, {dictionary}: the frame of the runs is not the lock's ({frame[0]})")
        return end("done", "", result=res_b, comparison=comparison)   # "done": run B ran and every check passed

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
            # a pending part's attempt stays in its checkpoint, never in an assembled file (``published_part``)
            by.setdefault(u[0], {})[name] = published_part(_read_json(os.path.join(folder, "parts", name + ".json")))
        for r, parts in by.items():
            doc = {"read": r, "choices_sha256": self.digest, "capture_manifest_sha256": self.cap.manifest_sha256,
                   "version": __version__, "units": parts}
            _write_json(doc, os.path.join(folder, f"read_{r}.json"))
            with open(os.path.join(folder, f"read_{r}.md"), "w", encoding="utf-8", newline="\n") as fh:
                fh.write(markdown(r, parts))
        # read (e)'s verdict is checked against the lock's roster, never against one inferred from the parts
        _write_json(verdicts(by, self.cap.fixed_tap, self.digest, **self.e_roster()),
                    os.path.join(folder, "verdicts.json"))
        files, earlier = [], []
        for root, _, names in os.walk(folder):
            for n in sorted(names):
                p = os.path.join(root, n)
                rel = os.path.relpath(p, folder).replace(os.sep, "/")
                if rel.startswith("earlier/"):
                    # a part of another lock or protocol identity: kept and listed, never assembled
                    old = _read_json(p) if n.endswith(".json") else {}
                    earlier.append({"path": rel, "sha256": sha256(p), "choices_sha256": old.get("choices_sha256"),
                                    "protocol": old.get("protocol")})
                elif rel != "manifest.json" and not rel.startswith("parts/"):
                    files.append({"path": rel, "sha256": sha256(p), "bytes": os.path.getsize(p)})
        files.sort(key=lambda f: f["path"])
        earlier.sort(key=lambda f: f["path"])
        manifest = {"experiment": EXPERIMENT, "version": __version__, "choices_sha256": self.digest,
                    "capture_manifest_sha256": self.cap.manifest_sha256, "settings": self.settings(),
                    "protocol": self.protocol, "protocol_id": self.protocol_id,
                    "reads": sorted(by), "files": files, "lock": {"choices.json": self.digest},
                    "loads": {f"{h}/{s}": n for (h, s), n in sorted(self.cap.loads.items())},
                    "earlier_protocol_parts": earlier}
        if earlier:
            self.log(f"{len(earlier)} parts of another lock or protocol are kept under results/earlier/, not assembled")
        _write_json(manifest, os.path.join(folder, "manifest.json"))
        self.log(f"results written: {len(files)} files under the lock {self.digest}")
        self.log("done")
        return manifest

    def e_roster(self) -> dict:
        """What read (e)'s verdict is checked against, as ``verdicts``' arguments: from the lock (checked against its
        digest by ``check_lock``), the steps of each dictionary's choice at the fixed tap (``e__<fixed tap>__<dictionary>``;
        None for a dictionary whose choice the lock does not hold, or holds as anything but a record) and the states
        layer its fold errors give (``states_model``); from the settings the registered number of draws of every
        control, as an exact count (``exact_count``: None when it is missing, a bool, a fraction or not a number); the
        lock's protocol identity; the job's taps. Nothing is filled in: whatever is missing or malformed is passed on as
        it is, and the verdict reads it as INCOMPLETE (``e_roster_faults``)."""
        units = self.choices.get("units") if isinstance(self.choices, dict) else None
        steps, states = {}, {}
        for d in ("empty", "diff"):
            unit = units.get(self.unit_name(("e", self.cap.fixed_tap, d))) if isinstance(units, dict) else None
            choice = unit.get("choice") if isinstance(unit, dict) else None
            steps[d] = list(choice) if isinstance(choice, dict) else None
            states[d] = states_model(choice) if isinstance(choice, dict) else None
        lock_protocol = self.choices.get("protocol") if isinstance(self.choices, dict) else None
        protocol = protocol_id(lock_protocol) if isinstance(lock_protocol, dict) else None
        return {"e_steps": steps, "e_draws": exact_count(self.a.get("draws")), "e_taps": list(self.taps),
                "e_protocol": protocol, "e_states": states}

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
                  "projection_note": projection_note(self.a)}
        timed_text = ", ".join(f"{a} x {b} {s:.3g} s" for (a, b), s in timed_fits.items())
        self.log(f"timing on {self.dev}: dictionary fits ({int(self.a['rounds'])} rounds, {v.shape[0]:,} tokens) "
                 f"{timed_text}; one ridge fit {t_ridge:.3g} s; one logistic fit "
                 f"({int(yk.shape[1])} buckets) {t_log:.3g} s, with a text state {t_log_text:.3g} s")
        self.log(f"the job counted: {counts['dictionary']:,} dictionary fits, {counts['ridge']:,} ridge fits, "
                 f"{counts['logistic']:,} + {counts['logistic_text']:,} logistic fits (without and with a text "
                 f"block): about {minutes:.1f} min projected, a reference and not a bound ({projection_note(self.a)})")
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
        # with the excess size rule every fold also fits each of its b_fold_nulls Gaussian replicates at every size
        reps = int(a["b_fold_nulls"]) if str(a["b_size_rule"]) == "excess" else 0
        self.fits_by_size = {"per_size_of_the_grid": tt * F * (1 + reps), "at_the_locked_size": tt * (3 + 3 * N),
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
        # the second run of read (e) at the fixed tap, both dictionaries: every model and its draws, the drop-one
        # models; the lock's folds are not repeated
        second = 1 if on and self.cap.fixed_tap in self.taps else 0
        second_plain = second * 2 * 3 * (1 + D)
        second_text = second * 2 * text_rows * (1 + 3 + D)
        return {"dictionary": dict_fits, "ridge": ridge, "logistic": logistic + second_plain,
                "logistic_text": logistic_text + second_text, "logistic_second_run_of_the_fixed_tap": second_plain,
                "logistic_text_second_run_of_the_fixed_tap": second_text}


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


# ------------------------------------------------------------------ read (e) twice at the fixed tap
def backend_flags(dev) -> dict:
    """The device and the numeric flags a run of read (e) ran under (they are read, never set here)."""
    dev = torch.device(dev)
    return {"device": str(dev), "matmul_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn_tf32": bool(torch.backends.cudnn.allow_tf32),
            "float32_matmul_precision": torch.get_float32_matmul_precision(), "threads": torch.get_num_threads(),
            "card": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"}


def struct_bits(x) -> Optional[bytes]:
    """The 8 bytes of a number's IEEE double (None for None): +0.0 and -0.0 differ."""
    return None if x is None else struct.pack("<d", float(x))


def _num(x) -> float:
    """A stored number (None, as JSON stores a value that is not a finite number, read as not a number)."""
    return float("nan") if x is None else float(x)


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _is_number(x) -> bool:
    """A number as a result stores it: an int or a float (not a bool), or None (a value that is not a finite number)."""
    return x is None or (isinstance(x, (int, float)) and not isinstance(x, bool))


def exact_count(x) -> Optional[int]:
    """A count of at least 1 given exactly, else None: an int (not a bool), a float that is a whole number, or a
    string of decimal digits (as a command line gives it). A bool, a fraction, a number below 1, any other value and a
    missing one (None) give None: nothing is rounded, truncated or coerced."""
    if isinstance(x, bool):
        return None
    if isinstance(x, int):
        n = x
    elif isinstance(x, float):
        if not (math.isfinite(x) and x.is_integer()):
            return None
        n = int(x)
    elif isinstance(x, str) and re.fullmatch(r"[0-9]+", x.strip()):
        n = int(x.strip())
    else:
        return None
    return n if n >= 1 else None


def published_part(part):
    """A part as an assembled file carries it: a pending fixed-tap part of read (e) without the attempt its checkpoint
    holds (``repeat.attempt``); every other part as it is."""
    rep = part.get("repeat") if isinstance(part, dict) else None
    if isinstance(rep, dict) and "attempt" in rep:
        return dict(part, repeat={k: v for k, v in rep.items() if k != "attempt"})
    return part


# ------------------------------------------------------------------ read (e)'s values that are not finite numbers
NOT_FINITE = {"nan": float("nan"), "+inf": float("inf"), "-inf": float("-inf")}
NOT_FINITE_FAULTS = {"lost": "stored as null without its kind (not a number or an infinity: it cannot be told apart)",
                     "not a number": "not a number",
                     "disagrees": "not of the kind its record names"}


def not_finite_kind(x) -> Optional[str]:
    """None for a finite number; "nan", "+inf" or "-inf" for a value that is not one."""
    x = float(x)
    if math.isfinite(x):
        return None
    return "nan" if math.isnan(x) else ("+inf" if x > 0 else "-inf")


def e_mark_not_finite(result: dict) -> dict:
    """Read (e)'s own record of its values that are not finite numbers, so that a part written as JSON (where
    ``_clean`` writes every such value as null) is read back exactly: each step record of ``result["gains"]`` (in
    memory, its values as computed) gets ``not_finite_kinds`` = {"observed": the kind of its gain, or None; "draws":
    {the position of a draw: its kind}} for every value that is not a finite number ("nan", "+inf", "-inf").
    -> ``result``, changed in place. ``e_step_values`` reads a record back."""
    for g in (result.get("gains") or {}).values():
        g["not_finite_kinds"] = {"observed": not_finite_kind(g["observed"]),
                                 "draws": {str(i): k for i, k in enumerate(map(not_finite_kind, g["draws"])) if k}}
    return result


def e_step_values(g) -> Tuple[Optional[float], Optional[List[float]], List[str]]:
    """(gain, draws, faults) of one step record of read (e), its values exact. A number is taken as it is. A value
    stored as null (the results' JSON writes every value that is not a finite number so) takes its kind from the
    record's ``not_finite_kinds`` (``e_mark_not_finite``). A null whose kind is not written there (a record written
    without it) cannot be told apart (not a number, or an infinity of either sign): a FAULT, never read as not a number
    by default. A record that has ``not_finite_kinds`` must name the kind of exactly its values that are not finite
    numbers, each draw by its position as ``e_mark_not_finite`` writes it (``str(i)``: a position written otherwise,
    such as "00" or "019", is a fault). With any fault both values are None."""
    if not isinstance(g, dict) or "observed" not in g or not isinstance(g.get("draws"), (list, tuple)):
        return None, None, ["it holds no gain and draws"]
    kinds = g.get("not_finite_kinds")
    at: dict = {}
    if kinds is not None:
        at = kinds.get("draws") if isinstance(kinds, dict) else None
        if not (isinstance(at, dict) and set(kinds) <= {"observed", "draws"}
                and kinds.get("observed") in (None, *NOT_FINITE)
                and all(isinstance(v, str) and v in NOT_FINITE for v in at.values())
                and all(isinstance(k, str) and re.fullmatch(r"[0-9]+", k) and k == str(int(k))
                        and int(k) < len(g["draws"]) for k in at)):
            return None, None, ["its record of the values that are not finite numbers is malformed"]

    def value(x, kind):
        if x is None:
            return (NOT_FINITE[kind], None) if kinds is not None and kind in NOT_FINITE else (None, "lost")
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            return None, "not a number"
        x = float(x)
        if kinds is not None and kind != not_finite_kind(x):
            return None, "disagrees"
        return x, None

    gain, gain_fault = value(g["observed"], kinds.get("observed") if kinds is not None else None)
    pairs = [value(x, at.get(str(i))) for i, x in enumerate(g["draws"])]
    faults = [f"its gain is {NOT_FINITE_FAULTS[gain_fault]}"] if gain_fault else []
    for what, words in NOT_FINITE_FAULTS.items():
        where = [i for i, (_, f) in enumerate(pairs) if f == what]
        if where:
            faults.append(f"{len(where)} of its draws {'is' if len(where) == 1 else 'are'} {words} (positions "
                          f"{where[:5]}{' ...' if len(where) > 5 else ''})")
    if faults:
        return None, None, faults
    return gain, [x for x, _ in pairs], []


STATES_MODEL = re.compile(r"text:lm_last_token_layer_(\d+)")
STATES_UNSCORABLE = ("no model of the language model's last token at a kept layer has finite grouped-fold errors in "
                     "the lock: the clause that reads the states is unscorable (neither kept nor missed)")


def _finite_fold_errors(c) -> Optional[List[float]]:
    """A model's grouped-fold errors in the lock when there are some and every one is a finite number; None when they
    are missing, empty or hold any value that is not a finite number (wherever it stands in the list)."""
    errs = c.get("fold_error") if isinstance(c, dict) else None
    if not isinstance(errs, (list, tuple)) or not errs or not all(_is_number(x) for x in errs):
        return None
    vals = [_num(x) for x in errs]
    return vals if all(math.isfinite(v) for v in vals) else None


def states_model(choice: dict) -> Optional[str]:
    """The model of read (e) that stands for the language model's states, read from the lock (no fit). Candidates are
    the models of its last token at a kept layer only (``text:lm_last_token_layer_<n>``); a layer is eligible only
    when its grouped-fold errors are there and all finite (one that is missing or not finite makes the layer not
    eligible, explicitly, whatever its place in the list); among the eligible layers the one whose smallest error is
    the smallest is taken, a tie going to the lower layer. None when no layer is eligible: the clause that reads the
    states is then unscorable (``STATES_UNSCORABLE``), never scored on a layer taken through a tie of infinities."""
    cands = []
    for m, c in (choice or {}).items():
        hit = STATES_MODEL.fullmatch(m) if isinstance(m, str) else None
        errs = _finite_fold_errors(c) if hit else None
        if errs is not None:
            cands.append((min(errs), int(hit.group(1)), m))
    return min(cands)[2] if cands else None


def lock_fold_errors(choice: dict) -> dict:
    """Each model's grouped-fold errors in the lock as they are, the best and the second best of them (the two
    smallest FINITE errors) and how many are not finite numbers; a value that is not a number never decides by its
    place in the list (no fit)."""
    out = {}
    for m, c in (choice or {}).items():
        raw = c.get("fold_error") if isinstance(c, dict) else None
        raw = list(raw) if isinstance(raw, (list, tuple)) else []
        vals = [_num(x) if _is_number(x) else float("nan") for x in raw]
        fin = sorted(v for v in vals if math.isfinite(v))
        out[m] = {"penalty": c.get("penalty") if isinstance(c, dict) else None, "fold_error": raw,
                  "best": fin[0] if fin else None, "second_best": fin[1] if len(fin) > 1 else None,
                  "not_finite": len(vals) - len(fin)}
    return out


def _absdiff(x, y) -> float:
    x, y = _num(x), _num(y)
    if math.isnan(x) or math.isnan(y):
        return 0.0 if math.isnan(x) and math.isnan(y) else float("inf")
    return abs(x - y)


def _margin(g: dict) -> dict:
    """A step's margin over its largest draw, unrounded: {"margin": the gain minus the largest draw, or None when it
    is not finite; "margin_finite"; "gain_finite"; "draws_not_finite": how many draws are not finite numbers;
    "draw_count": how many draws}. The margin is NOT FINITE whenever the gain or any draw is not a finite number (or
    there is no draw): it is then written so, never taken from a maximum whose value depends on the order of the draws
    (``max`` over a list that holds a value that is not a number does). The raw values stay in the step's record."""
    gain = _num(g.get("observed"))
    draws = [_num(d) for d in (g.get("draws") or [])]
    bad = sum(1 for d in draws if not math.isfinite(d))
    finite = math.isfinite(gain) and bad == 0 and bool(draws)
    return {"margin": gain - max(draws) if finite else None, "margin_finite": finite, "gain_finite": math.isfinite(gain),
            "draws_not_finite": bad, "draw_count": len(draws)}


def e_clauses(res: dict, dictionary: str, states: Optional[str]) -> List[Tuple[str, str, Optional[bool]]]:
    """(kind, decision, its answer) of one run of read (e) at the fixed tap: each step's pass; for the empty-prompt
    dictionary, whether level and place recover 0.15 or more (the weighted share of the model of level and place)
    and whether the patch step passes with a gain under 0.05; for the caption-difference dictionary, whether the
    words step passes, whether the language model's states recover more than the words (the difference of their
    weighted shares above 0; ``states`` from ``states_model``) and whether the coverage of the read half's captions by
    owned words lies in [0.30, 0.80] (no fit). A clause of the caption-difference dictionary whose inputs are absent
    (no words step, no eligible state layer, no coverage) is answered None: UNSCORABLE, neither kept nor missed."""
    out = []
    gains, share = res["gains"], res["share"]
    for m, g in gains.items():
        out.append(("step", f"the step {m} passes its control", bool(g["passes"])))
    if dictionary == "empty":
        if "cell" in share:
            out.append(("forecast", "level and place recover 0.15 or more", _num(share["cell"]["weighted"]) >= 0.15))
        if "patch" in gains:
            g = gains["patch"]
            out.append(("forecast", "the patch step passes with a gain under 0.05",
                        bool(g["passes"]) and _num(g["observed"]) < 0.05))
    if dictionary == "diff":
        words = gains.get("text:words")
        out.append(("forecast", "the words step passes its control", bool(words["passes"]) if words else None))
        scorable = states is not None and states in share and "text:words" in share
        out.append(("forecast", "the language model's states recover more than the words",
                    _num(share[states]["weighted"]) - _num(share["text:words"]["weighted"]) > 0 if scorable else None))
        cov = (res.get("ranges_read") or {}).get("coverage")
        out.append(("no fit", "the coverage of the read half's captions by owned words is between 0.30 and 0.80",
                    0.30 <= _num(cov) <= 0.80 if cov is not None else None))
    return out


def e_decisions(a: dict, b: dict, dictionary: str, states: Optional[str]) -> List[dict]:
    """Each decision of read (e) at the fixed tap judged in run A and in run B (the decisions of BOTH runs, in A's
    order, then any that only B holds), and whether they agree: ``agree`` is True when both runs answer alike, False
    when they answer differently or only one run holds the decision (``only_in``), None for a clause that is
    unscorable in both runs (``unscorable``: neither kept nor missed)."""
    ca = {d: (k, x) for k, d, x in e_clauses(a, dictionary, states)}
    cb = {d: (k, x) for k, d, x in e_clauses(b, dictionary, states)}
    out = []
    for d in list(ca) + [d for d in cb if d not in ca]:
        kind = (ca.get(d) or cb.get(d))[0]
        x = ca[d][1] if d in ca else None
        y = cb[d][1] if d in cb else None
        both = d in ca and d in cb
        unscorable = both and x is None and y is None
        rec = {"kind": kind, "decision": d, "a": x, "b": y, "unscorable": unscorable,
               "agree": None if unscorable else bool(both and x is not None and y is not None and x == y)}
        if not both:
            rec["only_in"] = "a" if d in ca else "b"
        out.append(rec)
    return out


def compare_e_runs(a: dict, b: dict, dictionary: str, states: Optional[str]) -> dict:
    """What the two runs of read (e) at the fixed tap give, side by side, unrounded: every model's shares, every
    step's gain, draws, count at or above, number of draws, pass and margin (the gain minus the largest draw,
    ``_margin``); the largest absolute difference over all shares and over all gains (the gains' on their values read
    back exactly, ``e_step_values``: a gain of +inf in one run and -inf in the other differs by infinity, the same
    value in both runs by nothing, not a number in both by nothing and in one run only by infinity); the number of
    draws whose order against the observed gain differs; the named items of each dictionary; each decision in both
    runs. Two runs that hold other steps or other models, a step whose two runs hold different numbers of draws, or a
    step whose values cannot be read back exactly (``e_step_values``), are REFUSED (ValueError): they are never
    compared by the part they share. Each step's copies keep the kinds of its values that are not finite numbers
    (``not_finite_kinds``)."""
    if set(a["gains"]) != set(b["gains"]):
        raise ValueError(f"the two runs hold other steps ({sorted(set(a['gains']) ^ set(b['gains']))})")
    if set(a["share"]) != set(b["share"]):
        raise ValueError(f"the two runs hold other models ({sorted(set(a['share']) ^ set(b['share']))})")
    steps, order_total, gain_diffs = {}, 0, []
    for m, ga in a["gains"].items():
        gb = b["gains"][m]
        oa, da, fa = e_step_values(ga)
        ob, db, fb = e_step_values(gb)
        if fa or fb:
            raise ValueError(f"the step {m} cannot be read back exactly ({'; '.join(fa + fb)})")
        if len(da) != len(db):
            raise ValueError(f"the step {m} holds {len(da)} draws in run A and {len(db)} in run B")
        diff = sum(1 for x, y in zip(da, db) if (not (x < oa)) != (not (y < ob)))
        order_total += diff
        # the gains' difference on the values read back, never on the stored ones (after the results' JSON a +inf and a
        # -inf are both null): the same value, an infinity of the same sign included, is no difference
        gain_diffs.append(0.0 if oa == ob else _absdiff(oa, ob))
        steps[m] = {run: dict({"gain": g["observed"], "draws": g["draws"], "at_or_above": g["at_or_above"],
                               "m": g.get("m"), "passes": g["passes"], "not_finite_kinds": g.get("not_finite_kinds")},
                              **_margin(g)) for run, g in (("a", ga), ("b", gb))}
        steps[m]["draws_ordered_differently"] = diff
    shares = {m: {"a": a["share"][m], "b": b["share"][m]} for m in a["share"]}
    share_diff = max([_absdiff(s["a"][w], s["b"][w]) for s in shares.values() for w in ("weighted", "plain")],
                     default=0.0)
    gain_diff = max(gain_diffs, default=0.0)
    named: dict = {}
    if dictionary == "empty":
        named["share_after_level_and_place"] = {r: x["share"].get("cell", {}).get("weighted") for r, x in
                                                (("a", a), ("b", b))}
        if "patch" in steps:
            named["patch_step"] = {r: steps["patch"][r] for r in ("a", "b")}
    if dictionary == "diff":
        if "text:words" in steps:
            named["words_step_margin"] = {r: {k: steps["text:words"][r][k] for k in
                                              ("margin", "margin_finite", "draws_not_finite")} for r in ("a", "b")}
        if states is not None and states in shares and "text:words" in shares:
            named["states_minus_words"] = {r: _num(shares[states][r]["weighted"]) -
                                           _num(shares["text:words"][r]["weighted"]) for r in ("a", "b")}
            named["states_model"] = states
        else:
            named["states_minus_words"] = "unscorable"
            named["states_model"] = states
        named["coverage"] = {r: (x.get("ranges_read") or {}).get("coverage") for r, x in (("a", a), ("b", b))}
    dec = e_decisions(a, b, dictionary, states)
    return {"steps": steps, "shares": shares, "largest_share_difference": share_diff,
            "largest_gain_difference": gain_diff, "draws_ordered_differently": order_total, "named": named,
            "decisions": dec, "all_agree": all(d["agree"] for d in dec if not d["unscorable"]),
            "unscorable": [d["decision"] for d in dec if d["unscorable"]], "limits": list(E_REPEAT_LIMITS)}


E_STATEMENTS = ("no_step", "no_text")
E_STOP_WORDS = {"no_step": "read e: no predictor named in advance that a sampler has recovered the buckets' codes at "
                           "this size",
                "no_text": "read e: no text reading named in advance recovered the difference's codes at this size"}
E_STATEMENT_NAMES = {"no_step": "the first statement (no step of either dictionary above its bar)",
                     "no_text": "the second statement (no text step of the caption-difference dictionary above its "
                                "bar)"}
# each statement keeps its own consequence: only the first stops the selection design
E_CONSEQUENCES = {"no_step": "read e at the fixed tap, both runs: the first statement holds: the selection design stops",
                  "no_text": "read e at the fixed tap, both runs: the second statement holds: the text reading is "
                             "reported as failed, with the score-fusion form as the reading left; this does not stop "
                             "the selection design"}
E_READ_AT = ("read e's two statements are read at the fixed tap only, from run A and from run B; the other taps are "
             "computed once, reported beside it, and decide nothing")
HELD, SPLIT = "agreed: the statement holds", "a split: undecided"
CORROBORATED = "not held, corroborated: one and the same step passes in both runs"
NOT_CORROBORATED = "not held, not corroborated: the two runs passed different steps"
E_NOT_STARTED = "run A is written; the timing record shows no start of run B by the attempt that wrote it"
E_INTERRUPTED = "run B started (one start line of the attempt that wrote run A, after its line of run A) and did not end"
E_DRAWS_NOT_EXACT = ("the registered number of draws ({given}) is not a whole number of at least 1 given exactly: "
                     "read e was not made (no fit ran; nothing was rounded, truncated or coerced)")


def run_b_start(path: str, choices_sha256: str, protocol: str, unit: str, attempt) -> Tuple[str, str]:
    """(status, reason) of run B of a PENDING fixed-tap part of read (e) (run A on disk, run B not ended), from the
    attempt BOUND to that part (``attempt``: the part's own ``repeat.attempt``, written with its checkpoint and removed
    when run B ends) and the job's timing record (timings.jsonl): "interrupted" when run B counts as started, else "not
    started". Either keeps run A and pauses the verdict; nothing is computed.

    Every timing line of a run of read (e) names the lock (``choices_sha256``, ``protocol_id``), the unit and the
    attempt that wrote it. Only lines of this lock and this unit are read, and run B counts as STARTED only when they
    hold exactly one line of run A by the bound attempt and exactly one start line of run B by it, written after that
    line of run A:

        the part names no attempt                      "not started": nothing can be matched
        no line of run A by it, or more than one       "not started": the record does not match the part
        no start line of run B by it                   "not started" (a start by another lock, unit or attempt never
                                                       counts)
        a start line of run B by it before run A's     "not started": out of order, not counted
        more than one start line of run B by it        "not started": not unique, not counted
        exactly one, after its line of run A           "interrupted"

    A start line records that an attempt reached the start of run B; it is not proof that run B's fit ran. A line that
    cannot be read (one cut short by a stop) is skipped."""
    if not isinstance(attempt, str) or not attempt:
        return "not started", ("the part names no attempt: no start of run B can be matched to it, so none is "
                               "counted")
    lines = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            for raw in fh:
                try:
                    x = json.loads(raw)
                except ValueError:
                    continue
                if (isinstance(x, dict) and x.get("stage") == "reads" and x.get("unit") == unit
                        and x.get("choices_sha256") == choices_sha256 and x.get("protocol_id") == protocol
                        and x.get("attempt") == attempt):
                    lines.append(x)
    runs_a = [i for i, x in enumerate(lines) if x.get("run") == "A"]
    starts = [i for i, x in enumerate(lines) if x.get("run") == "B" and x.get("status") == "started"]
    if len(runs_a) != 1:
        return "not started", (f"the timing record holds {len(runs_a)} lines of run A by the attempt the part names, "
                               f"not one: the record does not match the part, so no start of run B is counted")
    if not starts:
        return "not started", E_NOT_STARTED
    if any(i < runs_a[0] for i in starts):
        return "not started", ("the timing record holds a start line of run B by the attempt the part names before "
                               "its line of run A: out of order, so no start is counted")
    if len(starts) > 1:
        return "not started", (f"the timing record holds {len(starts)} start lines of run B by the attempt the part "
                               f"names: not unique, so no start is counted")
    return "interrupted", E_INTERRUPTED


def e_witnesses(steps: Dict[str, Sequence[str]]) -> Dict[str, List[Tuple[str, str]]]:
    """The witnesses (dictionary, step) of read (e)'s two statements at the fixed tap, from the lock's steps of each
    dictionary: the first statement's are every step of both dictionaries; the second's are the text steps (named
    "text:...") of the caption-difference dictionary."""
    return {"no_step": [(d, m) for d in ("empty", "diff") for m in steps[d]],
            "no_text": [("diff", m) for m in steps["diff"] if m.startswith("text:")]}


def e_stop_statements(results: Dict[str, dict], steps: Dict[str, Sequence[str]]) -> Dict[str, dict]:
    """One run's two statements at the fixed tap ONLY (``results``: {dictionary: that run's result at the fixed tap},
    whose frames ``e_frame_faults`` found whole): {statement: {"holds": no witness passes, "passing": the witnesses
    whose step passes its control}}. Nothing of another tap enters."""
    out = {}
    for k, roster in e_witnesses(steps).items():
        passing = [(d, m) for d, m in roster if results[d]["gains"][m]["passes"] is True]
        out[k] = {"holds": not passing, "passing": passing}
    return out


def e_step_faults(g, m_registered) -> List[str]:
    """Why one step's record of read (e) is not well formed: its fields; EXACTLY the registered number of draws; and
    its recorded count at or above, number of draws and pass checked against its raw draws by the registered rule,
    unchanged (``screen_stats.at_or_above``: the draws d with not (d < gain); ``screen_stats.passes`` and a finite
    gain), on its values read back exactly (``e_step_values``: a value that is not a finite number by its kind; a null
    whose kind is not written is a fault, never read as not a number by default)."""
    if not isinstance(g, dict):
        return ["not a record"]
    lack = [k for k in ("observed", "draws", "at_or_above", "m", "passes") if k not in g]
    if lack:
        return [f"no {', '.join(lack)}"]
    gain, draws, faults = e_step_values(g)
    if faults:
        return faults
    out = []
    if len(draws) != m_registered:
        out.append(f"{len(draws)} draws, not the registered {m_registered}")
    if not _is_int(g["m"]) or g["m"] != len(draws):
        out.append(f"its recorded number of draws {g['m']!r} is not the number of its draws ({len(draws)})")
    count = S.at_or_above(gain, draws)
    if not _is_int(g["at_or_above"]) or g["at_or_above"] != count:
        out.append(f"its recorded count at or above {g['at_or_above']!r} is not its draws' count ({count})")
    rule = bool(S.passes(count, len(draws)) and math.isfinite(gain))
    if not isinstance(g["passes"], bool) or g["passes"] != rule:
        out.append(f"its recorded pass {g['passes']!r} is not the pass rule's on its draws ({rule})")
    return out


def e_frame_faults(result, steps: Sequence[str], m_registered) -> List[str]:
    """Why one run's result of one dictionary at the fixed tap is not the frame the lock names: its gains and its
    shares hold exactly the lock's ``steps`` (no step missing, none added), every step's record is well formed
    (``e_step_faults``), every share is a record of numbers."""
    if not isinstance(result, dict) or not isinstance(result.get("gains"), dict) or \
            not isinstance(result.get("share"), dict):
        return ["no record of gains and shares"]
    out, want = [], list(steps)
    for key in ("gains", "share"):
        have = result[key]
        lack, extra = [m for m in want if m not in have], sorted(str(m) for m in have if m not in want)
        if lack or extra:
            out.append(f"its {key} hold other steps than the lock's" + (f"; missing {lack}" if lack else "") +
                       (f"; not in the lock {extra}" if extra else ""))
    for m in want:
        if m in result["gains"]:
            out += [f"the step {m}: {x}" for x in e_step_faults(result["gains"][m], m_registered)]
        s = result["share"].get(m)
        if m in result["share"] and not (isinstance(s, dict) and "weighted" in s and "plain" in s and
                                         _is_number(s["weighted"]) and _is_number(s["plain"])):
            out.append(f"the share of {m} is not a record of numbers")
    return out


def e_roster_faults(steps, draws, taps, fixed_tap: str) -> List[str]:
    """Why the roster read (e)'s verdict is checked against cannot be used. The job gives it from its lock
    (``Job.e_roster``); a roster that is not given (a call without it) or that is malformed in any part is a fault,
    and a fault makes the verdict INCOMPLETE: no roster is ever inferred from the parts or filled in with a default."""
    out = []
    if not isinstance(steps, dict):
        out.append("the lock's steps of read e at the fixed tap were not given" if steps is None else
                   "the lock's steps of read e at the fixed tap are not a record by dictionary")
    else:
        for d in ("empty", "diff"):
            ms, nm = steps.get(d), DICTIONARY_NAMES[d]
            if ms is None:
                out.append(f"the lock holds no choice of read e for the {nm} dictionary at the fixed tap")
            elif not isinstance(ms, (list, tuple)) or not all(isinstance(m, str) for m in ms) or \
                    len(set(ms)) != len(ms):
                out.append(f"the lock's steps of the {nm} dictionary are not a list of distinct names")
            elif not set(SR.E_STEPS) <= set(ms):
                out.append(f"the lock's steps of the {nm} dictionary lack "
                           f"{[m for m in SR.E_STEPS if m not in ms]}")
            elif d == "diff" and not any(m.startswith("text:") for m in ms):
                out.append("the lock's steps of the caption-difference dictionary hold no text step: an empty text "
                           "roster (the second statement cannot be read)")
    if not _is_int(draws) or draws < 1:
        out.append(f"the registered number of draws is not given as a whole number of at least 1 ({draws!r})")
    if not isinstance(taps, (list, tuple)) or not all(isinstance(t, str) for t in taps):
        out.append("the job's taps were not given as a list of names")
    elif fixed_tap not in taps:
        out.append("the fixed tap is not among the job's taps")
    return out


def e_lock_faults(digest, protocol, states) -> List[str]:
    """Why what the lock gives beside the roster cannot be used (each part of it mandatory; a fault makes the verdict
    INCOMPLETE): its digest; its protocol identity; each dictionary's states layer as the lock's fold errors give it
    (``states_model``: a model of the language model's last token, or None when no layer is eligible)."""
    out = []
    if not isinstance(digest, str) or not digest:
        out.append("the lock's digest was not given")
    if not isinstance(protocol, str) or not protocol:
        out.append("the lock's protocol identity was not given")
    if not isinstance(states, dict):
        out.append("the lock's states layers of read e were not given")
        return out
    for d in ("empty", "diff"):
        if d not in states:
            out.append(f"the lock's states layer of the {DICTIONARY_NAMES[d]} dictionary was not given")
        elif states[d] is not None and not (isinstance(states[d], str) and STATES_MODEL.fullmatch(states[d])):
            out.append(f"the lock's states layer of the {DICTIONARY_NAMES[d]} dictionary is not a model of the "
                       f"language model's last token ({states[d]!r})")
    return out


def e_part_faults(key, part: dict, unit: str, digest: str, protocol: str, states) -> List[str]:
    """Why a fixed-tap part of read (e) cannot be consumed: it is filed (``key``: the results' file name; None when
    the caller gives no names) or stamped under another unit than ``unit``, stamped with another lock's digest or
    another protocol identity, or it names another states layer than the lock's (``states``), or none."""
    out = []
    if key is not None and key != unit:
        out.append(f"it is filed as {key!r}, not {unit!r}")
    if part.get("unit") != unit:
        out.append(f"it is stamped with the unit {part.get('unit')!r}, not {unit!r}")
    if part.get("choices_sha256") != digest:
        out.append(f"it is stamped with the lock {part.get('choices_sha256')!r}, not the lock read")
    if part.get("protocol") != protocol:
        out.append(f"it is stamped with the protocol identity {part.get('protocol')!r}, not {protocol!r}")
    rep = part.get("repeat")
    if not isinstance(rep, dict) or "states_model" not in rep:
        out.append("it names no states layer")
    elif rep["states_model"] != states:
        out.append(f"it names the states layer {rep['states_model']!r}; the lock's fold errors give {states!r}")
    return out


def e_other_taps(parts: Sequence[dict], fixed_tap: str, taps) -> dict:
    """Read (e) at the other taps, reported beside the fixed tap (computed once; they decide nothing): for each
    expected tap, whether each dictionary's part is present (or not made, with its reason), and the steps of a present
    part whose recorded pass is true; parts of a tap that was not expected are listed as such. A part that is missing
    here pauses nothing."""
    expected = [t for t in taps if t != fixed_tap] if isinstance(taps, (list, tuple)) else []
    have: Dict[object, Dict[object, dict]] = {}
    for p in parts:
        if p.get("tap") != fixed_tap:
            have.setdefault(p.get("tap"), {})[p.get("dictionary")] = p
    out = {"computed": "once (by design)", "decides": "nothing", "taps": {}, "not_expected": []}
    for t in expected:
        out["taps"][t] = {}
        for d in ("empty", "diff"):
            p = have.get(t, {}).get(d)
            gains = ((p.get("result") or {}).get("gains") or {}) if p is not None else {}
            out["taps"][t][d] = ({"part": "missing"} if p is None else
                                 {"part": "not made", "reason": p["not_made"]} if "not_made" in p else
                                 {"part": "present", "steps_above_their_bar":
                                  sorted(m for m, g in gains.items() if isinstance(g, dict) and g.get("passes") is True)})
    for t in sorted((x for x in have if x not in expected), key=str):
        out["not_expected"] += [[t, d] for d in sorted(have[t], key=str)]
    return out


def e_statement_record(k: str, run_a: dict, run_b: dict, results: Dict[str, Dict[str, dict]]) -> dict:
    """One statement read from both runs (``run_a``, ``run_b``: ``e_stop_statements``' entry for it; ``results``:
    {run: {dictionary: result}}): HELD (both runs: no witness passes), SPLIT, CORROBORATED (it holds in neither run and
    one and the same witness passes in both) or NOT_CORROBORATED (it holds in neither run, but the two runs pass
    different witnesses); every passing witness with its run, its unrounded gain, its count at or above and M, and its
    margin (``_margin``); the witnesses that pass in both runs, in A only and in B only."""
    pa, pb = set(run_a["passing"]), set(run_b["passing"])
    if run_a["holds"] and run_b["holds"]:
        record = HELD
    elif run_a["holds"] != run_b["holds"]:
        record = SPLIT
    else:
        record = CORROBORATED if pa & pb else NOT_CORROBORATED
    passing = []
    for run, these in (("a", run_a["passing"]), ("b", run_b["passing"])):
        for d, m in these:
            g = results[run][d]["gains"][m]
            passing.append(dict({"run": run, "dictionary": d, "step": m, "gain": g["observed"],
                                 "at_or_above": g["at_or_above"], "m": g["m"]}, **_margin(g)))
    return {"statement": E_STOP_WORDS[k], "holds_a": run_a["holds"], "holds_b": run_b["holds"], "record": record,
            "passing": passing, "passing_in_both": sorted([d, m] for d, m in pa & pb),
            "passing_in_a_only": sorted([d, m] for d, m in pa - pb),
            "passing_in_b_only": sorted([d, m] for d, m in pb - pa)}


# ------------------------------------------------------------------ the tables and the verdicts
def markdown(read: str, parts: dict) -> str:
    from ..capture.reads import table
    lines = [f"# read {read}", ""]
    rows: list = []
    notes: List[str] = []
    not_made: List[str] = []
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
                         "primary": r["primary_endpoint"],
                         "size rule": (p.get("b_settings") or {}).get("size_rule"),
                         "statistic": r.get("stability_statistic"), "eligible": r.get("stability_eligible")})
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
            if "not_made" in p:                                       # no fit ran: nothing to put in the table
                not_made.append(f"{p.get('tap')}, {p.get('dictionary')}: {p['not_made']}")
                continue
            rep = p.get("repeat") or {}
            runs = [("A", r)]
            if rep.get("status") == "done" and rep.get("result"):
                runs.append(("B", rep["result"]))
            for run, rr in runs:
                for m in sorted(rr["gains"], key=lambda m: (SR.E_STEPS.index(m) if m in SR.E_STEPS else 3, m)):
                    g = rr["gains"][m]
                    rows.append({"tap": p["tap"], "dictionary": p["dictionary"], "run": run,
                                 "computed": p.get("computed", "once (by design)"), "model": m,
                                 "share": rr["share"][m]["weighted"], "gain": g["observed"], "passes": g["passes"],
                                 "oracle recall": rr["active_sets"][m]["oracle_top_k_recall"],
                                 "deployable F1": rr["active_sets"][m]["deployable"]["f1"]})
            if "repeat" in p:
                notes.append(f"{p['tap']}, {p['dictionary']}: run B {rep.get('status')}"
                             + (f" ({rep.get('reason')})" if rep.get("reason") else "")
                             + (f"; the largest difference between the runs: shares "
                                f"{rep['comparison']['largest_share_difference']!r}, gains "
                                f"{rep['comparison']['largest_gain_difference']!r}"
                                if rep.get("comparison") else ""))
        elif read == "cp" and r:
            for s, t in r["teacher"].items():
                rows.append({"surface": s, "final families": t["final"]["families"],
                             "mean L above 0": t["final"]["above_zero"], "sign test": t["final"]["sign_test"]})
    if rows:
        cols = list(dict.fromkeys(k for row in rows for k in row))
        lines.append(table(rows, cols))
    if not_made:
        lines += ["", "Not made:"] + [f"- {x}" for x in not_made]
    if read == "e" and parts:
        lines += ["", "The second run at the fixed tap:"] + [f"- {x}" for x in notes]
        lines += ["", "What the second run does not test:"] + [f"- {x}" for x in E_REPEAT_LIMITS]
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


SECOND_RUN_NOTE = ("the logistic fits count the second run of read (e) at the fixed tap (every model, its draws and "
                   "the drop-one models, for both dictionaries)")


def projection_note(a: dict) -> str:
    """``PROJECTION_NOTE``, with what the settings add: under the excess size rule, the fits a size of the grid are
    (1 + b_fold_nulls) times the folds' fits; the second run of read (e) at the fixed tap."""
    note = PROJECTION_NOTE + "; " + SECOND_RUN_NOTE
    if str(a["b_size_rule"]) == "excess":
        n = int(a["b_fold_nulls"])
        note += (f"; under the excess size rule each fold also fits its {n} Gaussian replicates at every size of the "
                 f"grid, so the fits a size of the grid are {1 + n} times the folds' fits (counted in "
                 f"per_size_of_the_grid)")
    return note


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


def b_eligibility(result: dict) -> str:
    """Read (b)'s guard on a half with no use, as one result holds it: "the plain route" when the result has no
    ``stability_eligible`` (the default statistic, where the guard does not exist), "eligible" (True), "not eligible"
    (False), and "undecided" for any other value it holds (None: the data's weighted record is missing, so the guard
    could not be read)."""
    if "stability_eligible" not in result:
        return "the plain route"
    v = result["stability_eligible"]
    return "eligible" if v is True else ("not eligible" if v is False else "undecided")


def verdicts(by: Dict[str, dict], fixed_tap: str, digest: str, e_steps: Optional[Dict[str, Sequence[str]]] = None,
             e_draws: Optional[int] = None, e_taps: Optional[Sequence[str]] = None, e_protocol: Optional[str] = None,
             e_states: Optional[Dict[str, Optional[str]]] = None) -> dict:
    """The stop rules stated before the run, worded as what was tested, read from the results. Read (b): when the
    variance bar passes and the stability bar fails at a locked size with two or more active, the row says that the
    stable-dictionary bar was not met (``STABLE_BAR_NOT_MET``), never that there are no buckets (with several active a
    correct fit need not be unique); ``buckets_exist`` itself is unchanged; a dictionary that is not eligible (the
    guard on a half with no use) gets its own line and no line on buckets passing or not; one whose eligibility is
    undecided (``b_eligibility``: its data's weighted record is missing) gets its own line, and no line on buckets
    or on the stability bar, its records and control draws kept as they are, the other target read on its own. Read
    (c)'s row counts the language model's own designs (its last token and its suffix tokens at each kept layer) and
    its floor row (a floor above its control is a read of the model that predicted); the unmerged base model's rows
    never count. The borderline rule (no design above its control, the best within 0.05 < (1 + c) / (draws + 1) <=
    0.20) is read at the output only. Read (e) (``_e_verdicts``) is read at the fixed tap only and checked against what
    the job gives from its lock: ``e_steps`` (each dictionary's steps), ``e_draws`` (the registered number of draws),
    ``e_taps`` (the job's taps), ``e_protocol`` (the lock's protocol identity) and ``e_states`` (each dictionary's
    states layer, from the lock's fold errors). They may be left out, so that the other reads' verdicts can be read
    alone; read (e)'s verdict is then INCOMPLETE, never read against a roster taken from the parts."""
    out = {"choices_sha256": digest, "verdicts": []}
    b = by.get("b", {})
    if b:
        first = next(iter(b.values()))
        bs = first.get("b_settings") or {}
        if bs:
            out["read_b_pair"] = dict(bs)
            out["verdicts"].append(f"read b: the size chosen by {SIZE_RULE_WORDS.get(bs.get('size_rule'), '?')}; "
                                   f"the repeatability read as {STATISTIC_WORDS.get(bs.get('statistic'), '?')}")
        res_b = {p["target"]: p["result"] for p in b.values() if p["tap"] == fixed_tap}
        prim = {t: x["buckets_exist"] for t, x in res_b.items()}
        e, r = prim.get("empty"), prim.get("diff")
        names = {"empty": "the empty-prompt response", "diff": "the caption difference"}
        # the guard on a half with no use (only when the weighted cosine is the statistic): not eligible, or undecided
        # when the data's weighted record is missing (an absent key is the plain route, where the guard does not exist)
        guard = {t: b_eligibility(x) for t, x in res_b.items()}
        out["read_b_eligibility"] = dict(guard)
        ineligible = {t for t, g in guard.items() if g == "not eligible"}
        undecided = {t for t, g in guard.items() if g == "undecided"}
        for t in ("empty", "diff"):
            if t in ineligible:
                out["verdicts"].append(f"read b at the fixed tap, {names[t]}: not eligible: a half of the read half "
                                       f"had no use of its dictionary (the guard on a half with no use); the "
                                       f"statistic is kept as it is")
            if t in undecided:
                out["verdicts"].append(f"read b at the fixed tap, {names[t]}: eligibility undecided: the weighted "
                                       f"record of the data is missing (a half of the read half had fewer rows than "
                                       f"the dictionary's size), so the guard on a half with no use could not be "
                                       f"read; its buckets are neither passed nor failed, and its records and every "
                                       f"control draw are kept as they are")
        unstable = {t for t, x in res_b.items() if not x["buckets_exist"] and x["variance_explained"]["passes"]
                    and not x["stability"]["passes"] and int(x["active"]) >= 2 and t not in ineligible
                    and t not in undecided}
        for t in ("empty", "diff"):
            if t in unstable:
                out["verdicts"].append(f"read b at the fixed tap, {names[t]}: {STABLE_BAR_NOT_MET}")
        plain = [t for t in ("empty", "diff") if prim.get(t) is False and t not in unstable and t not in ineligible
                 and t not in undecided]
        if plain == ["empty", "diff"]:
            out["verdicts"].append("read b at the fixed tap: no buckets at this size for the empty-prompt response nor "
                                   "for the caption difference")
        elif plain == ["diff"] and e:
            out["verdicts"].append("read b at the fixed tap: the caption difference formed no buckets at this size")
        elif e is not None and not unstable and not ineligible and not undecided:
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
        out["read_e_fixed_tap"] = _e_verdicts(e, fixed_tap, out["verdicts"], e_steps, e_draws, e_taps, digest,
                                              e_protocol, e_states)
    cp = by.get("cp", {})
    for p in cp.values():
        r = p.get("result")
        if r:
            t = r["teacher"].get("output", {}).get("final", {})
            if t.get("sign_test") is not None and t["sign_test"] > 0.05:
                out["verdicts"].append("read cp: the teacher's own count of final families with L > 0 is not above "
                                       "chance: the screen cannot test binding at these levels (reported, not a stop)")
    return out


DICTIONARY_NAMES = {"empty": "empty-prompt", "diff": "caption-difference"}


def _e_verdicts(parts, fixed_tap: str, lines: List[str], e_steps=None, e_draws=None, e_taps=None, digest=None,
                e_protocol=None, e_states=None) -> dict:
    """Read (e)'s verdict, read at the FIXED TAP ONLY and appended to ``lines``; the other taps are reported beside it
    (``e_other_taps``) and decide nothing: a pass there neither keeps a statement from holding nor makes one hold.
    ``parts``: {the unit's name, as the results' file names it: its part}.

    THE ROSTER FIRST. The roster is the one the job gives from its lock (``e_roster_faults``; never one inferred from
    the parts). Then, for each of the two dictionaries, its one part at the fixed tap, filed and stamped under its own
    unit (``e__<fixed tap>__<dictionary>``) with the lock's digest and protocol identity, naming the states layer the
    lock gives (the layer read is the lock's, ``e_states``, never a label taken from the part on trust); its run A and
    its run B, each with exactly the lock's steps, exactly the registered number of draws in every step, every value
    read back exactly, and every step's recorded count, number of draws and pass as the pass rule gives them on its raw
    draws (``e_frame_faults``). A part that was not made (``Job.e_not_made``: no fit ran) is a fault with its own
    reason. Any fault: "paused: incomplete": neither statement is read, so none holds and none is cleared, and every
    step that depends on read (e) waits for review. A run B that is not done: "paused: no second run" (a statement
    that holds in run A is reported as observed once).

    THEN EACH STATEMENT from run A and run B (``e_statement_record``): AGREED (it holds in both: its own consequence,
    ``E_CONSEQUENCES``; only the first statement stops the selection design), a SPLIT ("paused: the stop statement
    split"; a statement on which the runs agree keeps its outcome), NOT HELD AND CORROBORATED (one and the same step
    passes in both runs), or NOT HELD AND NOT CORROBORATED (the runs passed different steps: every design decision that
    depends on it not holding is held for review; there is no third run). A step's pass or a forecast's clause that
    splits is "undecided"; a clause whose inputs are absent is "unscorable". Nothing here clears a pause."""
    filed = list(parts.items()) if isinstance(parts, dict) else [(None, p) for p in parts]
    every = [p for _, p in filed]
    state = {"tap": fixed_tap, "read_at": E_READ_AT,
             "roster": {"steps": e_steps, "draws": e_draws, "taps": e_taps, "protocol": e_protocol,
                        "states": e_states},
             "faults": e_roster_faults(e_steps, e_draws, e_taps, fixed_tap) +
             e_lock_faults(digest, e_protocol, e_states),
             "fixed_tap_parts": sorted(str(p.get("dictionary")) for p in every if p.get("tap") == fixed_tap),
             "missing_second_run": {}, "undecided": {}, "unscorable": {}, "statements": {}, "held_for_review": [],
             "stop_statements_run_a": None, "stop_statements_run_b": None,
             "selection_design_stops": False, "text_reading_failed": False,
             "other_taps": e_other_taps(every, fixed_tap, e_taps)}
    roster_whole = not state["faults"]
    runs: Dict[str, Dict[str, dict]] = {"a": {}, "b": {}}
    states_of: Dict[str, Optional[str]] = {}
    for d in ("empty", "diff"):
        nm = DICTIONARY_NAMES[d]
        mine = [(k, p) for k, p in filed if p.get("tap") == fixed_tap and p.get("dictionary") == d]
        if len(mine) != 1:
            state["faults"].append(f"the {nm} dictionary has {len(mine)} parts at the fixed tap, not one")
            continue
        key, p = mine[0]
        if "not_made" in p:
            # a part that was not made (no fit ran: ``Job.e_not_made``): its own reason, and nothing of it is read
            state["faults"].append(f"the {nm} dictionary's part was not made: {p['not_made']}")
            continue
        rep = p.get("repeat") if isinstance(p.get("repeat"), dict) else {}
        if roster_whole:
            state["faults"] += [f"the {nm} dictionary's part: {x}" for x in
                                e_part_faults(key, p, f"e__{fixed_tap}__{d}", digest, e_protocol, e_states[d])]
            states_of[d] = e_states[d]                              # the lock's layer, never the part's label
        runs["a"][d] = p.get("result")
        if roster_whole:
            state["faults"] += [f"the {nm} dictionary, run A: {x}" for x in
                                e_frame_faults(p.get("result"), e_steps[d], e_draws)]
        if rep.get("status") != "done" or rep.get("result") is None:
            state["missing_second_run"][d] = "done, empty" if rep.get("status") == "done" else \
                str(rep.get("status") or "not started")
            continue
        runs["b"][d] = rep["result"]
        if roster_whole:
            state["faults"] += [f"the {nm} dictionary, run B: {x}" for x in
                                e_frame_faults(rep["result"], e_steps[d], e_draws)]
    unknown = sorted({str(p.get("dictionary")) for p in every if p.get("tap") == fixed_tap} - {"empty", "diff"})
    if unknown:
        state["faults"].append(f"parts of other dictionaries at the fixed tap: {unknown}")
    if state["faults"]:
        state["state"] = "paused: incomplete"
        shown = "; ".join(state["faults"][:4]) + (f"; and {len(state['faults']) - 4} more"
                                                  if len(state["faults"]) > 4 else "")
        lines.append(f"read e at the fixed tap: paused: incomplete ({shown}): neither statement is read, so none "
                     f"holds and none is cleared; every step that depends on read e waits for review")
        return state
    if state["missing_second_run"]:
        stop_a = e_stop_statements(runs["a"], e_steps)
        state["stop_statements_run_a"] = {k: v["holds"] for k, v in stop_a.items()}
        state["state"] = "paused: no second run"
        lines += [E_STOP_WORDS[k] + " (observed once: the fixed tap's second run is missing)"
                  for k in E_STATEMENTS if stop_a[k]["holds"]]
        lines.append("read e at the fixed tap: paused: no second run ("
                     + ", ".join(f"the {DICTIONARY_NAMES[d]} dictionary: run B {s}"
                                 for d, s in sorted(state["missing_second_run"].items()))
                     + "); run A stands as a single observation, not repeated; every step that depends on read e "
                       "waits for review")
        return state
    stop_a, stop_b = e_stop_statements(runs["a"], e_steps), e_stop_statements(runs["b"], e_steps)
    state["stop_statements_run_a"] = {k: v["holds"] for k, v in stop_a.items()}
    state["stop_statements_run_b"] = {k: v["holds"] for k, v in stop_b.items()}
    for k in E_STATEMENTS:
        state["statements"][k] = e_statement_record(k, stop_a[k], stop_b[k], runs)
    for d in ("empty", "diff"):
        dec = e_decisions(runs["a"][d], runs["b"][d], d, states_of.get(d))
        und = [x["decision"] for x in dec if x["agree"] is False]
        uns = [x["decision"] for x in dec if x["unscorable"]]
        if und:
            state["undecided"][d] = und
            lines.append(f"read e at the fixed tap, the {DICTIONARY_NAMES[d]} dictionary: undecided (the two runs "
                         f"split; neither kept nor missed): " + "; ".join(und))
        if uns:
            state["unscorable"][d] = uns
            lines.append(f"read e at the fixed tap, the {DICTIONARY_NAMES[d]} dictionary: unscorable (neither kept "
                         f"nor missed): " + "; ".join(uns))
    split = [k for k in E_STATEMENTS if state["statements"][k]["record"] == SPLIT]
    state["held_for_review"] = [k for k in E_STATEMENTS if state["statements"][k]["record"] == NOT_CORROBORATED]
    if split:
        state["state"] = "paused: the stop statement split"
        lines.append("read e: paused: the stop statement split between the two runs at the fixed tap ("
                     + "; ".join(E_STOP_WORDS[k] for k in split)
                     + "); undecided, which is neither a stop nor permission to go on: every step that depends on "
                       "read e waits for review")
    elif state["held_for_review"]:
        state["state"] = "held for review: a statement that does not hold is not corroborated"
    else:
        state["state"] = "the two runs agree on the stop statements"
    for k in E_STATEMENTS:
        record = state["statements"][k]["record"]
        if record == HELD:
            lines += [E_STOP_WORDS[k], E_CONSEQUENCES[k]]
        elif record == NOT_CORROBORATED:
            lines.append(f"read e at the fixed tap: {E_STATEMENT_NAMES[k]} does not hold in either run, but it is not "
                         f"corroborated: the two runs passed different steps; every design decision that depends on "
                         f"it not holding is held for review")
    state["selection_design_stops"] = state["statements"]["no_step"]["record"] == HELD
    state["text_reading_failed"] = state["statements"]["no_text"]["record"] == HELD
    return state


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
