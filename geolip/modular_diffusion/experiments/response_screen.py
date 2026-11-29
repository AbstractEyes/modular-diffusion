"""The response screen: what a frozen teacher (Stable Diffusion 1.5) and its named modules answer, with a caption and with
the empty prompt, on fixed noisy latents of real pictures, stored for later reads. Inference only; nothing trains.

    python -m geolip.modular_diffusion.run response_screen teacher=<folder> data=<shards> captions=<jsonl> out=<folder>
    from geolip.modular_diffusion.experiments import response_screen; response_screen.main(tiny=1, rows=8, ..., out=...)

| variant | what it does                                                                                              |
|---------|-----------------------------------------------------------------------------------------------------------|
| capture | every pass below, written unit by unit; a stopped job continues by the same call and ends with the same files |
| timing  | nothing stored: the seconds of one teacher pass with the hooks at each batch size of ``time_batches``, of one |
|         | language-model pass and one T5 pass, and the projected minutes of the capture; to size the job first          |

THE PRECISION RULE. The difference a caption makes to the teacher's answer is small beside the answer itself, so a
difference rebuilt from two answers each rounded to half precision would be dominated by their rounding errors.
Therefore: the teacher runs in float32 (its weights are checked, no
autocast; before any pass TF32 is switched off for matrix products AND for convolutions, which cuDNN would otherwise run
in TF32, and float32 matrix products are set to their highest precision; the three values, read back after setting,
go into the manifest, and they are left so after the job); every caption difference is computed in float32 on the device from passes OF THE SAME BATCH CALL
on the same noisy latent and stored AS ITS OWN TENSOR, cast to float16 only after the subtraction; no read should ever
rebuild a caption difference from two stored float16 tensors.

ROWS. ``data`` is a folder of latent shards (``capture.data``; the teacher's image encoder times 0.18215) whose row i is
the source's row ``first_row + i``; ``captions`` a JSON-lines file of {"row", "caption"} for those rows (the ids in the
shards must be the teacher's tokens of these captions; checked). The first ``fit_rows`` rows are the fit half, the rest
the read half (recorded; the capture treats them alike). The first ``twins`` rows of EACH half are also read with
another row's caption: a fixed derangement within those rows of the half (``capture.taps.derangement``, seeded by the
crc32 of "<tag>/derangement/fit" and ".../read"), so no row gets its own.

PASSES. For every row and every level of ``levels`` (steps t = 0 .. 999, larger is noisier): ONE noise draw from a CPU
generator seeded by the crc32 of "<tag>/<row>/<level>" (float32), z_t = sqrt(a_t) x0 + sqrt(1 - a_t) noise, and on that
z_t, in one batch call with the other rows of its group: the row's caption, the empty prompt, and for a twin row the
other caption. Then the matched screen (below).

TAPS. ``taps`` names modules of the teacher's U-Net (``capture.taps``); the response of a module is d = out - in, token
by token. For every (row, level), ``reservoir_positions`` draws K places of the tap's grid (the same for every prompt of
the pair and for every tap of the same grid size); K = ceil(tokens / (rows x levels)), clamped to the tap's own number
of places (the manifest records each tap's grid and the K used).

HELD ROWS: ``held_rows`` (a comma-separated list of the source's row numbers) is written into the manifest unchanged;
the capture treats those rows like any other, and the list tells later reads which rows to keep out of every fit.

STORES (safetensors shards with an ``index.json`` each, one shard a unit, float16 unless said):

    answers/            index int32 [n, 2] (row, level); empty: eps under the empty prompt; caption: eps(caption) -
                        eps(empty); other_index int32 [m, 3] (row, level, the other caption's row); other: eps(other) -
                        eps(empty); all [., 4, h, w]
    latents/            index int32 [rows] (the source's row) and x0 float32 [rows, C, h, w]: the clean latents, so that
                        z_t of any (row, level) is rebuilt exactly (``rebuild_z_t``; the manifest holds the noise rule,
                        the schedule's pins and the sha256 of z_t for three (row, level) pairs)
    reservoirs/<tap>/   index int32 [n K, 4] (row, level, y, x); the views of ``views``: input_caption, input_empty (the
                        module's input under the caption / the empty prompt), response_empty (d under the empty prompt),
                        response_caption (d under the caption), response_diff (d(caption) - d(empty)), each [n K, C];
                        noisy_patch, float32 [n K, C ph pw]: the numbers of z_t under the token (token (y, x) of an
                        h x w tap on an H x W latent covers rows y ph .. (y + 1) ph - 1 and columns x pw .. (x + 1) pw - 1,
                        ph = H / h, pw = W / w, all channels, flattened (channel, row, column); ``noisy_patches``)
    whole/              at ``fixed_tap``, for the twin rows, all places: index int32 [m, 3]; caption: d(caption) -
                        d(empty); other: d(other) - d(empty); [m, H W, C] (``whole=0`` leaves it out)
    matched/            float32, one shard a family (below)
    text_teacher/       the teacher's text states (float16 [N, 77, D]), their ids and end-of-text places, for every caption
    text_lm/, text_t5/  the language model's and T5's packed reads (``capture.text_side``), when ``lm`` / ``t5`` are given
    text_lm_base/       with ``lm_compare_base=1``: every text read by the UNMERGED base by the same protocol (same class,
                        layers, suffix); its units run after the merged model's, which is freed first
    captions.jsonl      every caption used, by its number: 0 the empty prompt, then the rows' captions in row order, then
                        the matched screen's written prompts
    passes.safetensors  the pass table int32 [P, 7]: pass, row, level, kind (``KINDS``), the caption's row (-1: none),
                        the matched family (-1), the draw (-1)
    manifest.json       every pin and parameter, the taps found with their grids, the halves, the derangements, the pass
                        counts written out, every file's sha256 and size, the environment; byte-stable: the measured
                        seconds live in timings.json and log.txt, the two files that differ from run to run

THE MATCHED SCREEN (``matched``: a JSON file, see ``load_matched`` and the package's example
``response_screen_example.json``): families of one row each, with the row's own caption (original), a paraphrase and an
edit that uses exactly the original's words. For each family, each of its levels and draws (each draw its own noise,
seeded by "<tag>/matched/<family id>/<level>/<draw>"): four prompts on the same z_t in one batch call (original,
paraphrase, edit, empty). Stored in float32 a (family, level, draw): at each tap of ``matched_taps``, the module's input
and response under the empty prompt and, for each written prompt, its difference from the empty prompt in input and in
response; the same for eps.

RESUME: each finished unit leaves parts/<unit>.json (its files with their sha256); a unit with that file is not run
again, and an unfinished unit is run again from its start. ``max_units`` > 0 stops after that many newly run units (a
long job split over sessions); settings.json holds the arguments that shape the files and a resumed job must match them.
The files repeat byte for byte when the job is continued on the same kind of device with the same ``threads`` (on the
CPU the thread count changes the last digits of a matrix product; on a card, ``det=on`` takes the deterministic
kernels); every unit records the device it ran on in timings.jsonl, and the manifest lists them all.

Arguments (key=value): variant, teacher, repo, revision, tiny (the tiny random teacher; with no ``data``, synthetic rows,
captions and a matched file are written into <out>/synthetic), data, captions, out, device, first_row, rows, fit_rows,
twins, levels, tag, taps, fixed_tap, tokens, views, whole, block (rows a unit), batch (rows a teacher call), matched,
matched_families, matched_taps, lm, lm_adapter, lm_layers (empty: the quarter points of the depth), lm_suffix, lm_dtype,
t5, t5_dtype, text_batch, text_block (captions a text unit), text_store (fp16 / bf16 / fp32), max_tokens, source_repo,
source_revision, source_files (the pictures' pins, recorded), held_rows, max_units, threads, det, time_batches,
time_repeats, lm_class (the class that loads the language model; empty: ``text_side.choose_model_class``),
lm_load_options (a JSON object of ``from_pretrained`` keywords, for example {"attn_implementation": "eager"}),
lm_allow_fast_kernels, lm_parity_tol (the batched-against-alone tolerance of the text reads), lm_compare_base.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import sys
import time
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor

from .. import __version__
from ..config import in_notebook, parse
from ..determinism import mode as det_mode

EXPERIMENT = "response_screen"
VARIANTS = ("capture", "timing")
VIEWS = ("input_caption", "input_empty", "response_empty", "response_caption", "response_diff", "noisy_patch")
KINDS = ("caption", "empty", "other", "original", "paraphrase", "edit", "matched_empty")
WRITTEN = ("original", "paraphrase", "edit")
BRANCHES = WRITTEN + ("empty",)
TAPS = ("down_blocks.2.attentions.0", "down_blocks.2.attentions.1", "up_blocks.1.attentions.0",
        "up_blocks.1.attentions.1", "up_blocks.1.attentions.2", "mid_block")
FIXED_TAP = "up_blocks.1.attentions.1"
LEVELS = (45, 145, 245, 345, 445, 545, 645, 745, 845, 945, 350, 750)
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
EXAMPLE = "response_screen_example.json"
UNSTABLE = ("log.txt", "timings.json", "timings.jsonl")      # the files that differ from run to run
DEFAULTS = dict(variant="capture", teacher="", repo="stable-diffusion-v1-5/stable-diffusion-v1-5",
                revision="451f4fe16113bff5a5d2269ed5ad43b0592e9a14", tiny=0, data="", captions="", out="",
                device="cpu", first_row=1000, rows=2000, fit_rows=1000, twins=250,
                levels=",".join(str(x) for x in LEVELS), tag="response_screen", taps=",".join(TAPS),
                fixed_tap=FIXED_TAP, tokens=500_000, views=",".join(VIEWS), whole=1, block=100, batch=8, matched="",
                matched_families=24, matched_taps=f"{FIXED_TAP},mid_block", lm="", lm_adapter="", lm_layers="",
                lm_suffix=" In one line, the picture shows:", lm_dtype="fp32", t5="", t5_dtype="fp32", text_batch=16,
                text_block=512, text_store="fp16", max_tokens=512, source_repo="lmms-lab-encoder/COCO-Caption2017",
                source_revision="3bdd5827e243cc3084ac69a1111e69c3ab9193ff",
                source_files="data/val-00000-of-00002.parquet,data/val-00001-of-00002.parquet", max_units=0,
                threads=4, det="", time_batches="1,2,4,8", time_repeats=3, held_rows="", lm_class="",
                lm_load_options="", lm_allow_fast_kernels=0, lm_parity_tol=1e-3, lm_compare_base=0)
# the arguments that do not shape the stored files (a resumed job may change them)
NOT_SHAPING = ("out", "max_units", "threads", "device", "variant", "time_batches", "time_repeats", "det")


# ------------------------------------------------------------------ small helpers
def _ints(text: str, what: str) -> List[int]:
    try:
        out = [int(x) for x in str(text).split(",") if x.strip()]
    except ValueError:
        raise ValueError(f"{what} is a comma-separated list of whole numbers, not {text!r}") from None
    return out


def _names(text: str) -> List[str]:
    return [x.strip() for x in str(text).split(",") if x.strip()]


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(obj, path: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, indent=1)
        fh.write("\n")
    os.replace(tmp, path)


def _read_json(path: str):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _save(tensors: Dict[str, Tensor], path: str) -> None:
    """One shard through a side file and a rename (a stopped write never leaves a whole-looking file)."""
    from safetensors.torch import save_file
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    save_file({k: v.detach().cpu().contiguous() for k, v in tensors.items()}, tmp)
    os.replace(tmp, path)


def _version(name: str) -> Optional[str]:
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return None


def _card(device: torch.device) -> str:
    if device.type == "cuda" and torch.cuda.is_available():
        return torch.cuda.get_device_name(device)
    return f"cpu ({platform.processor() or platform.machine()})"


# ------------------------------------------------------------------ the matched screen's file
def words(text: str) -> List[str]:
    """The lower-case words of a text (letters, digits and apostrophes)."""
    return re.findall(r"[a-z0-9']+", str(text).lower())


def example_path() -> str:
    """The package's example file of the matched screen (four families of its own making)."""
    from importlib.resources import files
    return str(files("geolip.modular_diffusion.experiments").joinpath(EXAMPLE))


def load_matched(spec, families: Optional[int] = 24) -> dict:
    """The matched screen's file (a path or an already read dict), validated. It holds ``levels`` (steps), ``draws``,
    ``branches`` (exactly original, paraphrase, edit, empty), ``groups`` ({name: count}) and ``families``: each with an
    ``id``, a ``group``, a ``row`` and the three written prompts. ValueError naming the family when: the count is not
    ``families`` (None: any), two families share an id or a row, an edit does not use exactly the original's words (or
    repeats the original), a paraphrase repeats the original or the edit, a written prompt is empty, or the groups'
    counts are not as declared."""
    d = _read_json(spec) if isinstance(spec, (str, os.PathLike)) else dict(spec)
    for k in ("levels", "draws", "branches", "groups", "families"):
        if k not in d:
            raise ValueError(f"the matched file has no {k!r}")
    levels = [int(x) for x in d["levels"]]
    if not levels or len(set(levels)) != len(levels) or not all(0 <= x <= 999 for x in levels):
        raise ValueError(f"the matched file's levels are distinct steps in 0 .. 999, not {d['levels']}")
    if int(d["draws"]) < 1:
        raise ValueError("the matched file's draws is at least 1")
    if list(d["branches"]) != list(BRANCHES):
        raise ValueError(f"the matched file's branches are {list(BRANCHES)}, not {d['branches']}")
    fams = list(d["families"])
    if families is not None and len(fams) != int(families):
        raise ValueError(f"the matched file holds {len(fams)} families; {families} are expected (matched_families=)")
    seen_ids, seen_rows = {}, {}
    for f in fams:
        fid = str(f.get("id", ""))
        for k in ("id", "group", "row") + WRITTEN:
            if k not in f:
                raise ValueError(f"family {fid or '?'}: no {k!r}")
        if fid in seen_ids:
            raise ValueError(f"family {fid}: the id is used twice")
        seen_ids[fid] = True
        row = int(f["row"])
        if row in seen_rows:
            raise ValueError(f"family {fid}: row {row} is also family {seen_rows[row]}'s")
        seen_rows[row] = fid
        o, p, e = (str(f[k]) for k in WRITTEN)
        if not (words(o) and words(p) and words(e)):
            raise ValueError(f"family {fid}: a written prompt is empty")
        if Counter(words(e)) != Counter(words(o)):
            raise ValueError(f"family {fid}: the edit does not use exactly the original's words")
        if words(e) == words(o):
            raise ValueError(f"family {fid}: the edit repeats the original")
        if words(p) == words(o) or words(p) == words(e):
            raise ValueError(f"family {fid}: the paraphrase repeats the original or the edit")
    groups = {str(k): int(v) for k, v in dict(d["groups"]).items()}
    found = dict(Counter(str(f["group"]) for f in fams))
    if found != groups:
        bad = sorted(set(found) | set(groups), key=str)
        raise ValueError("the groups are not as declared: " + ", ".join(f"{g} {found.get(g, 0)} (declared "
                                                                       f"{groups.get(g, 0)})" for g in bad))
    d["levels"], d["draws"], d["families"] = levels, int(d["draws"]), fams
    return d


# ------------------------------------------------------------------ synthetic rows for the tiny teacher
COLORS = ("red", "blue", "green", "white", "black", "yellow")
THINGS = ("cat", "car", "chair", "kite", "bench", "clock")


def synthetic_rows(folder: str, teacher, first_row: int, rows: int, families: int, seed: int = 0) -> Tuple[str, str, str]:
    """Synthetic rows for the tiny teacher: latent shards of ``rows`` random latents of the teacher's size whose ids are
    the teacher's tokens of a caption "a <color> <thing> next to a <color> <thing>", the captions file, and a matched
    file of ``families`` families on the first rows (half of them "fit", half "final"; the edit exchanges the colors).
    Returns (data folder, captions file, matched file)."""
    from ..capture.data import shard_name, write_shard
    from ..capture.taps import seeded
    data = os.path.join(folder, "shards")
    os.makedirs(data, exist_ok=True)
    g = seeded(f"synthetic/{seed}")
    caps = []
    for _ in range(int(rows)):
        c1, c2 = torch.randperm(len(COLORS), generator=g)[:2].tolist()
        t1, t2 = torch.randperm(len(THINGS), generator=g)[:2].tolist()
        caps.append((COLORS[c1], THINGS[t1], COLORS[c2], THINGS[t2]))
    text = [f"a {a} {b} next to a {c} {d}" for a, b, c, d in caps]
    cfg = teacher.unet.config
    lat = torch.randn(int(rows), int(cfg.in_channels), int(cfg.sample_size), int(cfg.sample_size), generator=g)
    write_shard(os.path.join(data, shard_name(0)), lat, teacher.tokenize(text).cpu())
    _write_json({"shard_size": int(rows), "size": int(cfg.sample_size) * 8, "scale": 0.18215, "latent": "synthetic",
                 "seed": int(seed), "rows": int(rows), "shards": [shard_name(0)], "counts": [int(rows)]},
                os.path.join(data, "index.json"))
    cap_path = os.path.join(folder, "captions.jsonl")
    with open(cap_path, "w", encoding="utf-8", newline="\n") as fh:
        for i, c in enumerate(text):
            fh.write(json.dumps({"row": int(first_row) + i, "caption": c}) + "\n")
    fams = []
    for i in range(min(int(families), int(rows))):
        a, b, c, d = caps[i]
        fams.append({"id": f"F{i:02d}", "group": "fit" if i < (int(families) + 1) // 2 else "final",
                     "row": int(first_row) + i, "original": text[i],
                     "paraphrase": f"beside a {d} that is {c} there is a {b} that is {a}",
                     "edit": f"a {c} {b} next to a {a} {d}"})
    groups = dict(Counter(f["group"] for f in fams))
    m_path = os.path.join(folder, "matched.json")
    _write_json({"levels": [845, 545, 245], "draws": 2, "branches": list(BRANCHES), "groups": groups,
                 "families": fams}, m_path)
    return data, cap_path, m_path


# ------------------------------------------------------------------ the job
def main(argv=(), **overrides) -> dict:
    a = parse(DEFAULTS, argv, **overrides)
    if not a["out"]:
        raise ValueError("out= is required")
    if a["variant"] not in VARIANTS:
        raise ValueError(f"unknown variant {a['variant']!r}; known: {list(VARIANTS)}")
    for k in ("lm_dtype", "t5_dtype", "text_store"):
        if a[k] not in DTYPES:
            raise ValueError(f"{k} is one of {sorted(DTYPES)}, not {a[k]!r}")
    with det_mode(a["det"]) as det:
        return _switched(a, det)


def strict_float32() -> dict:
    """TF32 off for matrix products and for convolutions (cuDNN runs convolutions in TF32 by default, which keeps
    about ten bits of each operand's mantissa), float32 matrix products at their highest precision; -> the three
    values as read back AFTER setting them. They are left so when the job ends."""
    b = torch.backends
    b.cuda.matmul.allow_tf32 = False
    b.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    return {"cuda.matmul.allow_tf32": bool(b.cuda.matmul.allow_tf32), "cudnn.allow_tf32": bool(b.cudnn.allow_tf32),
            "float32_matmul_precision": torch.get_float32_matmul_precision()}


def _switched(a: dict, det) -> dict:
    """The job under ``strict_float32`` (set before any teacher pass and left set) with the convolution autotuner off
    (restored afterwards)."""
    b = torch.backends
    saved = b.cudnn.benchmark
    switches = strict_float32()
    if switches != {"cuda.matmul.allow_tf32": False, "cudnn.allow_tf32": False, "float32_matmul_precision": "highest"}:
        raise RuntimeError(f"the float32 switches did not hold: {switches}")
    b.cudnn.benchmark = False
    switches["cudnn.benchmark"] = bool(b.cudnn.benchmark)
    try:
        return _run(a, det, switches)
    finally:
        b.cudnn.benchmark = saved


class Job:
    """The job's plan: its rows, captions, halves, twins, levels, taps, positions, prompts, units and pass table, made
    from the arguments (and the teacher's module tree); the teacher and the text models are loaded when first needed."""

    def __init__(self, a: dict, log=print):
        self.a, self.log = a, log
        self.device = torch.device(a["device"])
        self.tag = str(a["tag"])
        self.out = str(a["out"])
        self.first_row, self.n_rows = int(a["first_row"]), int(a["rows"])
        self.fit_rows, self.twins = int(a["fit_rows"]), int(a["twins"])
        if self.n_rows < 2 or not 1 <= self.fit_rows < self.n_rows:
            raise ValueError("rows >= 2 and fit_rows in 1 .. rows - 1 (the fit half, then the read half)")
        if self.twins < 0 or self.twins > min(self.fit_rows, self.n_rows - self.fit_rows) or self.twins == 1:
            raise ValueError(f"twins (rows of each half read with another row's caption) is 0 or 2 .. "
                             f"{min(self.fit_rows, self.n_rows - self.fit_rows)}, not {self.twins}")
        self.levels = _ints(a["levels"], "levels")
        if not self.levels or len(set(self.levels)) != len(self.levels) or not all(0 <= t <= 999 for t in self.levels):
            raise ValueError(f"levels are distinct steps in 0 .. 999, not {a['levels']!r}")
        self.taps = _names(a["taps"])
        self.fixed_tap = str(a["fixed_tap"])
        self.matched_taps = _names(a["matched_taps"])
        if len(set(self.taps)) != len(self.taps):
            raise ValueError(f"taps names a module twice: {a['taps']!r}")
        if int(a["whole"]) and self.twins and self.fixed_tap not in self.taps:
            raise ValueError(f"fixed_tap {self.fixed_tap!r} must be one of taps= (or whole=0)")
        self.views = _names(a["views"])
        bad = [v for v in self.views if v not in VIEWS]
        if bad:
            raise ValueError(f"views are among {list(VIEWS)}, not {bad}")
        if int(a["block"]) < 1 or int(a["batch"]) < 1:
            raise ValueError("block and batch are at least 1")
        self.rows = list(range(self.first_row, self.first_row + self.n_rows))
        self.held_rows = _ints(a["held_rows"], "held_rows")
        self._teacher = None
        self._synthetic = None

    # ---------------------------------------------------------- inputs
    def teacher(self):
        if self._teacher is None:
            if self.a["tiny"]:
                from ..capture.teacher import tiny_teacher
                t = tiny_teacher(0).to(self.device, torch.float32)
                self.where = "tiny random teacher"
            else:
                from ..capture.teacher import find_snapshot, load_teacher
                self.where = self.a["teacher"] or find_snapshot(self.a["repo"], self.a["revision"] or None)
                t = load_teacher(self.where, device=self.device, dtype=torch.float32)
            check_float32(t)
            self._teacher = t
            self.log(f"teacher loaded: {self.where} on {self.device}, every tensor float32")
        return self._teacher

    def inputs(self) -> None:
        """The data, the captions, the matched file, the caption list, the halves' twins and the taps' grids."""
        a = self.a
        data, captions, matched = a["data"], a["captions"], a["matched"]
        if not data:
            if not a["tiny"]:
                raise ValueError("data= (a folder of latent shards) and captions= are required with the real teacher")
            data, captions, m = synthetic_rows(os.path.join(self.out, "synthetic"), self.teacher(), self.first_row,
                                               self.n_rows, int(a["matched_families"]))
            matched = matched or m
        if not captions:
            raise ValueError("captions= (a JSON-lines file of {\"row\", \"caption\"}) is required")
        from ..capture.data import rows_in_order
        self.x0, ids = rows_in_order(data, 0, self.n_rows)
        by_row = {}
        with open(captions, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    by_row[int(r["row"])] = str(r["caption"])
        missing = [r for r in self.rows if r not in by_row]
        if missing:
            raise ValueError(f"{captions} has no caption for rows {missing[:5]}{' ...' if len(missing) > 5 else ''}")
        self.caption_of = {r: by_row[r] for r in self.rows}
        tok = self.teacher().tokenize([self.caption_of[r] for r in self.rows]).cpu().long()
        wrong = (tok != ids).any(dim=1).nonzero().reshape(-1).tolist()
        if wrong:
            r = self.rows[wrong[0]]
            raise ValueError(f"the shards' ids of row {r} are not the teacher's tokens of its caption {self.caption_of[r]!r} "
                             f"({len(wrong)} rows differ): the shards and the captions file are not of the same rows")
        self.data, self.captions_file = data, captions
        # the matched screen
        self.matched = None
        if matched:
            m = load_matched(matched, int(a["matched_families"]))
            for f in m["families"]:
                if int(f["row"]) not in self.caption_of:
                    raise ValueError(f"family {f['id']}: row {f['row']} is outside the job's rows {self.rows[0]} .. "
                                     f"{self.rows[-1]}")
                if str(f["original"]) != self.caption_of[int(f["row"])]:
                    raise ValueError(f"family {f['id']}: the original is not the caption of row {f['row']} "
                                     f"({self.caption_of[int(f['row'])]!r})")
            self.matched = m
            self.matched_file = matched
        # the caption list: 0 the empty prompt, the rows' captions, the matched screen's paraphrases and edits
        self.texts: List[dict] = [{"index": 0, "text": "", "source": "empty"}]
        self.index_of_row = {}
        for r in self.rows:
            self.index_of_row[r] = len(self.texts)
            self.texts.append({"index": len(self.texts), "text": self.caption_of[r], "source": "row", "row": r})
        self.index_of_written: Dict[Tuple[int, str], int] = {}
        for k, f in enumerate(self.matched["families"] if self.matched else []):
            self.index_of_written[(k, "original")] = self.index_of_row[int(f["row"])]
            for p in ("paraphrase", "edit"):
                self.index_of_written[(k, p)] = len(self.texts)
                self.texts.append({"index": len(self.texts), "text": str(f[p]), "source": "matched",
                                   "family": str(f["id"]), "prompt": p})
        # twins and their derangements, one a half
        from ..capture.taps import derangement
        self.other_of: Dict[int, int] = {}
        self.derangements = {}
        if self.twins:
            for half, first in (("fit", self.first_row), ("read", self.first_row + self.fit_rows)):
                rows = list(range(first, first + self.twins))
                p = derangement(self.twins, f"{self.tag}/derangement/{half}")
                self.derangements[half] = [[rows[i], rows[p[i]]] for i in range(self.twins)]
                for i, r in enumerate(rows):
                    self.other_of[r] = rows[p[i]]
        # the taps' grids, from the module tree (checked against the recorded shapes at the first pass)
        from ..capture.taps import tap_grid, tap_modules
        unet = self.teacher().unet
        tap_modules(unet, sorted(set(self.taps) | set(self.matched_taps if self.matched else [])))
        self.grids = {name: tap_grid(unet, name) for name in sorted(set(self.taps) | set(self.matched_taps))}
        # K places a (row, level): ceil(tokens / (rows x levels)), clamped to each tap's own number of places
        self.k = math.ceil(int(a["tokens"]) / (self.n_rows * len(self.levels))) if self.views else 0
        self.k_of = {name: min(self.k, self.grids[name][0] * self.grids[name][1]) for name in self.taps}
        cfg = unet.config
        self.latent_shape = (int(cfg.in_channels), int(cfg.sample_size), int(cfg.sample_size))
        if tuple(self.x0.shape[1:]) != self.latent_shape:
            raise ValueError(f"the shards' latents are {tuple(self.x0.shape[1:])}; the teacher reads {self.latent_shape}")
        for name in self.taps:
            gh, gw, _ = self.grids[name]
            if self.latent_shape[1] % gh or self.latent_shape[2] % gw:
                raise ValueError(f"{name}'s grid {gh} x {gw} does not divide the latent {self.latent_shape[1:]}")

    def patch(self, name: str) -> Tuple[int, int]:
        """(ph, pw): the latent rows and columns under one token of a tap: token (y, x) covers latent rows
        y ph .. (y + 1) ph - 1 and columns x pw .. (x + 1) pw - 1, all channels."""
        gh, gw, _ = self.grids[name]
        return self.latent_shape[1] // gh, self.latent_shape[2] // gw

    # ---------------------------------------------------------- the plan
    def row_prompts(self, row: int) -> List[Tuple[str, int, int]]:
        """(kind, caption number, caption's row) of every prompt of a row, in batch order: caption, empty, other."""
        out = [("caption", self.index_of_row[row], row), ("empty", 0, -1)]
        if row in self.other_of:
            o = self.other_of[row]
            out.append(("other", self.index_of_row[o], o))
        return out

    def matched_prompts(self, k: int) -> List[Tuple[str, int, int]]:
        f = self.matched["families"][k]
        return [("original", self.index_of_written[(k, "original")], int(f["row"])),
                ("paraphrase", self.index_of_written[(k, "paraphrase")], -1),
                ("edit", self.index_of_written[(k, "edit")], -1),
                ("matched_empty", 0, -1)]

    def units(self) -> List[dict]:
        """Every unit in running order: the teacher's text states, the pass units (a level, a block of rows), the
        matched families, the language model's and T5's caption blocks."""
        a = self.a
        units = [{"name": "text_teacher", "kind": "text_teacher"}, {"name": "latents", "kind": "latents"}]
        blk = int(a["block"])
        for level in self.levels:
            for start in range(0, self.n_rows, blk):
                rows = self.rows[start:start + blk]
                units.append({"name": f"pass_t{level:03d}_r{rows[0]:05d}", "kind": "pass", "level": level,
                              "rows": rows})
        for k, f in enumerate(self.matched["families"] if self.matched else []):
            units.append({"name": f"matched_{k:03d}", "kind": "matched", "family": k})
        tb = int(a["text_block"])
        for kind, on in (("text_lm", a["lm"]), ("text_lm_base", a["lm"] and int(a["lm_compare_base"])),
                         ("text_t5", a["t5"])):
            if on:
                for s in range(0, len(self.texts), tb):
                    units.append({"name": f"{kind}_c{s:05d}", "kind": kind, "first": s,
                                  "n": min(tb, len(self.texts) - s)})
        return units

    def pass_table(self) -> Tensor:
        """int32 [P, 7] in the order the passes run: pass, row, level, kind, caption's row, family, draw."""
        rows = []
        for u in self.units():
            if u["kind"] == "pass":
                for r in u["rows"]:
                    for kind, _, cr in self.row_prompts(r):
                        rows.append([len(rows), r, u["level"], KINDS.index(kind), cr, -1, -1])
            elif u["kind"] == "matched":
                k = u["family"]
                f = self.matched["families"][k]
                for level in self.matched["levels"]:
                    for draw in range(self.matched["draws"]):
                        for kind, _, cr in self.matched_prompts(k):
                            rows.append([len(rows), int(f["row"]), level, KINDS.index(kind), cr, k, draw])
        return torch.tensor(rows, dtype=torch.int32).reshape(-1, 7)

    def expected_passes(self) -> Dict[str, int]:
        """The pass counts written out: rows x levels (caption) + rows x levels (empty) + 2 twins x levels (other) +
        families x matched levels x draws x 4."""
        L = len(self.levels)
        m = self.matched
        matched = len(m["families"]) * len(m["levels"]) * m["draws"] * len(BRANCHES) if m else 0
        out = {"caption": self.n_rows * L, "empty": self.n_rows * L, "other": 2 * self.twins * L, "matched": matched}
        out["total"] = sum(out.values())
        return out

    def expected_bytes(self) -> Dict[str, int]:
        """The stores' sizes at these settings (the numbers only, without the files' headers)."""
        c, h, w = self.latent_shape
        L, R, T2 = len(self.levels), self.n_rows, 2 * self.twins
        out = {"answers": (2 * R * L + T2 * L) * c * h * w * 2, "latents": R * c * h * w * 4}
        for name in self.taps:
            gh, gw, ch = self.grids[name]
            ph, pw = self.patch(name)
            per = sum(ch * 2 for v in self.views if v != "noisy_patch") + (c * ph * pw * 4 if "noisy_patch" in
                                                                            self.views else 0)
            out[f"reservoirs/{name}"] = R * L * self.k_of[name] * per
        if int(self.a["whole"]) and self.twins:
            gh, gw, ch = self.grids[self.fixed_tap]
            out["whole"] = 2 * T2 * L * gh * gw * ch * 2
        if self.matched:
            g = len(self.matched["families"]) * len(self.matched["levels"]) * self.matched["draws"]
            per = 4 * c * h * w * 4 + sum(8 * self.grids[t][0] * self.grids[t][1] * self.grids[t][2] * 4
                                          for t in self.matched_taps)
            out["matched"] = g * per
        d = self.teacher().context_dim
        out["text_teacher"] = len(self.texts) * 77 * d * 2
        return out

    # ---------------------------------------------------------- the noise
    def noised(self, row: int, level: int, tag: Optional[str] = None) -> Tensor:
        """float32 [1, C, h, w] on the CPU: z_t of a row at a level from its own seeded noise draw."""
        from ..capture.taps import seeded
        x0 = self.x0[row - self.first_row]
        if tag is None:
            return rebuild_z_t(x0, row, level, self.tag, self.teacher().alphas_cumprod)
        noise = torch.randn((1,) + self.latent_shape, generator=seeded(tag), dtype=torch.float32)
        return self.teacher().process.noised(x0.unsqueeze(0).float(), noise, int(level)).float()


def check_float32(teacher) -> None:
    """ValueError unless every tensor of the teacher's U-Net and text encoder is float32 (the precision rule)."""
    for what, m in (("U-Net", teacher.unet), ("text encoder", teacher.text_encoder)):
        bad = sorted({str(p.dtype) for p in list(m.parameters()) + list(m.buffers())
                      if p.is_floating_point() and p.dtype != torch.float32})
        if bad:
            raise ValueError(f"the teacher's {what} holds {bad} tensors; the response screen runs the teacher in "
                             f"float32 only (load it with dtype=torch.float32)")
    if teacher.dtype != torch.float32:
        raise ValueError(f"the teacher's states are {teacher.dtype}; float32 only")


@torch.no_grad()
def teacher_call(teacher, z: Tensor, level: int, states: Tensor, taps: Sequence[str]):
    """(eps float32 [B, 4, h, w], the recording of ``taps``): one batch call of the teacher in float32 with autocast off,
    every input on the teacher's device."""
    from ..capture.taps import record
    dev = teacher.device
    t = teacher.process.fed(z.shape[0], int(level), dev)
    with torch.autocast(device_type=dev.type, enabled=False):
        with record(teacher.unet, list(taps)) as rec:
            eps = teacher.predict(z.to(dev, torch.float32), t, states.to(dev, torch.float32))
    if eps.dtype != torch.float32 or not bool(torch.isfinite(eps).all()):
        raise RuntimeError(f"the teacher's answer is {eps.dtype} or not finite")
    return eps, rec


def noisy_patches(z: Tensor, ys: Tensor, xs: Tensor, ph: int, pw: int) -> Tensor:
    """float32 [k, C ph pw]: for each token (y, x), the numbers of z_t [C, H, W] under it: rows y ph .. (y + 1) ph - 1,
    columns x pw .. (x + 1) pw - 1, all channels, flattened in the order (channel, row, column)."""
    c = z.shape[0]
    grid = z.float().reshape(c, z.shape[1] // ph, ph, z.shape[2] // pw, pw).permute(1, 3, 0, 2, 4)   # [h, w, C, ph, pw]
    return grid[ys.long(), xs.long()].reshape(len(ys), c * ph * pw).clone()


# ------------------------------------------------------------------ the units
def _pass_unit(job: Job, unit: dict, states: Tensor) -> Dict[str, Dict[str, Tensor]]:
    """The stores' shards of one pass unit (one level, a block of rows). Every difference is taken in float32 between
    rows of the same batch call, then cast."""
    from ..capture.taps import reservoir_positions
    a = job.a
    teacher = job.teacher()
    level = int(unit["level"])
    whole = bool(int(a["whole"])) and job.twins > 0
    acc: Dict[str, Dict[str, List[Tensor]]] = {"answers": {}}
    for name in job.taps:
        acc[f"reservoirs/{name}"] = {}
    if whole:
        acc["whole"] = {}

    def put(store: str, key: str, x: Tensor) -> None:
        acc[store].setdefault(key, []).append(x.detach().cpu())

    rows = unit["rows"]
    for s in range(0, len(rows), int(a["batch"])):
        sub = rows[s:s + int(a["batch"])]
        layout, zs, ci, z_of = [], [], [], {}
        for r in sub:
            z = job.noised(r, level)
            z_of[r] = z
            for kind, c, cr in job.row_prompts(r):
                layout.append((r, kind, cr))
                zs.append(z)
                ci.append(c)
        eps, rec = teacher_call(teacher, torch.cat(zs), level, states[ci], job.taps)
        at = {}
        for i, (r, kind, cr) in enumerate(layout):
            at[(r, kind)] = (i, cr)
        for r in sub:
            ic, ie = at[(r, "caption")][0], at[(r, "empty")][0]
            put("answers", "index", torch.tensor([[r, level]], dtype=torch.int32))
            put("answers", "empty", eps[ie:ie + 1].half())
            put("answers", "caption", (eps[ic:ic + 1] - eps[ie:ie + 1]).half())
            if (r, "other") in at:
                io, cr = at[(r, "other")]
                put("answers", "other_index", torch.tensor([[r, level, cr]], dtype=torch.int32))
                put("answers", "other", (eps[io:io + 1] - eps[ie:ie + 1]).half())
        for name in job.taps:
            x_in, x_out = rec[name]
            gh, gw, ch = job.grids[name]
            if tuple(x_in.shape[1:]) != (gh * gw, ch) or x_out.shape != x_in.shape:
                raise RuntimeError(f"{name} recorded {tuple(x_in.shape)} in and {tuple(x_out.shape)} out; its grid "
                                   f"implies [B, {gh * gw}, {ch}]")
            d = x_out - x_in
            store = f"reservoirs/{name}"
            for r in sub:
                ic, ie = at[(r, "caption")][0], at[(r, "empty")][0]
                if job.views:
                    pos = reservoir_positions(f"{job.tag}/positions", r, level, gh * gw, job.k_of[name])
                    ys, xs = pos // gw, pos % gw
                    idx = torch.stack([torch.full_like(pos, r), torch.full_like(pos, level), ys, xs], 1)
                    put(store, "index", idx.to(torch.int32))
                    p = pos.to(d.device)
                    if "input_caption" in job.views:
                        put(store, "input_caption", x_in[ic, p].half())
                    if "input_empty" in job.views:
                        put(store, "input_empty", x_in[ie, p].half())
                    if "response_empty" in job.views:
                        put(store, "response_empty", d[ie, p].half())
                    if "response_caption" in job.views:
                        put(store, "response_caption", d[ic, p].half())
                    if "response_diff" in job.views:
                        put(store, "response_diff", (d[ic, p] - d[ie, p]).half())
                    if "noisy_patch" in job.views:
                        put(store, "noisy_patch", noisy_patches(z_of[r][0], ys, xs, *job.patch(name)))
                if whole and name == job.fixed_tap and (r, "other") in at:
                    io, cr = at[(r, "other")]
                    put("whole", "index", torch.tensor([[r, level, cr]], dtype=torch.int32))
                    put("whole", "caption", (d[ic:ic + 1] - d[ie:ie + 1]).half())
                    put("whole", "other", (d[io:io + 1] - d[ie:ie + 1]).half())
        del eps, rec
    out = {}
    for store, keys in acc.items():
        if keys:
            out[store] = {k: torch.cat(v) for k, v in keys.items()}
    return out


def _matched_unit(job: Job, unit: dict, states: Tensor) -> Dict[str, Dict[str, Tensor]]:
    """One family of the matched screen, float32: for each of its levels and draws, the four prompts in one batch
    call on the same z_t."""
    teacher = job.teacher()
    k = int(unit["family"])
    f = job.matched["families"][k]
    row = int(f["row"])
    acc: Dict[str, List[Tensor]] = {}

    def put(key: str, x: Tensor) -> None:
        acc.setdefault(key, []).append(x.detach().float().cpu())

    prompts = job.matched_prompts(k)
    for level in job.matched["levels"]:
        for draw in range(job.matched["draws"]):
            z = job.noised(row, level, tag=f"{job.tag}/matched/{f['id']}/{level}/{draw}")
            eps, rec = teacher_call(teacher, z.expand(len(prompts), -1, -1, -1).contiguous(), level,
                                    states[[c for _, c, _ in prompts]], job.matched_taps)
            ie = len(prompts) - 1
            acc.setdefault("index", []).append(torch.tensor([[k, level, draw]], dtype=torch.int32))
            put("eps.empty", eps[ie:ie + 1])
            for i, p in enumerate(WRITTEN):
                put(f"eps.diff.{p}", eps[i:i + 1] - eps[ie:ie + 1])
            for name in job.matched_taps:
                x_in, x_out = rec[name]
                d = x_out - x_in
                put(f"{name}.input_empty", x_in[ie:ie + 1])
                put(f"{name}.response_empty", d[ie:ie + 1])
                for i, p in enumerate(WRITTEN):
                    put(f"{name}.input_diff.{p}", x_in[i:i + 1] - x_in[ie:ie + 1])
                    put(f"{name}.response_diff.{p}", d[i:i + 1] - d[ie:ie + 1])
    return {"matched": {key: torch.cat(v) for key, v in acc.items()}}


def check_finite(shards: Dict[str, Dict[str, Tensor]], unit: str) -> None:
    """Once a shard, on the CPU, after the cast: ValueError naming the store, the unit and the view when a stored
    tensor holds a value that is not finite (a float16 overflow must not pass silently)."""
    for store, tensors in shards.items():
        for key, v in tensors.items():
            if v.is_floating_point() and not bool(torch.isfinite(v.cpu()).all()):
                raise ValueError(f"store {store}, unit {unit}, view {key}: a value is not finite after the cast to "
                                 f"{str(v.dtype).replace('torch.', '')} (it overflows the stored precision)")


def _cast_text(t: Dict[str, Tensor], dtype: torch.dtype, what: str) -> Dict[str, Tensor]:
    out = {}
    for k, v in t.items():
        if v.is_floating_point():
            v = v.to(dtype)
            if not bool(torch.isfinite(v).all()):
                raise ValueError(f"{what}: {k} is not finite in {dtype} (text_store=fp32 or bf16 keeps it)")
        out[k] = v
    return out


def _text_unit(job: Job, unit: dict, models: dict, teacher_text_states: dict) -> Dict[str, Dict[str, Tensor]]:
    from ..capture import text_side
    a = job.a
    store_dtype = DTYPES[a["text_store"]]
    if unit["kind"] == "text_teacher":
        t = teacher_text_states
        return {"text_teacher": _cast_text({"ids": t["ids"], "states": t["states"],
                                            "eot": t["eot"].to(torch.int32)}, store_dtype, "teacher text states")}
    caps = [x["text"] for x in job.texts[unit["first"]:unit["first"] + unit["n"]]]
    model, tok, info = models[unit["kind"]]
    # the batch-against-alone check runs once a model: on the job's first block of that model (so a continued job
    # writes the same files as an unstopped one)
    first = int(unit["first"]) == 0
    if unit["kind"] in ("text_lm", "text_lm_base"):
        layers = _ints(a["lm_layers"], "lm_layers") or None
        packed, rinfo = text_side.lm_read(model, tok, caps, layers, a["lm_suffix"], int(a["text_batch"]),
                                          max_tokens=int(a["max_tokens"]), parity_tol=float(a["lm_parity_tol"]),
                                          check_alone=first)
    else:
        packed, rinfo = text_side.t5_read(model, tok, caps, int(a["text_batch"]), max_tokens=int(a["max_tokens"]),
                                          parity_tol=float(a["lm_parity_tol"]), check_alone=first)
    rinfo["batch_against_alone_checked_here"] = first
    models.setdefault("read_info", {})[unit["kind"]] = rinfo
    return {unit["kind"]: _cast_text(packed, store_dtype, unit["kind"])}


def _rows_of(store: str, tensors: Dict[str, Tensor]) -> Dict[str, int]:
    out = {"rows": int(tensors["index"].shape[0]) if "index" in tensors else int(tensors["lengths"].shape[0])
           if "lengths" in tensors else int(tensors["states"].shape[0])}
    if "other_index" in tensors:
        out["other_rows"] = int(tensors["other_index"].shape[0])
    return out


# ------------------------------------------------------------------ running
def _run(a: dict, det, switches: dict) -> dict:
    out = a["out"]
    os.makedirs(out, exist_ok=True)
    log_path = os.path.join(out, "log.txt")

    def log(line: str) -> None:
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(line + "\n")

    torch.set_num_threads(int(a["threads"]))
    t0 = time.time()
    job = Job(a, log)
    job.inputs()
    if a["variant"] == "timing":
        return _timing(a, job, log, t0)
    return _capture(a, job, det, switches, log, t0)


def _settings(a: dict) -> dict:
    return {k: a[k] for k in sorted(a) if k not in NOT_SHAPING}


def _models(job: Job, kind: str, models: dict) -> None:
    from ..capture import text_side
    a = job.a
    if kind in models:
        return
    if kind in ("text_lm", "text_lm_base"):
        options = json.loads(a["lm_load_options"]) if str(a["lm_load_options"]).strip() else {}
        if not isinstance(options, dict):
            raise ValueError(f"lm_load_options is a JSON object of from_pretrained keywords, not {a['lm_load_options']!r}")
        # the unmerged base (the comparator) is read by the class the merged model was loaded with
        cls = text_side.choose_model_class(a["lm"], a["lm_adapter"], a["lm_class"])
        if kind == "text_lm_base" and "text_lm" in models:
            del models["text_lm"]                       # the merged model is freed before the base is loaded
            import gc
            gc.collect()
            if job.device.type == "cuda":
                torch.cuda.empty_cache()
        adapter = a["lm_adapter"] if kind == "text_lm" else ""
        models[kind] = text_side.load_causal_lm(a["lm"], adapter, job.device, DTYPES[a["lm_dtype"]], job.log,
                                                model_class=cls, allow_fast_kernels=bool(int(a["lm_allow_fast_kernels"])),
                                                **options)
    else:
        models[kind] = text_side.load_t5_encoder(a["t5"], job.device, DTYPES[a["t5_dtype"]], job.log)


def _capture(a: dict, job: Job, det, switches: dict, log, t0: float) -> dict:
    from ..capture import text_side
    out = a["out"]
    settings_path = os.path.join(out, "settings.json")
    settings = _settings(a)
    if os.path.exists(settings_path):
        old = _read_json(settings_path)
        if old != settings:
            diff = sorted(k for k in set(old) | set(settings) if old.get(k) != settings.get(k))
            raise ValueError(f"{out} holds a job made with other settings ({', '.join(diff)}); continue it with the "
                             f"same arguments, or choose another out=")
    else:
        _write_json(settings, settings_path)
    units = job.units()
    table = job.pass_table()
    want = job.expected_passes()
    if table.shape[0] != want["total"]:
        raise RuntimeError(f"the pass table holds {table.shape[0]} passes; written out the count is {want}")
    size = job.expected_bytes()
    log(f"RESPONSE SCREEN: teacher {job.where}; device {_card(job.device)}; torch {torch.__version__}; package "
        f"{__version__}; teacher in float32, TF32 off")
    log(f"job size: {len(units)} units; passes {want['total']:,} (caption {want['caption']:,} + empty {want['empty']:,}"
        f" + other {want['other']:,} + matched {want['matched']:,}); K = {job.k} places a (row, level), clamped to "
        f"each tap's places (" + ", ".join(f"{t} {k}" for t, k in job.k_of.items()) + "); stores about "
        f"{sum(size.values()) / 1e9:.2f} GB (" + ", ".join(f"{k} {v / 1e9:.3g}" for k, v in size.items()) + ")")
    parts_dir = os.path.join(out, "parts")
    os.makedirs(parts_dir, exist_ok=True)
    with open(os.path.join(out, "captions.jsonl"), "w", encoding="utf-8", newline="\n") as fh:
        for x in job.texts:
            fh.write(json.dumps(x, ensure_ascii=False) + "\n")
    _save({"passes": table}, os.path.join(out, "passes.safetensors"))
    teacher = job.teacher()
    tt = text_side.teacher_text(teacher, [x["text"] for x in job.texts], batch=int(a["text_batch"]))
    states = tt["states"]                                   # float32, the states every pass is given
    models: dict = {}
    ran, done_passes, seconds, newly = [], 0, {}, 0
    passes_of = {}
    for u in units:
        if u["kind"] == "pass":
            passes_of[u["name"]] = sum(len(job.row_prompts(r)) for r in u["rows"])
        elif u["kind"] == "matched":
            passes_of[u["name"]] = len(job.matched["levels"]) * job.matched["draws"] * len(BRANCHES)
        else:
            passes_of[u["name"]] = 0
    total_passes = sum(passes_of.values())
    stopped = False
    for i, u in enumerate(units):
        marker = os.path.join(parts_dir, u["name"] + ".json")
        if os.path.exists(marker):
            done_passes += passes_of[u["name"]]
            continue
        if int(a["max_units"]) and newly >= int(a["max_units"]):
            stopped = True
            break
        u0 = time.time()
        if u["kind"] == "pass":
            shards = _pass_unit(job, u, states)
        elif u["kind"] == "matched":
            shards = _matched_unit(job, u, states)
        elif u["kind"] == "latents":
            shards = {"latents": {"index": torch.tensor(job.rows, dtype=torch.int32),
                                  "x0": job.x0.float().contiguous()}}
        else:
            if u["kind"] in ("text_lm", "text_lm_base", "text_t5"):
                _models(job, u["kind"], models)
            shards = _text_unit(job, u, models, tt)
        check_finite(shards, u["name"])
        files = []
        for store, tensors in shards.items():
            rel = f"{store}/{u['name']}.safetensors"
            path = os.path.join(out, *rel.split("/"))
            _save(tensors, path)
            files.append(dict({"store": store, "path": rel, "sha256": sha256(path), "bytes": os.path.getsize(path)},
                              **_rows_of(store, tensors)))
        info = {}
        if u["kind"] in ("text_lm", "text_lm_base", "text_t5"):
            info = {"load": {k: v for k, v in models[u["kind"]][2].items()},
                    "read": models.get("read_info", {}).get(u["kind"], {})}
        _write_json({"unit": u["name"], "kind": u["kind"], "files": files, "info": info}, marker)
        took = time.time() - u0
        seconds[u["name"]] = took
        with open(os.path.join(out, "timings.jsonl"), "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps({"unit": u["name"], "seconds": took, "passes": passes_of[u["name"]],
                                 "card": _card(job.device)}) + "\n")
        ran.append(u["name"])
        newly += 1
        done_passes += passes_of[u["name"]]
        log(_progress(u["name"], i + 1, len(units), done_passes, total_passes, seconds, passes_of, t0))
    if stopped:
        log(f"stopped after {newly} units (max_units); the same call continues the job")
        return {"experiment": EXPERIMENT, "stopped": True, "ran": ran}
    manifest = _manifest(a, job, units, table, want, switches, det)
    _write_json(manifest, os.path.join(out, "manifest.json"))
    _timings(out, t0)
    log(f"manifest written: {len(manifest['files'])} files, {manifest['bytes'] / 1e9:.3f} GB")
    log("done")
    manifest["ran"] = ran
    return manifest


def _progress(name: str, done: int, total: int, passes: int, all_passes: int, seconds: Dict[str, float],
              passes_of: Dict[str, int], t0: float) -> str:
    spent = (time.time() - t0) / 60
    timed = [(seconds[n], passes_of[n]) for n in seconds if passes_of[n] > 0]
    if timed and sum(p for _, p in timed) > 0:
        rate = sum(s for s, _ in timed) / sum(p for _, p in timed)
        tail = f"about {(all_passes - passes) * rate / 60:.1f} min of passes left ({1 / rate:.1f} passes a second)"
    else:
        tail = "time left not known yet"
    return (f"unit {name}: {done}/{total} units; passes {passes:,}/{all_passes:,}; {spent:.1f} min spent; {tail}")


def _timings(out: str, t0: float) -> None:
    rows = []
    path = os.path.join(out, "timings.jsonl")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            rows = [json.loads(x) for x in fh if x.strip()]
    sec = sum(r["seconds"] for r in rows)
    passes = sum(r["passes"] for r in rows)
    _write_json({"units": rows, "seconds": sec, "passes": passes,
                 "passes_a_second": passes / sec if sec > 0 else None, "this_session_seconds": time.time() - t0},
                os.path.join(out, "timings.json"))


def _manifest(a: dict, job: Job, units: List[dict], table: Tensor, want: Dict[str, int], switches: dict, det) -> dict:
    out = a["out"]
    stores: Dict[str, dict] = {}
    unit_info = {}
    for u in units:
        part = _read_json(os.path.join(out, "parts", u["name"] + ".json"))
        if part.get("info"):
            unit_info[u["name"]] = part["info"]
        for f in part["files"]:
            s = stores.setdefault(f["store"], {"shards": [], "counts": [], "other_counts": []})
            s["shards"].append(os.path.basename(f["path"]))
            s["counts"].append(int(f["rows"]))
            s["other_counts"].append(int(f.get("other_rows", 0)))
            s.setdefault("files", []).append(f)
    files = []
    for store, s in stores.items():
        index = {"store": store, "shards": s["shards"], "counts": s["counts"], "rows": sum(s["counts"])}
        if any(s["other_counts"]):
            index["other_counts"] = s["other_counts"]
            index["other_rows"] = sum(s["other_counts"])
        path = os.path.join(out, *store.split("/"), "index.json")
        _write_json(index, path)
        files += [{"path": f["path"], "sha256": f["sha256"], "bytes": f["bytes"]} for f in s["files"]]
        files.append({"path": f"{store}/index.json", "sha256": sha256(path), "bytes": os.path.getsize(path)})
    for rel in ("captions.jsonl", "passes.safetensors", "settings.json"):
        p = os.path.join(out, rel)
        files.append({"path": rel, "sha256": sha256(p), "bytes": os.path.getsize(p)})
    files.sort(key=lambda f: f["path"])
    kinds = Counter(KINDS[int(k)] for k in table[:, 3].tolist())
    cards = set()
    tpath = os.path.join(out, "timings.jsonl")
    if os.path.exists(tpath):
        with open(tpath, encoding="utf-8") as fh:
            cards = {json.loads(x).get("card") for x in fh if x.strip()}
    teacher = job.teacher()
    m = job.matched
    manifest = {
        "experiment": EXPERIMENT, "version": __version__,
        "args": {k: a[k] for k in sorted(a) if k not in ("out", "max_units")},
        "pins": {"teacher": {"folder": job.where, "repo": a["repo"], "revision": a["revision"]},
                 "pictures": {"repo": a["source_repo"], "revision": a["source_revision"],
                              "files": _names(a["source_files"]), "rows": [job.rows[0], job.rows[-1]],
                              "data": _rel(job.data, out), "captions": _rel(job.captions_file, out)},
                 "language_model": {"base": a["lm"], "adapter": a["lm_adapter"]}, "t5": a["t5"],
                 "matched": _rel(getattr(job, "matched_file", ""), out)},
        "conventions": {"steps": "t = 0 .. 999, larger is noisier", "noised": "z_t = sqrt(a_t) x0 + sqrt(1 - a_t) noise",
                        "noise": f"one draw a (row, level): a CPU generator seeded by crc32('{job.tag}/<row>/<level>'), "
                                 "float32", "matched_noise": f"crc32('{job.tag}/matched/<family id>/<level>/<draw>')",
                        "positions": f"crc32('{job.tag}/positions/<grid places>/<row>/<level>'), without replacement, "
                                     "sorted", "response": "d = out - in, token by token; token p = y W + x",
                        "differences": "computed in float32 between rows of one batch call, then cast"},
        "halves": {"fit": [job.rows[0], job.rows[job.fit_rows - 1]], "read": [job.rows[job.fit_rows], job.rows[-1]]},
        "levels": job.levels, "twins_a_half": job.twins, "derangements": job.derangements,
        "schedule": schedule_record(teacher),
        "z_t_checks": z_t_checks(job),
        "held_rows": job.held_rows,
        "switches": switches,
        "taps": {name: dict({"grid": list(job.grids[name][:2]), "places": job.grids[name][0] * job.grids[name][1],
                             "channels": job.grids[name][2]},
                            **({"k": job.k_of[name], "patch": list(job.patch(name)),
                                "patch_rule": f"token (y, x) covers latent rows y*{job.patch(name)[0]} .. "
                                              f"(y+1)*{job.patch(name)[0]}-1 and columns x*{job.patch(name)[1]} .. "
                                              f"(x+1)*{job.patch(name)[1]}-1, all {job.latent_shape[0]} channels, "
                                              f"flattened (channel, row, column)"} if name in job.taps else {}))
                 for name in sorted(set(job.taps) | set(job.matched_taps if m else []))},
        "fixed_tap": job.fixed_tap, "k": job.k, "views": job.views,
        "latents": "latents/: index int32 [rows] (the source's row), x0 float32 [rows, C, h, w], the clean latents every "
                   "z_t is made from",
        "matched": ({"families": [{"id": f["id"], "group": f["group"], "row": int(f["row"])} for f in m["families"]],
                     "levels": m["levels"], "draws": m["draws"], "taps": job.matched_taps} if m else None),
        "captions": {"count": len(job.texts), "rows": job.n_rows, "written": len(job.texts) - 1 - job.n_rows},
        "kinds": list(KINDS), "pass_table": "passes.safetensors: pass, row, level, kind, caption row, family, draw",
        "passes": {"written_out": want, "by_kind": {k: int(kinds.get(k, 0)) for k in KINDS},
                   "total": int(table.shape[0])},
        "stores": {s: {"shards": len(v["shards"]), "rows": sum(v["counts"]),
                       "other_rows": sum(v["other_counts"])} for s, v in stores.items()},
        "text": unit_info,
        "lm_suffix": next(({"text": v["read"].get("suffix"), "ids": v["read"].get("suffix_ids"),
                            "tokens": v["read"].get("suffix_tokens"), "strings": v["read"].get("suffix_strings")}
                           for k, v in unit_info.items() if k.startswith("text_lm_c")), None),
        "environment": {"python": sys.version.split()[0], "torch": torch.__version__,
                        "diffusers": _version("diffusers"), "transformers": _version("transformers"),
                        "cards": sorted(c for c in cards if c), "switches": switches,
                        "teacher_dtype": str(teacher.dtype).replace("torch.", "")},
        "files": files, "bytes": sum(f["bytes"] for f in files),
        "not_byte_stable": list(UNSTABLE),
    }
    det.record(manifest)
    return manifest


def schedule_record(teacher) -> dict:
    """The teacher's noise schedule as pins: its settings and the sha256 of its float64 alphas_cumprod."""
    from ..capture.schedule import BETA_END, BETA_START, STEPS
    a = teacher.alphas_cumprod.double().cpu().contiguous()
    return {"beta_schedule": "scaled_linear", "beta_start": BETA_START, "beta_end": BETA_END, "steps": STEPS,
            "formula": "betas = (sqrt(beta_start) + (sqrt(beta_end) - sqrt(beta_start)) t / (steps - 1))^2 for t = 0 .. "
                       "steps - 1, float64; alphas_cumprod = cumprod(1 - betas); z_t = sqrt(a_t) x0 + sqrt(1 - a_t) "
                       "noise with sqrt(a_t) and sqrt(1 - a_t) cast to float32 before the products",
            "prediction": teacher.kind, "alphas_cumprod_float64_sha256": hashlib.sha256(a.numpy().tobytes()).hexdigest()}


def z_t_checks(job: "Job") -> List[dict]:
    """The sha256 of the float32 bytes of z_t for the first, a middle and the last (row, level) pairs: a later reader
    that rebuilds z_t from the stored clean latents and the noise rule must find the same digests."""
    pairs = [(job.rows[0], job.levels[0]), (job.rows[len(job.rows) // 2], job.levels[len(job.levels) // 2]),
             (job.rows[-1], job.levels[-1])]
    return [{"row": r, "level": t, "z_t_float32_sha256":
             hashlib.sha256(job.noised(r, t).contiguous().numpy().tobytes()).hexdigest()} for r, t in pairs]


def rebuild_z_t(x0: Tensor, row: int, level: int, tag: str, alphas_cumprod: Tensor) -> Tensor:
    """z_t of a (row, level) from a stored clean latent x0 [C, h, w] and the noise rule: one float32 draw from a CPU
    generator seeded by crc32("<tag>/<row>/<level>"), z_t = sqrt(a_t) x0 + sqrt(1 - a_t) noise (``capture.schedule``)."""
    from ..capture.schedule import add_noise
    from ..capture.taps import seeded
    g = seeded(f"{tag}/{int(row)}/{int(level)}")
    noise = torch.randn((1,) + tuple(x0.shape), generator=g, dtype=torch.float32)
    return add_noise(x0.unsqueeze(0).float(), noise, torch.tensor([int(level)]), alphas_cumprod.double()).float()


def _rel(path: str, out: str) -> str:
    """A path inside the job folder written relative to it (so the manifest does not depend on where the folder is)."""
    if not path:
        return ""
    p, o = os.path.abspath(path), os.path.abspath(out)
    try:
        inside = os.path.commonpath([p, o]) == o
    except ValueError:                                  # another drive
        inside = False
    return os.path.relpath(p, o).replace(os.sep, "/") if inside else str(path)


def verify(out: str) -> List[str]:
    """Every file of a finished job's manifest checked against its recorded sha256 and size: the faults found (an
    empty list when all hold)."""
    m = _read_json(os.path.join(out, "manifest.json"))
    faults = []
    for f in m["files"]:
        p = os.path.join(out, *f["path"].split("/"))
        if not os.path.exists(p):
            faults.append(f"{f['path']}: missing")
        elif os.path.getsize(p) != f["bytes"] or sha256(p) != f["sha256"]:
            faults.append(f"{f['path']}: changed")
    return faults


# ------------------------------------------------------------------ the timing variant
def _seconds(fn, repeats: int, cuda: bool) -> float:
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    fn()
    sync()
    total = 0.0
    for _ in range(int(repeats)):
        sync()
        s0 = time.perf_counter()
        fn()
        sync()
        total += time.perf_counter() - s0
    return total / int(repeats)


def _timing(a: dict, job: Job, log, t0: float) -> dict:
    from ..capture import text_side
    teacher = job.teacher()
    cuda = job.device.type == "cuda"
    reps = max(1, int(a["time_repeats"]))
    states = text_side.teacher_text(teacher, ["a photo", ""])["states"]
    want = job.expected_passes()
    rows = {}
    L = len(job.levels)
    twin_rows = 2 * job.twins                       # rows read with three prompts (caption, empty, other)
    plain_rows = job.n_rows - twin_rows
    matched_calls = want["matched"] // len(BRANCHES)
    for b in _ints(a["time_batches"], "time_batches"):
        z1 = torch.cat([job.noised(job.rows[i % job.n_rows], job.levels[0]) for i in range(b)])
        calls = {2: (z1.repeat_interleave(2, 0), states.repeat(b, 1, 1))}
        if job.twins:
            calls[3] = (z1.repeat_interleave(3, 0), torch.cat([states, states[:1]]).repeat(b, 1, 1))
        sec = {}
        try:
            for prompts, (z, st) in calls.items():
                def one(z=z, st=st):
                    eps, rec = teacher_call(teacher, z, job.levels[0], st, job.taps)
                    return eps.sum().item()
                sec[prompts] = _seconds(one, reps, cuda)
        except torch.cuda.OutOfMemoryError:
            if cuda:
                torch.cuda.empty_cache()
            if 2 not in sec:
                log(f"teacher with the hooks, {b} rows a call: out of the card's memory; no larger batch is tried")
                break
        fits_three = (3 in sec) or not job.twins
        # the capture's seconds: its plain rows in two-prompt calls, its twin rows in three-prompt calls, the matched
        # screen in four-prompt calls of one row (counted at the two-prompt rate a pass)
        s2 = sec[2] / (2 * b)
        s3 = sec[3] / (3 * b) if 3 in sec else float("nan")
        total = (plain_rows * L * 2 * s2 + (twin_rows * L * 3 * s3 if job.twins else 0.0) + matched_calls * 4 * s2)
        rows[str(b)] = {"rows": b, "passes": 2 * b, "seconds": sec[2], "passes_a_second": 2 * b / sec[2],
                        "seconds_three_prompts": sec.get(3), "fits_three_prompts": bool(fits_three),
                        "capture_minutes": total / 60 if fits_three else float("nan")}
        log(f"teacher with the hooks, {b} rows a call: two prompts {sec[2]:.4g} s ({2 * b / sec[2]:.1f} passes a second)"
            + (f"; three prompts {sec[3]:.4g} s" if 3 in sec else ("; three prompts: out of the card's memory"
                                                                    if job.twins else ""))
            + f"; the capture in about {rows[str(b)]['capture_minutes']:.1f} min")
        if not fits_three:
            break
    # the text reads as steady batched work (blocks of text_block captions, each with its one repeat check), and the
    # one-off batch-against-alone check apart, counted once a model
    block = int(a["text_block"])
    caps = [x["text"] for x in job.texts[1:1 + block]] or [""]
    n_blocks = math.ceil(len(job.texts) / block)
    text = {}
    tol = float(a["lm_parity_tol"])
    for kind, on in (("text_lm", a["lm"]), ("text_t5", a["t5"])):
        if not on:
            continue
        models: dict = {}
        _models(job, kind, models)
        model, tok, info = models[kind]
        if kind == "text_lm":
            def read(check, cs, model=model, tok=tok):
                return text_side.lm_read(model, tok, cs, _ints(a["lm_layers"], "lm_layers") or None, a["lm_suffix"],
                                         int(a["text_batch"]), max_tokens=int(a["max_tokens"]), parity_tol=tol,
                                         check_alone=check)
        else:
            def read(check, cs, model=model, tok=tok):
                return text_side.t5_read(model, tok, cs, int(a["text_batch"]), max_tokens=int(a["max_tokens"]),
                                         parity_tol=tol, check_alone=check)
        steady = _seconds(lambda: read(False, caps), reps, cuda)
        first = caps[:int(a["text_batch"])]
        check = max(0.0, _seconds(lambda: read(True, first), reps, cuda) - _seconds(lambda: read(False, first), reps,
                                                                                     cuda))
        per_model = steady * n_blocks * (block / len(caps)) + check
        models_read = 2 if kind == "text_lm" and int(a["lm_compare_base"]) else 1
        text[kind] = {"captions_timed": len(caps), "block_seconds": steady, "blocks": n_blocks,
                      "check_seconds_once": check, "models": models_read,
                      "job_minutes": per_model * models_read / 60, "dtypes": info["dtypes"]}
        log(f"{kind}: a block of {len(caps)} captions {steady:.4g} s (steady, with its repeat check) x {n_blocks} "
            f"blocks + the batch-against-alone check once {check:.3g} s" +
            (" ; x 2 for the unmerged base's read" if models_read == 2 else "") +
            f": about {text[kind]['job_minutes']:.1f} min")
        del models
    result = {"experiment": EXPERIMENT, "variant": "timing", "version": __version__, "card": _card(job.device),
              "torch": torch.__version__, "passes": want, "teacher": rows, "text": text,
              "store_bytes": job.expected_bytes(), "seconds": time.time() - t0}
    _write_json(result, os.path.join(a["out"], "timing.json"))
    log("done")
    return result


def report(manifest: dict) -> str:
    """A short markdown account of a finished job: its passes by kind and its stores."""
    from ..capture.reads import table
    lines = [f"# response screen: {manifest.get('pins', {}).get('teacher', {}).get('folder')}", "",
             f"package {manifest.get('version')}; cards {manifest.get('environment', {}).get('cards')}; "
             f"{manifest.get('bytes', 0) / 1e9:.3f} GB in {len(manifest.get('files', []))} files", "",
             "## passes", "", table([{"kind": k, "passes": v} for k, v in manifest["passes"]["by_kind"].items()],
                                    ["kind", "passes"]),
             "", "## stores", "", table([dict(store=s, **v) for s, v in manifest["stores"].items()],
                                        ["store", "shards", "rows", "other_rows"])]
    return "\n".join(lines).rstrip() + "\n"


def summarize(root: str) -> str:
    """The report of every job folder under ``root`` holding a manifest.json of this experiment, one after another."""
    parts = []
    for dirpath, _, names in sorted(os.walk(root)):
        if "manifest.json" in names:
            m = _read_json(os.path.join(dirpath, "manifest.json"))
            if m.get("experiment") == EXPERIMENT:
                parts.append(f"# job {os.path.relpath(dirpath, root)}\n\n" + report(m))
    return "\n".join(parts)


if __name__ == "__main__" and not in_notebook():
    main(sys.argv[1:])
