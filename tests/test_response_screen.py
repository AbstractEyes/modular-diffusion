"""The response screen on the tiny teacher with a handful of synthetic rows: the precision rule (every stored caption
difference is the float32 difference of one batch call cast to float16, bit for bit, and a difference rebuilt from two
float16 tensors is not), a job stopped and continued ends with the same files, the manifest's pass counts agree with
the counts written out and with every store, the matched file's validation, the text side through the job, the timing
variant."""
import json
import os

import pytest
import torch

pytest.importorskip("diffusers")
pytest.importorskip("transformers")

from safetensors.torch import load_file  # noqa: E402

from geolip.modular_diffusion.config import parse  # noqa: E402
from geolip.modular_diffusion.experiments import response_screen as R  # noqa: E402
from tiny_text_models import causal_lm_folder, t5_folder  # noqa: E402

SMALL = dict(tiny=1, rows=8, fit_rows=4, twins=2, first_row=100, levels="45,545,945", tokens=48, block=3, batch=2,
             matched_families=4, threads=2)


def _files(out):
    """{relative path: bytes} of every file of a job folder but the ones that differ from run to run."""
    found = {}
    for root, _, names in os.walk(out):
        for n in names:
            rel = os.path.relpath(os.path.join(root, n), out).replace(os.sep, "/")
            if n in R.UNSTABLE:
                continue
            with open(os.path.join(root, n), "rb") as fh:
                found[rel] = fh.read()
    return found


@pytest.fixture(scope="module")
def text_dirs(tmp_path_factory):
    base = tmp_path_factory.mktemp("text_models")
    return causal_lm_folder(str(base / "lm")), t5_folder(str(base / "t5"))


@pytest.fixture(scope="module")
def whole(tmp_path_factory, text_dirs):
    out = str(tmp_path_factory.mktemp("screen") / "whole")
    lm, t5 = text_dirs
    torch.backends.cudnn.allow_tf32 = True                 # as PyTorch starts: the job must switch it off
    m = R.main(out=out, lm=lm, t5=t5, text_block=7, held_rows="101,106", lm_compare_base=1, **SMALL)
    assert torch.backends.cudnn.allow_tf32 is False and torch.backends.cuda.matmul.allow_tf32 is False
    return out, m


def _job(out, **kw):
    files = dict(data=os.path.join(out, "synthetic", "shards"), captions=os.path.join(out, "synthetic", "captions.jsonl"),
                 matched=os.path.join(out, "synthetic", "matched.json"))
    a = parse(R.DEFAULTS, out=out, **dict(SMALL, **files, **kw) if not set(kw) & set(files) else
              dict(SMALL, **dict(files, **kw)))
    job = R.Job(a, log=lambda s: None)
    job.inputs()
    return job


def _store(out, store):
    index = json.load(open(os.path.join(out, *store.split("/"), "index.json"), encoding="utf-8"))
    return [load_file(os.path.join(out, *store.split("/"), n)) for n in index["shards"]], index


def test_every_store_and_the_manifest(whole):
    out, m = whole
    assert os.path.exists(os.path.join(out, "manifest.json")) and R.verify(out) == []
    for k in ("pins", "conventions", "halves", "levels", "derangements", "taps", "k", "views", "matched", "passes",
              "stores", "text", "environment", "files"):
        assert k in m, k
    assert m["halves"] == {"fit": [100, 103], "read": [104, 107]}
    fixed, mid = m["taps"]["up_blocks.1.attentions.1"], m["taps"]["mid_block"]
    assert (fixed["grid"], fixed["places"], fixed["channels"], fixed["k"], fixed["patch"]) == ([4, 4], 16, 64, 2, [4, 4])
    assert (mid["grid"], mid["places"], mid["channels"], mid["k"], mid["patch"]) == ([2, 2], 4, 64, 2, [8, 8])
    assert "rows y*8 .. (y+1)*8-1" in mid["patch_rule"]
    assert m["k"] == 2                                    # ceil(48 / (8 rows x 3 levels))
    assert m["held_rows"] == [101, 106]
    assert m["switches"]["cudnn.allow_tf32"] is False and m["switches"]["cuda.matmul.allow_tf32"] is False
    assert m["switches"]["float32_matmul_precision"] == "highest"
    assert m["schedule"]["steps"] == 1000 and len(m["z_t_checks"]) == 3
    stores = set(m["stores"])
    assert stores == {"answers", "latents", "whole", "matched", "text_teacher", "text_lm", "text_lm_base", "text_t5"} | {
        f"reservoirs/{t}" for t in R.TAPS}
    assert m["lm_suffix"]["text"] == R.DEFAULTS["lm_suffix"] and m["lm_suffix"]["strings"] == [
        "In", "one", "line", ",", "the", "picture", "shows", ":"] and len(m["lm_suffix"]["ids"]) == 8
    # the comparator: the unmerged base by the same protocol (here no adapter, so the same numbers), its units last
    merged, _ = _store(out, "text_lm")
    base, _ = _store(out, "text_lm_base")
    assert [sorted(s) for s in merged] == [sorted(s) for s in base]
    assert all(torch.equal(a[k], b[k]) for a, b in zip(merged, base) for k in a)
    units = [json.loads(x)["unit"] for x in open(os.path.join(out, "timings.jsonl"), encoding="utf-8")]
    assert max(i for i, u in enumerate(units) if u.startswith("text_lm_c")) < min(
        i for i, u in enumerate(units) if u.startswith("text_lm_base"))
    lm_units = {k: v for k, v in m["text"].items() if k.startswith("text_lm")}
    assert all("channel_rms" in v["read"] for v in lm_units.values())
    # the batch-against-alone check runs on each model's first block only
    for k, v in lm_units.items():
        first = k.endswith("_c00000")
        assert v["read"]["batch_against_alone_checked_here"] is first
        assert (v["read"]["parity"]["texts"] > 0) is first, k
    for half, pairs in m["derangements"].items():
        assert all(r != o for r, o in pairs) and sorted(o for _, o in pairs) == sorted(r for r, _ in pairs)
    # the loaders' printed dtypes are kept with the text units
    lm_info = [v for k, v in m["text"].items() if k.startswith("text_lm")]
    assert lm_info and all(set(v["load"]["dtypes"]) == {"float32"} and v["read"]["repeat"] for v in lm_info)
    log = open(os.path.join(out, "log.txt"), encoding="utf-8").read()
    assert "job size:" in log and "min spent" in log and "loaded dtypes" in log and log.rstrip().endswith("done")
    timings = json.load(open(os.path.join(out, "timings.json"), encoding="utf-8"))
    assert timings["passes"] == m["passes"]["total"]


def test_pass_counts_agree(whole):
    out, m = whole
    L, R_, T = 3, 8, 2
    written = {"caption": R_ * L, "empty": R_ * L, "other": 2 * T * L, "matched": 4 * 3 * 2 * 4}
    written["total"] = sum(written.values())
    assert m["passes"]["written_out"] == written and m["passes"]["total"] == written["total"] == 156
    table = load_file(os.path.join(out, "passes.safetensors"))["passes"]
    assert table.shape == (156, 7) and table[:, 0].tolist() == list(range(156))
    kinds = {k: int((table[:, 3] == i).sum()) for i, k in enumerate(R.KINDS)}
    assert kinds == m["passes"]["by_kind"]
    assert kinds["caption"] == kinds["empty"] == 24 and kinds["other"] == 12
    assert kinds["original"] == kinds["paraphrase"] == kinds["edit"] == kinds["matched_empty"] == 24
    other = table[table[:, 3] == R.KINDS.index("other")]
    assert all(int(r) != int(c) for r, c in other[:, [1, 4]].tolist())     # no row read with its own caption
    # every store's rows agree with the table
    shards, index = _store(out, "answers")
    assert index["rows"] == kinds["empty"] and index["other_rows"] == kinds["other"]
    assert sum(s["index"].shape[0] for s in shards) == kinds["empty"]
    for t in R.TAPS:
        shards, index = _store(out, f"reservoirs/{t}")
        assert index["rows"] == kinds["empty"] * m["k"]
        idx = torch.cat([s["index"] for s in shards])
        for v in R.VIEWS:
            assert torch.cat([s[v] for s in shards]).shape[0] == idx.shape[0]
    shards, index = _store(out, "whole")
    assert index["rows"] == kinds["other"] and shards[0]["caption"].shape[1:] == (16, 64)
    shards, index = _store(out, "matched")
    assert index["rows"] == kinds["matched_empty"]
    assert shards[0]["eps.empty"].dtype == torch.float32
    assert shards[0]["up_blocks.1.attentions.1.response_diff.edit"].shape == (6, 16, 64)
    shards, index = _store(out, "text_teacher")
    captions = [json.loads(x) for x in open(os.path.join(out, "captions.jsonl"), encoding="utf-8")]
    assert index["rows"] == len(captions) == 1 + 8 + 2 * 4 and captions[0]["text"] == ""
    assert shards[0]["states"].shape == (len(captions), 77, 32)
    _, index = _store(out, "text_lm")
    assert index["rows"] == len(captions) and len(index["shards"]) == 3              # 17 captions, 7 a unit
    _, index = _store(out, "text_t5")
    assert index["rows"] == len(captions)


def test_precision_rule(whole):
    """Point 2: the stored difference is the float32 difference of the same batch call, cast to float16 after the
    subtraction, bit for bit. Point 3: the difference rebuilt from two float16 tensors is not that tensor."""
    out, _ = whole
    job = _job(out)
    torch.set_num_threads(int(SMALL["threads"]))           # the job's own thread count: the same CPU kernels
    teacher = job.teacher()
    assert teacher.dtype == torch.float32 and all(p.dtype == torch.float32 for p in teacher.unet.parameters())
    level, rows = 545, job.rows[0:2]                        # the first teacher call of unit pass_t545_r00100
    zs, ci, layout = [], [], []
    for r in rows:
        z = job.noised(r, level)
        for kind, c, _ in job.row_prompts(r):
            zs.append(z)
            ci.append(c)
            layout.append((r, kind))
    from geolip.modular_diffusion.capture import text_side
    states = text_side.teacher_text(teacher, [x["text"] for x in job.texts], batch=int(job.a["text_batch"]))["states"]
    eps, rec = R.teacher_call(teacher, torch.cat(zs), level, states[ci], job.taps)
    stored = load_file(os.path.join(out, "answers", "pass_t545_r00100.safetensors"))
    res = load_file(os.path.join(out, "reservoirs", "up_blocks.1.attentions.1", "pass_t545_r00100.safetensors"))
    whole_ = load_file(os.path.join(out, "whole", "pass_t545_r00100.safetensors"))
    x_in, x_out = rec["up_blocks.1.attentions.1"]
    d = x_out - x_in
    rebuilt_differs = []
    for j, r in enumerate(rows):
        ic, ie = layout.index((r, "caption")), layout.index((r, "empty"))
        diff32 = eps[ic] - eps[ie]
        assert torch.isfinite(diff32).all() and torch.isfinite(stored["caption"][j].float()).all()
        assert stored["index"][j].tolist() == [r, level]
        assert torch.equal(stored["caption"][j], diff32.half())                     # point 2, bit for bit
        assert torch.equal(stored["empty"][j], eps[ie].half())
        rebuilt = eps[ic].half() - eps[ie].half()                                   # what point 3 forbids
        rebuilt_differs.append(not torch.equal(rebuilt, stored["caption"][j]))
        # the reservoir's response difference and the whole difference at the fixed tap, the same way
        k = job.k
        pos = res["index"][j * k:(j + 1) * k]
        assert pos[:, 0].tolist() == [r] * k and pos[:, 1].tolist() == [level] * k
        p = (pos[:, 2] * 4 + pos[:, 3]).long()
        assert torch.equal(res["response_diff"][j * k:(j + 1) * k], (d[ic, p] - d[ie, p]).half())
        assert torch.equal(res["response_empty"][j * k:(j + 1) * k], d[ie, p].half())
        assert torch.equal(res["response_caption"][j * k:(j + 1) * k], d[ic, p].half())
        assert torch.equal(res["input_caption"][j * k:(j + 1) * k], x_in[ic, p].half())
        io = layout.index((r, "other"))
        assert torch.equal(whole_["caption"][j], (d[ic] - d[ie]).half())
        assert torch.equal(whole_["other"][j], (d[io] - d[ie]).half())
        assert torch.equal(stored["other"][j], (eps[io] - eps[ie]).half())
    assert any(rebuilt_differs)


# ------------------------------------------------------------------ a run with a spy on every teacher call
class Spy:
    """Wraps ``teacher_call``: keeps, for every call, the z given, the level, the answer and the taps' recording (copies),
    and the float32 switches as they stood at the first call."""

    def __init__(self, real):
        self.real, self.calls, self.first_switches = real, [], None

    def __call__(self, teacher, z, level, states, taps):
        if self.first_switches is None:
            self.first_switches = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
                                   torch.get_float32_matmul_precision())
        eps, rec = self.real(teacher, z, level, states, taps)
        self.calls.append({"z": z.clone(), "level": int(level), "eps": eps.clone(),
                           "rec": {n: (rec[n][0].clone(), rec[n][1].clone()) for n in taps}})
        return eps, rec


@pytest.fixture(scope="module")
def spied(tmp_path_factory):
    """A capture run with every teacher call kept; each call paired with its rows of the pass table (the table is in
    the order the passes run)."""
    out = str(tmp_path_factory.mktemp("spied") / "job")
    spy = Spy(R.teacher_call)
    R.teacher_call = spy
    try:
        m = R.main(out=out, **SMALL)
    finally:
        R.teacher_call = spy.real
    table = load_file(os.path.join(out, "passes.safetensors"))["passes"]
    at = 0
    for c in spy.calls:
        n = c["z"].shape[0]
        c["passes"] = table[at:at + n]
        at += n
    assert at == table.shape[0]
    return out, m, spy.calls, table


def _hand_z_t(x0, tag_string, level, schedule):
    """z_t by hand from the manifest's stated rule: crc32 of the tag string seeds a CPU generator, one float32 randn of
    the latent's shape, z_t = sqrt(a_t) x0 + sqrt(1 - a_t) noise on the scaled linear schedule."""
    import math
    import zlib
    g = torch.Generator().manual_seed(zlib.crc32(tag_string.encode("utf-8")))
    noise = torch.randn((1,) + tuple(x0.shape), generator=g, dtype=torch.float32)
    t = torch.arange(schedule["steps"], dtype=torch.float64)
    lo, hi = math.sqrt(schedule["beta_start"]), math.sqrt(schedule["beta_end"])
    a = torch.cumprod(1.0 - (lo + (hi - lo) * t / (schedule["steps"] - 1)) ** 2, dim=0)
    return a[level].sqrt().float() * x0.unsqueeze(0) + (1.0 - a[level]).sqrt().float() * noise, a


def test_z_t_given_to_the_teacher_is_rebuilt_by_hand(spied):
    """Every z the teacher was given equals, bit for bit, a z_t made in this test from the stored clean latents, the
    manifest's schedule pins and its noise rule (rows of one (row, level) or one matched draw share it)."""
    import hashlib
    out, m, calls, table = spied
    lat = load_file(os.path.join(out, "latents", "latents.safetensors"))
    x0_of = {int(r): lat["x0"][i] for i, r in enumerate(lat["index"].tolist())}
    assert lat["x0"].dtype == torch.float32
    tag = m["args"]["tag"]
    fam_id = [f["id"] for f in m["matched"]["families"]]
    _, a = _hand_z_t(lat["x0"][0], "x", 0, m["schedule"])
    assert hashlib.sha256(a.contiguous().numpy().tobytes()).hexdigest() == m["schedule"]["alphas_cumprod_float64_sha256"]
    checked = 0
    for c in calls:
        for z, (_, row, level, kind, _, fam, draw) in zip(c["z"], c["passes"].tolist()):
            s = f"{tag}/{row}/{level}" if fam < 0 else f"{tag}/matched/{fam_id[fam]}/{level}/{draw}"
            want, _ = _hand_z_t(x0_of[row], s, level, m["schedule"])
            assert torch.equal(z.unsqueeze(0), want), (row, level, R.KINDS[kind])
            checked += 1
    assert checked == m["passes"]["total"]
    for check in m["z_t_checks"]:
        want, _ = _hand_z_t(x0_of[check["row"]], f"{tag}/{check['row']}/{check['level']}", check["level"], m["schedule"])
        assert hashlib.sha256(want.contiguous().numpy().tobytes()).hexdigest() == check["z_t_float32_sha256"]


def _views_of(calls, level, rows):
    """{row: (call, caption place, empty place, other place or None)} for the pass calls at ``level`` holding ``rows``."""
    found = {}
    for c in calls:
        p = c["passes"]
        for i, (_, row, lv, kind, _, fam, _) in enumerate(p.tolist()):
            if fam < 0 and lv == level and row in rows:
                found.setdefault(row, {"call": c})[R.KINDS[kind]] = i
    return found


def test_reservoir_views_against_the_recording(spied):
    """For one tap, each stored view row equals the float32 value at its stored (row, level, y, x) of the caption row
    or the empty row of the call that made it, cast to float16; the noisy patch is z_t's slice under the token."""
    out, m, calls, table = spied
    tap = "up_blocks.1.attentions.1"
    for unit, level, rows in (("pass_t545_r00100", 545, [100, 101, 102]), ("pass_t945_r00106", 945, [106, 107])):
        res = load_file(os.path.join(out, "reservoirs", tap, f"{unit}.safetensors"))
        where = _views_of(calls, level, rows)
        ph, pw = m["taps"][tap]["patch"]
        for i, (r, lv, y, x) in enumerate(res["index"].tolist()):
            w = where[r]
            x_in, x_out = w["call"]["rec"][tap]
            d = x_out - x_in
            p, ic, ie = y * 4 + x, w["caption"], w["empty"]
            assert lv == level
            assert torch.equal(res["input_caption"][i], x_in[ic, p].half())
            assert torch.equal(res["input_empty"][i], x_in[ie, p].half())
            assert torch.equal(res["response_empty"][i], d[ie, p].half())
            assert torch.equal(res["response_caption"][i], d[ic, p].half())
            assert torch.equal(res["response_diff"][i], (d[ic, p] - d[ie, p]).half())
            z = w["call"]["z"][ic]
            assert torch.equal(res["noisy_patch"][i], z[:, y * ph:(y + 1) * ph, x * pw:(x + 1) * pw].reshape(-1))
        assert not torch.equal(res["input_caption"], res["input_empty"])     # the two views are not one tensor
    # the mid block's patches (8 x 8 latent numbers a token on the tiny teacher)
    res = load_file(os.path.join(out, "reservoirs", "mid_block", "pass_t945_r00103.safetensors"))
    where = _views_of(calls, 945, [103, 104, 105])
    for i, (r, lv, y, x) in enumerate(res["index"].tolist()):
        z = where[r]["call"]["z"][where[r]["empty"]]
        assert torch.equal(res["noisy_patch"][i], z[:, y * 8:(y + 1) * 8, x * 8:(x + 1) * 8].reshape(-1))


def test_other_and_whole_indexes_agree_with_the_pass_table(spied):
    out, m, calls, table = spied
    want = sorted((r, lv, cr) for _, r, lv, kind, cr, fam, _ in table.tolist() if R.KINDS[kind] == "other")
    shards, _ = _store(out, "answers")
    got = sorted(tuple(x) for s in shards if "other_index" in s for x in s["other_index"].tolist())
    assert got == want and len(want) == 12
    shards, _ = _store(out, "whole")
    assert sorted(tuple(x) for s in shards for x in s["index"].tolist()) == want
    shards, _ = _store(out, "answers")
    assert sorted(tuple(x) for s in shards for x in s["index"].tolist()) == sorted(
        (r, lv) for _, r, lv, kind, *_ in table.tolist() if R.KINDS[kind] == "empty")


def test_every_prompt_of_a_pair_shares_the_positions(spied):
    """One block of places a (row, level), read by the caption's and the empty prompt's views alike (the values of both
    views match the recording at those same places); another level or another row gives other places."""
    out, m, calls, table = spied
    tap = "up_blocks.1.attentions.1"
    res = load_file(os.path.join(out, "reservoirs", tap, "pass_t545_r00100.safetensors"))
    k = m["taps"][tap]["k"]
    blocks = {}
    for i in range(0, res["index"].shape[0], k):
        r, lv = res["index"][i, :2].tolist()
        assert (r, lv) not in blocks and (res["index"][i:i + k, :2] == torch.tensor([r, lv], dtype=torch.int32)).all()
        blocks[(r, lv)] = res["index"][i:i + k, 2:]
    where = _views_of(calls, 545, [100])
    x_in, _ = where[100]["call"]["rec"][tap]
    yx = blocks[(100, 545)]
    p = (yx[:, 0] * 4 + yx[:, 1]).long()
    start = list(blocks).index((100, 545)) * k
    assert torch.equal(res["input_caption"][start:start + k], x_in[where[100]["caption"], p].half())
    assert torch.equal(res["input_empty"][start:start + k], x_in[where[100]["empty"], p].half())
    other_level = load_file(os.path.join(out, "reservoirs", tap, "pass_t045_r00100.safetensors"))["index"]
    assert not torch.equal(other_level[:k, 2:], yx)                       # row 100 at level 45
    assert not torch.equal(blocks[(101, 545)], yx)                       # row 101 at level 545


def test_matched_screen_numerically(spied):
    """Each matched call fed ONE z_t to its four prompts; every stored difference equals the float32 eps[i] -
    eps[empty] of that call, and the taps' differences likewise."""
    out, m, calls, table = spied
    mcalls = [c for c in calls if int(c["passes"][0, 5]) >= 0]
    assert len(mcalls) == 4 * 3 * 2
    for k in range(4):
        st = load_file(os.path.join(out, "matched", f"matched_{k:03d}.safetensors"))
        mine = [c for c in mcalls if int(c["passes"][0, 5]) == k]
        for g, c in enumerate(mine):
            z, eps = c["z"], c["eps"]
            assert z.shape[0] == 4 and all(torch.equal(z[0], z[i]) for i in range(1, 4))
            kinds = [R.KINDS[x] for x in c["passes"][:, 3].tolist()]
            assert kinds == ["original", "paraphrase", "edit", "matched_empty"]
            assert st["index"][g].tolist() == [k, int(c["passes"][0, 2]), int(c["passes"][0, 6])]
            assert torch.equal(st["eps.empty"][g], eps[3])
            for i, p in enumerate(R.WRITTEN):
                assert torch.equal(st[f"eps.diff.{p}"][g], eps[i] - eps[3])
                for tap in ("up_blocks.1.attentions.1", "mid_block"):
                    x_in, x_out = c["rec"][tap]
                    d = x_out - x_in
                    assert torch.equal(st[f"{tap}.response_diff.{p}"][g], d[i] - d[3])
                    assert torch.equal(st[f"{tap}.input_diff.{p}"][g], x_in[i] - x_in[3])
            for tap in ("up_blocks.1.attentions.1", "mid_block"):
                x_in, x_out = c["rec"][tap]
                assert torch.equal(st[f"{tap}.response_empty"][g], (x_out - x_in)[3])


@pytest.mark.parametrize("variant", ["capture", "timing"])
def test_float32_switches_are_set_before_the_first_pass(tmp_path, monkeypatch, variant):
    b = torch.backends
    saved = (b.cuda.matmul.allow_tf32, b.cudnn.allow_tf32, torch.get_float32_matmul_precision())
    b.cuda.matmul.allow_tf32, b.cudnn.allow_tf32 = True, True
    torch.set_float32_matmul_precision("high")
    spy = Spy(R.teacher_call)
    monkeypatch.setattr(R, "teacher_call", spy)
    try:
        extra = dict(time_batches="1", time_repeats=1) if variant == "timing" else dict(max_units=3)
        R.main(variant=variant, out=str(tmp_path / variant), **dict(SMALL, **extra))
        assert spy.calls and spy.first_switches == (False, False, "highest")
    finally:
        b.cuda.matmul.allow_tf32, b.cudnn.allow_tf32 = saved[:2]
        torch.set_float32_matmul_precision(saved[2])


def test_a_float16_overflow_is_not_silent(tmp_path, monkeypatch):
    real = R.teacher_call

    def loud(teacher, z, level, states, taps):
        eps, rec = real(teacher, z, level, states, taps)
        return eps * 1e6, rec                                   # far above the float16 range

    monkeypatch.setattr(R, "teacher_call", loud)
    with pytest.raises(ValueError, match="store answers, unit pass_t045_r00100, view empty"):
        R.main(out=str(tmp_path / "loud"), **SMALL)
    with pytest.raises(ValueError, match="view x"):
        R.check_finite({"answers": {"x": torch.tensor([7e4]).half()}}, "u")


def test_k_is_clamped_to_each_tap(whole):
    out, _ = whole
    job = _job(out, tokens=24 * 10)                      # K = 10: the 4 x 4 taps keep 10, the 2 x 2 middle block 4
    assert job.k == 10 and job.k_of["mid_block"] == 4 and job.k_of["up_blocks.1.attentions.1"] == 10


def test_half_precision_teacher_is_refused():
    from geolip.modular_diffusion.capture.teacher import tiny_teacher
    with pytest.raises(ValueError, match="float32"):
        R.check_float32(tiny_teacher(0).to(dtype=torch.float16))


def test_noise_is_seeded(whole):
    out, _ = whole
    job = _job(out)
    a, b = job.noised(101, 45), job.noised(101, 45)
    assert torch.equal(a, b) and not torch.equal(a, job.noised(101, 545)) and a.dtype == torch.float32


def test_resume_gives_the_same_files(tmp_path, whole):
    out_whole, _ = whole
    full = str(tmp_path / "unstopped")
    R.main(out=full, **SMALL)
    part = str(tmp_path / "stopped")
    r = R.main(out=part, max_units=2, **SMALL)
    r = R.main(out=part, max_units=1, **SMALL)
    assert r["ran"] == ["pass_t045_r00100"]
    assert r["stopped"] and os.path.exists(os.path.join(part, "parts", "latents.json"))
    assert not os.path.exists(os.path.join(part, "manifest.json"))
    # a unit killed before its marker: its shard is there, its marker is not
    os.remove(os.path.join(part, "parts", "pass_t045_r00100.json"))
    r = R.main(out=part, max_units=1, **SMALL)
    assert r["ran"] == ["pass_t045_r00100"]
    R.main(out=part, **SMALL)
    a, b = _files(full), _files(part)
    assert sorted(a) == sorted(b)
    assert all(a[k] == b[k] for k in a), [k for k in a if a[k] != b[k]]
    assert R.verify(part) == []
    with pytest.raises(ValueError, match="other settings"):
        R.main(out=part, **dict(SMALL, tokens=24))


def test_matched_validation(tmp_path):
    ex = R.load_matched(R.example_path(), families=4)
    assert len(ex["families"]) == 4
    with pytest.raises(ValueError, match="24 are expected"):
        R.load_matched(R.example_path())
    base = json.load(open(R.example_path(), encoding="utf-8"))

    def broken(change):
        d = json.loads(json.dumps(base))
        change(d)
        return d

    faults = {
        "id is used twice": lambda d: d["families"][1].__setitem__("id", "pair_a"),
        "row 0 is also family pair_a": lambda d: d["families"][1].__setitem__("row", 0),
        "pair_b: the edit does not use exactly": lambda d: d["families"][1].__setitem__("edit", "A box on a dog."),
        "pair_c: the edit repeats the original": lambda d: d["families"][2].__setitem__("edit",
                                                                                       d["families"][2]["original"]),
        "pair_d: the paraphrase repeats": lambda d: d["families"][3].__setitem__("paraphrase", d["families"][3]["edit"]),
        "pair_a: the paraphrase repeats": lambda d: d["families"][0].__setitem__("paraphrase",
                                                                                d["families"][0]["original"]),
        "groups are not as declared": lambda d: d["families"][0].__setitem__("group", "final"),
        "branches": lambda d: d.__setitem__("branches", ["original", "edit", "paraphrase", "empty"]),
        "pair_b: no 'edit'": lambda d: d["families"][1].pop("edit"),
    }
    for msg, change in faults.items():
        with pytest.raises(ValueError, match=msg.replace("(", r"\(")):
            R.load_matched(broken(change), families=4)


def test_matched_original_must_be_the_rows_caption(tmp_path, whole):
    out, _ = whole
    d = json.load(open(os.path.join(out, "synthetic", "matched.json"), encoding="utf-8"))
    d["families"][0]["original"] = d["families"][1]["original"]
    d["families"][0]["edit"] = d["families"][1]["edit"]
    d["families"][0]["paraphrase"] = d["families"][1]["paraphrase"]
    path = str(tmp_path / "m.json")
    json.dump(d, open(path, "w", encoding="utf-8"))
    with pytest.raises(ValueError, match="F00: the original is not the caption"):
        _job(out, matched=path)


def test_shards_and_captions_must_agree(tmp_path, whole):
    out, _ = whole
    rows = [json.loads(x) for x in open(os.path.join(out, "synthetic", "captions.jsonl"), encoding="utf-8")]
    rows[3]["caption"] = "something else"
    path = str(tmp_path / "c.jsonl")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="row 103"):
        _job(out, captions=path)


def test_timing_variant(tmp_path, text_dirs):
    lm, t5 = text_dirs
    r = R.main(variant="timing", out=str(tmp_path / "t"), lm=lm, t5=t5, time_batches="1,2", time_repeats=1,
               text_batch=4, **SMALL)
    assert set(r["teacher"]) == {"1", "2"} and all(v["seconds"] > 0 for v in r["teacher"].values())
    assert set(r["text"]) == {"text_lm", "text_t5"} and r["passes"]["total"] == 156
    assert os.path.exists(str(tmp_path / "t" / "timing.json"))
