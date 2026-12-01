"""The settings of read (b)'s size rule and statistic, the locked dictionary's record, the protocol identity and the
second run of read (e) at the fixed tap, through the job on the output of the capture job with the tiny teacher: the
lock and every result carry the settings; reads (d) and (e) check the dictionary file against the lock; a lock of
another protocol identity is refused and every byte stays where it was; parts of another lock are set aside, never onto
a file, and never assembled; read (e)'s verdict is read at the fixed tap only, against the lock's roster, and pauses on
any frame that is not whole, any part stamped otherwise than the lock and any number of draws that is not exact; its
values that are not finite keep their kind through the part and the assembly; a fixed-tap part with run A alone stays
an observation through the real resume and the real assembly, its run B counted as started only from one start line
of the attempt its checkpoint carries (each of the three places a stop can cut), and timed as done only once its
checks have passed, both runs' frames against the lock among them; with a number of draws that is not exact, read (e)
makes no fit and its parts are not made."""
import json
import os
import shutil

import pytest
import torch

from geolip.modular_diffusion.capture import screen_reads as SR
from geolip.modular_diffusion.capture import screen_stats as S

pytest.importorskip("diffusers")
pytest.importorskip("transformers")

from safetensors.torch import load_file, save_file  # noqa: E402

from geolip.modular_diffusion.experiments import response_screen as R  # noqa: E402
from geolip.modular_diffusion.experiments import response_screen_reads as RR  # noqa: E402
from tiny_text_models import causal_lm_folder, t5_folder  # noqa: E402

CAPTURE = dict(tiny=1, rows=24, fit_rows=12, twins=4, first_row=100, levels="45,545,945", tokens=24 * 3 * 4, block=6,
               batch=4, matched_families=4, threads=2, text_block=16, held_rows="101,113", lm_compare_base=1)
READS = dict(taps="up_blocks.1.attentions.1,mid_block", dict_k="2,4", dict_active="1,2", rounds=10, q_grid="2,4",
             draws=3, draws_c=4, draws_ranges=50, null_draws=3, min_pictures=2, logistic_penalties="1e-3,1e-1",
             newton_steps=8, threads=2)
REPAIRED = dict(b_size_rule="excess", b_statistic="use_weighted_cosine", b_fold_nulls=2)
FIXED = "up_blocks.1.attentions.1"
DRAWS_19 = dict(taps=FIXED, reads="b,e", draws=19)      # with 19 draws a control a step can pass: c = 0
DECISIVE = set(RR.E_STOP_WORDS.values()) | set(RR.E_CONSEQUENCES.values())


@pytest.fixture(scope="module")
def capture(tmp_path_factory):
    base = tmp_path_factory.mktemp("repair_capture")
    lm, t5 = causal_lm_folder(str(base / "lm")), t5_folder(str(base / "t5"))
    out = str(base / "capture")
    R.main(out=out, lm=lm, t5=t5, **CAPTURE)
    return out


def _both(capture, out, **kw):
    a = dict(READS, **kw)
    lock = RR.main(variant="lock", capture=capture, out=out, **a)
    RR.main(variant="reads", capture=capture, out=out, **a)
    return lock


@pytest.fixture(scope="module")
def ran(capture, tmp_path_factory):
    out = str(tmp_path_factory.mktemp("repair_reads") / "plain")
    return out, _both(capture, out)


@pytest.fixture(scope="module")
def ran_repaired(capture, tmp_path_factory):
    out = str(tmp_path_factory.mktemp("repair_reads") / "repaired")
    return out, _both(capture, out, **REPAIRED)


@pytest.fixture(scope="module")
def ran_19(capture, tmp_path_factory):
    out = str(tmp_path_factory.mktemp("repair_reads") / "draws19")
    _both(capture, out, **DRAWS_19)
    return out


@pytest.fixture(scope="module")
def ran_without_the_fixed_tap(capture, tmp_path_factory):
    out = str(tmp_path_factory.mktemp("repair_reads") / "no_fixed_tap")
    _both(capture, out, taps="mid_block", reads="b,e")
    return out


def _json(*path):
    with open(os.path.join(*path), encoding="utf-8") as fh:
        return json.load(fh)


def _write(obj, *path):
    with open(os.path.join(*path), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, indent=1, sort_keys=True)
        fh.write("\n")


def _copy(src, dst):
    shutil.copytree(src, dst)
    return dst


def _snapshot(folder):
    """{path: bytes} of every file under a folder."""
    found = {}
    for root, _, names in os.walk(folder):
        for n in names:
            with open(os.path.join(root, n), "rb") as fh:
                found[os.path.relpath(os.path.join(root, n), folder).replace(os.sep, "/")] = fh.read()
    return found


def _part(out, name):
    return os.path.join(out, "results", "parts", name + ".json")


def _edit(out, name, edit):
    p = _json(_part(out, name))
    edit(p)
    _write(p, _part(out, name))


def _gains(p, run):
    return (p["result"] if run == "a" else p["repeat"]["result"])["gains"]


def _timing_lines(out):
    lines = []
    with open(os.path.join(out, "timings.jsonl"), encoding="utf-8") as fh:
        for x in fh:
            try:
                lines.append(json.loads(x))
            except ValueError:
                pass
    return lines


def _write_timing_lines(out, lines):
    with open(os.path.join(out, "timings.jsonl"), "w", encoding="utf-8", newline="\n") as fh:
        for x in lines:
            fh.write(json.dumps(x) + "\n")


# ------------------------------------------------------------------ the settings
@pytest.mark.parametrize("which", ["plain", "repaired"])
def test_the_settings_reach_the_lock_and_every_result_of_read_b(ran, ran_repaired, which):
    out, _ = ran if which == "plain" else ran_repaired
    want = ({"size_rule": "frozen", "statistic": "mean_cosine", "fold_nulls": 3} if which == "plain" else
            {"size_rule": "excess", "statistic": "use_weighted_cosine", "fold_nulls": 2})
    settings = _json(out, "lock", "settings.json")
    for key, short in (("b_size_rule", "size_rule"), ("b_statistic", "statistic"), ("b_fold_nulls", "fold_nulls")):
        assert settings["settings"][key] == want[short] and settings["protocol"][key] == want[short]
    choices = _json(out, "lock", "choices.json")
    assert choices["protocol"] == settings["protocol"] and choices["protocol"]["e_fixed_tap_runs"] == 2
    assert choices["settings"]["b_size_rule"] == want["size_rule"]
    for name, unit in choices["units"].items():
        if name.startswith("b__"):
            assert unit["b_settings"] == want and unit["choice"]["size_rule"] == want["size_rule"]
            if which == "repaired":
                ch = unit["choice"]
                assert f"{ch['K']}x{ch['active']}" == ch["sizes"]["excess"]
                assert set(ch["excess"]["contrast"]) == set(ch["grid"])
    doc = _json(out, "results", "read_b.json")
    for unit in doc["units"].values():
        assert unit["b_settings"] == want
        assert unit["result"]["stability_statistic"] == want["statistic"]
        assert ("use_weighted_cosine" in unit["result"]) == (which == "repaired")
        assert ("stability_eligible" in unit["result"]) == (which == "repaired")
        if which == "repaired":                  # every replicate draw's raw values are kept
            w = unit["result"]["use_weighted_cosine"]
            assert len(w["draws_share_first"]) == len(w["draws"]) == READS["null_draws"]
    v = _json(out, "results", "verdicts.json")
    assert v["read_b_pair"] == want
    assert any(x.startswith("read b: the size chosen by " + RR.SIZE_RULE_WORDS[want["size_rule"]]) for x in v["verdicts"])
    assert _json(out, "results", "manifest.json")["protocol"] == settings["protocol"]


def test_the_timing_counts_under_each_rule(capture, tmp_path):
    def job(**kw):
        return RR.Job(dict(RR.DEFAULTS, variant="timing", capture=capture, out=str(tmp_path / "w"), **dict(READS, **kw)))
    plain, excess = job(), job(b_size_rule="excess", b_fold_nulls=2)
    wp, we = plain.work(), excess.work()
    assert excess.fits_by_size["per_size_of_the_grid"] == 3 * plain.fits_by_size["per_size_of_the_grid"]
    assert excess.fits_by_size["at_the_locked_size"] == plain.fits_by_size["at_the_locked_size"]
    grid = len(plain.grid)
    assert we["dictionary"] - wp["dictionary"] == 2 * plain.fits_by_size["per_size_of_the_grid"] * grid
    # the second run of read (e) at the fixed tap is counted: per dictionary 3 (1 + draws) plain fits and
    # text rows x (4 + draws) fits with a text block
    assert wp["logistic_second_run_of_the_fixed_tap"] == 2 * 3 * (1 + READS["draws"])
    assert wp["logistic_text_second_run_of_the_fixed_tap"] % (2 * (4 + READS["draws"])) == 0
    assert "3 times the folds' fits" in RR.projection_note(excess.a)
    assert "times the folds' fits" not in RR.projection_note(plain.a)
    r = RR.main(variant="timing", capture=capture, out=str(tmp_path / "t"), **dict(READS, b_size_rule="excess",
                                                                                  b_fold_nulls=2))
    assert r["dictionary_fits"]["per_size_of_the_grid"] == excess.fits_by_size["per_size_of_the_grid"]
    assert "3 times the folds' fits" in r["projection_note"]


def test_the_settings_are_checked(capture, tmp_path):
    for bad in (dict(b_size_rule="largest"), dict(b_statistic="best_match"), dict(b_size_rule="excess", b_fold_nulls=0)):
        with pytest.raises(ValueError):
            RR.main(variant="timing", capture=capture, out=str(tmp_path / "x"), **dict(READS, **bad))


# ------------------------------------------------------------------ what the size rule changes downstream
@pytest.mark.parametrize("which", ["plain", "repaired"])
def test_b_d_and_e_record_the_locked_dictionary_and_its_rule(ran, ran_repaired, which):
    out, _ = ran if which == "plain" else ran_repaired
    choices = _json(out, "lock", "choices.json")
    rule = "frozen" if which == "plain" else "excess"
    seen = 0
    for read in ("b", "d", "e"):
        for unit in _json(out, "results", f"read_{read}.json")["units"].values():
            rec = unit["dictionary_record"]
            target = unit.get("target", unit.get("dictionary"))
            rel = f"tensors/dictionaries/{unit['tap']}/{target}.safetensors"
            t = load_file(os.path.join(out, "lock", *rel.split("/")))
            assert rec["size_rule"] == rule and rec["dictionary"] == "lock/" + rel
            assert rec["dictionary_sha256"] == choices["tensors"][rel]
            assert (rec["K"], rec["active"]) == (int(t["K"][0]), int(t["active"][0]))
            ch = choices["units"][f"b__{unit['tap']}__{target}"]["choice"]
            assert (rec["K"], rec["active"]) == (ch["K"], ch["active"])
            seen += 1
    assert seen >= 3 * 2


def _reads_job(capture, out, **kw):
    job = RR.Job(dict(RR.DEFAULTS, variant="reads", capture=capture, out=out, **dict(READS, **kw)))
    job.choices, job.digest = job.check_lock()
    job.cap.open_read_half()
    return job


def test_a_dictionary_changed_after_the_lock_stops_d_and_e(ran, capture, tmp_path):
    out = _copy(ran[0], str(tmp_path / "changed"))
    job = _reads_job(capture, out)                               # the lock is whole when the job starts
    path = os.path.join(out, "lock", "tensors", "dictionaries", FIXED, "empty.safetensors")
    t = load_file(path)
    t["prototypes"] = -t["prototypes"]
    save_file(t, path)
    results = os.path.join(out, "results")
    with pytest.raises(ValueError, match="changed after the lock"):
        job.read_d(FIXED, "empty", results)
    with pytest.raises(ValueError, match="changed after the lock"):
        job.read_e(FIXED, "empty", results)
    with pytest.raises(ValueError, match="changed after the lock"):
        job.read_b(FIXED, "empty", results)
    # the other dictionary is untouched and still reads
    assert job.read_d(FIXED, "diff", results)["dictionary_record"]["size_rule"] == "frozen"


# ------------------------------------------------------------------ the protocol identity
def test_a_part_of_another_lock_is_set_aside_made_again_and_not_assembled(ran, capture, tmp_path, monkeypatch):
    out = _copy(ran[0], str(tmp_path / "both"))
    name = "b__mid_block__empty"
    path = os.path.join(out, "results", "parts", name + ".json")
    old = _json(path)
    del old["protocol"]
    old["choices_sha256"] = "0" * 64
    old["result"]["buckets_exist"] = "a part of the earlier protocol"
    _write(old, path)
    calls = []
    real = SR.b_read

    def spy(*args, **kw):
        calls.append(args[6])
        return real(*args, **kw)

    monkeypatch.setattr(SR, "b_read", spy)
    RR.main(variant="reads", capture=capture, out=out, **READS)
    assert calls == [f"{READS.get('tag', RR.DEFAULTS['tag'])}/b/mid_block/empty"]       # only that part is made again
    kept = os.path.join(out, "results", "earlier", "0" * 16, "parts", name + ".json")
    assert _json(kept) == old                                    # kept unchanged and readable
    man = _json(out, "results", "manifest.json")
    assert [e["path"] for e in man["earlier_protocol_parts"]] == [f"earlier/{'0' * 16}/parts/{name}.json"]
    assert man["earlier_protocol_parts"][0]["choices_sha256"] == "0" * 64
    assert not any(f["path"].startswith("earlier/") for f in man["files"])
    doc = _json(out, "results", "read_b.json")
    assert doc["units"][name]["choices_sha256"] == man["choices_sha256"]
    assert doc["units"][name]["result"]["buckets_exist"] != "a part of the earlier protocol"
    assert RR.verify(os.path.join(out, "results")) == []


def test_two_parts_of_earlier_locks_with_one_name_are_both_kept(ran, capture, tmp_path):
    out = _copy(ran[0], str(tmp_path / "twice"))
    name = "b__mid_block__empty"
    stale = _json(_part(out, name))
    del stale["protocol"]
    stale["choices_sha256"] = "0" * 64
    stale["result"]["buckets_exist"] = "a part of an earlier lock"
    first = os.path.join(out, "results", "earlier", "0" * 16, "parts", name + ".json")
    os.makedirs(os.path.dirname(first))
    _write(dict(stale, note="set aside before"), first)          # an archive of the same name is already there
    with open(first, "rb") as fh:
        kept = fh.read()
    _write(stale, _part(out, name))
    RR.main(variant="reads", capture=capture, out=out, **READS)
    with open(first, "rb") as fh:
        assert fh.read() == kept                                 # never replaced
    second = os.path.join(out, "results", "earlier", "0" * 16, "parts", name + "_2.json")
    assert _json(second) == stale
    man = _json(out, "results", "manifest.json")
    assert [e["path"] for e in man["earlier_protocol_parts"]] == [f"earlier/{'0' * 16}/parts/{name}.json",
                                                                 f"earlier/{'0' * 16}/parts/{name}_2.json"]
    assert RR.verify(os.path.join(out, "results")) == []


def _another_identity(out, how):
    """The lock of ``out`` made a lock of another protocol identity or of none (as before the identity existed), whole
    in itself (its checksum written again); or an unfinished lock with one part of another identity."""
    if how == "a part of another identity":
        os.remove(os.path.join(out, "lock", "choices.json"))
        os.remove(os.path.join(out, "lock", "choices.sha256"))
        parts = os.path.join(out, "lock", "parts")
        name = sorted(os.listdir(parts))[0]
        p = _json(parts, name)
        p["protocol"] = "0" * 16
        _write(p, parts, name)
        return
    for rel in ("settings.json", "choices.json"):
        doc = _json(out, "lock", rel)
        if how == "unstamped":
            del doc["protocol"]
            doc.pop("protocol_id", None)
        else:
            doc["protocol"] = dict(doc["protocol"], e_fixed_tap_runs=1)
            if "protocol_id" in doc:
                doc["protocol_id"] = RR.protocol_id(doc["protocol"])
        _write(doc, out, "lock", rel)
    with open(os.path.join(out, "lock", "choices.sha256"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(RR.sha256(os.path.join(out, "lock", "choices.json")) + "\n")


@pytest.mark.parametrize("how", ["unstamped", "another identity", "a part of another identity"])
def test_a_lock_of_another_protocol_is_refused_and_every_byte_stays_where_it_is(ran, capture, tmp_path, how):
    out = _copy(ran[0], str(tmp_path / how.replace(" ", "_")))
    _another_identity(out, how)
    before = _snapshot(out)
    with pytest.raises(ValueError, match="choose another out="):
        RR.main(variant="lock", capture=capture, out=out, **READS)
    assert _snapshot(out) == before                              # nothing written, moved or removed
    if how != "a part of another identity":
        with pytest.raises(ValueError, match="choose another out="):
            RR.main(variant="reads", capture=capture, out=out, **READS)
        assert _snapshot(out) == before
    assert not os.path.exists(os.path.join(out, "earlier"))


# ------------------------------------------------------------------ read (e) twice at the fixed tap
def test_read_e_is_computed_twice_at_the_fixed_tap_and_once_elsewhere(ran):
    out, _ = ran
    doc = _json(out, "results", "read_e.json")
    for name, unit in doc["units"].items():
        if unit["tap"] == FIXED:
            rep = unit["repeat"]
            assert rep["status"] == "done" and rep["result"] is not None
            assert rep["comparison"]["all_agree"]
            # on the processor the two runs are equal
            assert rep["comparison"]["largest_share_difference"] == 0.0
            assert rep["comparison"]["largest_gain_difference"] == 0.0
            assert rep["comparison"]["draws_ordered_differently"] == 0
            assert unit["run_a"]["status"] == "done" and unit["computed"].startswith("twice")
        else:
            assert "repeat" not in unit and unit["computed"] == "once (by design)"
    v = _json(out, "results", "verdicts.json")
    e = v["read_e_fixed_tap"]
    assert e["state"] == "the two runs agree on the stop statements" and e["faults"] == []
    # with 3 draws a control no step can pass (20 (1 + 0) > 3 + 1): both statements hold, read at the fixed tap
    assert e["statements"]["no_step"]["record"] == e["statements"]["no_text"]["record"] == RR.HELD
    assert e["selection_design_stops"] is True and RR.E_STOP_WORDS["no_step"] in v["verdicts"]
    choices = _json(out, "lock", "choices.json")
    assert e["roster"]["steps"]["diff"] == list(choices["units"][f"e__{FIXED}__diff"]["choice"])
    assert e["roster"]["draws"] == READS["draws"] and e["roster"]["taps"] == [FIXED, "mid_block"]
    assert e["roster"]["protocol"] == choices["protocol_id"]
    assert e["roster"]["states"] == {d: RR.states_model(choices["units"][f"e__{FIXED}__{d}"]["choice"])
                                     for d in ("empty", "diff")}
    # every step record of both runs carries the kinds of its values that are not finite (here: none)
    for name, unit in doc["units"].items():
        if unit["tap"] == FIXED:
            assert "attempt" not in unit["repeat"]                              # run B ended: no attempt is kept
            for res in (unit["result"], unit["repeat"]["result"]):
                assert all(g["not_finite_kinds"] == {"observed": None, "draws": {}} for g in res["gains"].values())
    assert {d: x["part"] for d, x in e["other_taps"]["taps"]["mid_block"].items()} == {"empty": "present",
                                                                                        "diff": "present"}
    md = open(os.path.join(out, "results", "read_e.md"), encoding="utf-8").read()
    assert "What the second run does not test" in md
    runs = [x for x in _timing_lines(out) if "run" in x]
    assert {(r["unit"], r["run"], r["status"]) for r in runs} >= {(f"e__{FIXED}__empty", "A", "done"),
                                                                   (f"e__{FIXED}__empty", "B", "started"),
                                                                   (f"e__{FIXED}__empty", "B", "done")}
    # every run's line names the lock, the unit and one execution of the job; that name is in no lock or result file
    assert all(r["choices_sha256"] == v["choices_sha256"] and r["protocol_id"] == choices["protocol_id"] for r in runs)
    attempts = {r["attempt"] for r in runs}
    assert len(attempts) == 1
    for folder in ("lock", "results"):
        for path, data in _snapshot(os.path.join(out, folder)).items():
            assert next(iter(attempts)).encode() not in data, path


@pytest.mark.parametrize("status", ["not started", "failed", "interrupted"])
def test_a_part_with_run_a_alone_is_kept_and_pauses_through_the_resume_and_the_assembly(ran, capture, tmp_path,
                                                                                         monkeypatch, status):
    out = _copy(ran[0], str(tmp_path / status.replace(" ", "_")))
    name = f"e__{FIXED}__empty"
    path = os.path.join(out, "results", "parts", name + ".json")
    part = _json(path)
    run_a = part["result"]
    part["repeat"].update(status=status, result=None, reason="set by the test")
    part["repeat"].pop("comparison", None)
    attempt = [x for x in _timing_lines(out) if x.get("unit") == name and x.get("run") == "A"][-1]["attempt"]
    if status != "failed":                                       # a pending checkpoint carries the attempt that wrote it
        part["repeat"]["attempt"] = attempt
    _write(part, path)
    if status == "not started":                                  # the timing record as such a stop leaves it
        _write_timing_lines(out, [x for x in _timing_lines(out) if not (x.get("unit") == name and x.get("run") == "B")])
    calls = []
    real = SR.e_read
    monkeypatch.setattr(SR, "e_read", lambda *a, **k: calls.append(a[9]) or real(*a, **k))
    RR.main(variant="reads", capture=capture, out=out, **READS)
    assert calls == []                                           # neither run A nor run B is computed again
    doc = _json(out, "results", "read_e.json")
    assert doc["units"][name]["result"] == run_a and doc["units"][name]["repeat"]["status"] == status
    v = _json(out, "results", "verdicts.json")
    assert v["read_e_fixed_tap"]["state"] == "paused: no second run"
    assert v["read_e_fixed_tap"]["missing_second_run"] == {"empty": status}
    assert any("paused: no second run" in x for x in v["verdicts"])
    assert not set(v["verdicts"]) & DECISIVE                     # a stop is reported as observed once, never fired
    # the attempt stays in the pending checkpoint and in no assembled file
    assert ("attempt" in _json(path)["repeat"]) == (status != "failed")
    assert "attempt" not in doc["units"][name]["repeat"]
    for rel in ("read_e.json", "read_e.md", "verdicts.json", "manifest.json"):
        with open(os.path.join(out, "results", rel), "rb") as fh:
            assert attempt.encode() not in fh.read(), rel
    # a second resume does not clear the pause
    RR.main(variant="reads", capture=capture, out=out, **READS)
    assert _json(out, "results", "verdicts.json")["read_e_fixed_tap"]["state"] == "paused: no second run"


def test_a_failed_run_b_is_kept_with_run_a(ran, capture, tmp_path, monkeypatch):
    out = _copy(ran[0], str(tmp_path / "fails"))
    name = f"e__{FIXED}__diff"
    original = _json(out, "results", "parts", name + ".json")
    os.remove(os.path.join(out, "results", "parts", name + ".json"))
    real = SR.e_read
    seen = []

    def second_fails(*a, **k):
        if a[9].endswith(f"/e/{FIXED}/diff"):
            seen.append(a[9])
            if len(seen) == 2:
                raise RuntimeError("run B stopped by the test")
        return real(*a, **k)

    monkeypatch.setattr(SR, "e_read", second_fails)
    RR.main(variant="reads", capture=capture, out=out, **READS)
    part = _json(out, "results", "parts", name + ".json")
    assert len(seen) == 2 and part["repeat"]["status"] == "failed" and "run B stopped" in part["repeat"]["reason"]
    assert part["repeat"]["result"] is None and part["result"] == original["result"]
    assert "attempt" not in part["repeat"]                        # run B ended (failed): the attempt is removed
    v = _json(out, "results", "verdicts.json")
    assert v["read_e_fixed_tap"]["state"] == "paused: no second run"
    assert _run_b_statuses(out, name) == ["started", "failed"]     # timed as failed, never as done


def _run_b_statuses(out, name):
    """The statuses of run B's timing lines of a unit, by the last execution that computed its run A."""
    lines = [x for x in _timing_lines(out) if x.get("unit") == name and "run" in x]
    attempt = [x for x in lines if x["run"] == "A"][-1]["attempt"]
    return [x["status"] for x in lines if x["run"] == "B" and x["attempt"] == attempt]


@pytest.mark.parametrize("fault", ["the coverage differs", "the two runs cannot be compared"])
def test_a_run_b_that_fails_its_checks_is_timed_failed_never_done(ran, capture, tmp_path, monkeypatch, fault):
    out = _copy(ran[0], str(tmp_path / "checks"))
    name = f"e__{FIXED}__empty"
    os.remove(_part(out, name))                                  # made again: run A, then run B
    tag = f"{READS.get('tag', RR.DEFAULTS['tag'])}/e/{FIXED}/empty"
    real_read, real_ranges = SR.e_read, SR.ranges_read
    reads, ranges = [], []

    def e_read(*a, **k):
        r = real_read(*a, **k)
        if a[9] == tag:
            reads.append(a[9])
            if fault == "the two runs cannot be compared" and len(reads) == 2:   # run B holds one step less
                step = sorted(m for m in r["gains"] if m.startswith("text:"))[0]
                r["gains"].pop(step)
                r["share"].pop(step)
        return r

    def ranges_read(*a, **k):
        r = real_ranges(*a, **k)
        ranges.append(1)                                         # only this unit is computed: run A, then run B
        if fault == "the coverage differs" and len(ranges) == 2:
            r["coverage"] = float(r["coverage"]) + 0.125
        return r

    monkeypatch.setattr(SR, "e_read", e_read)
    monkeypatch.setattr(SR, "ranges_read", ranges_read)
    with pytest.raises(RuntimeError, match="coverage differs" if fault == "the coverage differs" else "other steps"):
        RR.main(variant="reads", capture=capture, out=out, **READS)
    part = _json(_part(out, name))
    assert part["repeat"]["status"] == "failed" and fault in part["repeat"]["reason"]
    assert part["repeat"]["result"] is None and "attempt" not in part["repeat"]
    assert _run_b_statuses(out, name) == ["started", "failed"]     # never "done": its checks did not pass


def _without_its_first_text_step(r):
    step = sorted(m for m in r["gains"] if m.startswith("text:"))[0]
    r["gains"].pop(step)
    r["share"].pop(step)


def _one_draw_short(r):
    for m, g in list(r["gains"].items()):
        r["gains"][m] = S.against(g["observed"], g["draws"][:-1])


LOCKED_FRAMES = {   # case: (the dictionary, the runs changed as read (e) returns them, the change, what the fault says)
    "the same text step missing in both runs": ("diff", "ab", _without_its_first_text_step,
                                                "run A: its gains hold other steps than the lock's"),
    "every step one draw short in both runs": ("empty", "ab", _one_draw_short,
                                               "run A: the step cell: 2 draws, not the registered 3"),
    "run B's recorded count at or above": (
        "empty", "b", lambda r: r["gains"]["cell"].update(at_or_above=r["gains"]["cell"]["at_or_above"] + 1),
        "run B: the step cell: its recorded count at or above"),
    "run B's recorded number of draws": ("empty", "b", lambda r: r["gains"]["cell"].update(m=4),
                                         "run B: the step cell: its recorded number of draws 4"),
    "run B's recorded pass": ("empty", "b", lambda r: r["gains"]["cell"].update(passes=True),
                              "run B: the step cell: its recorded pass True"),
}


@pytest.mark.parametrize("case", sorted(LOCKED_FRAMES))
def test_a_run_b_is_never_done_while_either_run_is_not_the_locks_frame(ran, capture, tmp_path, monkeypatch, case):
    out = _copy(ran[0], str(tmp_path / "locked_frame"))
    dictionary, changed, change, want = LOCKED_FRAMES[case]
    name = f"e__{FIXED}__{dictionary}"
    os.remove(_part(out, name))                                  # made again: run A, then run B
    tag = f"{READS.get('tag', RR.DEFAULTS['tag'])}/e/{FIXED}/{dictionary}"
    real = SR.e_read
    seen = []

    def e_read(*a, **k):
        r = real(*a, **k)
        if a[9] == tag:
            seen.append(a[9])
            if "ab"[len(seen) - 1] in changed:                   # run A is the first call, run B the second
                change(r)
        return r

    monkeypatch.setattr(SR, "e_read", e_read)
    # the two runs are comparable with each other (the same steps, the same numbers of draws, the same coverage)
    with pytest.raises(RuntimeError, match="the frame of the runs is not the lock's"):
        RR.main(variant="reads", capture=capture, out=out, **READS)
    assert len(seen) == 2                                        # run A and run B only: no new fit and no retry
    rep = _json(_part(out, name))["repeat"]
    assert rep["status"] == "failed" and rep["result"] is None and "comparison" not in rep and "attempt" not in rep
    assert "the frame of the runs is not the lock's" in rep["reason"] and want in rep["reason"], rep["reason"]
    assert _run_b_statuses(out, name) == ["started", "failed"]     # never timed, nor published, as done
    # the resume computes nothing again, and the verdict pauses on run A's own frame or on the second run that failed
    RR.main(variant="reads", capture=capture, out=out, **READS)
    assert len(seen) == 2
    v = _json(out, "results", "verdicts.json")
    e = v["read_e_fixed_tap"]
    if changed == "ab":
        assert e["state"] == "paused: incomplete" and any(want in f for f in e["faults"]), e["faults"]
    else:
        assert e["state"] == "paused: no second run" and e["missing_second_run"] == {dictionary: "failed"}
    assert not set(v["verdicts"]) & DECISIVE


def test_a_split_of_an_aggregate_stop_statement_pauses_through_the_assembly(ran_19, capture, tmp_path):
    out = _copy(ran_19, str(tmp_path / "split"))
    for d in ("empty", "diff"):
        def every_step_fails(p, d=d):
            for run in "ab":
                for m in _gains(p, run):
                    _gains(p, run)[m] = S.against(-1.0, [0.0] * 19)      # under its bar, by the pass rule
            if d == "empty":
                _gains(p, "b")["patch"] = S.against(1.0, [0.0] * 19)     # one step passes, in run B only
        _edit(out, f"e__{FIXED}__{d}", every_step_fails)
    RR.main(variant="reads", capture=capture, out=out, **dict(READS, **DRAWS_19))
    v = _json(out, "results", "verdicts.json")
    e = v["read_e_fixed_tap"]
    assert e["faults"] == [] and e["state"] == "paused: the stop statement split"
    assert e["statements"]["no_step"]["record"] == RR.SPLIT
    assert e["statements"]["no_step"]["passing_in_b_only"] == [["empty", "patch"]]
    assert any("paused: the stop statement split" in x for x in v["verdicts"])
    assert RR.E_STOP_WORDS["no_step"] not in v["verdicts"] and RR.E_CONSEQUENCES["no_step"] not in v["verdicts"]
    assert RR.E_STOP_WORDS["no_text"] in v["verdicts"]           # the statement on which both runs agree


def _drop_first_text_step(p):
    step = sorted(m for m in p["result"]["gains"] if m.startswith("text:"))[0]
    for res in (p["result"], p["repeat"]["result"]):
        res["gains"].pop(step)
        res["share"].pop(step)


FRAME_FAULTS = {   # case: (the fixed-tap part, how it is changed, what the fault says); the job's draws: 3
    "unequal draws": ("empty", lambda p: _gains(p, "b").update(cell=S.against(0.5, [0.0, 0.0])),
                      "run B: the step cell: 2 draws, not the registered 3"),
    "two draw lists shorter than the number of draws alike": (
        "empty", lambda p: [_gains(p, r).update(cell=S.against(0.5, [0.0, 0.0])) for r in "ab"],
        "run A: the step cell: 2 draws, not the registered 3"),
    "asymmetric keys": ("empty", lambda p: [p["repeat"]["result"][k].pop("cell") for k in ("gains", "share")],
                        "run B: its gains hold other steps than the lock's"),
    "a missing text step": ("diff", _drop_first_text_step, "run A: its gains hold other steps than the lock's"),
    "a recorded count that is not its draws'": (
        "empty", lambda p: _gains(p, "a")["cell"].update(at_or_above=_gains(p, "a")["cell"]["at_or_above"] + 1),
        "is not its draws' count"),
    "a recorded number of draws that is not its draws'": (
        "empty", lambda p: _gains(p, "a")["cell"].update(m=4), "its recorded number of draws 4"),
    "a recorded pass that is not the pass rule's": (
        "empty", lambda p: _gains(p, "a")["cell"].update(passes=True), "its recorded pass True"),
}


@pytest.mark.parametrize("case", sorted(FRAME_FAULTS))
def test_a_fixed_tap_frame_that_is_not_whole_pauses_through_the_assembly(ran, capture, tmp_path, case):
    out = _copy(ran[0], str(tmp_path / "frame"))
    dictionary, edit, want = FRAME_FAULTS[case]
    _edit(out, f"e__{FIXED}__{dictionary}", edit)
    RR.main(variant="reads", capture=capture, out=out, **READS)
    v = _json(out, "results", "verdicts.json")
    e = v["read_e_fixed_tap"]
    assert e["state"] == "paused: incomplete" and e["statements"] == {}
    assert any(want in f for f in e["faults"]), (want, e["faults"])
    assert not set(v["verdicts"]) & DECISIVE and any("paused: incomplete" in x for x in v["verdicts"])
    # the same job without the change: both statements hold
    assert _json(ran[0], "results", "verdicts.json")["read_e_fixed_tap"]["selection_design_stops"] is True


def test_a_sole_witness_at_another_tap_keeps_neither_statement_from_holding(ran, capture, tmp_path):
    out = _copy(ran[0], str(tmp_path / "other_tap"))
    for d in ("empty", "diff"):
        def every_step_passes(p):
            for m in p["result"]["gains"]:
                p["result"]["gains"][m] = S.against(1.0, [0.0] * 19)     # above its bar, by its own 19 draws
        _edit(out, f"e__mid_block__{d}", every_step_passes)
    RR.main(variant="reads", capture=capture, out=out, **READS)
    v = _json(out, "results", "verdicts.json")
    e = v["read_e_fixed_tap"]
    assert e["faults"] == [] and e["state"] == "the two runs agree on the stop statements"
    assert e["statements"]["no_step"]["record"] == e["statements"]["no_text"]["record"] == RR.HELD
    assert RR.E_STOP_WORDS["no_step"] in v["verdicts"] and RR.E_STOP_WORDS["no_text"] in v["verdicts"]
    passing = e["other_taps"]["taps"]["mid_block"]["diff"]["steps_above_their_bar"]
    assert passing == sorted(_json(_part(out, "e__mid_block__diff"))["result"]["gains"])


def test_without_the_fixed_tap_read_e_is_incomplete_and_the_other_tap_decides_nothing(ran_without_the_fixed_tap):
    v = _json(ran_without_the_fixed_tap, "results", "verdicts.json")
    e = v["read_e_fixed_tap"]
    assert e["state"] == "paused: incomplete" and e["fixed_tap_parts"] == []
    assert any("the fixed tap is not among the job's taps" in f for f in e["faults"])
    assert any("holds no choice of read e" in f for f in e["faults"])
    assert {d: x["part"] for d, x in e["other_taps"]["taps"]["mid_block"].items()} == {"empty": "present",
                                                                                        "diff": "present"}
    assert not set(v["verdicts"]) & DECISIVE


def _no_text_steps(job):
    choice = job.choices["units"][f"e__{FIXED}__diff"]["choice"]
    for m in [m for m in choice if m.startswith("text:")]:
        choice.pop(m)


LOCK_ROSTERS = {   # case: (how the lock or the setting the job reads is changed in memory, what the fault says)
    "no choice of the caption difference": (lambda job: job.choices["units"].pop(f"e__{FIXED}__diff"),
                                            "holds no choice of read e for the caption-difference dictionary"),
    "a choice that is not a record": (
        lambda job: job.choices["units"][f"e__{FIXED}__empty"].update(choice=["level", "cell", "patch"]),
        "holds no choice of read e for the empty-prompt dictionary"),
    "a choice without the patch step": (lambda job: job.choices["units"][f"e__{FIXED}__empty"]["choice"].pop("patch"),
                                        "lack ['patch']"),
    "a choice without a text step": (_no_text_steps, "an empty text roster"),
    "a lock without its units": (lambda job: job.choices.pop("units"), "holds no choice of read e"),
    "a number of draws that is not a whole number": (lambda job: job.a.update(draws="many"), "whole number"),
    "taps without the fixed tap": (lambda job: setattr(job, "taps", ["mid_block"]),
                                   "the fixed tap is not among the job's taps"),
}


@pytest.mark.parametrize("case", sorted(LOCK_ROSTERS))
def test_a_lock_roster_that_is_missing_or_malformed_pauses_the_assembly_never_the_defaults(ran, capture, tmp_path,
                                                                                          case):
    out = _copy(ran[0], str(tmp_path / "roster"))
    job = _reads_job(capture, out)
    units = job.units("reads")
    edit, want = LOCK_ROSTERS[case]
    edit(job)
    job.assemble(units, os.path.join(out, "results"))
    v = _json(out, "results", "verdicts.json")
    e = v["read_e_fixed_tap"]
    assert e["state"] == "paused: incomplete" and any(want in f for f in e["faults"]), (want, e["faults"])
    assert not set(v["verdicts"]) & DECISIVE
    # the same parts with the lock as it is: both statements hold and the stop is read
    _reads_job(capture, out).assemble(units, os.path.join(out, "results"))
    assert _json(out, "results", "verdicts.json")["read_e_fixed_tap"]["selection_design_stops"] is True


class Stop(BaseException):
    """A stop from outside the job (as a signal leaves one), not an error the job catches."""


CUTS = {   # where the job is stopped from outside: (what is stopped, the status on disk, the status the resume reads)
    "(a) the checkpoint written, run B's start line not": ("before the start line", "not started", "not started"),
    "(b) run B's start line written, the rewrite not": ("after the start line", "not started", "interrupted"),
    "(c) the rewrite written, run B's fit not run": ("after the rewrite", "interrupted", "interrupted"),
    "(b) with run B's start line written twice": ("after the start line", "not started", "not started"),
}


@pytest.mark.parametrize("cut", sorted(CUTS))
def test_the_resume_reads_run_b_by_the_attempt_its_checkpoint_carries(ran, capture, tmp_path, monkeypatch, cut):
    out = _copy(ran[0], str(tmp_path / "boundary"))
    name = f"e__{FIXED}__empty"
    os.remove(_part(out, name))                                  # made again, by a new execution of the job
    where, on_disk, status = CUTS[cut]
    real_timing, real_write = RR.Job._run_timing, RR._write_json

    def timing(self, unit, run, started, st="done"):
        if unit == name and run == "B" and st == "started" and where != "after the rewrite":
            if where == "after the start line":
                real_timing(self, unit, run, started, st)
            raise Stop()
        return real_timing(self, unit, run, started, st)

    def write(obj, path):
        real_write(obj, path)
        if (where == "after the rewrite" and os.path.basename(path) == name + ".json"
                and (obj.get("repeat") or {}).get("status") == "interrupted"):
            raise Stop()

    monkeypatch.setattr(RR.Job, "_run_timing", timing)
    monkeypatch.setattr(RR, "_write_json", write)
    with pytest.raises(Stop):
        RR.main(variant="reads", capture=capture, out=out, **READS)
    monkeypatch.setattr(RR.Job, "_run_timing", real_timing)
    monkeypatch.setattr(RR, "_write_json", real_write)
    part = _json(_part(out, name))
    assert part["repeat"]["status"] == on_disk and part["repeat"]["result"] is None
    attempt = part["repeat"]["attempt"]                          # the pending checkpoint carries its attempt
    lines = _timing_lines(out)
    mine = [x for x in lines if x.get("unit") == name and x.get("choices_sha256") == part["choices_sha256"]
            and x.get("attempt") == attempt]
    assert [x["run"] for x in mine] == (["A"] if where == "before the start line" else ["A", "B"])
    # the first execution's own lines of run B are there too, by another attempt
    assert any(x.get("unit") == name and x.get("run") == "B" and x.get("attempt") != attempt for x in lines)
    # beside them, start lines of another lock, another protocol, another unit and another execution
    start = {"stage": "reads", "unit": name, "run": "B", "status": "started", "choices_sha256": part["choices_sha256"],
             "protocol_id": part["protocol"], "attempt": attempt}
    stale = [dict(start, choices_sha256="0" * 64), dict(start, protocol_id="0" * 16),
             dict(start, unit=f"e__{FIXED}__diff"), dict(start, attempt="another execution")]
    _write_timing_lines(out, lines + stale + ([start] if cut.endswith("twice") else []))
    calls = []
    real_read = SR.e_read
    monkeypatch.setattr(SR, "e_read", lambda *a, **k: calls.append(a[9]) or real_read(*a, **k))
    RR.main(variant="reads", capture=capture, out=out, **READS)    # the resume: nothing is computed again
    assert calls == []
    part = _json(_part(out, name))
    assert part["repeat"]["status"] == status and part["repeat"]["result"] is None
    assert part["repeat"]["attempt"] == attempt                  # still pending: the checkpoint keeps its attempt
    if cut.endswith("twice"):
        assert "not unique" in part["repeat"]["reason"]
    v = _json(out, "results", "verdicts.json")
    assert v["read_e_fixed_tap"]["state"] == "paused: no second run"
    assert v["read_e_fixed_tap"]["missing_second_run"] == {"empty": status}
    assert not set(v["verdicts"]) & DECISIVE
    for rel in ("read_e.json", "read_e.md", "verdicts.json", "manifest.json"):       # no assembled file holds it
        with open(os.path.join(out, "results", rel), "rb") as fh:
            assert attempt.encode() not in fh.read(), rel


# ------------------------------------------------------------------ the number of draws, the stamps, the states layer
@pytest.mark.parametrize("given", [True, 20.5, "many", None])
def test_a_number_of_draws_that_is_not_exact_pauses_read_e(ran, capture, tmp_path, given):
    out = _copy(ran[0], str(tmp_path / "draws"))
    job = _reads_job(capture, out)
    names = [job.unit_name(u) for u in job.units("reads") if u[0] == "e"]
    by = {"e": {n: RR.published_part(_json(_part(out, n))) for n in names}}   # the parts as the assembly reads them
    if given is None:
        job.a.pop("draws")                                       # the setting missing altogether
    else:
        job.a["draws"] = given
    roster = job.e_roster()
    assert roster["e_draws"] is None                             # never rounded, truncated or coerced
    e = RR.verdicts(by, job.cap.fixed_tap, job.digest, **roster)["read_e_fixed_tap"]
    assert e["state"] == "paused: incomplete" and any("whole number" in f for f in e["faults"]), e["faults"]
    # given exactly, as a command line gives it (text), the number is taken and the stop is read
    job.a["draws"] = str(READS["draws"])
    roster = job.e_roster()
    assert roster["e_draws"] == READS["draws"]
    assert RR.verdicts(by, job.cap.fixed_tap, job.digest, **roster)["read_e_fixed_tap"]["selection_design_stops"]


NOT_EXACT = {"true": True, "false": False, "a fraction": 20.5, "missing": None}   # None: no setting at all


@pytest.mark.parametrize("case", sorted(NOT_EXACT))
def test_read_e_makes_no_fit_with_a_number_of_draws_that_is_not_exact(ran, capture, tmp_path, monkeypatch, case):
    out = _copy(ran[0], str(tmp_path / "entry"))
    job = _reads_job(capture, out)                               # the lock checked with the settings it was made with
    logged = []
    job.log = logged.append
    if NOT_EXACT[case] is None:
        job.a.pop("draws")
    else:
        job.a["draws"] = NOT_EXACT[case]                         # the setting as read (e) is entered with it
    given = "missing" if NOT_EXACT[case] is None else repr(NOT_EXACT[case])
    reason = RR.E_DRAWS_NOT_EXACT.format(given=given)
    calls = []
    for owner, fn in ((SR, "e_read"), (SR, "ranges_read"), (S, "fit_logistic"), (RR.Job, "_locked_dictionary"),
                      (RR.Job, "_e_sets")):
        real = getattr(owner, fn)
        monkeypatch.setattr(owner, fn, lambda *a, real=real, fn=fn, **k: calls.append(fn) or real(*a, **k))
    results = os.path.join(out, "results")
    units = job.units("reads")
    for u in [u for u in units if u[0] == "e"]:
        part = job.read_e(u[1], u[2], results)                   # read (e)'s entry, as the reads call it
        assert calls == []                                       # no fit, and no other work of read (e)
        assert part["result"] is None and "repeat" not in part and part["computed"] == "not made"
        assert part["not_made"] == reason
        RR._write_json(job._stamped(part, job.unit_name(u)), _part(out, job.unit_name(u)))   # as the reads write it
    assert len(logged) == 4 and all(reason in x for x in logged)
    assert not any(x.get("attempt") == job.attempt for x in _timing_lines(out))            # no run was timed
    # assembled against the lock's roster as the lock was made (the setting given back), so that the pause below is
    # the parts' own; a setting that is not exact pauses the roster too (the test above)
    job.a["draws"] = READS["draws"]
    job.assemble(units, results)
    v = _json(out, "results", "verdicts.json")
    e = v["read_e_fixed_tap"]
    assert e["state"] == "paused: incomplete" and e["statements"] == {} and e["roster"]["draws"] == READS["draws"]
    assert e["faults"] == [f"the {d} dictionary's part was not made: {reason}"
                           for d in ("empty-prompt", "caption-difference")], e["faults"]
    assert not set(v["verdicts"]) & DECISIVE and any("paused: incomplete" in x for x in v["verdicts"])
    assert {d: x["part"] for d, x in e["other_taps"]["taps"]["mid_block"].items()} == {"empty": "not made",
                                                                                        "diff": "not made"}
    assert "Not made:" in open(os.path.join(out, "results", "read_e.md"), encoding="utf-8").read()


STAMPS = {   # case: (how the fixed-tap part on disk is changed, what the fault says)
    "another unit": (lambda p: p.update(unit="e__mid_block__empty"), "stamped with the unit"),
    "another lock": (lambda p: p.update(choices_sha256="0" * 64), "stamped with the lock"),
    "another protocol identity": (lambda p: p.update(protocol="0" * 16), "stamped with the protocol identity"),
    "another states layer": (lambda p: p["repeat"].update(states_model="text:lm_last_token_layer_99"),
                             "names the states layer"),
}


@pytest.mark.parametrize("case", sorted(STAMPS))
def test_a_fixed_tap_part_stamped_otherwise_than_the_lock_pauses_the_assembly(ran, capture, tmp_path, case):
    out = _copy(ran[0], str(tmp_path / "stamps"))
    edit, want = STAMPS[case]
    _edit(out, f"e__{FIXED}__empty", edit)
    job = _reads_job(capture, out)
    job.assemble(job.units("reads"), os.path.join(out, "results"))
    v = _json(out, "results", "verdicts.json")
    e = v["read_e_fixed_tap"]
    assert e["state"] == "paused: incomplete" and any(want in f for f in e["faults"]), (want, e["faults"])
    assert not set(v["verdicts"]) & DECISIVE


@pytest.mark.parametrize("kinds", ["kept", "not recorded"])
def test_a_draw_of_minus_infinity_is_read_back_through_the_part_and_the_assembly(ran, capture, tmp_path, kinds):
    out = _copy(ran[0], str(tmp_path / "kinds"))
    name = f"e__{FIXED}__empty"
    part = _json(_part(out, name))
    for run in ("a", "b"):
        g = _gains(part, run)["cell"]
        _gains(part, run)["cell"] = S.against(g["observed"], [float("-inf")] + list(g["draws"][1:]))
    RR.e_mark_not_finite(part["result"])
    RR.e_mark_not_finite(part["repeat"]["result"])
    if kinds == "not recorded":
        del part["result"]["gains"]["cell"]["not_finite_kinds"]  # as a record written without the kinds
    RR._write_json(part, _part(out, name))                       # the results' own writer: the draw is stored as null
    stored = _json(_part(out, name))["result"]["gains"]["cell"]
    assert stored["draws"][0] is None
    job = _reads_job(capture, out)
    job.assemble(job.units("reads"), os.path.join(out, "results"))
    e = _json(out, "results", "verdicts.json")["read_e_fixed_tap"]
    if kinds == "kept":
        assert stored["not_finite_kinds"]["draws"] == {"0": "-inf"}
        assert e["faults"] == [] and e["state"] == "the two runs agree on the stop statements"
        doc = _json(out, "results", "read_e.json")["units"][name]["result"]["gains"]["cell"]
        assert RR.e_step_values(doc)[1][0] == float("-inf")      # the assembled file keeps the kind
    else:
        assert e["state"] == "paused: incomplete"
        assert any("stored as null without its kind" in f for f in e["faults"]), e["faults"]
