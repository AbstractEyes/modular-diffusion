"""Read (b)'s size rule and stability statistic as settings: with the defaults the same numbers by the same work as the
plain code (counting spies on the fits, the Gaussians, the encodings and the moves of codes to the processor); the
size rule on the excess over a Gaussian of each fold's training rows; the cosine weighted by use, computed only when
named, with its two flags, its guard on a half with no use (and an eligibility left undecided when the data's record
is missing) and the raw values of every draw. Read (e) at the fixed tap, on handed results: its two statements read
there only, against the roster a lock gives (its steps, its exact number of draws, its protocol identity and states
layers, each part's stamps), from two runs; the margin, the pass and the kind of a value that is not a finite number,
kept through the results' JSON (each draw by its position as the writer writes it), and the largest difference of the
gains read on the values read back; the states layer; when run B counts as started, by the attempt its part carries;
the number of draws checked as given, before anything runs."""
import json
import math
import struct

import pytest
import torch

import reads_b_before as before
from geolip.modular_diffusion.capture import screen_reads as SR
from geolip.modular_diffusion.capture import screen_stats as S
from geolip.modular_diffusion.experiments import response_screen_reads as RR


# ------------------------------------------------------------------ helpers
def differences(a, b, path="") -> list:
    """The paths at which two results differ: numbers by their 8 bytes (a value that is not a number equals only
    another such value), tensors by dtype and content."""
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) and math.isnan(b):
            return []
        return [] if struct.pack("<d", a) == struct.pack("<d", b) else [path]
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        if a.dtype != b.dtype or a.shape != b.shape:
            return [path]
        if a.is_floating_point():
            same = bool((a.isnan() == b.isnan()).all()) and torch.equal(a.nan_to_num(), b.nan_to_num())
        else:
            same = torch.equal(a, b)
        return [] if same else [path]
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return [f"{path}: keys {sorted(set(a) ^ set(b))}"]
        return [d for k in a for d in differences(a[k], b[k], f"{path}/{k}")]
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return [f"{path}: length"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in differences(x, y, f"{path}[{i}]")]
    return [] if (type(a) is type(b) and a == b) else [path]


class Moves(torch.Tensor):
    """A code tensor that counts its moves to the processor."""
    count = [0]

    def cpu(self, *args, **kw):
        Moves.count[0] += 1
        return super().cpu(*args, **kw)


def install_spies(monkeypatch, moves=False):
    """Counting spies on ``fit_dictionary`` (with each call's tag and rounds), ``Gaussian`` and ``encode``; with
    ``moves`` the codes ``encode`` returns count their ``.cpu()`` moves."""
    calls = {"fit": [], "gaussian": 0, "encode": 0}
    real_fit, real_gauss, real_encode = S.fit_dictionary, S.Gaussian, S.encode

    def fit(v, k, a, tag, rounds=50, *args, **kw):
        calls["fit"].append((k, a, tag, rounds))
        return real_fit(v, k, a, tag, rounds, *args, **kw)

    class Gaussian(real_gauss):
        def __init__(self, x):
            calls["gaussian"] += 1
            super().__init__(x)

    def encode(*args, **kw):
        calls["encode"] += 1
        i, v = real_encode(*args, **kw)
        return (i.as_subclass(Moves), v.as_subclass(Moves)) if moves else (i, v)

    monkeypatch.setattr(S, "fit_dictionary", fit)
    monkeypatch.setattr(S, "Gaussian", Gaussian)
    monkeypatch.setattr(S, "encode", encode)
    Moves.count[0] = 0
    return calls


def planted_pairs(seed, n, d, per=20, noise=0.01):
    """Eight prototypes in +/- pairs (the suite's planted dictionary), ``per`` tokens a picture."""
    gen = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(d, 4, generator=gen))
    p0 = torch.cat([q.T, -q.T])
    idx = torch.randint(8, (n,), generator=gen)
    y = (torch.rand(n, generator=gen) + 0.5)[:, None] * p0[idx] + noise * torch.randn(n, d, generator=gen)
    return y, torch.arange(n) // per


def smooth_gaussian(seed, n, d):
    gen = torch.Generator().manual_seed(seed)
    cov = torch.exp(-((torch.arange(d)[:, None] - torch.arange(d)[None]) ** 2) / 50.0).double() + \
        1e-3 * torch.eye(d).double()
    return (torch.randn(n, d, generator=gen).double() @ torch.linalg.cholesky(cov).T).float()


def folds_of(pic, k=5, tag="folds"):
    f = S.grouped_folds(sorted(set(pic.tolist())), k, tag)
    return S.fold_of_rows(pic, f)


def locked_at(y, k, a, tag, rounds):
    sc = S.Scaling.fit(y)
    v, _ = S.unit_view(y, sc)
    rec: list = []
    p = S.fit_dictionary(v, k, a, f"{tag}/locked", rounds, record=rec)
    return {"prototypes": p, "mean": sc.mean, "std": sc.std, "K": k, "active": a,
            "start_residuals": torch.tensor(rec, dtype=torch.float64)}


GRID = [(4, 1), (8, 1), (8, 2)]


# ------------------------------------------------------------------ the size rule
@pytest.mark.parametrize("fixture", ["planted", "smooth"])
def test_the_plain_size_rule_returns_the_same_numbers_by_the_same_work(monkeypatch, fixture):
    y, pic = planted_pairs(3, 1200, 16)
    if fixture == "smooth":
        y = smooth_gaussian(4, 1200, 16)
    folds = folds_of(pic)
    calls = install_spies(monkeypatch)
    old = before.b_choose(y, pic, folds, 5, GRID, "choose", rounds=20)
    old_calls = {"fit": list(calls["fit"]), "gaussian": calls["gaussian"], "encode": calls["encode"]}
    calls["fit"].clear()
    calls["gaussian"] = calls["encode"] = 0
    new = SR.b_choose(y, pic, folds, 5, GRID, "choose", rounds=20)
    assert new.pop("size_rule") == "frozen"
    assert differences(old, new) == []
    assert calls["fit"] == old_calls["fit"]                     # the same fits, under the same tags and rounds
    assert calls["gaussian"] == old_calls["gaussian"] == 0      # no replicate is drawn
    assert calls["encode"] == old_calls["encode"]
    # the excess rule adds exactly each fold's replicates: one Gaussian a fold, every size a replicate
    calls["fit"].clear()
    calls["gaussian"] = 0
    ex = SR.b_choose(y, pic, folds, 5, GRID, "choose", rounds=20, size_rule="excess", fold_nulls=2)
    assert calls["gaussian"] == 5
    assert len(calls["fit"]) == len(old_calls["fit"]) + 5 * 2 * len(GRID)
    assert differences(ex["grid"], old["grid"]) == []           # the data's fold values are the plain rule's


def test_the_size_rule_is_checked():
    y, pic = planted_pairs(3, 400, 8)
    with pytest.raises(ValueError, match="size_rule"):
        SR.b_choose(y, pic, folds_of(pic), 5, [(2, 1)], "x", rounds=3, size_rule="largest")
    with pytest.raises(ValueError, match="fold_nulls"):
        SR.b_choose(y, pic, folds_of(pic), 5, [(2, 1)], "x", rounds=3, size_rule="excess", fold_nulls=0)


def clusters(seed, npic=100, per=40, d=16, k=8):
    """``k`` clusters of random unit centers, a gain and a little noise a token (one active bucket)."""
    g = torch.Generator().manual_seed(seed)
    c = torch.nn.functional.normalize(torch.randn(k, d, generator=g), dim=1)
    n = npic * per
    gain = 1 + 0.1 * torch.randn(n, 1, generator=g)
    y = c[torch.randint(k, (n,), generator=g)] * gain + 0.06 * torch.randn(n, d, generator=g)
    return y, torch.arange(n) // per


def test_on_eight_clusters_the_excess_rule_takes_eight_by_one_where_the_plain_rule_takes_the_largest():
    y, pic = clusters(1)
    ch = SR.b_choose(y, pic, pic % 5, 5, GRID, "eight", rounds=50, size_rule="excess", fold_nulls=3)
    assert ch["sizes"]["frozen"] == "8x2", ch["sizes"]          # the largest size of the grid
    assert ch["sizes"]["excess"] == "8x1", ch["sizes"]
    assert (ch["K"], ch["active"]) == (8, 1) and ch["size_rule"] == "excess"
    plain = SR.b_choose(y, pic, pic % 5, 5, GRID, "eight", rounds=50)
    assert (plain["K"], plain["active"]) == (8, 2)


def test_on_a_gaussian_the_excess_is_reported_with_its_standard_error_at_every_size():
    y = smooth_gaussian(5, 2000, 16)
    pic = torch.arange(2000) // 20
    ch = SR.b_choose(y, pic, pic % 5, 5, GRID, "gauss", rounds=20, size_rule="excess", fold_nulls=2)
    ex = ch["excess"]
    assert set(ex["contrast"]) == {f"{k}x{a}" for k, a in GRID}
    for name, c in ex["contrast"].items():
        assert len(c["folds"]) == 5 and math.isfinite(c["mean"]) and math.isfinite(c["se"]) and c["se"] >= 0
        assert all(len(r) == 2 for r in ex["replicates"][name])
        # d is the data's fold value minus the mean of that fold's replicates
        for f in range(5):
            assert c["folds"][f] == ch["grid"][name]["folds"][f] - sum(ex["replicates"][name][f]) / 2
    assert ch["sizes"]["excess"] in ex["contrast"] and ch["sizes"]["frozen"] in ex["contrast"]


def test_the_rounds_reach_the_fold_replicates_fits(monkeypatch):
    y, pic = planted_pairs(6, 800, 8)
    calls = install_spies(monkeypatch)
    SR.b_choose(y, pic, folds_of(pic), 5, [(2, 1), (4, 1)], "depth", rounds=7, size_rule="excess", fold_nulls=2)
    reps = [c for c in calls["fit"] if "/null" in c[2]]
    assert len(reps) == 5 * 2 * 2 and all(c[3] == 7 for c in reps)
    assert all(c[3] == 7 for c in calls["fit"])
    assert {c[2] for c in reps} == {f"depth/fold{f}/null{r}/{k}x1" for f in range(5) for r in range(2) for k in (2, 4)}


# ------------------------------------------------------------------ the cosine weighted by use
def _b_inputs(seed=11, n=1200, d=16):
    y, pic = planted_pairs(seed, n, d)
    npic = int(pic.max()) + 1
    fit, read = pic < npic // 2, pic >= npic // 2
    return y[fit], y[read], pic[read] - npic // 2, npic // 2


@pytest.mark.parametrize("k,a", [(8, 1), (8, 2)])
def test_the_default_statistic_returns_the_same_numbers_by_the_same_work(monkeypatch, k, a):
    yf, yr, pr, npr = _b_inputs()
    locked = locked_at(yf, k, a, "same", 20)
    calls = install_spies(monkeypatch, moves=True)
    old, old_kept = before.b_read(yf, yr, pr, npr, locked, 5, "same", rounds=20)
    old_calls = (list(calls["fit"]), calls["gaussian"], calls["encode"], Moves.count[0])
    calls["fit"].clear()
    calls["gaussian"] = calls["encode"] = 0
    Moves.count[0] = 0
    new, new_kept = SR.b_read(yf, yr, pr, npr, locked, 5, "same", rounds=20)
    new_calls = (list(calls["fit"]), calls["gaussian"], calls["encode"], Moves.count[0])
    assert new_calls == old_calls                               # fits, Gaussians, encodings, moves to the processor
    assert new.pop("stability_statistic") == "mean_cosine"
    assert new.pop("mean_cosine") is new["stability"]
    assert not any("weighted" in key or "eligib" in key for key in new)
    assert differences(old, new) == [] and differences(old_kept, new_kept) == []
    # the spies can see the difference: the weighted cosine encodes each half once more and moves its codes
    calls["fit"].clear()
    calls["gaussian"] = calls["encode"] = 0
    Moves.count[0] = 0
    w, _ = SR.b_read(yf, yr, pr, npr, locked, 5, "same", rounds=20, statistic="use_weighted_cosine")
    assert calls["fit"] == old_calls[0] and calls["gaussian"] == old_calls[1]
    assert calls["encode"] - old_calls[2] == 2 * (1 + 5)
    assert Moves.count[0] - old_calls[3] == 4 * (1 + 5)
    # with the weighted cosine named, the mean cosine's record is the default's stability, bit for bit
    assert differences(w["mean_cosine"], new["stability"]) == []
    assert w["stability_statistic"] == "use_weighted_cosine"
    assert differences(w["stability"], {k2: v for k2, v in w["use_weighted_cosine"].items()
                                        if k2 in w["stability"]}) == []


def test_the_statistic_is_checked():
    yf, yr, pr, npr = _b_inputs(n=400, d=8)
    with pytest.raises(ValueError, match="statistic"):
        SR.b_read(yf, yr, pr, npr, locked_at(yf, 2, 1, "x", 3), 1, "x", rounds=3, statistic="best_match")


def _match(pairs, cosines):
    return {"pairs": pairs, "cosines": cosines, "mean": sum(cosines) / len(cosines)}


def test_the_use_and_the_weighted_cosine_by_hand():
    p = torch.eye(3)
    rows = torch.tensor([[2.0, 0, 0], [1.0, 0, 0], [0, 3.0, 0], [0, 0, 0.5]])
    e = SR.use_energy(rows, p, 1)
    assert e.dtype == torch.float64 and e.device.type == "cpu"
    assert torch.allclose(e, torch.tensor([5.0, 9.0, 0.25], dtype=torch.float64), rtol=0, atol=1e-12)
    eb = torch.tensor([1.0, 2.0, 1.0], dtype=torch.float64)
    m = _match([(0, 1), (1, 0), (2, 2)], [0.9, 0.8, 0.6])
    rec = SR.use_weighted_record(m, e, eb)
    sa, sb = [5 / 14.25, 9 / 14.25, 0.25 / 14.25], [0.25, 0.5, 0.25]
    w = [0.5 * (sa[0] + sb[1]), 0.5 * (sa[1] + sb[0]), 0.5 * (sa[2] + sb[2])]
    assert abs(rec["use_weighted_cosine"] - (w[0] * 0.9 + w[1] * 0.8 + w[2] * 0.6)) < 1e-12
    assert max(abs(x - y) for x, y in zip(rec["share_first"], sa)) < 1e-12
    assert max(abs(x - y) for x, y in zip(rec["share_second"], sb)) < 1e-12
    assert rec["zero_energy_first"] is False and rec["zero_energy_second"] is False
    assert rec["mean_cosine"] == m["mean"] and rec["pairs"] == [[0, 1], [1, 0], [2, 2]]


def test_equal_use_gives_the_mean_cosine():
    ones = torch.ones(4, dtype=torch.float64)
    m = _match([(0, 2), (1, 0), (2, 3), (3, 1)], [0.99, 0.5, 0.25, 0.7])
    assert abs(SR.use_weighted_record(m, ones, 3 * ones)["use_weighted_cosine"] - m["mean"]) < 1e-12


def test_a_prototype_with_no_use_has_weight_zero():
    ea = torch.tensor([1.0, 2.0, 0.0], dtype=torch.float64)
    eb = torch.tensor([0.0, 1.0, 3.0], dtype=torch.float64)
    m = _match([(0, 1), (1, 2), (2, 0)], [0.9, 0.8, 0.95])               # the unused pair (2, 0) has cosine 0.95
    rec = SR.use_weighted_record(m, ea, eb)
    assert rec["share_first"][2] == 0.0 and rec["share_second"][0] == 0.0
    hand = 0.5 * (1 / 3 + 1 / 4) * 0.9 + 0.5 * (2 / 3 + 3 / 4) * 0.8
    assert abs(rec["use_weighted_cosine"] - hand) < 1e-12


def test_a_half_with_no_use_keeps_the_formula():
    eb = torch.tensor([1.0, 3.0], dtype=torch.float64)
    m = _match([(0, 1), (1, 0)], [0.6, 0.9])
    other = 0.25 * 0.9 + 0.75 * 0.6                                     # the second half's own weighted cosine
    zero = torch.zeros(2, dtype=torch.float64)
    one = SR.use_weighted_record(m, zero, eb)
    assert abs(one["use_weighted_cosine"] - 0.5 * other) < 1e-12
    assert (one["zero_energy_first"], one["zero_energy_second"]) == (True, False)
    two = SR.use_weighted_record(m, eb, zero)
    assert (two["zero_energy_first"], two["zero_energy_second"]) == (False, True)
    both = SR.use_weighted_record(m, zero, zero)
    assert both["use_weighted_cosine"] == 0.0 and both["zero_energy_first"] and both["zero_energy_second"]
    # rows with no positive projection on any prototype have no use
    assert float(SR.use_energy(-torch.eye(3), torch.eye(3), 1).sum()) == 0.0


def with_no_use(monkeypatch, halves):
    """Within ``_two_halves_weighted``, the use of the named halves (``{tag: ("first", "second")}``) set to zero, so a
    half with no use is read through the real ``b_read``; the matchings and the true uses are recorded."""
    real_two, real_energy, real_match = SR._two_halves_weighted, SR.use_energy, S.match_cosine
    seen = {"tag": None, "n": 0, "match": {}, "energy": {}, "last": None}

    def match(a, b):
        seen["last"] = real_match(a, b)
        return seen["last"]

    def two(v_a, v_b, k, a, tag, rounds):
        seen["tag"], seen["n"] = tag, 0
        out = real_two(v_a, v_b, k, a, tag, rounds)
        seen["match"][tag] = seen["last"]
        return out

    def energy(v, p, a):
        e = real_energy(v, p, a)
        half = ("first", "second")[seen["n"]]
        seen["n"] += 1
        seen["energy"][(seen["tag"], half)] = e
        return torch.zeros_like(e) if half in halves.get(seen["tag"], ()) else e

    monkeypatch.setattr(S, "match_cosine", match)
    monkeypatch.setattr(SR, "_two_halves_weighted", two)
    monkeypatch.setattr(SR, "use_energy", energy)
    return seen


NULLS = 20


@pytest.fixture(scope="module")
def guard_case():
    y, pic = planted_pairs(11, 4000, 32)
    fit, read = pic < 100, pic >= 100
    yf, yr, pr = y[fit], y[read], pic[read] - 100
    return yf, yr, pr, 100, locked_at(yf, 8, 1, "guard", 30)


def _weighted_by_hand(match, e_other, as_second=True):
    s = e_other / e_other.sum()
    return 0.5 * sum(float(s[j] if as_second else s[i]) * c for (i, j), c in zip(match["pairs"], match["cosines"]))


@pytest.mark.parametrize("half", ["first", "second"])
def test_one_data_half_with_no_use_is_not_eligible_whatever_its_comparison(monkeypatch, guard_case, half):
    yf, yr, pr, npr, locked = guard_case
    zero = {"guard/stability": (half,)}
    zero.update({f"guard/null{r}/stability": ("first", "second") for r in range(NULLS)})   # every draw 0.0
    seen = with_no_use(monkeypatch, zero)
    res, _ = SR.b_read(yf, yr, pr, npr, locked, NULLS, "guard", rounds=30, statistic="use_weighted_cosine")
    w = res["use_weighted_cosine"]
    other = "second" if half == "first" else "first"
    hand = _weighted_by_hand(seen["match"]["guard/stability"], seen["energy"][("guard/stability", other)],
                             as_second=other == "second")
    assert abs(w["observed"] - hand) < 1e-12 and w["observed"] > 0
    assert (w["zero_energy_first"], w["zero_energy_second"]) == ((True, False) if half == "first" else (False, True))
    assert all(d == 0.0 for d in w["draws"])
    # the record is the statistic's own (no guard inside it), and it passes: the value exceeds every draw
    assert differences(res["stability"], S.against(w["observed"], w["draws"])) == []
    assert res["stability"]["passes"] and res["variance_explained"]["passes"]
    assert res["stability_eligible"] is False and res["buckets_exist"] is False


def test_both_data_halves_with_no_use(monkeypatch, guard_case):
    yf, yr, pr, npr, locked = guard_case
    with_no_use(monkeypatch, {"guard/stability": ("first", "second")})
    res, _ = SR.b_read(yf, yr, pr, npr, locked, NULLS, "guard", rounds=30, statistic="use_weighted_cosine")
    w = res["use_weighted_cosine"]
    assert w["observed"] == 0.0 and w["zero_energy_first"] and w["zero_energy_second"]
    assert res["stability_eligible"] is False and res["buckets_exist"] is False


@pytest.mark.parametrize("halves", [("first",), ("first", "second")])
def test_a_replicate_with_no_use_keeps_its_value_and_leaves_the_data_eligible(monkeypatch, guard_case, halves):
    yf, yr, pr, npr, locked = guard_case
    seen = with_no_use(monkeypatch, {"guard/null0/stability": halves})
    res, _ = SR.b_read(yf, yr, pr, npr, locked, NULLS, "guard", rounds=30, statistic="use_weighted_cosine")
    w = res["use_weighted_cosine"]
    tag = "guard/null0/stability"
    if halves == ("first",):
        hand = _weighted_by_hand(seen["match"][tag], seen["energy"][(tag, "second")])
        assert abs(w["draws"][0] - hand) < 1e-12
        ref = SR.use_weighted_record(seen["match"][tag], torch.zeros_like(seen["energy"][(tag, "first")]),
                                     seen["energy"][(tag, "second")])
        assert w["draws"][0] == ref["use_weighted_cosine"]
        assert (w["draws_zero_energy_first"][0], w["draws_zero_energy_second"][0]) == (True, False)
    else:
        assert w["draws"][0] == 0.0
        assert (w["draws_zero_energy_first"][0], w["draws_zero_energy_second"][0]) == (True, True)
        assert w["draws_use_total_second"][0] == 0.0 and w["draws_share_second"][0] == [0.0] * locked["K"]
    # the draw's raw values are kept: its zero total of use and its shares of zero, and it is not a missing record
    assert w["draws_use_total_first"][0] == 0.0 and w["draws_share_first"][0] == [0.0] * locked["K"]
    assert w["draws_record_missing"] == [False] * NULLS and w["draws_finite"][0] is True
    assert not any(w["draws_zero_energy_first"][1:]) and not any(w["draws_zero_energy_second"][1:])
    assert not w["zero_energy_first"] and not w["zero_energy_second"] and res["stability_eligible"] is True
    assert res["buckets_exist"] == bool(res["variance_explained"]["passes"] and res["stability"]["passes"])


# ------------------------------------------------------------------ read (e) twice at the fixed tap: the comparison
FIXED, OTHER = "fixed", "other"
STATES = "text:lm_last_token_layer_4"
MODELS = ("level", "cell", "patch", "text:words", STATES)
DRAWS = [0.01 * i for i in range(20)]                     # the largest draw 0.19: a gain of 0.5 passes, 0.1 fails
FAIL = {m: 0.1 for m in MODELS}                           # every step under its bar
LOCK, PROTOCOL = "x", "p" * 16                            # the lock's digest and protocol identity the parts carry
# what a lock gives the verdict: each dictionary's steps at the fixed tap, the number of draws, the taps, the protocol
# identity and each dictionary's states layer
ROSTER = dict(e_steps={"empty": list(MODELS), "diff": list(MODELS)}, e_draws=len(DRAWS), e_taps=[FIXED, OTHER],
              e_protocol=PROTOCOL, e_states={"empty": STATES, "diff": STATES})


def e_result(gains=None, shares=None, coverage=0.5, draws=DRAWS):
    """A read (e) result with the steps level, cell, patch, words and one state row; every gain 0.5 (a pass) unless
    given; the weighted shares given or 0.2 a model; every step's record by the pass rule on ``draws``."""
    g = dict({m: 0.5 for m in MODELS}, **(gains or {}))
    s = dict({m: 0.2 for m in MODELS}, **(shares or {}))
    return {"gains": {m: S.against(g[m], list(draws)) for m in MODELS},
            "share": {m: {"weighted": s[m], "plain": s[m]} for m in MODELS},
            "ranges_read": {"coverage": coverage}}


def e_part(tap, dictionary, a, b=None, status="done"):
    p = {"read": "e", "tap": tap, "dictionary": dictionary, "result": a, "unit": f"e__{tap}__{dictionary}",
         "choices_sha256": LOCK, "protocol": PROTOCOL}
    if tap == FIXED:
        p["repeat"] = {"status": status, "result": b if status == "done" else None, "states_model": STATES}
    return p


def e_verdicts(parts, **roster):
    """The verdict of handed parts, filed under their units, read against ``ROSTER`` (or what ``roster`` gives in its
    place)."""
    out = RR.verdicts({"e": {f"e__{p['tap']}__{p['dictionary']}": p for p in parts}}, FIXED, LOCK,
                      **dict(ROSTER, **roster))
    return out["read_e_fixed_tap"], out["verdicts"]


def decisive(lines):
    """The lines of read (e) that fire a statement or its consequence."""
    words = set(RR.E_STOP_WORDS.values()) | set(RR.E_CONSEQUENCES.values())
    return [x for x in lines if x in words]


def four(a_fixed_empty, b_fixed_empty, a_fixed_diff=None, b_fixed_diff=None, other=None, status="done"):
    a_fixed_diff = a_fixed_diff or e_result()
    return [e_part(FIXED, "empty", a_fixed_empty, b_fixed_empty, status),
            e_part(FIXED, "diff", a_fixed_diff, b_fixed_diff or a_fixed_diff, status),
            e_part(OTHER, "empty", other or e_result()), e_part(OTHER, "diff", other or e_result())]


def test_two_runs_that_agree():
    state, lines = e_verdicts(four(e_result(), e_result()))
    assert state["state"] == "the two runs agree on the stop statements" and state["undecided"] == {}
    assert not any("paused" in x or "undecided" in x for x in lines)


def test_a_flipped_pass_of_one_step_is_undecided():
    a, b = e_result(), e_result(gains={"cell": 0.095})
    state, lines = e_verdicts(four(a, b))
    assert state["undecided"] == {"empty": ["the step cell passes its control"]}
    assert state["state"] == "the two runs agree on the stop statements"
    assert any("undecided" in x and "the step cell passes" in x for x in lines)
    cmp = RR.compare_e_runs(a, b, "empty", STATES)
    assert cmp["steps"]["cell"]["a"]["passes"] and not cmp["steps"]["cell"]["b"]["passes"]
    assert cmp["draws_ordered_differently"] == 10                # the draws 0.10 to 0.19 are at or above 0.095
    assert not cmp["all_agree"]


def test_the_sign_of_states_minus_words_reversed_is_undecided():
    a = e_result(shares={STATES: 0.3, "text:words": 0.2})
    b = e_result(shares={STATES: 0.2, "text:words": 0.3})
    state, _ = e_verdicts(four(e_result(), e_result(), a, b))
    assert state["undecided"] == {"diff": ["the language model's states recover more than the words"]}


def test_a_share_moved_across_the_bar_is_undecided():
    a, b = e_result(shares={"cell": 0.16}), e_result(shares={"cell": 0.14})
    state, _ = e_verdicts(four(a, b))
    assert state["undecided"] == {"empty": ["level and place recover 0.15 or more"]}


def test_values_exactly_at_a_threshold():
    clauses = dict((d, x) for _, d, x in RR.e_clauses(e_result(shares={"cell": 0.15}), "empty", STATES))
    assert clauses["level and place recover 0.15 or more"] is True                    # 0.15 itself is "or more"
    for gain, want in ((0.05, False), (0.0499, True)):                                # 0.05 is not under 0.05
        res = e_result()
        res["gains"]["patch"] = S.against(gain, [0.0] * 20)                           # the step passes
        patch = dict((d, x) for _, d, x in RR.e_clauses(res, "empty", STATES))
        assert patch["the patch step passes with a gain under 0.05"] is want
    tie = e_result(shares={STATES: 0.3, "text:words": 0.3})
    states = dict((d, x) for _, d, x in RR.e_clauses(tie, "diff", STATES))
    assert states["the language model's states recover more than the words"] is False   # zero is "not more"
    edge = dict((d, x) for _, d, x in RR.e_clauses(e_result(coverage=0.30), "diff", STATES))
    assert edge["the coverage of the read half's captions by owned words is between 0.30 and 0.80"] is True
    state, _ = e_verdicts(four(e_result(shares={"cell": 0.15}), e_result(shares={"cell": 0.15}), tie, tie))
    assert state["undecided"] == {}


def test_a_split_of_an_aggregate_stop_statement_pauses():
    fail = {m: 0.1 for m in ("level", "cell", "patch", "text:words", STATES)}
    a = e_result(gains=fail)
    b = e_result(gains=dict(fail, patch=0.5))                   # one step of the fixed tap passes in run B only
    state, lines = e_verdicts(four(a, b, e_result(gains=fail), e_result(gains=fail), other=e_result(gains=fail)))
    assert state["state"] == "paused: the stop statement split"
    assert state["stop_statements_run_a"]["no_step"] and not state["stop_statements_run_b"]["no_step"]
    assert any("paused: the stop statement split" in x for x in lines)
    assert RR.E_STOP_WORDS["no_step"] not in lines              # a split stop never fires
    assert RR.E_STOP_WORDS["no_text"] in lines                  # the stop on which both runs agree fires
    # without the split, the stop fires as stated
    state, lines = e_verdicts(four(a, a, e_result(gains=fail), e_result(gains=fail), other=e_result(gains=fail)))
    assert state["state"] == "the two runs agree on the stop statements" and RR.E_STOP_WORDS["no_step"] in lines


@pytest.mark.parametrize("status", ["failed", "interrupted", "not started"])
def test_a_missing_second_run_pauses_and_run_a_is_kept(status):
    fail = {m: 0.1 for m in ("level", "cell", "patch", "text:words", STATES)}
    a = e_result(gains=fail)
    parts = four(a, None, e_result(gains=fail), None, other=e_result(gains=fail), status=status)
    state, lines = e_verdicts(parts)
    assert state["state"] == "paused: no second run"
    assert state["missing_second_run"] == {"empty": status, "diff": status}
    assert any("paused: no second run" in x and f"run B {status}" in x for x in lines)
    assert RR.E_STOP_WORDS["no_step"] + " (observed once: the fixed tap's second run is missing)" in lines
    assert RR.E_STOP_WORDS["no_step"] not in lines
    assert parts[0]["result"] is a                              # run A is kept as it is


def test_runs_that_differ_in_their_last_digits_agree_and_the_difference_is_reported():
    a = e_result()
    b = e_result(gains={"cell": math.nextafter(0.5, 1.0)}, shares={"level": math.nextafter(0.2, 1.0)})
    cmp = RR.compare_e_runs(a, b, "empty", STATES)
    assert cmp["all_agree"] and cmp["largest_gain_difference"] == math.nextafter(0.5, 1.0) - 0.5
    assert cmp["largest_share_difference"] == math.nextafter(0.2, 1.0) - 0.2 > 0
    state, _ = e_verdicts(four(a, b))
    assert state["state"] == "the two runs agree on the stop statements" and state["undecided"] == {}


def test_the_states_layer_by_a_tie_a_layer_that_is_not_finite_and_no_eligible_layer():
    nan = float("nan")
    choice = {"level": {"fold_error": [3.0, 2.0], "penalty": 1.0},
              "text:lm_last_token_layer_10": {"fold_error": [1.0, 1.5], "penalty": 1.0},
              "text:lm_last_token_layer_2": {"fold_error": [1.0, 4.0], "penalty": 1.0},
              "text:lm_last_token_layer_7": {"fold_error": [1.2, 0.9], "penalty": 1.0},
              "text:lm_suffix_tokens_layer_3": {"fold_error": [0.1, 0.1], "penalty": 1.0}}   # not a states model
    assert RR.states_model(choice) == "text:lm_last_token_layer_7"
    choice["text:lm_last_token_layer_7"]["fold_error"] = [1.2, 1.0]
    assert RR.states_model(choice) == "text:lm_last_token_layer_2"          # a tie goes to the lower layer
    # a layer with an error that is missing or not finite is not eligible, wherever that value stands in its list
    for errs in ([nan, 0.5], [0.5, nan], [None, 0.5], [0.5, None], [0.5, float("inf")], [], None):
        c = dict(choice, **{"text:lm_last_token_layer_1": {"fold_error": errs, "penalty": 1.0}})
        assert RR.states_model(c) == "text:lm_last_token_layer_2", errs
    # no eligible layer: None, never a layer taken through a tie of values that are not finite
    bad = {m: (dict(c, fold_error=[nan, float("inf")]) if m.startswith("text:lm_last") else c) for m, c in choice.items()}
    assert RR.states_model(bad) is None and RR.states_model({"level": choice["level"]}) is None
    clauses = dict((d, x) for _, d, x in RR.e_clauses(e_result(), "diff", None))
    assert clauses["the language model's states recover more than the words"] is None          # unscorable
    cmp = RR.compare_e_runs(e_result(), e_result(), "diff", None)
    assert cmp["named"]["states_minus_words"] == "unscorable" and cmp["all_agree"]
    assert cmp["unscorable"] == ["the language model's states recover more than the words"]
    parts = four(e_result(), e_result(), e_result(), e_result())
    for p in parts:
        if "repeat" in p:
            p["repeat"]["states_model"] = None
    state, lines = e_verdicts(parts, e_states={"empty": None, "diff": None})   # the lock's layers: none eligible
    assert state["unscorable"] == {"diff": ["the language model's states recover more than the words"]}
    assert state["undecided"] == {} and any("unscorable (neither kept nor missed)" in x for x in lines)
    # the layer read is the lock's: a part that names another layer than the lock gives pauses, whichever it names
    for named, lock in ((STATES, None), (None, STATES), ("text:lm_last_token_layer_9", STATES)):
        parts = four(e_result(), e_result(), e_result(), e_result())
        next(p for p in parts if p["tap"] == FIXED and p["dictionary"] == "diff")["repeat"]["states_model"] = named
        state, lines = e_verdicts(parts, e_states={"empty": STATES, "diff": lock})
        assert state["state"] == "paused: incomplete" and decisive(lines) == []
        assert any("names the states layer" in f and "the lock's fold errors give" in f for f in state["faults"])
    # the lock's fold errors as they are; the best two among the finite ones, and how many are not finite
    errs = RR.lock_fold_errors(dict(choice, x={"fold_error": [nan, 0.5, 3.0, None], "penalty": 0.1}))
    assert errs["level"] == {"penalty": 1.0, "fold_error": [3.0, 2.0], "best": 2.0, "second_best": 3.0, "not_finite": 0}
    assert (errs["x"]["best"], errs["x"]["second_best"], errs["x"]["not_finite"]) == (0.5, 3.0, 2)


# ------------------------------------------------------------------ read (e)'s two statements, at the fixed tap only
@pytest.mark.parametrize("statement", ["no_step", "no_text"])
def test_passes_at_another_tap_keep_neither_statement_from_holding(statement):
    if statement == "no_step":
        fixed = [e_result(gains=FAIL) for _ in range(4)]                       # nothing passes at the fixed tap
    else:
        fixed = [e_result(gains=dict(FAIL, cell=0.5)) for _ in range(4)]       # a step passes; every text step fails
    state, lines = e_verdicts(four(*fixed, other=e_result()))                  # every step of the other tap passes
    assert state["statements"][statement]["record"] == RR.HELD
    assert RR.E_STOP_WORDS[statement] in lines and RR.E_CONSEQUENCES[statement] in lines
    assert state["other_taps"]["taps"][OTHER]["diff"]["steps_above_their_bar"] == sorted(MODELS)
    # the other tap decides nothing: the same fixed tap beside an other tap where nothing passes reads the same
    again, again_lines = e_verdicts(four(*[e_result(gains=FAIL if statement == "no_step" else dict(FAIL, cell=0.5))
                                           for _ in range(4)], other=e_result(gains=FAIL)))
    assert again["statements"] == state["statements"] and again_lines == lines


def test_each_statement_keeps_its_own_consequence():
    first, lines = e_verdicts(four(*[e_result(gains=FAIL) for _ in range(4)]))
    assert first["selection_design_stops"] is True and RR.E_CONSEQUENCES["no_step"] in lines
    # the second statement holding while the first does not: the text reading's report, no stop of the selection design
    second, lines = e_verdicts(four(*[e_result(gains=dict(FAIL, patch=0.5)) for _ in range(4)]))
    assert second["statements"]["no_text"]["record"] == RR.HELD
    assert second["statements"]["no_step"]["record"] == RR.CORROBORATED
    assert second["text_reading_failed"] is True and second["selection_design_stops"] is False
    assert decisive(lines) == [RR.E_STOP_WORDS["no_text"], RR.E_CONSEQUENCES["no_text"]]


def test_a_statement_not_held_is_corroborated_by_one_identical_witness():
    a = e_result(gains=dict(FAIL, cell=0.5))
    b = e_result(gains=dict(FAIL, cell=0.5, patch=0.5))                       # run B passes one step more
    state, lines = e_verdicts(four(a, b, e_result(gains=FAIL), e_result(gains=FAIL)))
    rec = state["statements"]["no_step"]
    assert rec["record"] == RR.CORROBORATED and rec["passing_in_both"] == [["empty", "cell"]]
    assert rec["passing_in_a_only"] == [] and rec["passing_in_b_only"] == [["empty", "patch"]]
    w = {(x["run"], x["step"]): x for x in rec["passing"]}
    assert set(w) == {("a", "cell"), ("b", "cell"), ("b", "patch")}
    assert (w[("a", "cell")]["gain"], w[("a", "cell")]["at_or_above"], w[("a", "cell")]["m"]) == (0.5, 0, 20)
    assert w[("a", "cell")]["margin"] == 0.5 - max(DRAWS) and w[("a", "cell")]["margin_finite"] is True
    assert state["held_for_review"] == [] and state["state"] == "the two runs agree on the stop statements"
    assert not any("not corroborated" in x for x in lines)


def test_a_statement_not_held_by_different_steps_in_the_two_runs_is_not_corroborated_and_held():
    a, b = e_result(gains=dict(FAIL, cell=0.5)), e_result(gains=dict(FAIL, patch=0.5))
    state, lines = e_verdicts(four(a, b, e_result(gains=FAIL), e_result(gains=FAIL)))
    rec = state["statements"]["no_step"]
    assert rec["record"] == RR.NOT_CORROBORATED and rec["passing_in_both"] == []
    assert rec["passing_in_a_only"] == [["empty", "cell"]] and rec["passing_in_b_only"] == [["empty", "patch"]]
    assert state["held_for_review"] == ["no_step"]
    assert state["state"] == "held for review: a statement that does not hold is not corroborated"
    assert any("not corroborated: the two runs passed different steps" in x for x in lines)
    assert not state["selection_design_stops"] and RR.E_STOP_WORDS["no_step"] not in lines
    # the second statement, on which both runs agree, keeps its outcome
    assert state["statements"]["no_text"]["record"] == RR.HELD and RR.E_STOP_WORDS["no_text"] in lines


def _drop(res, step):
    res["gains"].pop(step)
    res["share"].pop(step)


def _fixed(parts, dictionary, run):
    p = next(x for x in parts if x["tap"] == FIXED and x["dictionary"] == dictionary)
    return p["result"] if run == "a" else p["repeat"]["result"]


INCOMPLETE = {   # case: (how the handed parts are changed, what the fault says)
    "a missing dictionary": (lambda ps: ps.remove(next(x for x in ps if x["tap"] == FIXED and x["dictionary"] == "diff")),
                             "has 0 parts at the fixed tap"),
    "a missing text step": (lambda ps: [_drop(_fixed(ps, "diff", r), "text:words") for r in "ab"],
                            "missing ['text:words']"),
    "unequal draws": (lambda ps: _fixed(ps, "empty", "b")["gains"].update(cell=S.against(0.5, DRAWS[:19])),
                      "run B: the step cell: 19 draws, not the registered 20"),
    "asymmetric keys": (lambda ps: _drop(_fixed(ps, "empty", "b"), "cell"), "run B: its gains hold other steps"),
    "two draw lists shorter than the number of draws alike": (
        lambda ps: [_fixed(ps, "empty", r)["gains"].update(cell=S.against(0.5, DRAWS[:19])) for r in "ab"],
        "run A: the step cell: 19 draws, not the registered 20"),
    "a recorded count that is not its draws'": (
        lambda ps: _fixed(ps, "empty", "a")["gains"]["cell"].update(at_or_above=1), "recorded count at or above 1"),
    "a recorded number of draws that is not its draws'": (
        lambda ps: _fixed(ps, "empty", "a")["gains"]["cell"].update(m=21), "recorded number of draws 21"),
    "a recorded pass that is not the pass rule's": (
        lambda ps: _fixed(ps, "empty", "a")["gains"]["cell"].update(passes=True), "recorded pass True"),
    "a step that is not a record": (lambda ps: _fixed(ps, "empty", "b")["gains"].update(cell=0.5), "not a record"),
    "a run with no record": (lambda ps: next(x for x in ps if x["tap"] == FIXED and x["dictionary"] == "empty")
                             .update(result=None), "no record of gains and shares"),
    "a part stamped with another unit": (lambda ps: _fixed_part(ps, "empty").update(unit=f"e__{OTHER}__empty"),
                                         "stamped with the unit"),
    "a part stamped with another lock": (lambda ps: _fixed_part(ps, "diff").update(choices_sha256="0" * 64),
                                         "stamped with the lock"),
    "a part stamped with another protocol identity": (lambda ps: _fixed_part(ps, "empty").update(protocol="0" * 16),
                                                      "stamped with the protocol identity"),
    "a part stamped with no protocol identity": (lambda ps: _fixed_part(ps, "empty").pop("protocol"),
                                                 "stamped with the protocol identity None"),
    "a part whose second run names no states layer": (lambda ps: _fixed_part(ps, "diff")["repeat"].pop("states_model"),
                                                      "names no states layer"),
}


def _fixed_part(parts, dictionary):
    return next(x for x in parts if x["tap"] == FIXED and x["dictionary"] == dictionary)


@pytest.mark.parametrize("case", sorted(INCOMPLETE))
def test_an_incomplete_fixed_tap_frame_pauses_and_neither_holds_nor_clears(case):
    parts = four(*[e_result(gains=FAIL) for _ in range(4)])                   # whole, both statements would hold
    edit, want = INCOMPLETE[case]
    edit(parts)
    state, lines = e_verdicts(parts)
    assert state["state"] == "paused: incomplete" and state["statements"] == {}, state["faults"]
    assert any(want in f for f in state["faults"]), (want, state["faults"])
    assert decisive(lines) == [] and not state["selection_design_stops"] and not state["text_reading_failed"]
    assert any(x.startswith("read e at the fixed tap: paused: incomplete") for x in lines)
    # the unchanged parts: both statements hold and both consequences are read
    whole, whole_lines = e_verdicts(four(*[e_result(gains=FAIL) for _ in range(4)]))
    assert whole["selection_design_stops"] and whole["text_reading_failed"] and len(decisive(whole_lines)) == 4


ROSTERS = {   # case: (the roster in place of the lock's, what the fault says)
    "no roster at all": (dict(e_steps=None, e_draws=None, e_taps=None), "were not given"),
    "no steps": (dict(e_steps=None), "the lock's steps of read e at the fixed tap were not given"),
    "steps that are not a record": (dict(e_steps=list(MODELS)), "are not a record by dictionary"),
    "no choice of a dictionary": (dict(e_steps={"empty": list(MODELS)}), "holds no choice of read e for the "
                                                                           "caption-difference dictionary"),
    "steps that are not a list of names": (dict(e_steps={"empty": "level,cell,patch", "diff": list(MODELS)}),
                                           "not a list of distinct names"),
    "a step named twice": (dict(e_steps={"empty": list(MODELS) + ["cell"], "diff": list(MODELS)}),
                           "not a list of distinct names"),
    "steps without the patch": (dict(e_steps={"empty": [m for m in MODELS if m != "patch"], "diff": list(MODELS)}),
                                "lack ['patch']"),
    "an empty text roster": (dict(e_steps={"empty": list(MODELS), "diff": ["level", "cell", "patch"]}),
                             "an empty text roster"),
    "no number of draws": (dict(e_draws=None), "whole number"),
    "a number of draws that is text": (dict(e_draws="20"), "whole number"),
    "no draws": (dict(e_draws=0), "whole number"),
    "no taps": (dict(e_taps=None), "taps were not given"),
    "taps without the fixed tap": (dict(e_taps=[OTHER]), "the fixed tap is not among the job's taps"),
    "a step of the lock that the results lack": (dict(e_steps={"empty": list(MODELS) + ["text:pieces"],
                                                               "diff": list(MODELS)}), "missing ['text:pieces']"),
    "no protocol identity": (dict(e_protocol=None), "the lock's protocol identity was not given"),
    "a protocol identity of another lock": (dict(e_protocol="0" * 16), "stamped with the protocol identity"),
    "no states layers": (dict(e_states=None), "the lock's states layers of read e were not given"),
    "no states layer of a dictionary": (dict(e_states={"empty": STATES}), "states layer of the caption-difference "
                                                                         "dictionary was not given"),
    "a states layer that is not one": (dict(e_states={"empty": STATES, "diff": "level"}),
                                       "is not a model of the language model's last token"),
}


@pytest.mark.parametrize("case", sorted(ROSTERS))
def test_a_roster_that_is_missing_or_malformed_is_incomplete_never_inferred(case):
    roster, want = ROSTERS[case]
    parts = four(*[e_result(gains=FAIL) for _ in range(4)])                   # whole: with the lock's roster, a stop
    state, lines = e_verdicts(parts, **roster)
    assert state["state"] == "paused: incomplete" and any(want in f for f in state["faults"]), state["faults"]
    assert decisive(lines) == [] and not state["selection_design_stops"]


def test_a_call_without_the_roster_reads_the_other_verdicts_and_leaves_read_e_incomplete():
    parts = four(*[e_result(gains=FAIL) for _ in range(4)])
    out = RR.verdicts({"e": {f"e__{p['tap']}__{p['dictionary']}": p for p in parts}}, FIXED, "x")   # no roster given
    assert out["read_e_fixed_tap"]["state"] == "paused: incomplete" and decisive(out["verdicts"]) == []
    with_lock, lines = e_verdicts(parts)                                       # the same parts, the lock's roster
    assert with_lock["selection_design_stops"] and RR.E_STOP_WORDS["no_step"] in lines


# ------------------------------------------------------------------ values that are not finite numbers
def test_a_draw_that_is_not_a_number_first_or_last_gives_the_same_record():
    nan = float("nan")
    first, last = S.against(0.5, [nan] + DRAWS[1:]), S.against(0.5, DRAWS[1:] + [nan])
    assert math.isnan(max(first["draws"])) and max(last["draws"]) == max(DRAWS)   # what a plain max would give
    assert first["at_or_above"] == last["at_or_above"] == 1                    # a draw not a number counts against
    assert RR._margin(first) == RR._margin(last) == {"margin": None, "margin_finite": False, "gain_finite": True,
                                                     "draws_not_finite": 1, "draw_count": 20}
    a, b = e_result(), e_result()
    a["gains"]["cell"], b["gains"]["cell"] = first, last
    cmp = RR.compare_e_runs(a, b, "empty", STATES)
    keys = ("margin", "margin_finite", "gain_finite", "draws_not_finite", "draw_count")
    assert {k: cmp["steps"]["cell"]["a"][k] for k in keys} == {k: cmp["steps"]["cell"]["b"][k] for k in keys}
    # a passing witness with a draw that is not a number (at 39 draws one draw at or above still passes): its margin is
    # written as not finite, the same with the value first or last
    below = [0.001 * i for i in range(38)]                                     # 38 draws under 0.5, and one more
    recs = []
    for draws in ([nan] + below, below + [nan]):
        parts = four(*[e_result(gains=FAIL, draws=[1.0] * 39) for _ in range(4)])   # every other step fails
        for r in "ab":
            _fixed(parts, "empty", r)["gains"]["cell"] = S.against(0.5, draws)
        state, _ = e_verdicts(parts, e_draws=39)
        assert state["faults"] == [] and state["statements"]["no_step"]["record"] == RR.CORROBORATED
        recs.append([{k: v for k, v in w.items() if k != "run"} for w in state["statements"]["no_step"]["passing"]])
    assert recs[0] == recs[1] and recs[0][0]["margin"] is None and recs[0][0]["draws_not_finite"] == 1


@pytest.mark.parametrize("gain", [float("nan"), float("inf"), float("-inf")])
def test_a_gain_that_is_not_finite_never_passes(gain):
    g = S.against(gain, DRAWS)
    assert g["passes"] is False                                                 # the pass needs a finite gain
    if gain > 0:
        assert g["at_or_above"] == 0                                            # the count alone would have passed
    parts = four(*[e_result(gains=FAIL) for _ in range(4)])
    for r in "ab":
        _fixed(parts, "empty", r)["gains"]["cell"] = dict(g)
    state, _ = e_verdicts(parts)
    assert state["faults"] == [] and state["statements"]["no_step"]["record"] == RR.HELD
    assert RR._margin(g)["margin_finite"] is False and RR._margin(g)["gain_finite"] is False


NAN, INF = float("nan"), float("inf")


def _same_value(x, y):
    """Equal, with the values that are not finite told apart: not a number only to not a number, each infinity by its
    sign."""
    return (math.isnan(x) and math.isnan(y)) or x == y


@pytest.mark.parametrize("gain", [NAN, INF, -INF, 0.5])
def test_values_that_are_not_finite_keep_their_kind_through_the_results_json(tmp_path, gain):
    draws = DRAWS[:17] + [NAN, INF, -INF]                                     # 20 draws, one of each kind among them
    g = S.against(gain, draws)
    res = RR.e_mark_not_finite({"gains": {"cell": g}})
    assert g["not_finite_kinds"]["draws"] == {"17": "nan", "18": "+inf", "19": "-inf"}
    path = str(tmp_path / "part.json")
    RR._write_json(res, path)                                  # the results' own writer: every such value is null
    back = RR._read_json(path)["gains"]["cell"]
    assert back["draws"][17:] == [None, None, None] and (back["observed"] is None) == (not math.isfinite(gain))
    got_gain, got_draws, faults = RR.e_step_values(back)
    assert faults == [] and _same_value(got_gain, gain)
    assert all(_same_value(x, y) for x, y in zip(got_draws, draws)) and got_draws[19] == -INF
    # c, M and the pass by the rule on the values read back are the recorded ones, unchanged
    assert S.at_or_above(got_gain, got_draws) == back["at_or_above"] == g["at_or_above"]
    assert (S.passes(back["at_or_above"], len(got_draws)) and math.isfinite(got_gain)) == back["passes"] == g["passes"]
    assert back["m"] == len(got_draws) == 20 and RR.e_step_faults(back, len(draws)) == []
    # the minus infinity read as not a number would count at or above a finite gain: the record would not hold
    if math.isfinite(gain):
        assert S.at_or_above(gain, [RR._num(x) for x in back["draws"]]) == g["at_or_above"] + 1


def test_a_null_whose_kind_is_not_recorded_is_never_guessed_and_pauses(tmp_path):
    res = RR.e_mark_not_finite({"gains": {"cell": S.against(0.1, DRAWS[:19] + [-INF])}})
    path = str(tmp_path / "part.json")
    RR._write_json(res, path)
    kept = RR._read_json(path)["gains"]["cell"]
    legacy = {k: v for k, v in kept.items() if k != "not_finite_kinds"}     # as a record written without the kinds
    assert RR.e_step_faults(kept, 20) == []
    assert any("stored as null without its kind" in f for f in RR.e_step_faults(legacy, 20))
    # a record of the kinds that is malformed, or that disagrees with the values, is a fault too
    for kinds in ({"observed": None, "draws": {"19": "minus"}}, {"observed": None, "draws": {"20": "-inf"}},
                  {"observed": None, "draws": {"x": "-inf"}}, {"observed": "nan", "draws": {"19": "-inf"}},
                  {"observed": None, "draws": {"0": "nan", "19": "-inf"}}, {"observed": None}, ["-inf"]):
        assert RR.e_step_faults(dict(kept, not_finite_kinds=kinds), 20) != [], kinds
    # the comparison of the two runs refuses a value it cannot read back
    a, b = e_result(), e_result()
    a["gains"]["cell"], b["gains"]["cell"] = legacy, kept
    with pytest.raises(ValueError, match="cannot be read back exactly"):
        RR.compare_e_runs(a, b, "empty", STATES)
    # through the verdict: with its kind the record is read exactly; without it the fixed tap's frame is incomplete
    for record, want in ((kept, None), (legacy, "stored as null without its kind")):
        parts = four(*[e_result(gains=FAIL) for _ in range(4)])
        _fixed(parts, "empty", "a")["gains"]["cell"] = record
        state, lines = e_verdicts(parts)
        if want is None:
            assert state["faults"] == [] and state["statements"]["no_step"]["record"] == RR.HELD
        else:
            assert state["state"] == "paused: incomplete" and any(want in f for f in state["faults"]), state["faults"]
            assert decisive(lines) == []


def test_a_position_written_otherwise_than_the_writer_writes_it_is_a_fault(tmp_path):
    res = RR.e_mark_not_finite({"gains": {"cell": S.against(0.1, [-INF] + DRAWS[1:19] + [-INF])}})
    assert res["gains"]["cell"]["not_finite_kinds"]["draws"] == {"0": "-inf", "19": "-inf"}      # written as str(i)
    path = str(tmp_path / "part.json")
    RR._write_json(res, path)
    kept = RR._read_json(path)["gains"]["cell"]
    assert RR.e_step_values(kept)[2] == [] and RR.e_step_faults(kept, 20) == []
    # a position with a leading zero names no draw as the writer writes it: never matched, never passed over
    malformed = ["its record of the values that are not finite numbers is malformed"]
    for draws in ({"00": "-inf", "19": "-inf"}, {"0": "-inf", "019": "-inf"}, {"0": "-inf", "19": "-inf", "00": "nan"},
                  {"0": "-inf", "19": "-inf", "0019": "-inf"}):
        g = dict(kept, not_finite_kinds={"observed": None, "draws": draws})
        assert RR.e_step_values(g) == (None, None, malformed), draws
        assert RR.e_step_faults(g, 20) == malformed, draws


@pytest.mark.parametrize("gains,want", [((INF, -INF), INF), ((-INF, INF), INF), ((INF, INF), 0.0), ((-INF, -INF), 0.0),
                                        ((NAN, NAN), 0.0), ((NAN, INF), INF), ((INF, 0.5), INF), ((0.5, 0.25), 0.25)])
def test_the_largest_gain_difference_is_read_on_the_values_read_back(tmp_path, gains, want):
    runs = [RR.e_mark_not_finite(e_result(gains={"cell": g})) for g in gains]
    back = []
    for i, res in enumerate(runs):
        path = str(tmp_path / f"run_{i}.json")
        RR._write_json(res, path)                              # the results' own writer: a gain not finite is null
        back.append(RR._read_json(path))
        assert (back[i]["gains"]["cell"]["observed"] is None) == (not math.isfinite(gains[i]))
    # the same difference in memory and after the results' JSON, where +inf and -inf are both stored as null
    for a, b in (runs, back):
        assert RR.compare_e_runs(a, b, "empty", STATES)["largest_gain_difference"] == want


# ------------------------------------------------------------------ when run B counts as started
def _line(run, status, attempt, unit="e__fixed__empty", lock="a" * 64, protocol="b" * 16):
    return json.dumps({"stage": "reads", "unit": unit, "run": run, "status": status, "choices_sha256": lock,
                       "protocol_id": protocol, "attempt": attempt}) + "\n"


def test_run_b_counts_as_started_only_from_one_start_line_of_the_attempt_the_part_carries(tmp_path):
    path = str(tmp_path / "timings.jsonl")

    def read(*lines, attempt="x"):
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("".join(lines))
        return RR.run_b_start(path, "a" * 64, "b" * 16, "e__fixed__empty", attempt)

    assert RR.run_b_start(str(tmp_path / "none.jsonl"), "a" * 64, "b" * 16, "e__fixed__empty", "x")[0] == "not started"
    for missing in (None, "", 7):                              # a part that names no attempt: nothing can be matched
        status, reason = read(_line("A", "done", "x"), _line("B", "started", "x"), attempt=missing)
        assert status == "not started" and "names no attempt" in reason
    assert read(_line("A", "done", "x")) == ("not started", RR.E_NOT_STARTED)
    assert read(_line("A", "done", "x"), _line("B", "started", "x")) == ("interrupted", RR.E_INTERRUPTED)
    stale = [_line("B", "started", "x", lock="0" * 64), _line("B", "started", "x", protocol="0" * 16),
             _line("B", "started", "x", unit="e__fixed__diff"), _line("B", "started", "y")]
    assert read(_line("A", "done", "x"), *stale) == ("not started", RR.E_NOT_STARTED)   # another lock, protocol, unit
    # the attempt the part carries decides, never the last line of run A
    assert read(_line("A", "done", "x"), _line("A", "done", "y"), _line("B", "started", "y"))[0] == "not started"
    assert read(_line("A", "done", "y"), _line("A", "done", "x"), _line("B", "started", "x"))[0] == "interrupted"
    assert read(_line("A", "done", "y"), _line("B", "started", "y"), attempt="y")[0] == "interrupted"
    status, reason = read(_line("B", "started", "x"))                          # no line of run A by the attempt
    assert status == "not started" and "0 lines of run A" in reason
    status, reason = read(_line("A", "done", "x"), _line("A", "done", "x"), _line("B", "started", "x"))
    assert status == "not started" and "2 lines of run A" in reason            # the record does not match the part
    status, reason = read(_line("B", "started", "x"), _line("A", "done", "x"))  # a start before run A's line
    assert status == "not started" and "out of order" in reason
    status, reason = read(_line("A", "done", "x"), _line("B", "started", "x"), _line("B", "started", "x"))
    assert status == "not started" and "not unique" in reason                  # more than one: not counted
    # a line of run B's end is not a result: a part still pending stays a pending, started run B
    assert read(_line("A", "done", "x"), _line("B", "started", "x"), _line("B", "done", "x"))[0] == "interrupted"
    # a line cut short by a stop is skipped
    assert read(_line("A", "done", "x"), '{"stage": "reads", "un\n', _line("B", "started", "x"))[0] == "interrupted"
    # an assembled file carries a pending part without its attempt; the part itself keeps it
    pending = {"read": "e", "repeat": {"status": "not started", "attempt": "x", "result": None}}
    shown = RR.published_part(pending)
    assert "attempt" not in shown["repeat"] and pending["repeat"]["attempt"] == "x"
    assert RR.published_part({"read": "e", "repeat": {"status": "done"}}) == {"read": "e", "repeat": {"status": "done"}}


# ------------------------------------------------------------------ read (b)'s verdict beside a guard that fired
NAMES = {"empty": "the empty-prompt response", "diff": "the caption difference"}
B_KINDS = {"pass": (True, True, True), "plain fail": (False, False, True), "unstable": (True, False, True),
           "ineligible": (True, True, False), "undecided": (True, False, None)}   # None: the data's record missing
B_WANT = {"ineligible": "not eligible", "pass": "buckets pass", "plain fail": "no buckets",
          "unstable": RR.STABLE_BAR_NOT_MET, "undecided": "eligibility undecided"}


def _b_part(target, kind):
    ve, st, eligible = B_KINDS[kind]
    return {"tap": FIXED, "target": target, "result": {
        "variance_explained": {"passes": ve}, "stability": {"passes": st}, "active": 2,
        "buckets_exist": bool(ve and st and eligible), "stability_eligible": eligible}}


@pytest.mark.parametrize("ke,kd", [(a, b) for a in B_KINDS for b in B_KINDS if "ineligible" in (a, b)])
def test_no_line_on_buckets_follows_a_dictionary_that_is_not_eligible(ke, kd):
    v = RR.verdicts({"b": {"e": _b_part("empty", ke), "d": _b_part("diff", kd)}}, FIXED, "x")["verdicts"]
    lines = [x for x in v if x.startswith("read b")]
    assert not any("do not pass" in x or x.startswith("read b at the fixed tap: buckets of") for x in lines), lines
    for t, kind in (("empty", ke), ("diff", kd)):
        mine = [x for x in lines if NAMES[t] in x]
        assert any(B_WANT[kind] in x for x in mine), (t, kind, lines)
        if kind == "ineligible":
            assert not any("buckets pass" in x or "no buckets" in x for x in mine), (t, lines)


@pytest.mark.parametrize("sibling", sorted(B_KINDS))
def test_a_missing_weighted_record_of_the_data_leaves_eligibility_undecided(sibling):
    v = RR.verdicts({"b": {"e": _b_part("empty", "undecided"), "d": _b_part("diff", sibling)}}, FIXED, "x")
    lines = [x for x in v["verdicts"] if x.startswith("read b")]
    mine = [x for x in lines if NAMES["empty"] in x]
    assert v["read_b_eligibility"]["empty"] == "undecided"
    assert len(mine) == 1 and "eligibility undecided" in mine[0], lines
    assert not any(w in mine[0] for w in ("no buckets", "buckets pass", RR.STABLE_BAR_NOT_MET))
    assert not any(x.startswith("read b at the fixed tap: buckets of") or "nor for the caption" in x for x in lines)
    # the other target stands on its own and is read as such
    assert any(B_WANT[sibling] in x for x in lines if NAMES["diff"] in x), lines
    # the same numbers without the key (the default statistic, where the guard does not exist): the stability bar
    plain = _b_part("empty", "undecided")
    del plain["result"]["stability_eligible"]
    v = RR.verdicts({"b": {"e": plain, "d": _b_part("diff", sibling)}}, FIXED, "x")
    assert v["read_b_eligibility"]["empty"] == "the plain route"
    assert any(RR.STABLE_BAR_NOT_MET in x for x in v["verdicts"] if NAMES["empty"] in x), v["verdicts"]


def test_the_number_of_draws_is_taken_exactly_or_not_at_all():
    for given, want in ((20, 20), ("20", 20), (" 20 ", 20), (20.0, 20), (True, None), (False, None), (20.5, None),
                        ("20.5", None), ("twenty", None), (None, None), (0, None), (-3, None), ("-3", None),
                        (float("nan"), None), (float("inf"), None), ([20], None)):
        assert RR.exact_count(given) == want, given
    # a number of draws that is not exact pauses read e's verdict; an exact one is read
    parts = four(*[e_result(gains=FAIL) for _ in range(4)])
    for given in (RR.exact_count(True), RR.exact_count(20.5), RR.exact_count(None)):
        state, lines = e_verdicts(parts, e_draws=given)
        assert state["state"] == "paused: incomplete" and decisive(lines) == []
    state, _ = e_verdicts(parts, e_draws=RR.exact_count("20"))
    assert state["faults"] == [] and state["selection_design_stops"] is True


@pytest.mark.parametrize("given", [True, False, 20.5, "20.5", "true", "", 0, "0", -3, None, [20]])
def test_a_number_of_draws_that_is_not_exact_is_refused_as_given_before_anything_runs(tmp_path, given):
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="draws= is the number of draws") as refused:
        RR.main(variant="reads", capture=str(tmp_path / "capture"), out=str(out), draws=given)
    assert repr(given) in str(refused.value)                    # as given: True is never read as 1, nor 20.5 as 20
    assert not out.exists()                                     # nothing ran and nothing was written
    if isinstance(given, str):                                  # the same text as a command line gives it
        with pytest.raises(ValueError, match="draws= is the number of draws"):
            RR.main(["variant=reads", f"capture={tmp_path / 'capture'}", f"out={out}", f"draws={given}"])
        assert not out.exists()


def test_a_number_of_draws_given_exactly_is_taken_and_every_value_given_is_checked():
    for given in (20, "20", " 20 ", 20.0):
        with pytest.raises(ValueError, match="are required"):   # the number is taken; the job then needs its folders
            RR.main(capture="", out="", draws=given)
    # every value given is checked as given, in the order the settings take them: each item, then the keyword
    assert RR.given_values(["draws=true", "draws=20"], {}, "draws") == ["true", "20"]
    assert RR.given_values(["draws=20"], {"draws": True}, "draws") == ["20", True]
    assert RR.given_values(["tag=x", "draws"], {}, "draws") == []                   # an item without "=" is not one
    with pytest.raises(ValueError, match="are required"):
        RR.main(["draws=3", "draws=20"], capture="", out="")
    for argv, kw in ((["draws=true", "draws=20"], {}), (["draws=20"], {"draws": True}), (["draws=20", "draws=0"], {})):
        with pytest.raises(ValueError, match="draws= is the number of draws"):
            RR.main(argv, capture="", out="", **kw)


# ------------------------------------------------------------------ the weighted record keeps every draw's raw values
def test_the_raw_values_of_every_draw_are_kept(guard_case):
    yf, yr, pr, npr, locked = guard_case
    res, _ = SR.b_read(yf, yr, pr, npr, locked, NULLS, "guard", rounds=30, statistic="use_weighted_cosine")
    w = res["use_weighted_cosine"]
    assert w["record_missing"] is False and w["observed_finite"] is True
    assert w["draws_record_missing"] == [False] * NULLS and w["draws_finite"] == [True] * NULLS
    for key in SR.WEIGHTED_RAW:
        assert len(w[f"draws_{key}"]) == NULLS, key
    for r in range(NULLS):
        sa, sb = w["draws_share_first"][r], w["draws_share_second"][r]
        assert len(sa) == len(sb) == locked["K"]
        assert w["draws_use_total_first"][r] > 0 and w["draws_use_total_second"][r] > 0
        assert math.isfinite(w["draws_use_total_first"][r]) and math.isfinite(w["draws_use_total_second"][r])
        # the draw's value from its kept raw values, by the same formula in the same order
        pairs, cos = w["draws_pairs"][r], w["draws_pair_cosines"][r]
        assert sum(0.5 * (sa[i] + sb[j]) * c for (i, j), c in zip(pairs, cos)) == w["draws"][r]
    assert w["use_total_first"] > 0 and w["use_total_second"] > 0


@pytest.mark.parametrize("whose", ["a replicate", "the data"])
def test_a_record_with_a_half_smaller_than_k_is_missing_not_two_false_flags(monkeypatch, guard_case, whose):
    yf, yr, pr, npr, locked = guard_case
    tag = "guard/null3/stability" if whose == "a replicate" else "guard/stability"
    real = SR._two_halves_weighted

    def short(v_a, v_b, k, a, t, rounds):
        return real(v_a[:k - 1] if t == tag else v_a, v_b, k, a, t, rounds)     # that half has fewer rows than K

    monkeypatch.setattr(SR, "_two_halves_weighted", short)
    res, _ = SR.b_read(yf, yr, pr, npr, locked, NULLS, "guard", rounds=30, statistic="use_weighted_cosine")
    w = res["use_weighted_cosine"]
    if whose == "a replicate":
        assert w["draws_record_missing"] == [r == 3 for r in range(NULLS)]
        assert w["draws_zero_energy_first"][3] is None and w["draws_zero_energy_second"][3] is None
        assert w["draws_share_first"][3] is None and w["draws_use_total_second"][3] is None
        assert math.isnan(w["draws"][3]) and w["draws_finite"] == [r != 3 for r in range(NULLS)]
        assert w["record_missing"] is False and res["stability_eligible"] is True
        # the accounting as registered: a draw that is not a number counts at or above, so at 20 draws no pass
        assert w["at_or_above"] >= 1 and res["stability"]["passes"] is False and res["buckets_exist"] is False
    else:
        assert w["record_missing"] is True and w["zero_energy_first"] is None and w["zero_energy_second"] is None
        assert w["share_first"] is None and math.isnan(w["observed"]) and w["observed_finite"] is False
        assert res["stability_eligible"] is None and res["stability"]["passes"] is False
        assert res["buckets_exist"] is False and w["draws_record_missing"] == [False] * NULLS
        # the verdict reads the missing record as an undecided eligibility, never as buckets that failed
        v = RR.verdicts({"b": {"e": {"tap": FIXED, "target": "empty", "result": res}}}, FIXED, "x")
        lines = [x for x in v["verdicts"] if x.startswith("read b")]
        assert v["read_b_eligibility"] == {"empty": "undecided"} and len(lines) == 1, lines
        assert "eligibility undecided" in lines[0] and RR.STABLE_BAR_NOT_MET not in lines[0]
