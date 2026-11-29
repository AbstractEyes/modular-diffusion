"""The reads of the response screen: the one pass rule; planted answers recovered and planted nulls refused, read by
read (a dictionary, the parts of a response, a caption effect, a word-to-bucket link, binding distances); the lock
(no read-half tensor is loaded before it, the second stage refuses without it); held rows change nothing; a second
run gives the same files bit for bit; what a validation fold learns from; the Newton step's routes; an end-to-end run
on the output of the capture job with the tiny teacher."""
import json
import math
import os
import shutil

import pytest
import torch

from geolip.modular_diffusion.capture import screen_reads as SR
from geolip.modular_diffusion.capture import screen_stats as S
from geolip.modular_diffusion.capture.taps import seeded

# ------------------------------------------------------------------ planted token sets


def token_set(npic, levels, h, w):
    """Every place of an h x w grid at every level of every picture."""
    n = npic * levels * h * w
    pic = torch.arange(npic).repeat_interleave(levels * h * w)
    level = torch.arange(levels).repeat_interleave(h * w).repeat(npic)
    pos = torch.arange(h * w).repeat(npic * levels)
    y, x = pos // w, pos % w
    return {"pic": pic, "level": level, "pos": pos, "cell": SR.cell_of(y, x, h, w, 4), "yx": torch.stack([y, x], 1),
            "L": levels, "npos": h * w, "ncell": min(4, h) * min(4, w), "npic": npic, "H": h, "W": w,
            "cells_side": 4, "n": n}


def folds_of(ts, k=5, tag="folds"):
    f = S.grouped_folds(list(range(ts["npic"])), k, tag)
    return S.fold_of_rows(ts["pic"], f)


# ------------------------------------------------------------------ 8: the one pass rule
def test_8_the_integer_pass_rule():
    draws = [float(i) for i in range(20)]
    assert S.against(19.0, draws)["passes"] is False            # equal to the largest draw: a tie counts
    assert S.against(19.5, draws)["passes"] is True             # above every draw: 1 in 21
    assert S.passes(0, 20) and not S.passes(1, 20)
    assert S.passes(4, 99) and not S.passes(5, 99)
    big = [float(i) for i in range(1000)]
    assert S.against(950.0, big)["at_or_above"] == 50 and S.against(950.0, big)["passes"] is False
    assert S.against(950.5, big)["at_or_above"] == 49 and S.against(950.5, big)["passes"] is True
    assert S.passes(49, 1000) and not S.passes(50, 1000)
    assert S.against(float("nan"), draws)["passes"] is False


# ------------------------------------------------------------------ 1: the dictionary and its Gaussian reference
def _planted_view(gen, n, d=32, noise=0.01):
    q, _ = torch.linalg.qr(torch.randn(d, 4, generator=gen))
    p0 = torch.cat([q.T, -q.T])                                   # eight prototypes in +/- pairs: the mean is ~0
    idx = torch.randint(8, (n,), generator=gen)
    y = (torch.rand(n, generator=gen) + 0.5)[:, None] * p0[idx] + noise * torch.randn(n, d, generator=gen)
    return y, p0


def test_1_a_planted_dictionary_is_recovered_and_passes_and_a_smooth_gaussian_does_not():
    gen = torch.Generator().manual_seed(11)
    y, p0 = _planted_view(gen, 4000)
    npic = 200
    pic = torch.arange(4000) // 20
    fit, read = pic < npic // 2, pic >= npic // 2
    ts = {"pic": pic[fit], "npic": npic // 2}
    folds = folds_of(ts)
    ch = SR.b_choose(y[fit], pic[fit], folds, 5, [(4, 1), (8, 1), (8, 2)], "planted", rounds=50)
    sc = S.Scaling.fit(y[fit])
    v, _ = S.unit_view(y[fit], sc)
    p = S.fit_dictionary(v, ch["K"], ch["active"], "planted/locked", 50)
    locked = {"prototypes": p, "mean": sc.mean, "std": sc.std, "K": ch["K"], "active": ch["active"]}
    res, kept = SR.b_read(y[fit], y[read], pic[read] - npic // 2, npic // 2, locked, 20, "planted", rounds=50)
    assert res["variance_explained"]["passes"] and res["stability"]["passes"] and res["buckets_exist"], res
    # a smooth correlated Gaussian with no prototypes: its dictionary does not pass the reference of its own covariance
    d = 32
    cov = torch.exp(-((torch.arange(d)[:, None] - torch.arange(d)[None]) ** 2) / 50.0).double() + 1e-3 * torch.eye(d).double()
    yg = (torch.randn(4000, d, generator=gen).double() @ torch.linalg.cholesky(cov).T).float()
    ch_g = SR.b_choose(yg[fit], pic[fit], folds, 5, [(4, 1), (8, 1), (8, 2)], "smooth", rounds=50)
    scg = S.Scaling.fit(yg[fit])
    vg, _ = S.unit_view(yg[fit], scg)
    pg = S.fit_dictionary(vg, ch_g["K"], ch_g["active"], "smooth/locked", 50)
    lg = {"prototypes": pg, "mean": scg.mean, "std": scg.std, "K": ch_g["K"], "active": ch_g["active"]}
    rg, _ = SR.b_read(yg[fit], yg[read], pic[read] - npic // 2, npic // 2, lg, 20, "smooth", rounds=50)
    assert not rg["buckets_exist"], rg
    # the principal-directions row is a scale only: no flag reads it
    assert "beats_principal_of_K" not in rg and "note" in rg["principal_reference"]
    assert len(res["null_start_residuals"]) == 20 and all(len(r) == S.STARTS + 1 for r in res["null_start_residuals"])
    # the kept codes are every reservoir token's (fit and read), index and value
    assert kept["read_codes_index"].shape == (int(read.sum()), ch["active"])


PLANTED_STARTS = [("random", 8, 8), ("random", 16, 16), ("pairs", 8, 8)]


def _planted_centers(mode, clusters, g):
    c = torch.nn.functional.normalize(torch.randn(clusters, 16, generator=g), dim=1)
    if mode == "pairs":
        q, _ = torch.linalg.qr(torch.randn(16, clusters // 2, generator=g))
        c = torch.cat([q.T, -q.T])
    return c


@pytest.mark.parametrize("mode,clusters,k", PLANTED_STARTS)
def test_1_four_starts_leave_no_planted_cluster_uncovered(mode, clusters, k):
    """Planted clusters, ONE bucket active (d = 16, 3,000 unit tokens, noise 0.15, 50 rounds), 20 seeds: a cluster is
    left uncovered (its best one-to-one prototype at cosine under 0.9) in at most 1 of 20. Measured with this code: 0
    of 20 in each case, also from two other generator seeds; one start alone left one uncovered in 5, 15 and 0 of 20."""
    g = torch.Generator().manual_seed(1)
    c = _planted_centers(mode, clusters, g)
    bad = 0
    for seed in range(20):
        idx = torch.randint(clusters, (3000,), generator=g)
        v = torch.nn.functional.normalize(c[idx] + 0.15 * torch.randn(3000, 16, generator=g), dim=1)
        p = S.fit_dictionary(v, k, 1, f"c2/{seed}", 50)
        bad += min(S.match_cosine(c, p)["cosines"]) < 0.9
    assert bad <= 1, bad


def test_1_with_two_active_the_kept_fit_has_the_smallest_training_residual():
    """With two buckets active a planted center can be rebuilt as a sum of two prototypes, so a fit as good or better
    need not hold every center as a prototype: there the policy is judged by what it promises, the training residual.
    Over 10 seeds: the kept start is the one of the smallest residual (the lower index on a tie), the swap step never
    raises it, and the result is never worse than the first start alone."""
    g = torch.Generator().manual_seed(1)
    c = _planted_centers("random", 8, g)
    for seed in range(10):
        idx = torch.randint(8, (3000,), generator=g)
        v = torch.nn.functional.normalize(c[idx] + 0.15 * torch.randn(3000, 16, generator=g), dim=1)
        rec: list = []
        p = S.fit_dictionary(v, 8, 2, f"c2two/{seed}", 50, record=rec)
        assert len(rec) == S.STARTS + 1
        starts, final = rec[:S.STARTS], rec[-1]
        assert final <= min(starts) * (1 + 1e-6)
        assert abs(S.residual_energy(v, p, 2) - final) <= 1e-4 * max(1.0, final)
        alone = S.fit_dictionary(v, 8, 2, f"c2two/{seed}", 50, starts=1, swap=False)
        assert final <= S.residual_energy(v, alone, 2) * (1 + 1e-5)


def test_1_four_starts_together_equal_one_after_another():
    """The starts' rounds side by side give the dictionary of the rounds one after another, to float32 rounding (the
    products differ only in their shapes), and the same start wins."""
    g = torch.Generator().manual_seed(5)
    for n, d, k, a in ((3000, 16, 8, 1), (3000, 16, 8, 4), (4000, 32, 16, 8)):
        v = torch.nn.functional.normalize(torch.randn(n, d, generator=g), dim=1)
        r1, r2 = [], []
        p1 = S.fit_dictionary(v, k, a, "t", 30, record=r1, together=True, swap=False)
        p2 = S.fit_dictionary(v, k, a, "t", 30, record=r2, together=False, swap=False)
        assert float((p1 - p2).abs().max()) < 1e-5
        assert min(range(4), key=lambda s: (r1[s], s)) == min(range(4), key=lambda s: (r2[s], s))
        assert max(abs(x - y) / y for x, y in zip(r1, r2)) < 1e-6


def test_1_the_swap_step_draws_the_least_used_prototype_again():
    """Two prototypes in one cluster and a cluster with none: the swap step moves the one with the smallest total
    squared code to an uncovered row, and keeps it because the residual falls."""
    g = torch.Generator().manual_seed(2)
    c = torch.eye(4)
    idx = torch.arange(400) % 4
    v = torch.nn.functional.normalize(c[idx] + 0.05 * torch.randn(400, 4, generator=g), dim=1)
    p = torch.nn.functional.normalize(torch.stack([c[0] + 0.05 * c[1], c[0] - 0.05 * c[1], c[1], c[2]]), dim=1)
    before = S.residual_energy(v, p, 1)
    q, kept = S.swap_step(v, p, 1)
    assert kept >= 1 and S.residual_energy(v, q, 1) < before
    assert min(S.match_cosine(c, q)["cosines"]) > 0.95


def test_1_the_refit_is_exact_non_negative_least_squares():
    """The accelerated refit (100 steps, momentum restarted when a step turns uphill) against exact non-negative least
    squares on the same support: the mean excess residual under 1e-4 at 2, 4 and 8 active, on random and on
    ill-conditioned prototypes (cosines about 0.8 to 0.98)."""
    scipy_opt = pytest.importorskip("scipy.optimize")
    import numpy as np
    g = torch.Generator().manual_seed(3)
    for kind in ("random", "close"):
        for a in (2, 4, 8):
            if kind == "random":
                p = torch.nn.functional.normalize(torch.randn(16, 12, generator=g), dim=1)
                v = torch.nn.functional.normalize(torch.randn(300, 12, generator=g), dim=1)
            else:
                u = torch.nn.functional.normalize(torch.randn(1, 12, generator=g), dim=1)
                p = torch.nn.functional.normalize(u + 0.29 * torch.randn(16, 12, generator=g), dim=1)
                v = torch.nn.functional.normalize(torch.rand(300, 16, generator=g) @ p
                                                  + 0.05 * torch.randn(300, 12, generator=g), dim=1)
            idx, val = S.encode(v, p, a)
            gap = []
            for i in range(v.shape[0]):
                A = p[idx[i]].T.double().numpy()
                b = v[i].double().numpy()
                x, _ = scipy_opt.nnls(A, b)
                mine = float(((v[i] - (val[i][:, None] * p[idx[i]]).sum(0)) ** 2).sum())
                gap.append(mine - float(np.sum((b - A @ x) ** 2)))
            assert np.mean(gap) < 1e-4, (kind, a, np.mean(gap))


def test_1_coding_in_chunks_equals_coding_at_once():
    g = torch.Generator().manual_seed(4)
    p = torch.nn.functional.normalize(torch.randn(16, 12, generator=g), dim=1)
    v = torch.nn.functional.normalize(torch.randn(1000, 12, generator=g), dim=1)
    for a in (1, 2, 8):
        i1, x1 = S.encode(v, p, a, chunk=1000)
        i2, x2 = S.encode(v, p, a, chunk=128)
        assert torch.equal(i1, i2) and torch.equal(x1, x2)
        assert torch.equal(S.decode(i1, x1, p, chunk=1000), S.decode(i1, x1, p, chunk=77))


def test_1_the_null_is_fitted_at_the_locked_size():
    """Each Gaussian replicate is fitted at the data's locked (K, active): no replicate chooses."""
    gen = torch.Generator().manual_seed(3)
    y, _ = _planted_view(gen, 600, d=8)
    calls = []
    real = S.fit_dictionary

    def spy(v, k, a, tag, rounds=50, **kw):
        calls.append((k, a, tag))
        return real(v, k, a, tag, rounds, **kw)

    S.fit_dictionary = spy
    try:
        sc = S.Scaling.fit(y[:300])
        v, _ = S.unit_view(y[:300], sc)
        p = real(v, 4, 2, "x", 10)
        locked = {"prototypes": p, "mean": sc.mean, "std": sc.std, "K": 4, "active": 2}
        SR.b_read(y[:300], y[300:], torch.arange(300) // 10, 30, locked, 5, "null", rounds=10)
    finally:
        S.fit_dictionary = real
    null = [c for c in calls if "/null" in c[2] and "one_active" not in c[2]]
    assert len(null) == 5 * 3 and all((k, a) == (4, 2) for k, a, _ in null)
    # the one-active stability diagnostic: the two halves of every replicate at the locked K with one active
    one = [c for c in calls if "/null" in c[2] and "stability_one_active" in c[2]]
    assert len(one) == 5 * 2 and all((k, a) == (4, 1) for k, a, _ in one)


# ------------------------------------------------------------------ 2: read (a)
def _planted_a(seed, flip=True, npic=60):
    gen = torch.Generator().manual_seed(seed)
    L, h, w, c, cin, dt = 3, 4, 4, 8, 6, 5
    a_l = 1.0 * torch.randn(L, c, generator=gen)
    b_lp = 0.6 * torch.randn(L, h * w, c, generator=gen)
    w_l = 0.5 * torch.randn(L, cin, c, generator=gen)
    t_base = 0.6 * torch.randn(dt, c, generator=gen)
    signs = torch.tensor([1.0, -1.0, 1.0]) if flip else torch.ones(3)
    sets, texts, parts = [], [], []
    for half in range(2):
        ts = token_set(npic, L, h, w)
        x = torch.randn(ts["n"], cin, generator=gen)
        text = torch.randn(npic, dt, generator=gen)
        lv, pos, pic = ts["level"], ts["pos"], ts["pic"]
        p_level = a_l[lv]
        p_place = b_lp[lv, pos]
        p_stream = torch.einsum("ni,nic->nc", x, w_l[lv])
        p_text = signs[lv][:, None] * (text[pic] @ t_base)
        noise = 0.3 * torch.randn(ts["n"], c, generator=gen)
        ts["y"] = p_level + p_place + p_stream + p_text + noise
        ts["x"] = x
        sets.append(ts)
        texts.append(text)
        parts.append({"level": p_level, "place": p_place, "stream": p_stream, "text": p_text})
    return sets, texts, parts


def test_2_read_a_returns_each_parts_share_and_the_pooled_row_misses_a_flipping_text_effect():
    (fit, read), (tf, tr), (_, parts) = _planted_a(5)
    ch = SR.a_choose(fit, tf, folds_of(fit), 5)
    res = SR.a_read(fit, read, tf, tr, ch, 20, "planted_a")
    sst = float(((read["y"] - fit["y"].mean(0)) ** 2).double().sum())
    for step in ("level", "place", "stream", "text"):
        share = float((parts[step].double() ** 2).sum()) / sst
        if step == "level":
            share = float(((parts[step] - parts[step].mean(0)).double() ** 2).sum()) / sst
        assert abs(res["gain"][step] - share) < 0.04, (step, res["gain"][step], share)
        assert res["controls"][step]["passes"], (step, res["controls"][step])
    # the effect flips sign between levels: found level by level, cancelled in the pooled row
    assert res["gain"]["text"] > 0.05 and res["text_pooled"]["gain_of_text"] < 0.25 * res["gain"]["text"]
    assert set(res["drop_one"]) == {"level", "place", "stream", "text"}
    assert res["drop_one"]["stream"]["fall"] > 0.05


def stream_null_case(seed, effect=0.0, npic=60, levels=2, side=8, k=16, cin=48, c=8):
    """A module-like reservoir (each picture's own k places of a side x side grid at each level) whose input carries a
    strong mean at each place and whose response has level and place means and noise; ``effect`` > 0 plants a linear
    map from the input's own variation (about its place mean) to the response. -> fit, read, text_fit, text_read,
    the fit half's token folds."""
    gen = torch.Generator().manual_seed(1000 + seed)
    yy, xx = torch.meshgrid(torch.arange(side), torch.arange(side), indexing="ij")
    freq = torch.randn(cin, 2, generator=gen) * 0.5
    phase = torch.rand(cin, generator=gen) * 6.28
    field = 3.0 * torch.sin(yy.reshape(-1, 1) * freq[:, 0] + xx.reshape(-1, 1) * freq[:, 1] + phase)   # [places, cin]
    lev = torch.randn(levels, c, generator=gen)
    plc = 0.5 * torch.randn(levels, side * side, c, generator=gen)
    w = torch.randn(cin, c, generator=gen) / cin ** 0.5
    halves = []
    for _ in range(2):
        pos = torch.cat([torch.randperm(side * side, generator=gen)[:k] for _ in range(npic * levels)])
        pic = torch.arange(npic).repeat_interleave(levels * k)
        level = torch.arange(levels).repeat_interleave(k).repeat(npic)
        own = torch.randn(pos.shape[0], cin, generator=gen)
        x = field[pos] + own
        y = lev[level] + plc[level, pos] + torch.randn(pos.shape[0], c, generator=gen) + effect * (own @ w)
        py, px = pos // side, pos % side
        halves.append({"y": y, "x": x, "pic": pic, "level": level, "pos": pos, "cell": SR.cell_of(py, px, side, side, 4),
                       "yx": torch.stack([py, px], 1), "L": levels, "npos": side * side, "ncell": 16, "npic": npic,
                       "H": side, "W": side, "cells_side": 4, "n": pos.shape[0]})
    tf, tr = torch.randn(npic, 3, generator=gen), torch.randn(npic, 3, generator=gen)
    return halves[0], halves[1], tf, tr, folds_of(halves[0], tag=f"stream/{seed}")


def test_2_the_centered_stream_step_holds_its_control_on_a_null_and_finds_a_planted_effect():
    """A pure null with a strong place mean in the input: over 40 fixed seeds the centered step 3 passes its 20-draw
    control in at most 6; the uncentered form's count is printed beside it (not asserted). A planted effect is found."""
    centered = original = 0
    for s in range(40):
        fit, read, tf, tr, folds = stream_null_case(s)
        r = SR.a_read(fit, read, tf, tr, SR.a_choose(fit, tf, folds, 5, center=True), 20, f"null/{s}")
        centered += r["controls"]["stream"]["passes"]
        original += r["stream_original_form"]["control"]["passes"]
    print(f"stream step on a null, 40 seeds: centered passes {centered}, the original form passes {original}")
    assert centered <= 6, centered
    fit, read, tf, tr, folds = stream_null_case(99, effect=1.0)
    r = SR.a_read(fit, read, tf, tr, SR.a_choose(fit, tf, folds, 5, center=True), 20, "planted_stream")
    assert r["stream_centered"] and r["controls"]["stream"]["passes"] and r["gain"]["stream"] > 0.05


def test_2_the_stream_control_exchanges_inputs_between_pictures():
    """Read (a) step 3's control: a planted stream effect is found; with the inputs exchanged between pictures (the
    control's own construction applied to the data) the effect is gone."""
    fit, read, tf, tr, folds = stream_null_case(7, effect=1.0)
    ch = SR.a_choose(fit, tf, folds, 5, center=True)
    r = SR.a_read(fit, read, tf, tr, ch, 20, "exchange")
    assert r["controls"]["stream"]["passes"]
    table = SR.input_place_means(fit["x"], fit["level"], fit["pos"], fit)
    swapped = dict(read, x=SR._donor_inputs(read, read["x"], "swap"))
    r2 = SR.a_read(fit, swapped, tf, tr, ch, 20, "exchange")
    assert r2["gain"]["stream"] < 0.25 * r["gain"]["stream"]
    assert table.shape == (fit["L"] * fit["npos"], fit["x"].shape[1])


def test_2_a_null_step_does_not_pass():
    (fit, read), (tf, tr), _ = _planted_a(6)
    # the text vectors carry nothing: exchange them for fresh noise
    gen = torch.Generator().manual_seed(99)
    tf, tr = torch.randn(tf.shape, generator=gen), torch.randn(tr.shape, generator=gen)
    ch = SR.a_choose(fit, tf, folds_of(fit), 5)
    res = SR.a_read(fit, read, tf, tr, ch, 20, "null_a")
    assert not res["controls"]["text"]["passes"]


# ------------------------------------------------------------------ 3: read (c)
def _planted_c(seed, effect):
    gen = torch.Generator().manual_seed(seed)
    n, d, D = 60, 10, 40
    b = torch.randn(d, D, generator=gen)
    out = []
    for _ in range(2):
        x = torch.randn(n, d, generator=gen)
        y = effect * (x @ b) + torch.randn(n, D, generator=gen) + 0.5 * torch.randn(1, D, generator=gen)
        out.append((x, y))
    return out


def _c_once(seed, effect, draws=99):
    (xf, yf), (xr, yr) = _planted_c(seed, effect)
    ts = {"pic": torch.arange(60), "npic": 60}
    fold = folds_of(ts, tag=f"c/{seed}")
    ch = SR.c_choose(xf, yf, torch.arange(60), fold, 5, [4, 8, 16])
    return SR.c_read(xf, yf, xr, yr, ch, draws, f"c/{seed}")


def test_3_read_c_recovers_a_planted_caption_effect():
    r = _c_once(0, 0.5)
    assert r["read"]["passes"] and r["read"]["m"] == 99 and r["read"]["observed"] > 0.1, r["read"]


def test_3_read_c_with_no_effect_passes_rarely_over_40_seeds():
    passed = sum(_c_once(100 + s, 0.0)["read"]["passes"] for s in range(40))
    assert passed <= 6, passed


def test_3_the_other_caption_keeps_a_gain_only_when_the_caption_does_it():
    (xf, yf), (xr, yr) = _planted_c(1, 0.5)
    ch = SR.c_choose(xf, yf, torch.arange(60), folds_of({"pic": torch.arange(60), "npic": 60}), 5, [4, 8, 16])
    xo = torch.randn(xr.shape, generator=torch.Generator().manual_seed(7))
    b = torch.randn(10, 40, generator=torch.Generator().manual_seed(1))      # the planted map (its first draw)
    # the caption does it: the other caption's difference follows the other caption's vector
    r = SR.c_read(xf, yf, xr, yr, ch, 5, "other", x_other=xo, y_other=yr - 0.5 * (xr @ b) + 0.5 * (xo @ b))
    assert r["on_another_picture"]["gain"] > 0.1
    # the difference that stays with the picture whatever the caption: the other caption's vector predicts nothing
    r2 = SR.c_read(xf, yf, xr, yr, ch, 5, "other", x_other=xo, y_other=yr)
    assert r2["on_another_picture"]["gain"] < r["on_another_picture"]["gain"] - 0.1


# ------------------------------------------------------------------ 4: read (e)
def _planted_e(seed, link=True, npic=80):
    gen = torch.Generator().manual_seed(seed)
    ts = token_set(npic, 3, 4, 4)
    words = torch.rand(npic, 6, generator=gen) < 0.5
    wide = torch.rand(npic, generator=gen) < 0.5
    pw = torch.where(words[:, 0], 0.35, 0.15) if link else torch.full((npic,), 0.25)
    p = torch.stack([pw[ts["pic"]], torch.where(wide, 0.95, 0.05)[ts["pic"]], torch.full((ts["n"],), 0.2)], 1)
    y = (torch.rand(ts["n"], 3, generator=gen) < p).float()
    return ts, y, words


def test_4_a_planted_word_is_owned_beside_a_picture_wide_bucket():
    ts, y, words = _planted_e(1)
    r = SR.ranges_fit(ts, y, words, torch.tensor([0, 1, 2]), 1000, "e/planted")
    owned = {(x, i) for x, i, _, _ in r["words"]["owned"]}
    assert (0, 0) in owned, r["words"]["owned"]
    assert not any(i == 1 for _, i in owned)                     # the picture-wide bucket owns no word
    # the bar is the maximum over every (bucket, word): the picture-wide bucket's z (over pictures) does not set it
    assert r["words"]["draws"] == 1000


def test_4_with_no_link_something_is_owned_in_at_most_6_of_40_seeds():
    hits = 0
    for s in range(40):
        ts, y, words = _planted_e(200 + s, link=False, npic=60)
        r = SR.ranges_fit(ts, y, words, torch.tensor([0, 1, 2]), 1000, f"e/null/{s}", which=("words",))
        hits += bool(r["words"]["owned"])
    assert hits <= 6, hits


def test_4_the_permutations_run_on_per_picture_numbers(monkeypatch):
    ts, y, words = _planted_e(2, npic=40)
    seen = {"sums": 0, "z_rows": set()}
    real_sums, real_z = SR.picture_level_sums, S.two_sample_z

    def sums(*a, **k):
        seen["sums"] += 1
        return real_sums(*a, **k)

    def z(u, present):
        seen["z_rows"].add(u.shape[0])
        return real_z(u, present)

    monkeypatch.setattr(SR, "picture_level_sums", sums)
    monkeypatch.setattr(S, "two_sample_z", z)
    SR.ranges_fit(ts, y, words, torch.tensor([0, 1, 2]), 50, "e/count")
    assert seen["sums"] == 2                                       # levels and cells: summed once, then permuted
    assert seen["z_rows"] == {40}                                  # every word z is over pictures, never tokens


def test_4_a_word_in_one_picture_is_never_tested_and_every_complement_is_there():
    lists = [["cat", "dog"], ["cat"], ["cat", "bird"], ["cat"]]
    assert SR_vocab(lists, 2) == []                                 # dog and bird: one picture; cat: every picture
    assert SR_vocab(lists + [["dog"]], 2) == ["cat", "dog"]
    # a picture with tokens at one level only has no complement there: it is left out of that z
    sums = torch.ones(3, 2, 1, dtype=torch.float64)
    counts = torch.tensor([[2.0, 0.0], [1.0, 1.0], [1.0, 1.0]], dtype=torch.float64)
    sums[1, 0], sums[2, 0] = 2.0, 3.0
    z = SR.contrast_z(sums, counts, torch.eye(2, dtype=torch.bool))
    assert torch.isfinite(z).all()
    members = torch.eye(3, dtype=torch.bool)
    assert bool((~members).any(1).all())                           # each level-type has a complement


def SR_vocab(lists, k):
    from geolip.modular_diffusion.experiments.response_screen_reads import vocabulary
    return vocabulary(lists, k)


def test_4_read_e_recovers_a_planted_level_link_and_its_patch_control():
    """A bucket tied to the level is recovered by the level step above its control; the noisy patch, unrelated here,
    is not above its control."""
    gen = torch.Generator().manual_seed(4)
    out = []
    for _ in range(2):
        ts = token_set(30, 3, 2, 2)
        ts["patch"] = torch.randn(ts["n"], 4, generator=gen)
        p = torch.stack([torch.tensor([0.1, 0.5, 0.9])[ts["level"]], torch.full((ts["n"],), 0.3)], 1)
        out.append((ts, (torch.rand(ts["n"], 2, generator=gen) < p).float()))
    (fit, yf), (read, yr) = out

    def donors(half, ts, perm):
        """The donor picture's patch at the same level and place (every place is held here)."""
        per = ts["L"] * ts["npos"]
        i = torch.arange(ts["n"])
        return ts["patch"][perm[ts["pic"]] * per + i % per]

    ch = SR.e_choose(fit, yf, {}, [], folds_of(fit), 5, [1e-3, 1e-1], 10, 1e-7, "float64")
    r = SR.e_read(fit, read, yf, yr, {}, {}, [], ch, 20, "e/level", 10, 1e-7, "float64", donor_patch=donors)
    assert r["gains"]["level"]["passes"] and not r["gains"]["patch"]["passes"]
    assert r["active_sets"]["level"]["oracle_top_k_recall"] is not None


# ------------------------------------------------------------------ 6: read (c')
def test_6_binding_distances_give_the_stated_l_and_counts():
    o = torch.zeros(3, 5)
    p = torch.zeros(3, 5)
    p[:, 0] = 1.0
    e = torch.zeros(3, 5)
    e[:, 1] = torch.tensor([2.0, 0.5, 0.0])                         # the last row has a zero distance
    ls, left = SR.binding_l(o, p, e)
    assert left == 1 and ls == pytest.approx([math.log(2.0), math.log(0.5)])
    fams = {f"f{i}": [0.3] for i in range(7)}
    fams["f7"] = [-0.2]
    groups = {f: "final" for f in fams}
    s = SR.family_summary(fams, groups)
    assert s["final"]["above_zero"] == 7 and s["final"]["sign_test"] == pytest.approx(9 / 256)
    assert round(s["final"]["sign_test"], 3) == 0.035
    fams["f7"] = [0.1]
    assert SR.family_summary(fams, groups)["final"]["sign_test"] == pytest.approx(1 / 256)


# ------------------------------------------------------------------ reported numbers on planted cases
def test_the_deployable_precision_counts_every_token():
    y = torch.tensor([[1.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    prob = torch.full((3, 2), 0.9)
    r = SR.e_activesets(prob, y, torch.tensor([0.5, 0.5]))
    assert r["deployable"]["precision"] == pytest.approx(1 / 6)       # the two tokens with no bucket count
    assert r["deployable"]["recall"] == pytest.approx(1.0) and r["tokens_with_no_active_bucket"] == 2


def test_the_pooled_read_c_uses_the_fit_halfs_mean():
    """A planted level effect in the pooled row: the baseline's held-out R^2 is the level effect's share, not 0."""
    g = torch.Generator().manual_seed(12)
    n, D = 40, 20
    shift = 3.0 * torch.randn(2, D, generator=g)
    rows = []
    for _ in range(2):
        pic = torch.arange(n).repeat(2)
        group = torch.arange(2).repeat_interleave(n)
        y = shift[group] + torch.randn(2 * n, D, generator=g)
        rows.append((torch.randn(n, 6, generator=g)[pic], y, pic, group))
    (xf, yf, pf, gf), (xr, yr, pr, gr) = rows
    r = SR.c_read(xf, yf, xr, yr, {"q": 4, "penalty": 10.0}, 3, "pooled", group_fit=gf, group_read=gr, pic_fit=pf,
                  pic_read=pr)
    planted = float(((shift[gr] - shift.mean(0)) ** 2).sum()) / float(((yr - yf.mean(0)) ** 2).sum())
    assert r["r2_baseline"] == pytest.approx(planted, abs=0.05) and r["r2_baseline"] > 0.5


def test_d_purity_and_what_a_caption_moves_on_planted_codes():
    ts = token_set(30, 12, 2, 2)
    stages = torch.tensor(SR.stage_of_levels([45, 145, 245, 345, 350, 445, 545, 645, 745, 750, 845, 945]))
    st = stages[ts["level"]]
    idx, val = st[:, None], torch.ones(ts["n"], 1)                  # each bucket lives in one stage
    r = SR.d_purity(idx, val, ts, stages, 3, 20, "d")
    assert r["stage"]["observed"] == pytest.approx(1.0) and r["stage"]["passes"]
    g = torch.Generator().manual_seed(0)
    rnd = torch.randint(3, (ts["n"], 1), generator=g)
    assert not SR.d_purity(rnd, val, ts, stages, 3, 20, "d")["stage"]["passes"]
    same = SR.d_moves(idx, val, idx, val, 3, st)
    assert same["all"]["share_active_set_differs"] == 0.0 and same["all"]["mean_cosine"] == pytest.approx(1.0)
    moved = SR.d_moves(idx, val, (idx + 1) % 3, val, 3, st)
    assert moved["all"]["share_active_set_differs"] == 1.0 and moved["noisy"]["tokens"] == int((st == 2).sum())


def test_ranges_read_on_a_planted_word_link():
    words = torch.tensor([[True, False], [False, True], [True, True], [False, False]])
    pic = torch.arange(4).repeat_interleave(5)
    y = torch.stack([words[pic, 0].float(), torch.zeros(20)], 1)    # bucket 0 active exactly where word 0 is
    r = SR.ranges_read([[0, 0, 5.0, 0]], words, y, pic, 2)
    assert r["coverage"] == 0.5 and r["agreement"]["0"]["precision"] == 1.0 and r["agreement"]["0"]["recall"] == 1.0
    assert "1" not in r["agreement"]


def test_the_stop_verdict_of_read_c():
    from geolip.modular_diffusion.experiments.response_screen_reads import verdicts

    def row(c, m=99):
        return {"read": {"passes": S.passes(c, m), "at_or_above": c, "m": m}}

    def table(**designs):
        return {"c": {"u": {"place": "output", "level": "545", "result": designs}}}

    v = verdicts(table(lm_last_token_layer_4=row(30), base_lm_last_token_layer_4=row(0)), "t", "x")["verdicts"]
    assert any("no language-model read" in s for s in v)               # the base model's pass never counts
    v = verdicts(table(lm_last_token_layer_4=row(30), lm_mean_of_tokens_layer_4_floor=row(0)), "t", "x")["verdicts"]
    assert not any("no language-model read" in s for s in v)           # the floor row counts
    v = verdicts(table(lm_last_token_layer_4=row(10)), "t", "x")["verdicts"]
    assert any("BORDERLINE" in s for s in v)
    v = verdicts({"c": {"u": {"place": "up_blocks.1.attentions.1", "level": "545",
                              "result": {"lm_last_token_layer_4": row(10)}}}}, "t", "x")["verdicts"]
    assert not any("BORDERLINE" in s for s in v)                       # the borderline rule reads the output only


# ------------------------------------------------------------------ 9: what a validation fold learns from
def _centering_tables(alter_fit=None, alter_read=False):
    """Every table of (level, place) means the stream step learns, in order: in the choice, then for the locked fit."""
    fit, read, tf, tr, folds = stream_null_case(3, effect=0.5)
    if alter_fit is not None:
        fit = dict(fit)
        x = fit["x"].clone()
        x[alter_fit(folds)] = 1e4
        fit["x"] = x
    tables = []
    real = SR.input_place_means

    def spy(x, level, pos, ts):
        t = real(x, level, pos, ts)
        tables.append(t.clone())
        return t

    SR.input_place_means = spy
    try:
        ch = SR.a_choose(fit, tf, folds, 5, center=True)
        n_choice = len(tables)
        if alter_read:
            read = dict(read)
            read["x"] = torch.full_like(read["x"], 1e4)
        SR.a_read(fit, read, tf, tr, ch, 3, "centering")
    finally:
        SR.input_place_means = real
    return tables, n_choice


def test_9_the_stream_centering_is_learned_on_training_rows_only():
    """The stream step's (level, place) means of the module input: a fold's table ignores that fold's validation rows
    (and only that fold's does), and the locked table ignores the read half."""
    base, n = _centering_tables()
    assert n == 10 and len(base) > n                      # two tables a fold in the choice, then the locked fit's
    alt, _ = _centering_tables(alter_fit=lambda folds: folds == 0)
    for i in range(n):
        assert torch.equal(base[i], alt[i]) is (i % 5 == 0), i
    alt2, _ = _centering_tables(alter_read=True)
    assert all(torch.equal(a, b) for a, b in zip(base[n:], alt2[n:]))


def test_9_a_validation_fold_changes_nothing_learned_for_it():
    gen = torch.Generator().manual_seed(9)
    x, y = torch.randn(50, 7, generator=gen), torch.randn(50, 12, generator=gen)
    group = torch.randint(2, (50,), generator=gen)
    train = torch.arange(50) % 5 != 0
    mu, v, sc = SR.c_fold_learning(x, y, group, train, 4)
    x2, y2 = x.clone(), y.clone()
    x2[~train], y2[~train] = 1e3, -1e3
    mu2, v2, sc2 = SR.c_fold_learning(x2, y2, group, train, 4)
    assert torch.equal(mu, mu2) and torch.equal(v, v2) and torch.equal(sc.mean, sc2.mean) and torch.equal(sc.std, sc2.std)
    # read (b): what each fold's dictionary is fitted on (the training rows' view, scaled by their own statistics)
    seen = {}
    real = SR.b_fold_dictionary

    def spy(v, k, a, tag, rounds):
        seen.setdefault(tag, v.clone())
        return real(v, k, a, tag, rounds)

    yb = torch.randn(200, 6, generator=gen)
    picb = torch.arange(200) // 4
    fb = folds_of({"pic": picb, "npic": 50})
    SR.b_fold_dictionary = spy
    try:
        SR.b_choose(yb, picb, fb, 5, [(2, 1)], "fold", rounds=3)
        first = dict(seen)
        seen.clear()
        y2 = yb.clone()
        y2[fb == 0] = 1e3                                              # change fold 0's rows only
        SR.b_choose(y2, picb, fb, 5, [(2, 1)], "fold", rounds=3)
    finally:
        SR.b_fold_dictionary = real
    assert torch.equal(first["fold/fold0/2x1"], seen["fold/fold0/2x1"])
    assert not torch.equal(first["fold/fold1/2x1"], seen["fold/fold1/2x1"])


# ------------------------------------------------------------------ 10: the Newton step's routes
def test_10_the_newton_routes_agree_with_a_plain_float64_solve():
    gen = torch.Generator().manual_seed(10)
    n, npic, dt, dp = 400, 20, 5, 40                                 # more picture predictors than pictures
    pic = torch.arange(n) % npic
    xt = torch.cat([torch.ones(n, 1), torch.randn(n, dt - 1, generator=gen)], 1)
    xp = torch.randn(npic, dp, generator=gen)
    d = torch.rand(n, generator=gen).double() * 0.25
    gt, gp = torch.randn(dt, generator=gen).double(), torch.randn(dp, generator=gen).double()
    ref_t, ref_p = S.solve_newton(xt, xp, pic, d, gt, gp, 0.01, 1, n, "float64")
    pt, pp = S.solve_newton(xt, xp, pic, d, gt, gp, 0.01, 1, n, "pictures")
    assert torch.allclose(pt, ref_t, rtol=1e-8, atol=1e-8) and torch.allclose(pp, ref_p, rtol=1e-8, atol=1e-8)
    ft, fp = S.solve_newton(xt, xp, pic, d, gt, gp, 0.01, 1, n, "float32")
    assert torch.allclose(ft, ref_t, rtol=1e-3, atol=1e-3) and torch.allclose(fp, ref_p, rtol=1e-3, atol=1e-3)
    # whole fits by each route agree
    y = (torch.rand(n, 3, generator=gen) < 0.3).float()
    m64 = S.fit_logistic(xt, y, 0.01, xp, pic, route="float64")
    mpi = S.fit_logistic(xt, y, 0.01, xp, pic, route="pictures")
    assert torch.allclose(m64.wt, mpi.wt, atol=1e-6) and torch.allclose(m64.wp, mpi.wp, atol=1e-6)
    assert S.choose_route(5, 40, 20, torch.device("cpu")) == "pictures"


# ------------------------------------------------------------------ the job on the tiny teacher's capture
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


@pytest.fixture(scope="module")
def capture(tmp_path_factory):
    base = tmp_path_factory.mktemp("reads_capture")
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
    out = str(tmp_path_factory.mktemp("reads") / "one")
    lock = _both(capture, out)
    return out, lock


def _files(folder):
    found = {}
    for root, _, names in os.walk(folder):
        for n in names:
            if n in RR.UNSTABLE:
                continue
            rel = os.path.relpath(os.path.join(root, n), folder).replace(os.sep, "/")
            with open(os.path.join(root, n), "rb") as fh:
                found[rel] = fh.read()
    return found


def test_end_to_end_on_the_tiny_capture(ran, capture):
    out, lock = ran
    res = os.path.join(out, "results")
    assert RR.verify(res) == []
    m = json.load(open(os.path.join(res, "manifest.json"), encoding="utf-8"))
    assert m["reads"] == sorted(["a", "b", "c", "cp", "d", "e"]) and m["choices_sha256"] == lock["choices_sha256"]
    for r in m["reads"]:
        doc = json.load(open(os.path.join(res, f"read_{r}.json"), encoding="utf-8"))
        assert doc["choices_sha256"] == lock["choices_sha256"]
        assert all(p["choices_sha256"] == lock["choices_sha256"] for p in doc["units"].values())
    c = json.load(open(os.path.join(res, "read_c.json"), encoding="utf-8"))
    rows = next(iter(c["units"].values()))["result"]
    assert any(k.startswith("base_lm_") for k in rows) and "teacher_end_of_text" in rows
    assert any(k.startswith("lm_suffix_tokens_layer_") for k in rows) and "t5_first_8_positions" in rows
    assert "verdicts" in json.load(open(os.path.join(res, "verdicts.json"), encoding="utf-8"))
    assert "# read b" in RR.report(res)
    # the suffix design is the last four suffix positions (the tiny model's width is 16; its suffix has 8 tokens)
    cap = RR.Capture(capture)
    d = RR.designs(cap, [cap.caption_of_row[cap.rows["fit"][0]]])
    for k, x in d.items():
        if "suffix" in k:
            assert x.shape == (1, 4 * 16), (k, tuple(x.shape))


def test_the_lock_loads_no_read_half_tensor(capture, tmp_path, monkeypatch):
    """Every slice the first stage takes of a store is listed (a spy on safetensors' reader) and mapped to its rows:
    none is a read-half row or a held row, no float tensor is loaded whole; the counts agree."""
    import safetensors
    real = safetensors.safe_open
    taken = []

    class Slice:
        def __init__(self, s, path, key):
            self.s, self.path, self.key = s, path, key

        def get_shape(self):
            return self.s.get_shape()

        def __getitem__(self, sl):
            taken.append((self.path, self.key, sl))
            return self.s[sl]

    class Handle:
        def __init__(self, path, **kw):
            self.h, self.path = real(path, **kw), path

        def __enter__(self):
            self.h.__enter__()
            return self

        def __exit__(self, *a):
            return self.h.__exit__(*a)

        def keys(self):
            return self.h.keys()

        def get_tensor(self, k):
            taken.append((self.path, k, "whole"))
            return self.h.get_tensor(k)

        def get_slice(self, k):
            return Slice(self.h.get_slice(k), self.path, k)

    monkeypatch.setattr(safetensors, "safe_open", lambda path, framework="pt", **kw: Handle(path, framework=framework))
    out = str(tmp_path / "lock_only")
    r = RR.main(variant="lock", capture=capture, out=out, **READS)
    monkeypatch.setattr(safetensors, "safe_open", real)
    assert r["loads"] and all(k.startswith("fit/") for k in r["loads"]), r["loads"]
    man = json.load(open(os.path.join(capture, "manifest.json"), encoding="utf-8"))
    fit_rows = set(range(man["halves"]["fit"][0], man["halves"]["fit"][1] + 1)) - set(man["held_rows"])
    layout = {"index", "other_index", "lengths", "suffix.lengths", "suffix.start", "eot"}
    checked = 0
    for path, key, sl in taken:
        if sl == "whole":
            assert key in layout, (path, key)
            continue
        idx = load_file(path)
        if "index" in idx and key in idx and idx[key].shape[0] == idx["index"].shape[0]:
            rows = idx["index"].long()
            rows = rows if rows.dim() == 1 else rows[:, 0]
            assert set(rows[sl].tolist()) <= fit_rows, (path, key, sl)
            checked += 1
        elif os.path.basename(os.path.dirname(path)) == "text_teacher" and key == "states":
            caps = [json.loads(x) for x in open(os.path.join(capture, "captions.jsonl"), encoding="utf-8")]
            start = 0                                     # one shard of captions here
            for c in range(sl.start, sl.stop):
                assert caps[start + c].get("source") == "row" and caps[start + c]["row"] in fit_rows
            checked += 1
    assert checked > 0
    # the second stage refuses without the lock, and with a lock that was changed
    other = str(tmp_path / "no_lock")
    with pytest.raises(FileNotFoundError, match="variant=lock"):
        RR.main(variant="reads", capture=capture, out=other, **READS)
    with open(os.path.join(out, "lock", "choices.json"), "a", encoding="utf-8") as fh:
        fh.write(" ")
    with pytest.raises(ValueError, match="was changed"):
        RR.main(variant="reads", capture=capture, out=out, **READS)
    # the loader itself refuses the read half until it is opened
    cap = RR.Capture(capture)
    with pytest.raises(RR.ReadHalfClosed):
        cap.rows_of("reservoirs/mid_block", ["response_empty"], "read")
    cap.open_read_half()
    ix, _ = cap.rows_of("reservoirs/mid_block", ["response_empty"], "read")
    assert ix.shape[0] > 0 and not set(ix[:, 0].tolist()) & set(man["held_rows"])


def test_7_a_second_run_gives_the_same_files(ran, capture, tmp_path):
    out, _ = ran
    again = str(tmp_path / "again")
    _both(capture, again)
    a, b = _files(out), _files(again)
    assert sorted(a) == sorted(b)
    assert [k for k in a if a[k] != b[k]] == []


def _outlier_copy(src, dst, rows):
    """A copy of a capture with every stored number of ``rows`` (and of their captions' text reads) made huge."""
    shutil.copytree(src, dst)
    caps = [json.loads(x) for x in open(os.path.join(dst, "captions.jsonl"), encoding="utf-8")]
    cap_rows = {c["index"] for c in caps if c.get("source") == "row" and c["row"] in rows}
    for store in sorted(os.listdir(dst)):
        folders = [os.path.join(dst, store)]
        if store == "reservoirs":
            folders = [os.path.join(dst, store, t) for t in os.listdir(os.path.join(dst, store))]
        for folder in folders:
            if not os.path.exists(os.path.join(folder, "index.json")) or store == "matched":
                continue
            index = json.load(open(os.path.join(folder, "index.json"), encoding="utf-8"))
            start = 0
            for name, cnt in zip(index["shards"], index["counts"]):
                path = os.path.join(folder, name)
                t = load_file(path)
                if "lengths" in t:                         # a packed text read
                    for prefix in ("", "suffix."):
                        if prefix + "lengths" not in t:
                            continue
                        off = torch.cat([torch.zeros(1, dtype=torch.long), t[prefix + "lengths"].long().cumsum(0)])
                        for j in range(int(cnt)):
                            if start + j in cap_rows:
                                for k in t:
                                    if k.startswith(prefix) and t[k].is_floating_point() and (
                                            prefix or not k.startswith("suffix.")):
                                        t[k][off[j]:off[j + 1]] = t[k][off[j]:off[j + 1]] * 1000 + 1000
                elif store == "text_teacher":
                    for j in range(int(cnt)):
                        if start + j in cap_rows:
                            t["states"][j] = t["states"][j] * 1000 + 1000
                else:
                    for ik in ("index", "other_index"):
                        if ik not in t:
                            continue
                        r = t[ik].long() if t[ik].dim() == 1 else t[ik][:, 0].long()
                        m = torch.isin(r, torch.tensor(sorted(rows)))
                        for k in t:
                            if t[k].is_floating_point() and t[k].shape[0] == m.shape[0] and (
                                    (ik == "other_index") == (k == "other") or store == "whole"):
                                t[k][m] = t[k][m] * 1000 + 1000
                save_file(t, path)
                start += int(cnt)


def test_5_held_rows_change_no_fitted_number(ran, capture, tmp_path):
    out, _ = ran
    man = json.load(open(os.path.join(capture, "manifest.json"), encoding="utf-8"))
    held = set(man["held_rows"])
    planted = str(tmp_path / "planted_capture")
    _outlier_copy(capture, planted, held)
    o2 = str(tmp_path / "planted_reads")
    _both(planted, o2, verify_capture=0)
    a, b = _files(out), _files(o2)
    compared = 0
    for k in a:
        if k.startswith("lock/") or k.startswith("results/tensors/") or (
                k.startswith("results/read_") and not k.startswith("results/read_cp")):
            assert a[k] == b[k], k
            compared += 1
    assert compared > 10
    # the same outlier in a row that is not held does change the choices (the test can fail)
    loose = str(tmp_path / "loose_capture")
    _outlier_copy(capture, loose, {102})
    o3 = str(tmp_path / "loose_reads")
    RR.main(variant="lock", capture=loose, out=o3, verify_capture=0, **READS)
    assert _files(o3)["lock/choices.json"] != a["lock/choices.json"]


def test_4_the_donor_patch_is_cut_from_the_donors_rebuilt_z_t(ran, capture):
    out, _ = ran
    job = RR.Job(dict(RR.DEFAULTS, variant="reads", capture=capture, out=out, **READS))
    job.cap.open_read_half()
    tap = "up_blocks.1.attentions.1"
    ts = RR.tap_tokens(job.cap, tap, "fit", ["noisy_patch"], 4)
    lat = load_file(os.path.join(capture, "latents", "latents.safetensors"))
    x0 = {int(r): lat["x0"][i] for i, r in enumerate(lat["index"].tolist())}
    from geolip.modular_diffusion.capture.schedule import sd15_alphas_cumprod
    ph, pw = json.load(open(os.path.join(capture, "manifest.json"), encoding="utf-8"))["taps"][tap]["patch"]
    rows = job.cap.rows["fit"]
    ident = torch.arange(ts["npic"])
    own = job.donor_patch(tap)("fit", ts, ident)
    assert torch.equal(own, ts["noisy_patch"])                     # its own picture: the stored patch, bit for bit
    donors = SR.derange(ts["npic"], "donors")
    got = job.donor_patch(tap)("fit", ts, donors)
    for i in range(ts["pic"].shape[0]):
        r = rows[int(donors[ts["pic"][i]])]
        t = job.cap.levels[int(ts["level"][i])]
        z = R.rebuild_z_t(x0[r], r, t, job.cap.tag, sd15_alphas_cumprod())[0]
        y, x = ts["yx"][i].tolist()
        assert torch.equal(got[i], z[:, y * ph:(y + 1) * ph, x * pw:(x + 1) * pw].reshape(-1))


def test_timing_prints_the_projected_total(capture, tmp_path, monkeypatch):
    calls = []
    real = S.fit_dictionary

    def spy(v, k, a, tag, rounds=50, **kw):
        calls.append((k, a, tag))
        return real(v, k, a, tag, rounds, **kw)

    monkeypatch.setattr(S, "fit_dictionary", spy)
    r = RR.main(variant="timing", capture=capture, out=str(tmp_path / "t"), **READS)
    assert r["projected_minutes"] >= 0 and all(v > 0 for v in r["seconds"].values())
    assert r["fits"]["dictionary"] > 0 and r["fits"]["logistic"] > 0
    # the fits timed are the timing sizes of the grid, under their own tags
    grid = [tuple(int(x) for x in s.split("x")) for s in r["dictionary_seconds_by_size"]]
    sizes = RR.timing_sizes(grid)
    assert [f"{k}x{a}" for k, a in sizes] == list(r["dictionary_seconds_timed"])
    assert {(k, a) for k, a, t in calls} == set(sizes)
    assert all(t.endswith(f"/timing/{k}x{a}") for k, a, t in calls)
    # the charges and the projection follow from the timed fits; the fit counts add up
    timed = {tuple(int(x) for x in s.split("x")): sec for s, sec in r["dictionary_seconds_timed"].items()}
    per, total = RR.project_dictionary_seconds(grid, timed, r["dictionary_fits"])
    assert {f"{k}x{a}": s for (k, a), s in per.items()} == r["dictionary_seconds_by_size"]
    assert r["seconds"]["dictionary_projected"] == total
    f = r["dictionary_fits"]
    assert r["fits"]["dictionary"] == (f["per_size_of_the_grid"] * len(grid) + f["at_the_locked_size"] +
                                       f["at_the_locked_K_with_one_active"])
    n = int(READS.get("null_draws", RR.DEFAULTS["null_draws"]))
    per_tt = f["per_size_of_the_grid"] // int(READS.get("folds", RR.DEFAULTS["folds"]))
    assert f["at_the_locked_size"] == per_tt * (3 + 3 * n) and f["at_the_locked_K_with_one_active"] == per_tt * (3 + 2 * n)
    log = open(os.path.join(str(tmp_path / "t"), "log.txt"), encoding="utf-8").read()
    assert "projected" in log


def test_words_of_a_caption():
    ws, dropped = RR.caption_words("A Cat, sitting… on the “mat”!  " + "x" * 129)
    assert ws == ["a", "cat", "sitting", "on", "the", "mat"] and dropped == 1
    assert RR.caption_words("ﬁne")[0] == ["fine"]                   # NFKC


# ------------------------------------------------------------------ the dictionary's speed: the same numbers
def _close(n, d, k, g):
    u = torch.nn.functional.normalize(torch.randn(1, d, generator=g), dim=1)
    p = torch.nn.functional.normalize(u + 0.2 * torch.randn(k, d, generator=g), dim=1)
    v = torch.nn.functional.normalize(torch.rand(n, k, generator=g) @ p + 0.05 * torch.randn(n, d, generator=g), dim=1)
    return v, p


def _residual_written_out(v, p, a, chunk):
    """The residual as it was taken before the helper: each chunk of rows coded by ``encode``, rebuilt by ``decode``,
    the float32 squares summed in float64 over the chunk, the chunks added in order."""
    tot = 0.0
    for s in range(0, v.shape[0], chunk):
        x = v[s:s + chunk]
        i, c = S.encode(x, p, a)
        tot += float(((x - S.decode(i, c, p)) ** 2).double().sum())
    return tot


def test_the_residual_from_the_codes_in_hand_equals_encode_and_the_old_residual():
    """``encode_residual`` against ``encode`` followed by the residual written out, bit for bit: the indices, the
    values, each row's squared residual and the total, at 1, 2, 4 and 8 active, on random and on close-together
    prototypes (also in a transposed memory layout), with a chunk smaller than the rows and with the default one."""
    g = torch.Generator().manual_seed(23)
    for kind in ("random", "close", "transposed"):
        if kind == "close":
            v, p = _close(3000, 32, 16, g)
        else:
            p = torch.nn.functional.normalize(torch.randn(16, 32, generator=g), dim=1)
            v = torch.nn.functional.normalize(torch.randn(3000, 32, generator=g), dim=1)
            if kind == "transposed":
                p = p.T.contiguous().T
        for a in (1, 2, 4, 8):
            for chunk in (700, S.CODE_CHUNK):
                i, c, r, t = S.encode_residual(v, p, a, chunk=chunk)
                i0, c0 = S.encode(v, p, a, chunk=chunk)
                assert torch.equal(i, i0) and torch.equal(c, c0), (kind, a, chunk)
                assert torch.equal(r, ((v - S.decode(i0, c0, p, chunk=chunk)) ** 2).sum(1)), (kind, a, chunk)
                assert t == _residual_written_out(v, p, a, chunk), (kind, a, chunk)
            assert S.residual_energy(v, p, a) == _residual_written_out(v, p, a, 65536)


def _start_reference(v, k, g):
    """The seeding with every distance moved to the CPU before it is used (the earlier form of ``_start``)."""
    def sq(rows):
        return ((v.float() * v.float()).sum(1)[None] - 2 * rows.float() @ v.float().T +
                (rows.float() * rows.float()).sum(1)[:, None]).clamp_min(0.0).double().cpu()
    n = v.shape[0]
    tries = 2 + int(math.log(int(k))) if int(k) > 1 else 1
    first = int(torch.randint(n, (1,), generator=g))
    chosen = [first]
    d2 = sq(v[first:first + 1])[0]
    for _ in range(1, int(k)):
        w = d2.clamp_min(0.0)
        if float(w.sum()) <= 0:
            cand = torch.randint(n, (tries,), generator=g)
        else:
            cand = torch.multinomial(w / w.sum(), tries, replacement=True, generator=g)
        dc = torch.minimum(d2[None], sq(v[cand]))
        best = int(torch.argmin(dc.sum(1)))
        chosen.append(int(cand[best]))
        d2 = dc[best]
    return v[torch.tensor(chosen)].clone()


def test_the_seeding_chooses_the_same_rows_as_its_earlier_form():
    g = torch.Generator().manual_seed(24)
    v = torch.nn.functional.normalize(torch.randn(5000, 32, generator=g), dim=1)
    for k in (1, 8, 16, 64):
        assert torch.equal(S._start(v, k, seeded(f"s/{k}")), _start_reference(v, k, seeded(f"s/{k}")))


def test_the_hoisted_picture_product_gives_the_same_newton_step():
    """The picture route with the product of the picture rows computed once a fit: the step is bit-equal to the one
    computing it inside, and the whole fit agrees with the plain float64 solve."""
    g = torch.Generator().manual_seed(25)
    n, npic = 400, 20
    pic = torch.arange(n) % npic
    xt = torch.cat([torch.ones(n, 1), torch.randn(n, 4, generator=g)], 1)
    xp = torch.randn(npic, 40, generator=g)
    d = torch.rand(n, generator=g).double() * 0.25
    gt, gp = torch.randn(5, generator=g).double(), torch.randn(40, generator=g).double()
    a = S.solve_newton(xt, xp, pic, d, gt, gp, 0.01, 1, n, "pictures")
    b = S.solve_newton(xt, xp, pic, d, gt, gp, 0.01, 1, n, "pictures", xp.double() @ xp.double().T)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    y = (torch.rand(n, 3, generator=g) < 0.3).float()
    m1 = S.fit_logistic(xt, y, 0.01, xp, pic, route="pictures")
    m2 = S.fit_logistic(xt, y, 0.01, xp, pic, route="float64")
    assert float((m1.wt - m2.wt).abs().max()) < 1e-8 and float((m1.wp - m2.wp).abs().max()) < 1e-8


# ------------------------------------------------------------------ the swap step's policy as parameters
def _swap_reference(v, p, active, rounds=S.SWAP_ROUNDS):
    """The swap step's decisions written out with the rows rebuilt (K tries, kept when lower at all, no early end)."""
    def sq(q):                                     # the squared differences of the rebuilt rows [n, C] (float32)
        i, x = S.encode(v, q, active)
        return (v - S.decode(i, x, q)) ** 2

    def total(q):
        return sq(q).sum(1)

    def energy(q):                                 # summed in float64 over every entry (one chunk: n < 65,536)
        return float(sq(q).double().sum())
    k = p.shape[0]
    cur = energy(p)
    out, j, ranked, worst = [], 0, None, None
    for _ in range(k):
        if ranked is None:
            i, x = S.encode(v, p, active)
            cost = torch.zeros(k, dtype=torch.float64).index_add_(0, i.reshape(-1), (x.double() ** 2).reshape(-1))
            worst = int(torch.argsort(cost, stable=True)[0])
            far = (v @ p.T).amax(1) < 0.99
            res = torch.where(far, total(p), torch.full((v.shape[0],), -1.0))
            ranked = torch.sort(res, descending=True, stable=True).indices[:int(far.sum())]
            j = 0
        if j >= ranked.numel():
            break
        trial = p.clone()
        trial[worst] = v[int(ranked[j])]
        trial = S._rounds(v, trial, active, rounds)
        r = energy(trial)
        out.append((worst, int(ranked[j]), r < cur))
        if r < cur:
            p, cur, ranked = trial, r, None
        else:
            j += 1
    return out


def test_the_swap_steps_defaults_make_the_same_decisions_and_its_parameters_change_them():
    """The defaults (K tries, no early end, rel_tol 0) give the same sequence of decisions as the step written out
    with rebuilt rows; ``max_misses`` = 3 ends the step after three consecutive tries not kept (a kept swap resets the
    count); ``rel_tol`` refuses the tiny drops; ``fit_dictionary`` passes the parameters through."""
    g = torch.Generator().manual_seed(26)
    c = torch.nn.functional.normalize(torch.randn(8, 16, generator=g), dim=1)
    v = torch.nn.functional.normalize(c[torch.arange(2400) % 8] + 0.05 * torch.randn(2400, 16, generator=g), dim=1)
    w = torch.nn.functional.normalize(torch.stack([c[0] + 0.05 * c[1], c[0] - 0.05 * c[1]] + list(c[1:7])), dim=1)
    vs = torch.nn.functional.normalize(torch.randn(2000, 16, generator=g), dim=1)       # structureless rows
    ps = S.fit_dictionary(vs, 8, 2, "plain", 20, swap=False)
    for x, q, a in ((v, w, 1), (vs, ps, 2)):
        log: list = []
        S.swap_step(x, q, a, log=log)
        assert [(t[0], t[1], t[3]) for t in log] == _swap_reference(x, q, a)
    # rel_tol: a try is kept only when its drop is at least rel_tol of the current residual
    log: list = []
    S.swap_step(v, w, 1, log=log)
    cur0 = S.residual_energy(v, w, 1)
    first = next(t for t in log if t[3])
    assert log.index(first) == 0                    # the first try is kept here
    drop = 1.0 - first[2] / cur0
    for tol, kept_first in ((drop * 0.5, True), (min(1.0, drop * 1.5), False), (1.0, False)):
        lt: list = []
        S.swap_step(v, w, 1, log=lt, rel_tol=tol)
        assert lt[0][:3] == first[:3] and lt[0][3] is kept_first
    nothing: list = []
    assert S.swap_step(v, w, 1, log=nothing, rel_tol=1.0)[1] == 0 and len(nothing) == 8
    # max_misses = 3: no run of misses longer than 3, and the step stops at the third consecutive one
    p0 = S.fit_dictionary(v, 8, 1, "early", 30, swap=False)
    for x, q, a in ((v, w, 1), (v, p0, 1), (vs, ps, 2)):
        log3: list = []
        S.swap_step(x, q, a, log=log3, max_misses=3)
        run = longest = 0
        for t in log3:
            run = 0 if t[3] else run + 1
            longest = max(longest, run)
        assert longest <= 3
        full: list = []
        S.swap_step(x, q, a, log=full)
        assert full[:len(log3)] == log3
        assert len(log3) == len(full) or (longest == 3 and not log3[-1][3])
    # passed through fit_dictionary
    calls = []
    real = S.swap_step

    def spy(*args, **kw):
        calls.append(kw)
        return real(*args, **kw)

    S.swap_step = spy
    try:
        S.fit_dictionary(v, 8, 1, "through", 5)
        S.fit_dictionary(v, 8, 1, "through", 5, swap_tries=4, swap_max_misses=2, swap_rel_tol=1e-4)
    finally:
        S.swap_step = real
    assert calls[0] == {"tries": None, "max_misses": None, "rel_tol": 0.0}
    assert calls[1] == {"tries": 4, "max_misses": 2, "rel_tol": 1e-4}


# ------------------------------------------------------------------ read (b): the wording of a failed stability
def _b_row(tap, target, ve, st, active):
    return {"tap": tap, "target": target, "result": {
        "variance_explained": {"passes": ve}, "stability": {"passes": st}, "active": active,
        "buckets_exist": bool(ve and st)}}


def test_a_failed_stability_with_several_active_is_not_worded_as_no_buckets():
    from geolip.modular_diffusion.experiments.response_screen_reads import STABLE_BAR_NOT_MET, verdicts
    # the variance bar passes, the stability bar fails, two active: the stable-dictionary sentence, never "no buckets"
    v = verdicts({"b": {"e": _b_row("t", "empty", True, False, 2), "d": _b_row("t", "diff", True, False, 4)}},
                 "t", "x")["verdicts"]
    assert sum(STABLE_BAR_NOT_MET in x for x in v) == 2 and not any("no buckets" in x for x in v)
    # one active: the stability failing is the plain verdict
    v = verdicts({"b": {"e": _b_row("t", "empty", True, False, 1), "d": _b_row("t", "diff", False, False, 1)}},
                 "t", "x")["verdicts"]
    assert any("no buckets at this size for the empty-prompt response nor" in x for x in v)
    assert not any(STABLE_BAR_NOT_MET in x for x in v)
    # the variance bar failing at two active: no buckets, as before
    v = verdicts({"b": {"e": _b_row("t", "empty", True, True, 2), "d": _b_row("t", "diff", False, False, 2)}},
                 "t", "x")["verdicts"]
    assert any("the caption difference formed no buckets" in x for x in v)
    # mixed: one stable-bar sentence and one plain row
    v = verdicts({"b": {"e": _b_row("t", "empty", True, False, 2), "d": _b_row("t", "diff", False, False, 2)}},
                 "t", "x")["verdicts"]
    assert any(STABLE_BAR_NOT_MET in x and "empty-prompt" in x for x in v)
    assert any(x.endswith("the caption difference: no buckets at this size") for x in v)
    # a passing target beside an unstable one is named, in both orders
    v = verdicts({"b": {"e": _b_row("t", "empty", True, True, 2), "d": _b_row("t", "diff", True, False, 2)}},
                 "t", "x")["verdicts"]
    assert "read b at the fixed tap, the empty-prompt response: buckets pass" in v
    assert any(STABLE_BAR_NOT_MET in x and "caption difference" in x for x in v)
    v = verdicts({"b": {"e": _b_row("t", "empty", True, False, 2), "d": _b_row("t", "diff", True, True, 2)}},
                 "t", "x")["verdicts"]
    assert "read b at the fixed tap, the caption difference: buckets pass" in v
    assert any(STABLE_BAR_NOT_MET in x and "empty-prompt" in x for x in v)
    # every one of the nine combinations names both targets
    kinds = {"pass": (True, True), "plain fail": (False, False), "unstable": (True, False)}
    for ke, (ve_e, st_e) in kinds.items():
        for kd, (ve_d, st_d) in kinds.items():
            v = verdicts({"b": {"e": _b_row("t", "empty", ve_e, st_e, 2), "d": _b_row("t", "diff", ve_d, st_d, 2)}},
                         "t", "x")["verdicts"]
            text = " | ".join(v)
            assert "empty-prompt" in text and "caption difference" in text, (ke, kd, v)
            if "plain fail" in (ke, kd):
                assert "no buckets" in text or "do not pass" in text, (ke, kd, v)
            else:
                assert "no buckets" not in text and "do not pass" not in text, (ke, kd, v)


def test_the_timing_sizes_and_the_charge_of_every_size():
    grid = [(8, 1), (8, 2), (16, 1), (16, 4), (32, 8)]
    assert RR.timing_sizes(grid) == [(8, 2), (8, 8), (16, 2), (16, 8), (32, 2), (32, 8)]
    timed = {(8, 2): 0.3, (8, 8): 9.0, (16, 2): 0.4, (16, 8): 12.0, (32, 2): 0.6, (32, 8): 20.0}
    fits = {"per_size_of_the_grid": 10, "at_the_locked_size": 7, "at_the_locked_K_with_one_active": 5}
    per, total = RR.project_dictionary_seconds(grid, timed, fits)
    # each grid size is charged the timed fit of its own K in its own class
    assert per == {(8, 1): 0.3, (8, 2): 0.3, (16, 1): 0.4, (16, 4): 12.0, (32, 8): 20.0}
    hand = 10 * (0.3 + 0.3 + 0.4 + 12.0 + 20.0) + 7 * 20.0 + 5 * 0.6
    assert abs(total - hand) < 1e-9
    # only closed-form sizes: the one-active locked fits at the largest closed-form fit, which is the largest of all
    g2 = [(8, 1), (16, 2)]
    assert RR.timing_sizes(g2) == [(8, 2), (16, 2)]
    per2, total2 = RR.project_dictionary_seconds(g2, {(8, 2): 0.3, (16, 2): 0.4}, fits)
    assert per2 == {(8, 1): 0.3, (16, 2): 0.4} and abs(total2 - (10 * 0.7 + 7 * 0.4 + 5 * 0.4)) < 1e-9
    # only iterative sizes: no closed-form fit is timed, the one-active fits at the largest of all
    g3 = [(8, 4), (16, 3)]
    assert RR.timing_sizes(g3) == [(8, 4), (16, 4)]
    per3, total3 = RR.project_dictionary_seconds(g3, {(8, 4): 9.0, (16, 4): 12.0}, fits)
    assert per3 == {(8, 4): 9.0, (16, 3): 12.0} and abs(total3 - (10 * 21.0 + 7 * 12.0 + 5 * 12.0)) < 1e-9
