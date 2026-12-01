"""Read (b)'s size choice and its read as they were before the size rule and the stability statistic became settings,
copied unchanged (only their docstrings and comments shortened), for the tests that show the defaults return the same numbers by
the same work. Every call goes through ``screen_stats`` as the module's attribute, so a spy installed there counts the
calls of this copy and of the library alike."""
import math

import torch

from geolip.modular_diffusion.capture import screen_reads as SR
from geolip.modular_diffusion.capture import screen_stats as S
from geolip.modular_diffusion.capture.taps import seeded


def b_choose(y, pic, folds, nfold, grid, tag, rounds=50):
    """The size by the grouped folds: the smallest within one standard error of the best fold variance explained."""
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
            p = SR.b_fold_dictionary(vt, k, a, f"{tag}/fold{f}/{k}x{a}", rounds)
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
    return {"grid": stats, "best": best, "bar": bar, "K": k, "active": a}


def _two_halves(v_a, v_b, k, a, tag, rounds):
    if v_a.shape[0] < k or v_b.shape[0] < k:
        return None
    pa = S.fit_dictionary(v_a, k, a, f"{tag}/first", rounds)
    pb = S.fit_dictionary(v_b, k, a, f"{tag}/second", rounds)
    return S.match_cosine(pa, pb)["mean"]


def _lift_agreement(v_a, v_b, p, a):
    if a < 2:
        return None
    la = S.coactivation_lift(*S.encode(v_a, p, a), p.shape[0])
    lb = S.coactivation_lift(*S.encode(v_b, p, a), p.shape[0])
    return S.lift_agreement(la, lb)


def b_read(y_fit, y_read, pic_read, npic_read, locked, null_draws, tag, rounds=50):
    """Read (b) on the read half with the locked dictionary, against the Gaussian replicates."""
    k, a = int(locked["K"]), int(locked["active"])
    p = locked["prototypes"]
    sc = S.Scaling(locked["mean"], locked["std"])
    vf, kept_f = S.unit_view(y_fit, sc)
    vr, kept_r = S.unit_view(y_read, sc)
    ve = S.variance_explained(vr, p, a)
    first = SR.split_pictures(npic_read, f"{tag}/read_cut").to(pic_read.device)
    in_a = first[pic_read[kept_r]]
    va, vb = vr[in_a], vr[~in_a]
    stab = _two_halves(va, vb, k, a, f"{tag}/stability", rounds)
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
    gauss = S.Gaussian(y_fit)
    null_ve, null_stab, null_lift, null_starts, null_stab1 = [], [], [], [], []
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
        s = _two_halves(gvr[cut], gvr[~cut], k, a, f"{tag}/null{r}/stability", rounds)
        null_stab.append(s if s is not None else float("nan"))
        if a > 1:
            s1 = _two_halves(gvr[cut], gvr[~cut], k, 1, f"{tag}/null{r}/stability_one_active", rounds)
            null_stab1.append(s1 if s1 is not None else float("nan"))
        li = _lift_agreement(gvr[cut], gvr[~cut], gp, a)
        null_lift.append(li if li is not None else float("nan"))
    ve_c = S.against(ve, null_ve)
    st_c = S.against(stab if stab is not None else float("nan"), null_stab)
    res = {"K": k, "active": a, "variance_explained": ve_c, "stability": st_c,
           "buckets_exist": bool(ve_c["passes"] and st_c["passes"]),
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
