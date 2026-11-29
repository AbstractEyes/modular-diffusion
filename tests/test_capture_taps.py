"""Module taps on the tiny teacher: a module's own output put back gives the same answer bit for bit and another tensor
changes it; the recorded shapes are the module tree's; the reservoir places and the derangement are seeded and
repeat."""
import pytest
import torch

pytest.importorskip("diffusers")        # the capture tests need the optional extra

from geolip.modular_diffusion.capture.taps import (derangement, put_back, record, reservoir_positions,  # noqa: E402
                                                   tap_grid, tap_modules)
from geolip.modular_diffusion.capture.teacher import tiny_teacher  # noqa: E402

TAPS = ["down_blocks.2.attentions.0", "down_blocks.2.attentions.1", "up_blocks.1.attentions.0",
        "up_blocks.1.attentions.1", "up_blocks.1.attentions.2", "mid_block"]


@pytest.fixture(scope="module")
def teacher():
    return tiny_teacher(0)


def _inputs(teacher, n=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n, 4, 16, 16, generator=g)
    states = teacher.text_states(teacher.tokenize([f"a red cat {i}" for i in range(n)]))
    return z, torch.full((n,), 345, dtype=torch.long), states


def test_put_back_own_output_is_exact_and_another_changes(teacher):
    z, t, states = _inputs(teacher)
    with record(teacher.unet, TAPS) as rec:
        eps = teacher.predict(z, t, states)
    assert torch.isfinite(eps).all()
    for name in TAPS:
        x_in, x_out = rec[name]
        with put_back(teacher.unet, name, x_out):
            again = teacher.predict(z, t, states)
        assert torch.isfinite(again).all() and torch.equal(again, eps), name
        with put_back(teacher.unet, name, x_out + 0.01):
            moved = teacher.predict(z, t, states)
        assert not torch.equal(moved, eps), name
        with put_back(teacher.unet, name, x_in):        # the module's input in place of its output: no response
            skipped = teacher.predict(z, t, states)
        assert not torch.equal(skipped, eps), name
    assert torch.equal(teacher.predict(z, t, states), eps)      # every hook is gone after its block


def test_recorded_shapes_follow_the_module_tree(teacher):
    z, t, states = _inputs(teacher, n=2)
    with record(teacher.unet, TAPS) as rec:
        teacher.predict(z, t, states)
    cfg = teacher.unet.config
    size, ch = cfg.sample_size, list(cfg.block_out_channels)
    want = {"down_blocks.2.attentions.0": (size // 4, ch[2]), "down_blocks.2.attentions.1": (size // 4, ch[2]),
            "up_blocks.1.attentions.0": (size // 4, ch[::-1][1]), "up_blocks.1.attentions.1": (size // 4, ch[::-1][1]),
            "up_blocks.1.attentions.2": (size // 4, ch[::-1][1]), "mid_block": (size // 8, ch[-1])}
    for name in TAPS:
        x_in, x_out = rec[name]
        s, c = want[name]
        assert tap_grid(teacher.unet, name) == (s, s, c)
        assert x_in.dtype == torch.float32 and x_in.shape == (2, s * s, c) and x_out.shape == (2, s * s, c), name
    # the token order: place p = y W + x of the [B, C, H, W] states
    seen = {}
    h = tap_modules(teacher.unet, ["mid_block"])["mid_block"].register_forward_hook(
        lambda m, a, o: (seen.setdefault("out", o.detach().clone()), None)[1])
    with record(teacher.unet, ["mid_block"]) as rec:
        teacher.predict(z, t, states)
    h.remove()
    o = seen["out"]
    s = o.shape[-1]
    assert torch.equal(rec["mid_block"][1][1, 1 * s + 0], o[1, :, 1, 0])


def test_output_kinds_are_handed_back_as_received(teacher):
    """An attention module called with return_dict=False returns a 1-tuple, the middle block a bare tensor (and an
    attention module with return_dict=True an object with .sample): record reads each, put_back returns the same kind."""
    z, t, states = _inputs(teacher, n=2)
    seen = {}
    hooks = [tap_modules(teacher.unet, [n])[n].register_forward_hook(
        lambda m, a, o, _n=n: (seen.setdefault(_n, (o, a[0].detach().clone())), None)[1])
        for n in ("up_blocks.1.attentions.1", "mid_block")]
    teacher.predict(z, t, states)
    for h in hooks:
        h.remove()
    attn_out, attn_in = seen["up_blocks.1.attentions.1"]
    mid_out, _ = seen["mid_block"]
    assert isinstance(attn_out, tuple) and len(attn_out) == 1 and isinstance(mid_out, torch.Tensor)
    attn = tap_modules(teacher.unet, ["up_blocks.1.attentions.1"])["up_blocks.1.attentions.1"]
    replacement = torch.zeros(2, attn_in.shape[2] * attn_in.shape[3], attn_in.shape[1])
    for return_dict in (False, True):
        with record(teacher.unet, ["up_blocks.1.attentions.1"]) as rec:
            plain = attn(attn_in, encoder_hidden_states=states, return_dict=return_dict)
        own = plain[0] if not return_dict else plain.sample
        assert torch.equal(rec["up_blocks.1.attentions.1"][1], own.permute(0, 2, 3, 1).reshape(2, -1, own.shape[1]))
        with put_back(teacher.unet, "up_blocks.1.attentions.1", replacement):
            got = attn(attn_in, encoder_hidden_states=states, return_dict=return_dict)
        if return_dict:
            assert hasattr(got, "sample") and torch.equal(got.sample, torch.zeros_like(own))
        else:
            assert isinstance(got, tuple) and len(got) == 1 and torch.equal(got[0], torch.zeros_like(own))
    mid = tap_modules(teacher.unet, ["mid_block"])["mid_block"]
    with put_back(teacher.unet, "mid_block", torch.zeros(2, mid_out.shape[2] * mid_out.shape[3], mid_out.shape[1])):
        with record(teacher.unet, ["mid_block"]) as rec:
            teacher.predict(z, t, states)
    assert torch.equal(rec["mid_block"][1], torch.zeros_like(rec["mid_block"][1]))   # the recorded output is the tensor put back


def test_unknown_module_name_is_named(teacher):
    with pytest.raises(ValueError, match="up_blocks.1.attentions.7"):
        tap_modules(teacher.unet, ["up_blocks.1.attentions.7"])


def test_reservoir_positions():
    a = reservoir_positions("screen/positions", 1200, 345, 256, 21)
    b = reservoir_positions("screen/positions", 1200, 345, 256, 21)
    assert torch.equal(a, b) and a.numel() == 21
    assert len(set(a.tolist())) == 21 and int(a.min()) >= 0 and int(a.max()) < 256     # no place twice
    assert not torch.equal(a, reservoir_positions("screen/positions", 1201, 345, 256, 21))
    assert not torch.equal(a, reservoir_positions("screen/positions", 1200, 445, 256, 21))
    assert torch.equal(reservoir_positions("screen/positions", 7, 45, 4, 4), torch.arange(4))
    with pytest.raises(ValueError, match="k"):
        reservoir_positions("screen/positions", 7, 45, 4, 5)
    # a golden value, computed once: the generator is seeded by crc32 of the tag, so every process draws these places
    # (a seed from Python's hash() would change from process to process and fail here)
    assert reservoir_positions("golden/positions", 1234, 345, 256, 21).tolist() == [
        1, 6, 9, 29, 30, 31, 59, 60, 68, 89, 127, 130, 136, 155, 158, 170, 171, 180, 203, 206, 254]


def test_derangement():
    for n in (2, 3, 10, 250):
        p = derangement(n, f"screen/derangement/{n}")
        assert sorted(p) == list(range(n)) and all(p[i] != i for i in range(n))
        assert p == derangement(n, f"screen/derangement/{n}")
    assert derangement(250, "screen/derangement/fit") != derangement(250, "screen/derangement/read")
    with pytest.raises(ValueError):
        derangement(1, "x")
