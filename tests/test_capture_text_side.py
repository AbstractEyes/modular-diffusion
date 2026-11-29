"""The text side on tiny random models built from configurations (nothing fetched): the teacher's states and end-of-text
places; a causal language model's states at named layers, as is and with a suffix, with offsets that cut every token's
text out of the caption; a T5 encoder's; identical states on a repeated pass; the printed dtypes."""
import os

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("diffusers")

from geolip.modular_diffusion.capture import text_side  # noqa: E402
from geolip.modular_diffusion.capture.teacher import tiny_teacher  # noqa: E402
from tiny_text_models import causal_lm_folder, t5_folder  # noqa: E402

CAPTIONS = ["A dog sitting on top of a wooden box.", "", "a red cat next to a blue car", "Two kites ."]


@pytest.fixture(scope="module")
def lm_dir(tmp_path_factory):
    return causal_lm_folder(str(tmp_path_factory.mktemp("lm")))


@pytest.fixture(scope="module")
def t5_dir(tmp_path_factory):
    return t5_folder(str(tmp_path_factory.mktemp("t5")))


def _cut_back(packed, captions, prefix="", texts=None):
    """Every token's offsets cut its own text out of the caption (special tokens carry (0, 0))."""
    texts = texts or captions
    for i, c in enumerate(texts):
        ids, offs = text_side.caption_tokens(packed, i, prefix)
        for (s, e) in offs:
            if (s, e) != (0, 0):
                assert 0 <= s < e <= len(c) and c[s:e].strip() == c[s:e], (c, s, e)


def test_teacher_text():
    t = tiny_teacher(0)
    out = text_side.teacher_text(t, ["a red cat", "", "x" * 200], batch=2)
    assert out["ids"].shape == (3, 77) and out["states"].shape == (3, 77, 32) and out["states"].dtype == torch.float32
    assert out["eot"].tolist() == [10, 1, 76]        # after the 9 letters; the empty prompt's first place; cut at 77
    assert torch.equal(out["states"], text_side.teacher_text(t, ["a red cat", "", "x" * 200], batch=3)["states"])


def test_causal_lm_read(lm_dir, capsys):
    model, tok, info = text_side.load_causal_lm(lm_dir)
    printed = capsys.readouterr().out
    assert "loaded dtypes" in printed and "float32" in printed
    assert set(info["dtypes"]) == {"float32"}
    assert text_side.default_layers(model) == [1, 2, 3, 4]
    suffix = " In one line, the picture shows:"
    packed, ri = text_side.lm_read(model, tok, CAPTIONS, [1, -1], suffix, batch=3)
    assert ri["layers"] == [1, 4] and ri["repeat"] and ri["repeat_suffix"]
    lengths = packed["lengths"].tolist()
    assert lengths[1] == 0 and lengths[0] == 10                  # the empty caption has no tokens; 9 words and a stop
    T = sum(lengths)
    assert packed["ids"].shape == (T,) and packed["offsets"].shape == (T, 2)
    assert packed["layer_1"].shape == (T, 16) and packed["layer_4"].shape == (T, 16)
    _cut_back(packed, CAPTIONS)
    ids0, offs0 = text_side.caption_tokens(packed, 0)
    assert [CAPTIONS[0][s:e] for s, e in offs0] == ["A", "dog", "sitting", "on", "top", "of", "a", "wooden", "box", "."]
    # the suffixed read: the caption's own tokens first, then the suffix's, with offsets into caption + suffix
    s_len = len(ri["suffix_ids"])
    assert packed["suffix.lengths"].tolist() == [n + s_len for n in lengths]
    assert packed["suffix.start"].tolist() == lengths
    joined = [c + suffix for c in CAPTIONS]
    _cut_back(packed, CAPTIONS, "suffix.", joined)
    start = 0
    s_start = 0
    for i, n in enumerate(lengths):
        ids, _ = text_side.caption_tokens(packed, i)
        sids, soffs = text_side.caption_tokens(packed, i, "suffix.")
        assert sids[:n] == ids and sids[n:] == ri["suffix_ids"]
        assert [joined[i][a:b] for a, b in soffs[n:]] == ["In", "one", "line", ",", "the", "picture", "shows", ":"]
        # a causal model: the caption's tokens read the same with the suffix after them
        a = packed["layer_4"][start:start + n]
        b = packed["suffix.layer_4"][s_start:s_start + n]
        assert torch.allclose(a, b, atol=1e-5)
        start += n
        s_start += n + s_len
    # identical states on a repeated read
    again, _ = text_side.lm_read(model, tok, CAPTIONS, [1, -1], suffix, batch=3)
    for k in packed:
        assert torch.equal(packed[k], again[k]), k
    assert all(bool(torch.isfinite(v).all()) for v in packed.values() if v.is_floating_point())


def test_layers_checked(lm_dir):
    model, tok, _ = text_side.load_causal_lm(lm_dir, log=None)
    with pytest.raises(ValueError, match="outside"):
        text_side.lm_read(model, tok, CAPTIONS, [9])
    with pytest.raises(ValueError, match="twice"):
        text_side.lm_read(model, tok, CAPTIONS, [4, -1])


def test_repeat_check_refuses_a_model_that_does_not_repeat(lm_dir):
    model, tok, _ = text_side.load_causal_lm(lm_dir, log=None)
    calls = {"n": 0}
    h = model.model.layers[0].register_forward_hook(lambda m, a, o: calls.__setitem__("n", calls["n"] + 1) or
                                                     ((o[0] + calls["n"] * 1e-3,) + tuple(o[1:]) if isinstance(o, tuple)
                                                      else o + calls["n"] * 1e-3))
    try:
        with pytest.raises(RuntimeError, match="two passes"):
            text_side.lm_read(model, tok, CAPTIONS, [2])
    finally:
        h.remove()


def _fake_adapter(folder, names):
    from safetensors.torch import save_file
    os.makedirs(folder, exist_ok=True)
    save_file({n: torch.zeros(2, 2) for n in names}, os.path.join(folder, "adapter_model.safetensors"))
    return str(folder)


def test_adapter_needs_peft_or_merges(lm_dir, tmp_path):
    adapter = _fake_adapter(tmp_path / "a", ["base_model.model.model.layers.0.mlp.up_proj.lora_A.weight"])
    try:
        import peft  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="pip install peft"):
            text_side.load_causal_lm(lm_dir, adapter=adapter, log=None)
        pytest.skip("peft is not installed: the adapter merge is not run here")


def test_the_class_follows_the_adapters_names(lm_dir, tmp_path):
    """An adapter trained on a model whose language model sits under ``language_model`` is loaded with the base's own
    architecture; otherwise the causal-language-model class."""
    assert text_side.choose_model_class(lm_dir) == "AutoModelForCausalLM"
    plain = _fake_adapter(tmp_path / "plain", ["base_model.model.model.layers.0.mlp.up_proj.lora_A.weight"])
    assert text_side.choose_model_class(lm_dir, plain) == "AutoModelForCausalLM"
    nested = _fake_adapter(tmp_path / "nested", ["base_model.model.model.language_model.layers.0.mlp.up_proj.lora_A.weight"])
    assert text_side.choose_model_class(lm_dir, nested) == "LlamaForCausalLM"     # the tiny base's config architecture
    assert text_side.choose_model_class(lm_dir, nested, "Other") == "Other"


def test_adapter_check_and_the_merge_change():
    file_names = ["base_model.model.model.layers.0.q.lora_A.weight", "base_model.model.model.layers.0.q.lora_B.weight"]
    landed = ["base_model.model.model.layers.0.q.lora_A.default.weight",
              "base_model.model.model.layers.0.q.lora_B.default.weight"]
    assert text_side.adapter_check(file_names, landed) == {"missing": [], "unexpected": []}
    wrong = [n.replace("model.layers", "model.language_model.layers") for n in landed]     # the prefix dropped
    c = text_side.adapter_check(file_names, wrong)
    assert len(c["missing"]) == 2 and len(c["unexpected"]) == 2

    class Wrapped(torch.nn.Module):                     # a layer as an adapter wraps it: base_layer and lora_A
        def __init__(self):
            super().__init__()
            self.base_layer = torch.nn.Linear(3, 3)
            self.lora_A = torch.nn.ModuleDict()

    outer = torch.nn.Module()
    outer.base_model = torch.nn.Module()
    outer.base_model.model = torch.nn.Module()
    outer.base_model.model.q = Wrapped()
    before = text_side._fingerprints(outer)
    assert list(before) == ["q"]
    merged = torch.nn.Module()
    merged.q = torch.nn.Linear(3, 3)
    with torch.no_grad():
        merged.q.weight.copy_(outer.base_model.model.q.base_layer.weight)
        merged.q.bias.copy_(outer.base_model.model.q.base_layer.bias)
    assert text_side.weights_changed(before, merged) == 0               # a merge that changed nothing is found
    with torch.no_grad():
        merged.q.weight[0, 0] += 1.0
    assert text_side.weights_changed(before, merged) == 1


def test_dtype_is_enforced(lm_dir):
    model, _, info = text_side.load_causal_lm(lm_dir, log=None, dtype=torch.bfloat16)
    assert set(info["dtypes"]) == {"bfloat16"} and info["use_kernels"] is False and info["class"] == "LlamaForCausalLM"
    m = torch.nn.Linear(2, 2)
    m.register_buffer("kept", torch.zeros(2, dtype=torch.float64))
    m.to = lambda dtype=None, **kw: m                                  # a cast that leaves a tensor behind
    with pytest.raises(ValueError, match="still"):
        text_side.enforce_dtype(m, torch.float32, "x")


def test_empty_text_is_never_run_and_the_parity_check(lm_dir):
    model, tok, _ = text_side.load_causal_lm(lm_dir, log=None)
    widths = []
    h = model.model.register_forward_pre_hook(lambda m, a, kw: widths.append(kw["attention_mask"].sum(1).tolist()),
                                              with_kwargs=True)
    try:
        packed, ri = text_side.lm_read(model, tok, ["", "a red cat", ""], [2], " the picture", batch=3)
    finally:
        h.remove()
    assert packed["lengths"].tolist() == [0, 3, 0] and all(0 not in w for w in widths)
    assert packed["suffix.lengths"].tolist() == [2, 5, 2]                # the suffix's tokens alone
    assert ri["suffix_tokens"] == ["the", "picture"] and ri["suffix_strings"] == ["the", "picture"]
    assert ri["parity"]["texts"] == 1 and ri["parity"]["largest_relative"] <= 1e-3
    assert set(ri["channel_rms"]) == {"2"} and ri["channel_rms"]["2"]["largest"] >= ri["channel_rms"]["2"]["median"]
    # a padding that reaches real positions is found: a model whose answer depends on the batch's width
    leak = model.model.layers[0].register_forward_hook(
        lambda m, a, o: ((o[0] + 0.1 * o[0].shape[1],) + tuple(o[1:])) if isinstance(o, tuple) else o + 0.1 * o.shape[1])
    try:
        with pytest.raises(RuntimeError, match="padding reaches"):
            text_side.lm_read(model, tok, ["a red cat next to a blue car", "a cat"], [2], batch=2)
    finally:
        leak.remove()


QWEN = os.environ.get("MD_QWEN35_PATH", "")


@pytest.mark.skipif(not QWEN, reason="set MD_QWEN35_PATH to a local Qwen3.5 vision-and-language folder")
def test_real_base_model_text_path():
    """On the real base model (CPU, float32): the class, 25 hidden states with the last after the final norm, the empty
    prompt has no tokens, padding does not reach real positions, outlier channels are visible."""
    model, tok, info = text_side.load_causal_lm(QWEN, log=None)
    assert info["decoder"] == "Qwen3_5TextModel" and set(info["dtypes"]) == {"float32"}
    assert text_side.num_layers(model) == 24 and text_side.default_layers(model) == [6, 12, 18, 24]
    caps = ["", "A dog sitting on top of a wooden box.", "two cats"]
    packed, ri = text_side.lm_read(model, tok, caps, None, " In one line, the picture shows:", batch=3)
    assert packed["lengths"][0] == 0 and ri["parity"]["texts"] == 2 and ri["parity"]["largest_relative"] < 1e-4
    dec = text_side.decoder_of(model)
    ids = torch.tensor([text_side.tokens_with_offsets(tok, caps[1])[0]])
    with torch.no_grad():
        o = dec(input_ids=ids, output_hidden_states=True, use_cache=False)
    assert len(o.hidden_states) == 25 and torch.equal(o.hidden_states[-1], o.last_hidden_state)
    assert not torch.allclose(dec.norm(o.hidden_states[-1]), o.last_hidden_state)     # already normalized
    assert ri["channel_rms"]["18"]["largest"] > 10 * ri["channel_rms"]["18"]["median"]


def test_t5_read(t5_dir, capsys):
    model, tok, info = text_side.load_t5_encoder(t5_dir)
    assert "T5 encoder: loaded dtypes" in capsys.readouterr().out and set(info["dtypes"]) == {"float32"}
    packed, ri = text_side.t5_read(model, tok, CAPTIONS, batch=2)
    assert ri["repeat"]
    lengths = packed["lengths"].tolist()
    assert lengths == [11, 1, 9, 4]                              # every caption ends with </s>; the empty one is </s>
    assert packed["states"].shape == (sum(lengths), 16)
    _cut_back(packed, CAPTIONS)
    ids, offs = text_side.caption_tokens(packed, 0)
    assert ids[-1] == 2 and offs[-1] == [0, 0]
    again, _ = text_side.t5_read(model, tok, CAPTIONS, batch=2)
    assert all(torch.equal(packed[k], again[k]) for k in packed)
