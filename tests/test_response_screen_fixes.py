"""The capture's loader and timing: the language model's dtype is enforced before an adapter is attached (a loader
that returns half floats cannot make the merge round in them), and what was returned is recorded; the timing run
reports the text reads as steady batched work with the one-off checks apart, counts the unmerged base's read, times a
three-prompt call when twin rows are read, and its parts add up; the default teacher's pin."""
import math

import pytest
import torch

pytest.importorskip("diffusers")
transformers = pytest.importorskip("transformers")

from geolip.modular_diffusion.capture import text_side  # noqa: E402
from geolip.modular_diffusion.experiments import response_screen as R  # noqa: E402
from tiny_text_models import causal_lm_folder, t5_folder  # noqa: E402

SMALL = dict(tiny=1, rows=8, fit_rows=4, twins=2, first_row=100, levels="45,545,945", tokens=48, block=3, batch=2,
             matched_families=4, threads=2)


def test_the_dtype_is_enforced_before_the_adapter(tmp_path, monkeypatch):
    folder = causal_lm_folder(str(tmp_path / "lm"))
    real = transformers.AutoModelForCausalLM.from_pretrained
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained",
                        lambda *a, **k: real(*a, **k).half())             # a loader that returns half floats
    model, tok, info = text_side.load_causal_lm(folder, "", "cpu", torch.float32, log=None)
    pre = info["premerge_dtypes"]
    assert set(pre["returned_by_from_pretrained"]) == {"float16"}
    assert set(pre["before_the_adapter"]) == {"float32"} and set(info["dtypes"]) == {"float32"}


def test_the_merge_runs_on_the_asked_dtype(tmp_path, monkeypatch):
    peft = pytest.importorskip("peft")
    from peft import LoraConfig, get_peft_model
    folder = causal_lm_folder(str(tmp_path / "lm"))
    base = transformers.AutoModelForCausalLM.from_pretrained(folder)
    lora = get_peft_model(base, LoraConfig(r=2, target_modules=["q_proj", "v_proj"], init_lora_weights=False))
    adapter = str(tmp_path / "adapter")
    lora.save_pretrained(adapter)
    real = transformers.AutoModelForCausalLM.from_pretrained
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: real(*a, **k).half())
    seen = []
    # the merge is a method of the adapter's tuner class (the wrapped model reaches it by attribute lookup), defined on
    # the tuner itself or on a base of it depending on the package's version: the spy goes on the class that defines it
    from peft.tuners.lora import LoraModel
    owner = next(c for c in LoraModel.__mro__ if "merge_and_unload" in vars(c))
    real_merge = vars(owner)["merge_and_unload"]

    def spy(self, *a, **k):
        seen.append({str(p.dtype) for p in self.parameters()})
        return real_merge(self, *a, **k)

    monkeypatch.setattr(owner, "merge_and_unload", spy)
    _, _, info = text_side.load_causal_lm(folder, adapter, "cpu", torch.float32, log=None)
    assert seen == [{"torch.float32"}] and set(info["premerge_dtypes"]["at_the_merge"]) == {"float32"}


def test_the_default_teacher_pin():
    assert R.DEFAULTS["repo"] == "stable-diffusion-v1-5/stable-diffusion-v1-5"
    assert R.DEFAULTS["revision"] == "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"


def test_the_timing_parts_add_up(tmp_path):
    lm, t5 = causal_lm_folder(str(tmp_path / "lm")), t5_folder(str(tmp_path / "t5"))
    r = R.main(variant="timing", out=str(tmp_path / "t"), lm=lm, t5=t5, time_batches="1,2", time_repeats=1,
               text_batch=4, text_block=7, lm_compare_base=1, **SMALL)
    for b, row in r["teacher"].items():
        assert row["fits_three_prompts"] and row["seconds_three_prompts"] > 0
        assert math.isfinite(row["capture_minutes"]) and row["capture_minutes"] > 0
    lmr = r["text"]["text_lm"]
    assert lmr["models"] == 2 and r["text"]["text_t5"]["models"] == 1
    for v in r["text"].values():
        one = v["block_seconds"] * v["blocks"] * (7 / v["captions_timed"]) + v["check_seconds_once"]
        assert v["job_minutes"] == pytest.approx(one * v["models"] / 60)
        assert v["blocks"] == math.ceil(17 / 7)                            # 17 captions, 7 a block


def test_the_alone_check_runs_once_a_model(tmp_path, monkeypatch):
    """Over a job of several text blocks, single-text passes run in the first block of each model only."""
    lm = causal_lm_folder(str(tmp_path / "lm"))
    calls = []
    real = text_side._states

    def spy(seqs, batch, device, run, what, parity_tol=1e-3, check_alone=True):
        calls.append((what, check_alone))
        return real(seqs, batch, device, run, what, parity_tol, check_alone)

    monkeypatch.setattr(text_side, "_states", spy)
    R.main(out=str(tmp_path / "job"), lm=lm, text_block=5, **SMALL)          # 17 captions: 4 blocks
    plain = [c for w, c in calls if w == "language model"]
    assert len(plain) == 4 and plain == [True, False, False, False]
