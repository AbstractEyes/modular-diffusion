"""The text side of a capture: what three text encoders make of a list of captions, read from local folders only.

    (a) the teacher's own text encoder
        teacher_text(teacher, captions)      ids [N, 77], states [N, 77, D] (float32) and the end-of-text position of each
    (b) a causal language model: a base folder and an optional adapter folder (merged into the base at load)
        model, tok, info = load_causal_lm(base, adapter="", device="cpu", dtype=torch.float32)
        lm_read(model, tok, captions, layers, suffix)
            the hidden states at the named layers for every caption, once as it is and once with a fixed read-out
            suffix appended, with the token ids and each token's character offsets in the caption
    (c) a T5 encoder
        model, tok, info = load_t5_encoder(folder)
        t5_read(model, tok, captions)        token ids, character offsets and the encoder's states

Nothing downloads: every load passes ``local_files_only``. Each loader casts the model to the requested dtype, RAISES
unless every floating parameter and buffer has it, PRINTS every dtype it holds (how many tensors and numbers of each)
and returns them in ``info``. Each read runs its first batch twice and raises unless the two passes give identical,
finite states (``info["repeat"]``), and runs the same texts again ONE AT A TIME without padding and raises when a state
differs from the batched one by more than ``parity_tol`` of the largest magnitude of that state (the largest
differences are kept in ``info["parity"]``): a padding that leaked into real positions is found before anything is
stored. Every batch is padded on the RIGHT with an attention mask, run with ``use_cache=False``, and each text's states
are cut at its own length; a text with no tokens (a tokenizer that adds no beginning token gives the empty prompt none)
has length 0 and no rows, and the model is never called on it.

THE LANGUAGE MODEL'S CLASS (``choose_model_class``): an adapter fits the module names of the class it was trained on. A
vision-and-language checkpoint can be loaded by a causal-language-model class that drops a prefix of its module names
(``language_model``), and an adapter trained on the full class would then match nothing. So: with an adapter whose
tensor names hold ``.language_model.``, the class named in the base's own ``config.json`` (``architectures``) is used;
otherwise ``AutoModelForCausalLM``. After the adapter is attached and before the merge, every tensor of the adapter
file must have landed in the model (none missing, none unexpected), and after the merge at least one weight of a layer
the adapter touched must have changed; otherwise the loader raises. The states are read from the model's decoder
(``get_decoder``: the text model, with no picture) with ``output_hidden_states``: L + 1 states, 0 the embeddings, L the
last layer AFTER the final normalization (the others before it). The dtype is enforced right after ``from_pretrained``
(so a loader that returned another dtype cannot make the merge round in it), again on the model with its adapter just
before the merge, and again after it; ``info["premerge_dtypes"]`` keeps what ``from_pretrained`` returned, the census
before the adapter and the census at the merge.

FAST KERNELS: transformers uses the packages ``fla`` and ``causal_conv1d`` in place of its own PyTorch code for some
linear-attention layers when they are installed, and kernels from the Hub when ``use_kernels=True``. The loader passes
``use_kernels=False`` unless told otherwise and raises when either package is importable, unless
``allow_fast_kernels`` (the result records which were found).

PACKED FORM (variable lengths): a read returns one dict of tensors for all captions together. ``lengths`` int32 [N] the
tokens of each caption; ``ids`` int32 [T] and ``offsets`` int32 [T, 2] every caption's tokens one after another (T =
sum of lengths; caption i's tokens are rows sum(lengths[:i]) .. sum(lengths[:i + 1]) - 1); the states [T, D] float32
(``layer_<l>`` for each kept layer l of the language model, ``states`` for T5). A token's offsets (s, e) cut its text
out of the caption: caption[s:e] (special tokens carry (0, 0)). The suffixed read of the language model has the same
keys under ``suffix.`` and ``suffix.start`` int32 [N]: where in each caption's suffixed tokens the suffix begins.

THE SUFFIX: the caption's ids (with the tokenizer's own special tokens) followed by the suffix's ids (without any), so
the plain read's tokens are exactly the first tokens of the suffixed read and the suffix's offsets point into
caption + suffix. Language-model layers are indices of ``output_hidden_states`` (0 the embeddings, L the last layer;
negative indices count from the end); ``default_layers`` gives the quarter points L/4, L/2, 3L/4, L. No chat template
is applied: the model reads the bare text.

A fast tokenizer is required (it gives the character offsets); the optional packages (transformers; peft for an
adapter) are imported inside the functions.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn

TOKENS = 77


# ------------------------------------------------------------------ (a) the teacher's text encoder
def eot_id(teacher) -> int:
    """The id that ends a caption in the teacher's tokenizer (its end-of-text token; the test tokenizer's 0)."""
    tok = teacher.tokenizer
    if hasattr(tok, "eos") and not hasattr(tok, "eos_token_id"):
        return int(tok.eos)
    if getattr(tok, "eos_token_id", None) is None:
        raise ValueError("the teacher's tokenizer has no end-of-text id")
    return int(tok.eos_token_id)


def eot_positions(ids: Tensor, eos: int) -> Tensor:
    """long [N]: the first place after the first (the beginning token) where ``ids`` holds ``eos``; the last place when
    a row holds none (a caption cut at the length limit)."""
    hit = ids[:, 1:] == int(eos)
    first = hit.int().argmax(dim=1) + 1
    none = ~hit.any(dim=1)
    return torch.where(none, torch.full_like(first, ids.shape[1] - 1), first).long()


@torch.no_grad()
def teacher_text(teacher, captions: Sequence[str], batch: int = 64) -> Dict[str, Tensor]:
    """{"ids": int32 [N, 77], "states": float32 [N, 77, D], "eot": long [N]} for the captions through the teacher's
    tokenizer and text encoder, ``batch`` captions a call (in order, so the same list gives the same numbers)."""
    captions = [str(c) for c in captions]
    ids_all, states_all = [], []
    for i in range(0, len(captions), int(batch)):
        ids = teacher.tokenize(captions[i:i + int(batch)])
        ids_all.append(ids.cpu())
        states_all.append(teacher.text_states(ids).float().cpu())
    ids = torch.cat(ids_all)
    return {"ids": ids.to(torch.int32), "states": torch.cat(states_all), "eot": eot_positions(ids, eot_id(teacher))}


# ------------------------------------------------------------------ loading
def parameter_dtypes(model: nn.Module) -> Dict[str, Dict[str, int]]:
    """{dtype name: {"tensors": n, "numbers": m}} over the model's parameters and buffers."""
    out: Dict[str, Dict[str, int]] = {}
    for p in list(model.parameters()) + list(model.buffers()):
        d = out.setdefault(str(p.dtype).replace("torch.", ""), {"tensors": 0, "numbers": 0})
        d["tensors"] += 1
        d["numbers"] += int(p.numel())
    return out


def _say_dtypes(what: str, model: nn.Module, log: Optional[Callable[[str], None]]) -> Dict[str, Dict[str, int]]:
    dt = parameter_dtypes(model)
    if log:
        log(f"{what}: loaded dtypes " + "; ".join(f"{k} {v['tensors']} tensors, {v['numbers']:,} numbers"
                                                   for k, v in sorted(dt.items())))
    return dt


def _tokenizer(folder: str):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    if not getattr(tok, "is_fast", False):
        raise ValueError(f"the tokenizer of {folder} is not a fast tokenizer; character offsets need one (a folder with "
                         f"tokenizer.json)")
    return tok


FAST_PACKAGES = ("fla", "causal_conv1d")


def fast_kernels_found() -> Dict[str, bool]:
    """{package: importable} for the packages transformers would use in place of its own linear-attention code."""
    import importlib.util
    return {p: importlib.util.find_spec(p) is not None for p in FAST_PACKAGES}


def enforce_dtype(model: nn.Module, dtype: torch.dtype, what: str) -> nn.Module:
    """The model cast to ``dtype``; ValueError unless every floating parameter and buffer then has it."""
    model = model.to(dtype=dtype)
    bad = sorted({str(t.dtype) for t in list(model.parameters()) + list(model.buffers())
                  if t.is_floating_point() and t.dtype != dtype})
    if bad:
        raise ValueError(f"{what}: after the cast to {dtype} some tensors are still {bad}")
    return model


def adapter_tensor_names(adapter: str) -> List[str]:
    """The tensor names of an adapter folder's weight file (adapter_model.safetensors)."""
    import os
    from safetensors import safe_open
    path = os.path.join(adapter, "adapter_model.safetensors")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"an adapter folder holds adapter_model.safetensors: {adapter}")
    with safe_open(path, framework="pt") as fh:
        return sorted(fh.keys())


def choose_model_class(base: str, adapter: str = "", model_class: str = "") -> str:
    """The name of the class that loads ``base`` (see the module's text): ``model_class`` when given; with an adapter
    whose tensor names hold ``.language_model.``, the base's own architecture from its config.json (when transformers
    has it); otherwise ``AutoModelForCausalLM``."""
    import json
    import os
    import transformers
    if model_class:
        return str(model_class)
    if adapter and any(".language_model." in k for k in adapter_tensor_names(adapter)):
        with open(os.path.join(base, "config.json"), encoding="utf-8") as fh:
            arch = (json.load(fh).get("architectures") or [""])[0]
        if arch and hasattr(transformers, arch):
            return arch
        raise ValueError(f"the adapter's tensors name a language_model prefix, but the base's architecture {arch!r} is not "
                         f"a class of the installed transformers; name one with model_class=")
    return "AutoModelForCausalLM"


def _plain_name(name: str) -> str:
    """A model's adapter tensor name as the adapter file writes it (the adapter's own name, ``.default``, left out)."""
    return name.replace(".default.", ".").replace(".default", "")


def adapter_check(file_names: Sequence[str], model_names: Sequence[str]) -> Dict[str, List[str]]:
    """{"missing": adapter-file tensors with no place in the model, "unexpected": adapter tensors of the model the file
    does not hold}; names compared after ``_plain_name``."""
    have = {_plain_name(n) for n in model_names}
    want = set(file_names)
    return {"missing": sorted(want - have), "unexpected": sorted(have - want)}


def _fingerprints(model: nn.Module) -> Dict[str, Tuple[float, float]]:
    """{module path without the adapter wrapper's prefix: (sum, sum of squares) in float64} of the base weight of every
    layer an adapter wraps."""
    out = {}
    for name, m in model.named_modules():
        base = getattr(m, "base_layer", None)
        if base is not None and hasattr(m, "lora_A") and getattr(base, "weight", None) is not None:
            w = base.weight.detach().double()
            out[name.replace("base_model.model.", "", 1)] = (float(w.sum()), float((w * w).sum()))
    return out


def weights_changed(before: Dict[str, Tuple[float, float]], merged: nn.Module) -> int:
    """How many of the fingerprinted layers have another weight in the merged model."""
    n = 0
    for name, fp in before.items():
        w = merged.get_submodule(name).weight.detach().double()
        n += int((float(w.sum()), float((w * w).sum())) != fp)
    return n


def load_causal_lm(base: str, adapter: str = "", device="cpu", dtype: torch.dtype = torch.float32,
                   log: Optional[Callable[[str], None]] = print, model_class: str = "",
                   allow_fast_kernels: bool = False, **load_options):
    """(model, tokenizer, info): a causal language model from the local folder ``base``, eval, frozen, in ``dtype`` on
    ``device`` (enforced); with ``adapter`` (a local adapter folder, read with peft) merged into its weights at load and
    checked (see the module's text). ``load_options`` go to ``from_pretrained`` (for example
    ``attn_implementation``); ``use_kernels`` is False unless given. The tokenizer is the base folder's. ``info``: the
    folders, the class, the decoder's class, the fast packages found, the adapter's check and the dtypes (printed)."""
    import transformers
    fast = fast_kernels_found()
    if any(fast.values()) and not allow_fast_kernels:
        raise RuntimeError(f"fast linear-attention packages are installed ({[p for p, v in fast.items() if v]}): "
                           f"transformers would use them in place of its own code; uninstall them or pass "
                           f"allow_fast_kernels")
    cls_name = choose_model_class(base, adapter, model_class)
    cls = getattr(transformers, cls_name)
    opts = dict(load_options)
    opts.setdefault("use_kernels", False)
    model = cls.from_pretrained(base, local_files_only=True, dtype=dtype, **opts)
    returned = parameter_dtypes(model)                 # what from_pretrained returned, before any enforcement
    model = enforce_dtype(model, dtype, "language model as loaded, before the adapter")
    premerge = {"returned_by_from_pretrained": returned, "before_the_adapter": parameter_dtypes(model)}
    check = None
    if adapter:
        try:
            from peft import PeftModel
        except ImportError:
            raise ImportError("an adapter folder is merged with peft: pip install peft") from None
        model = PeftModel.from_pretrained(model, adapter, local_files_only=True)
        check = adapter_check(adapter_tensor_names(adapter), [n for n, _ in model.named_parameters() if "lora_" in n])
        if check["missing"] or check["unexpected"]:
            raise ValueError(f"the adapter does not fit the {cls_name} model: {len(check['missing'])} of its tensors found "
                             f"no place (first {check['missing'][:3]}), {len(check['unexpected'])} adapter tensors of "
                             f"the model are not in the file (first {check['unexpected'][:3]}); name the class it was "
                             f"trained on with model_class=")
        before = _fingerprints(model)
        # the merge runs in the asked dtype: every tensor (the base's and the adapter's) is cast and checked here
        model = enforce_dtype(model, dtype, "language model with its adapter, at the merge")
        premerge["at_the_merge"] = parameter_dtypes(model)
        model = model.merge_and_unload()
        changed = weights_changed(before, model)
        if not changed:
            raise ValueError(f"merging the adapter changed none of the {len(before)} layers it wraps")
        check = {"tensors": len(adapter_tensor_names(adapter)), "missing": 0, "unexpected": 0,
                 "layers_wrapped": len(before), "layers_changed": changed}
    model = enforce_dtype(model.to(device=device), dtype, "language model").eval()
    for p in model.parameters():
        p.requires_grad_(False)
    tok = _tokenizer(base)
    info = {"base": str(base), "adapter": str(adapter), "class": type(model).__name__, "class_chosen": cls_name,
            "decoder": type(decoder_of(model)).__name__, "fast_packages": fast, "use_kernels": opts["use_kernels"],
            "load_options": {k: str(v) for k, v in opts.items()}, "adapter_check": check,
            "premerge_dtypes": premerge, "dtypes": _say_dtypes("language model", model, log)}
    return model, tok, info


def decoder_of(model: nn.Module) -> nn.Module:
    """The model's text decoder (``get_decoder``), which reads text with no picture; the model itself when it has none."""
    get = getattr(model, "get_decoder", None)
    try:
        dec = get() if get is not None else None
    except Exception:
        dec = None
    return dec if dec is not None else model


def load_t5_encoder(folder: str, device="cpu", dtype: torch.dtype = torch.float32,
                    log: Optional[Callable[[str], None]] = print):
    """(model, tokenizer, info): a T5 encoder (``T5EncoderModel``) from a local folder, eval, frozen, in ``dtype``
    (enforced)."""
    from transformers import T5EncoderModel
    model = T5EncoderModel.from_pretrained(folder, local_files_only=True, dtype=dtype).to(device=device)
    model = enforce_dtype(model, dtype, "T5 encoder").eval()
    for p in model.parameters():
        p.requires_grad_(False)
    tok = _tokenizer(folder)
    return model, tok, {"folder": str(folder), "dtypes": _say_dtypes("T5 encoder", model, log)}


def num_layers(model: nn.Module) -> int:
    """The number of transformer layers of a language model (its text configuration's ``num_hidden_layers``)."""
    cfg = model.config
    cfg = getattr(cfg, "text_config", None) or cfg
    return int(cfg.num_hidden_layers)


def default_layers(model: nn.Module) -> List[int]:
    """The quarter points of the model's depth: L/4, L/2, 3L/4 and L (rounded down; indices of the hidden states)."""
    n = num_layers(model)
    return sorted({max(1, n * k // 4) for k in (1, 2, 3, 4)})


def resolve_layers(model: nn.Module, layers: Sequence[int]) -> List[int]:
    """The layer indices made nonnegative (0 .. L); ValueError for one outside."""
    n = num_layers(model)
    out = []
    for x in layers:
        x = int(x)
        y = x + n + 1 if x < 0 else x
        if not 0 <= y <= n:
            raise ValueError(f"layer {x} is outside the model's hidden states 0 .. {n}")
        out.append(y)
    if len(set(out)) != len(out):
        raise ValueError(f"layers {list(layers)} name one layer twice")
    return out


# ------------------------------------------------------------------ tokens
def tokens_with_offsets(tok, text: str, special: bool = True, max_tokens: int = 512) -> Tuple[List[int], List[List[int]]]:
    """(ids, offsets) of one text: offsets (start, end) in the text, special tokens (0, 0)."""
    enc = tok(str(text), add_special_tokens=bool(special), return_offsets_mapping=True, truncation=True,
              max_length=int(max_tokens))
    return list(enc["input_ids"]), [list(o) for o in enc["offset_mapping"]]


def _pack(seqs: List[List[int]], offs: List[List[List[int]]]) -> Dict[str, Tensor]:
    lengths = torch.tensor([len(s) for s in seqs], dtype=torch.int32)
    flat = [i for s in seqs for i in s]
    flat_off = [o for of in offs for o in of]
    return {"lengths": lengths, "ids": torch.tensor(flat, dtype=torch.int32).reshape(-1),
            "offsets": torch.tensor(flat_off, dtype=torch.int32).reshape(-1, 2)}


def _batches(n: int, batch: int):
    for i in range(0, n, int(batch)):
        yield list(range(i, min(n, i + int(batch))))


def _padded(seqs: List[List[int]], device) -> Tuple[Tensor, Tensor]:
    width = max(len(s) for s in seqs)
    ids = torch.zeros(len(seqs), width, dtype=torch.long)
    mask = torch.zeros(len(seqs), width, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        mask[i, :len(s)] = 1
    return ids.to(device), mask.to(device)


def _same(a: List[Tensor], b: List[Tensor]) -> bool:
    return all(bool(torch.isfinite(x).all()) and torch.equal(x, y) for x, y in zip(a, b))


@torch.no_grad()
def _states(seqs: List[List[int]], batch: int, device, run: Callable[[Tensor, Tensor], List[Tensor]],
            what: str, parity_tol: float = 1e-3, check_alone: bool = True) -> Tuple[List[Tensor], bool, dict]:
    """(per kept output float32 [T, D] over all sequences in order, repeat held, parity): right padding with an
    attention mask, each text cut at its own length, empty sequences give no rows and are never run. The first
    nonempty batch is run twice and must repeat exactly, and (with ``check_alone``) its texts are run again one at a
    time without padding: a state further from the batched one than ``parity_tol`` times the batched state's largest
    magnitude raises."""
    keep: List[List[Tensor]] = []
    checked = False
    parity = {"texts": 0, "largest_difference": 0.0, "largest_relative": 0.0, "tolerance": float(parity_tol)}
    for idx in _batches(len(seqs), batch):
        live = [i for i in idx if len(seqs[i])]
        if not live:
            continue
        ids, mask = _padded([seqs[i] for i in live], device)
        outs = run(ids, mask)
        if not checked:
            again = run(ids, mask)
            if not _same(outs, again):
                raise RuntimeError(f"{what}: two passes of the same captions gave different (or non-finite) states; "
                                   f"run it on the CPU or with deterministic algorithms (det=on)")
            for j, i in enumerate(live if check_alone else []):
                one_ids, one_mask = _padded([seqs[i]], device)
                alone = run(one_ids, one_mask)
                for o, a in zip(outs, alone):
                    ref = o[j, :len(seqs[i])].float()
                    diff = float((ref - a[0].float()).abs().max())
                    rel = diff / max(float(ref.abs().max()), 1e-30)
                    parity["largest_difference"] = max(parity["largest_difference"], diff)
                    parity["largest_relative"] = max(parity["largest_relative"], rel)
                    if rel > float(parity_tol):
                        raise RuntimeError(f"{what}: a text read in a padded batch differs from the same text read alone "
                                           f"by {diff:.3g} ({rel:.3g} of the state's largest magnitude, above "
                                           f"{parity_tol:g}): the padding reaches real positions")
                parity["texts"] += 1
            checked = True
        if not keep:
            keep = [[] for _ in outs]
        for k, o in enumerate(outs):
            for j, i in enumerate(live):
                keep[k].append(o[j, :len(seqs[i])].float().cpu())
    if not keep:
        return [], checked, parity
    return [torch.cat(parts) for parts in keep], checked, parity


def channel_rms(states: Tensor) -> Dict[str, float]:
    """The median and the largest over channels of each channel's root mean square over the tokens read ([T, D])."""
    if states.numel() == 0:
        return {"median": None, "largest": None, "tokens": 0}
    rms = states.float().pow(2).mean(dim=0).sqrt()
    return {"median": float(rms.median()), "largest": float(rms.max()), "tokens": int(states.shape[0])}


def lm_read(model: nn.Module, tok, captions: Sequence[str], layers: Optional[Sequence[int]] = None, suffix: str = "",
            batch: int = 16, device=None, max_tokens: int = 512,
            parity_tol: float = 1e-3, check_alone: bool = True) -> Tuple[Dict[str, Tensor], dict]:
    """(packed tensors, info): the language model's hidden states at ``layers`` (``default_layers`` when None) for each
    caption as it is and, when ``suffix`` is given, with the suffix appended (see the module's text), read through the
    model's decoder with ``use_cache=False``. ``info``: the layers, the repeat and parity checks, each kept layer's
    channel statistics (``channel_rms``) and the suffix's ids with their tokens and decoded strings. ``check_alone``
    False skips the batch-against-alone check (a caller that made it once on this model)."""
    device = device if device is not None else next(model.parameters()).device
    layers = resolve_layers(model, default_layers(model) if layers is None else layers)
    plain = [tokens_with_offsets(tok, c, True, max_tokens) for c in captions]
    seqs, offs = [p[0] for p in plain], [p[1] for p in plain]
    decoder = decoder_of(model)

    def run(ids: Tensor, mask: Tensor) -> List[Tensor]:
        hs = decoder(input_ids=ids, attention_mask=mask, output_hidden_states=True, use_cache=False).hidden_states
        if len(hs) != num_layers(model) + 1:
            raise RuntimeError(f"the decoder gave {len(hs)} hidden states; {num_layers(model) + 1} are read")
        return [hs[l] for l in layers]

    out = _pack(seqs, offs)
    states, rep, par = _states(seqs, batch, device, run, "language model", parity_tol, check_alone)
    width = int(getattr(getattr(model.config, "text_config", None) or model.config, "hidden_size"))
    for l, s in zip(layers, states or [torch.zeros(0, width)] * len(layers)):
        out[f"layer_{l}"] = s
    info = {"layers": layers, "suffix": str(suffix), "repeat": bool(rep), "parity": par,
            "tokens": int(out["ids"].numel()), "last_layer_after_final_norm": num_layers(model),
            "channel_rms": {str(l): channel_rms(out[f"layer_{l}"]) for l in layers}}
    if suffix:
        s_ids, s_off = tokens_with_offsets(tok, suffix, False, max_tokens)
        if not s_ids:
            raise ValueError(f"the suffix {suffix!r} has no tokens")
        seqs2 = [s + s_ids for s in seqs]
        offs2 = [o + [[a + len(c), b + len(c)] for a, b in s_off] for o, c in zip(offs, captions)]
        p2 = _pack(seqs2, offs2)
        for k, v in p2.items():
            out[f"suffix.{k}"] = v
        out["suffix.start"] = torch.tensor([len(s) for s in seqs], dtype=torch.int32)
        states2, rep2, par2 = _states(seqs2, batch, device, run, "language model with the suffix", parity_tol,
                                      check_alone)
        for l, s in zip(layers, states2):
            out[f"suffix.layer_{l}"] = s
        info.update({"suffix_ids": s_ids, "suffix_tokens": tok.convert_ids_to_tokens(s_ids),
                     "suffix_strings": [tok.decode([i]) for i in s_ids], "repeat_suffix": bool(rep2),
                     "parity_suffix": par2,
                     "channel_rms_suffix": {str(l): channel_rms(out[f"suffix.layer_{l}"]) for l in layers}})
    return out, info


def t5_read(model: nn.Module, tok, captions: Sequence[str], batch: int = 16, device=None,
            max_tokens: int = 512, parity_tol: float = 1e-3,
            check_alone: bool = True) -> Tuple[Dict[str, Tensor], dict]:
    """(packed tensors, info): the T5 encoder's token ids (with its special tokens), character offsets and last states
    (``states``) for each caption (``check_alone`` as in ``lm_read``)."""
    device = device if device is not None else next(model.parameters()).device
    plain = [tokens_with_offsets(tok, c, True, max_tokens) for c in captions]
    seqs, offs = [p[0] for p in plain], [p[1] for p in plain]

    def run(ids: Tensor, mask: Tensor) -> List[Tensor]:
        return [model(input_ids=ids, attention_mask=mask).last_hidden_state]

    out = _pack(seqs, offs)
    states, rep, par = _states(seqs, batch, device, run, "T5 encoder", parity_tol, check_alone)
    out["states"] = states[0] if states else torch.zeros(0, int(model.config.d_model))
    return out, {"repeat": bool(rep), "parity": par, "tokens": int(out["ids"].numel())}


def caption_tokens(packed: Dict[str, Tensor], i: int, prefix: str = "") -> Tuple[List[int], List[List[int]]]:
    """(ids, offsets) of caption ``i`` in a packed read (``prefix`` "suffix." for the suffixed read)."""
    lengths = packed[prefix + "lengths"].long()
    start = int(lengths[:i].sum())
    n = int(lengths[i])
    return (packed[prefix + "ids"][start:start + n].tolist(), packed[prefix + "offsets"][start:start + n].tolist())
