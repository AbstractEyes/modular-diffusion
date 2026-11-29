"""Module taps on the teacher's U-Net: what a named module receives and what it returns, recorded as token rows, and a
module made to return a given tensor instead.

    mods = tap_modules(unet, ["up_blocks.1.attentions.1", "mid_block"])      # dotted names -> modules
    with record(unet, names) as rec:
        eps = teacher.predict(z, t, states)
    x_in, x_out = rec["mid_block"]          # float32 token rows [B, H x W, C], one row a place of the picture's grid
    d = x_out - x_in                         # the module's RESPONSE, token by token
    with put_back(unet, "mid_block", x_out):
        eps_again = teacher.predict(z, t, states)                              # equal to eps, bit for bit

A tap's place p of an H x W grid is the token row p = y W + x. ``tap_grid(unet, name)`` gives the (H, W, C) the U-Net's
configuration implies for a module of the down path, the up path or the middle block (the U-Net's input size halves at
every down stage but the last and doubles back on the up path).

Seeded choices for a capture, never from Python's ``hash`` (which changes from process to process):

    seeded(tag)                    a CPU generator seeded by the crc32 of a readable tag
    reservoir_positions(tag, row, level, grid, k)
                                   k distinct places of a grid of ``grid`` places, drawn without replacement from
                                   seeded(f"{tag}/{grid}/{row}/{level}") and sorted; the same for every prompt of a
                                   (row, level), since the prompt is not part of the tag
    derangement(n, tag)            a permutation of 0 .. n - 1 that moves every item, drawn from seeded(tag) (whole
                                   permutations are drawn until one has no fixed point)
"""
from __future__ import annotations

import contextlib
import zlib
from typing import Dict, Iterator, List, Sequence, Tuple

import torch
from torch import Tensor, nn


def seeded(tag: str) -> torch.Generator:
    """A CPU generator seeded by the crc32 of ``tag`` (its UTF-8 bytes)."""
    return torch.Generator().manual_seed(zlib.crc32(str(tag).encode("utf-8")))


def tap_modules(unet: nn.Module, names: Sequence[str]) -> Dict[str, nn.Module]:
    """{name: module} for dotted module names of ``unet`` (``down_blocks.2.attentions.0``, ``mid_block``, ...).
    ValueError naming the first name that is not in the module tree, with the names that are there at that level."""
    out: Dict[str, nn.Module] = {}
    for name in names:
        try:
            out[name] = unet.get_submodule(str(name))
        except AttributeError:
            parent, _, _ = str(name).rpartition(".")
            try:
                there = [n for n, _ in (unet.get_submodule(parent) if parent else unet).named_children()]
            except AttributeError:
                there = [n for n, _ in unet.named_children()]
            raise ValueError(f"the U-Net has no module {name!r}; under {parent or 'the top'} it holds {there}") from None
    return out


def tap_grid(unet: nn.Module, name: str) -> Tuple[int, int, int]:
    """(H, W, C) of the hidden states a module of ``unet`` receives and returns, from the U-Net's configuration: a module
    under ``down_blocks.i`` sees the input size halved i times and ``block_out_channels[i]`` channels; under
    ``up_blocks.j`` the size of the down stage it mirrors (n - 1 - j) and the reversed list's j-th channels; the middle
    block the smallest size and the last channels."""
    cfg = unet.config
    size, ch = int(cfg.sample_size), [int(c) for c in cfg.block_out_channels]
    n = len(ch)
    head = str(name).split(".")
    if head[0] == "mid_block":
        s, c = size >> (n - 1), ch[-1]
    elif head[0] == "down_blocks" and len(head) > 1:
        i = int(head[1])
        s, c = size >> i, ch[i]
    elif head[0] == "up_blocks" and len(head) > 1:
        j = int(head[1])
        s, c = size >> (n - 1 - j), list(reversed(ch))[j]
    else:
        raise ValueError(f"tap_grid knows modules under down_blocks.i, up_blocks.j and mid_block, not {name!r}")
    return s, s, c


def to_tokens(x: Tensor) -> Tensor:
    """[B, C, H, W] -> float32 token rows [B, H x W, C] (place p = y W + x), a copy."""
    if x.dim() != 4:
        raise ValueError(f"a tap's hidden states are [B, C, H, W], not {tuple(x.shape)}")
    b, c, h, w = x.shape
    return x.detach().permute(0, 2, 3, 1).reshape(b, h * w, c).float().clone()


def from_tokens(tokens: Tensor, like: Tensor) -> Tensor:
    """Token rows [B, H x W, C] (or a tensor already shaped like ``like``) -> the layout, dtype and device of ``like``
    ([B, C, H, W]), contiguous."""
    if tokens.shape == like.shape:
        return tokens.to(device=like.device, dtype=like.dtype).contiguous()
    b, c, h, w = like.shape
    if tuple(tokens.shape) != (b, h * w, c):
        raise ValueError(f"a tensor put back must be [B, H x W, C] = {(b, h * w, c)} or {tuple(like.shape)}, not "
                         f"{tuple(tokens.shape)}")
    return tokens.reshape(b, h, w, c).permute(0, 3, 1, 2).to(device=like.device, dtype=like.dtype).contiguous()


def _hidden_in(args, kwargs) -> Tensor:
    if args:
        return args[0]
    if "hidden_states" in kwargs:
        return kwargs["hidden_states"]
    raise ValueError("a tapped module was called without its hidden states as the first argument or hidden_states=")


def _hidden_out(out) -> Tensor:
    if isinstance(out, Tensor):
        return out
    if isinstance(out, (tuple, list)) and out and isinstance(out[0], Tensor):
        return out[0]
    if hasattr(out, "sample"):
        return out.sample
    raise ValueError(f"a tapped module returned {type(out).__name__}; a tensor, a tuple led by one or an object with "
                     f".sample is read")


def _replace_out(out, new: Tensor):
    if isinstance(out, Tensor):
        return new
    if isinstance(out, tuple):
        return (new,) + tuple(out[1:])
    if isinstance(out, list):
        return [new] + list(out[1:])
    out.sample = new
    return out


class Recording:
    """What ``record`` kept: ``rec[name]`` = (input tokens, output tokens), float32 [B, H x W, C] each, from the last
    call of that module; ``response(name)`` = output - input."""

    def __init__(self, names: Sequence[str]):
        self.names = list(names)
        self.kept: Dict[str, Tuple[Tensor, Tensor]] = {}

    def __getitem__(self, name: str) -> Tuple[Tensor, Tensor]:
        if name not in self.kept:
            raise KeyError(f"nothing recorded at {name!r}: the module did not run inside the recording")
        return self.kept[name]

    def __contains__(self, name: str) -> bool:
        return name in self.kept

    def response(self, name: str) -> Tensor:
        x_in, x_out = self[name]
        return x_out - x_in


@contextlib.contextmanager
def record(unet: nn.Module, names: Sequence[str]) -> Iterator[Recording]:
    """Forward hooks on the named modules that keep, at every call, the module's incoming hidden states and its output as
    float32 token rows [B, H x W, C] (``to_tokens``); the hooks change nothing the U-Net computes and are removed on
    exit. A module called twice in one recording keeps its last call."""
    mods = tap_modules(unet, names)
    rec = Recording(names)
    handles = []
    for name, m in mods.items():
        def hook(module, args, kwargs, out, _name=name):
            rec.kept[_name] = (to_tokens(_hidden_in(args, kwargs)), to_tokens(_hidden_out(out)))
        handles.append(m.register_forward_hook(hook, with_kwargs=True))
    try:
        yield rec
    finally:
        for h in handles:
            h.remove()


@contextlib.contextmanager
def put_back(unet: nn.Module, name: str, tensor: Tensor) -> Iterator[None]:
    """The named module returns ``tensor`` (token rows [B, H x W, C] or its own [B, C, H, W] layout; cast to the output's
    dtype and device) in place of what it computed, for every call inside the block. The module still runs; only its
    output is replaced, in the structure it returned (a tensor, a tuple led by the tensor, or an object's .sample)."""
    mod = tap_modules(unet, [name])[name]

    def hook(module, args, out):
        return _replace_out(out, from_tokens(tensor, _hidden_out(out)))

    h = mod.register_forward_hook(hook)
    try:
        yield
    finally:
        h.remove()


def reservoir_positions(tag: str, row: int, level: int, grid: int, k: int) -> Tensor:
    """long [k]: k distinct places of a grid of ``grid`` places (H x W), drawn without replacement from
    ``seeded(f"{tag}/{grid}/{row}/{level}")`` and sorted. ValueError when k exceeds the grid."""
    grid, k = int(grid), int(k)
    if not 1 <= k <= grid:
        raise ValueError(f"k = {k} places of a grid of {grid}: k lies in 1 .. {grid} (lower the token count)")
    g = seeded(f"{tag}/{grid}/{int(row)}/{int(level)}")
    return torch.randperm(grid, generator=g)[:k].sort().values


def derangement(n: int, tag: str, tries: int = 10_000) -> List[int]:
    """A permutation p of 0 .. n - 1 with p[i] != i for every i, drawn from ``seeded(tag)``: whole permutations are drawn
    until one moves every item (about e draws on average). n >= 2."""
    n = int(n)
    if n < 2:
        raise ValueError(f"a derangement needs at least 2 items, not {n}")
    g = seeded(tag)
    ident = torch.arange(n)
    for _ in range(int(tries)):
        p = torch.randperm(n, generator=g)
        if not bool((p == ident).any()):
            return p.tolist()
    raise RuntimeError(f"no derangement of {n} items in {tries} draws")
