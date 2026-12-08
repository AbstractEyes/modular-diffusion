"""The refit of the coder replayed from CUDA graphs and run side by side on lanes (``screen_stats._refit``,
``_side_by_side``; version 0.21.1): the same numbers as v0.21.0's coder (``codes_before``, the tag's code), bit for
bit. On the processor the steps run as written; the tests of the card skip without a CUDA device. Every comparison
is of the numbers' bits (a float compared as its integer bits)."""
import threading

import pytest
import torch

import codes_before as before
from geolip.modular_diffusion.capture import screen_stats as S

CARD = torch.cuda.is_available()
card = pytest.mark.skipif(not CARD, reason="needs a CUDA device")
INT_OF = {torch.float32: torch.int32, torch.float64: torch.int64}


def same_bits(x, y) -> bool:
    if x.shape != y.shape or x.dtype != y.dtype:
        return False
    if x.dtype.is_floating_point:
        return bool(torch.equal(x.contiguous().view(INT_OF[x.dtype]), y.contiguous().view(INT_OF[y.dtype])))
    return bool(torch.equal(x, y))


def same_codes(c0, c1) -> bool:
    return torch.equal(c0[0], c1[0]) and same_bits(c0[1], c1[1])


def rows_and_prototypes(n, k, d, kind, seed, device):
    """Rows and prototypes of length 1: random, or close prototypes (cosines about 0.8 to 0.98) and rows near their
    span, as the refit's own test makes them."""
    g = torch.Generator().manual_seed(seed)
    unit = torch.nn.functional.normalize
    if kind == "random":
        p = unit(torch.randn(k, d, generator=g), dim=1)
        v = unit(torch.randn(n, d, generator=g), dim=1)
    else:
        u = unit(torch.randn(1, d, generator=g), dim=1)
        p = unit(u + 0.29 * torch.randn(k, d, generator=g), dim=1)
        v = unit(torch.rand(n, k, generator=g) @ p + 0.05 * torch.randn(n, d, generator=g), dim=1)
    return v.to(device), p.to(device)


def products(v, p):
    """``b_all`` and ``gpp`` as ``_encode_rows`` and ``encode`` make them."""
    pf = p.float()
    return v.float() @ pf.T, pf @ pf.T


@pytest.fixture
def library():
    """The library's switches at their defaults, no graph kept before or after a test."""
    was = (S.REFIT_GRAPHS, S.REFIT_LANES, S.REFIT_GRAPH_MAX)
    S.REFIT_GRAPHS, S.REFIT_LANES, S.REFIT_GRAPH_MAX = True, 4, 64
    S.clear_refit_graphs()
    yield S
    S.REFIT_GRAPHS, S.REFIT_LANES, S.REFIT_GRAPH_MAX = was
    S.clear_refit_graphs()


def coded(v, p, q, a):
    """Every way the library codes rows: encode, encode_many (a strided slice a dictionary), decode, the residual and
    the variance explained, from the module given (the library or v0.21.0's copy)."""
    def run(M):
        idx, val = M.encode(v, p, a)
        return {"encode": (idx, val), "encode_many": M.encode_many(v, [p, q], a), "decode": M.decode(idx, val, p),
                "residual": M.residual_energy(v, p, a), "variance_explained": M.variance_explained(v, p, a)}
    return run


def assert_same(got, want, where):
    assert same_codes(got["encode"], want["encode"]), where
    assert all(same_codes(x, y) for x, y in zip(got["encode_many"], want["encode_many"])), where
    assert same_bits(got["decode"], want["decode"]), where
    assert got["residual"] == want["residual"] and got["variance_explained"] == want["variance_explained"], where


def test_21_1_the_processor_codes_as_v0_21_0(library):
    for kind in ("random", "close"):
        for a in (1, 2, 3, 4, 8):
            v, p = rows_and_prototypes(1000, 16, 12, kind, 5, "cpu")
            b_all, gpp = products(v, p)
            assert same_codes(S._codes(b_all, gpp, a, S.REFIT_STEPS), before.codes(b_all, gpp, a, S.REFIT_STEPS))
    # more rows than a chunk: two chunks for every pass, the residual's chunks summed in order
    v, p = rows_and_prototypes(70000, 16, 12, "close", 14, "cpu")
    q, _ = rows_and_prototypes(16, 16, 12, "random", 15, "cpu")
    for a in (2, 4):
        run = coded(v, p, q, a)
        assert_same(run(S), run(before), ("processor", a))
    assert S.clear_refit_graphs() == 0          # nothing is captured on the processor


def test_21_1_a_residual_in_chunks_larger_than_a_coding_chunk_is_unchanged(library):
    v, p = rows_and_prototypes(3000, 8, 10, "random", 16, "cpu")
    assert S.residual_energy(v, p, 4, chunk=1000) == before.residual_energy(v, p, 4, chunk=1000)
    was = S.CODE_CHUNK
    S.CODE_CHUNK = 700                          # a residual chunk above the coding chunk: coded chunk by chunk
    try:
        assert S.residual_energy(v, p, 4, chunk=1000) == before.residual_energy(v, p, 4, chunk=1000)
    finally:
        S.CODE_CHUNK = was
    assert S.residual_energy(v[:0], p, 4) == 0.0


@card
def test_21_1_the_replay_equals_the_steps_bit_for_bit_on_the_card(library):
    S.REFIT_LANES = 1                           # graphs only, every replay on the current stream
    for kind in ("random", "close"):
        for k, a in ((8, 3), (8, 4), (16, 8), (64, 8)):
            for n in (1000, 3733, 65536):
                v, p = rows_and_prototypes(n, k, 24, kind, 6, "cuda")
                b_all, gpp = products(v, p)
                want = before.codes(b_all, gpp, a, S.REFIT_STEPS)
                assert same_codes(S._codes(b_all, gpp, a, S.REFIT_STEPS), want), (kind, k, a, n)   # captures
                assert same_codes(S._codes(b_all, gpp, a, S.REFIT_STEPS), want), (kind, k, a, n)   # replays
    assert len(S._REFIT_GRAPHS) == 3 * 3        # one graph a shape: n in 3 sizes x a in {3, 4, 8}


@card
def test_21_1_every_coding_pass_on_lanes_equals_v0_21_0_on_the_card(library):
    """Four lanes (the default), one lane, and graphs off: every pass equals v0.21.0's eager coder bit for bit, on
    rows of two chunks (encode_many: 2 chunks x 2 dictionaries side by side)."""
    v, p = rows_and_prototypes(70000, 32, 40, "close", 11, "cuda")
    q, _ = rows_and_prototypes(32, 32, 40, "random", 12, "cuda")
    for a in (4, 8):
        run = coded(v, p, q, a)
        want = run(before)
        for graphs, lanes in ((True, 4), (True, 1), (False, 4)):
            S.REFIT_GRAPHS, S.REFIT_LANES = graphs, lanes
            assert_same(run(S), want, (a, graphs, lanes))
    S.REFIT_GRAPHS, S.REFIT_LANES = True, 4
    assert any(key[4][0] == "lane" for key in S._REFIT_GRAPHS)     # some replays ran on lanes
    assert not S._OPEN_PASS                                         # every pass closed


@card
def test_21_1_each_call_gets_the_refit_of_its_own_inputs(library):
    """Two inputs of one shape through one graph: each call returns the steps' numbers for its own inputs, and the
    first result is not written over by the second replay."""
    va, pa = rows_and_prototypes(4000, 16, 24, "random", 9, "cuda")
    vb, pb = rows_and_prototypes(4000, 16, 24, "close", 10, "cuda")
    (ba, ga), (bb, gb) = products(va, pa), products(vb, pb)
    xa = S._codes(ba, ga, 8, S.REFIT_STEPS)[1]
    xa_kept = xa.clone()
    xb = S._codes(bb, gb, 8, S.REFIT_STEPS)[1]
    assert len(S._REFIT_GRAPHS) == 1
    assert same_bits(xa, xa_kept)
    assert same_bits(xa, before.codes(ba, ga, 8, S.REFIT_STEPS)[1])
    assert same_bits(xb, before.codes(bb, gb, 8, S.REFIT_STEPS)[1])
    assert not same_bits(xa, xb)


@card
def test_21_1_the_kept_graphs_are_capped_least_recently_used_first(library):
    """Three shapes through a cache of two: the least recently used graph is released first, a hit counts as a use, and
    a shape whose graph was released is captured again with the same numbers."""
    S.REFIT_LANES, S.REFIT_GRAPH_MAX = 1, 2
    ins = {n: products(*rows_and_prototypes(n, 16, 24, "random", 20 + n, "cuda")) for n in (1000, 2000, 3000)}
    for n in (1000, 2000, 3000):
        assert same_codes(S._codes(*ins[n], 4, S.REFIT_STEPS), before.codes(*ins[n], 4, S.REFIT_STEPS)), n
    assert [key[0][0] for key in S._REFIT_GRAPHS] == [2000, 3000]
    S._codes(*ins[2000], 4, S.REFIT_STEPS)
    assert [key[0][0] for key in S._REFIT_GRAPHS] == [3000, 2000]
    assert same_codes(S._codes(*ins[1000], 4, S.REFIT_STEPS), before.codes(*ins[1000], 4, S.REFIT_STEPS))
    assert [key[0][0] for key in S._REFIT_GRAPHS] == [2000, 1000]


@card
def test_21_1_raising_the_lanes_grows_their_streams(library):
    """Two lanes, then four: the device's streams grow to four, the third lane is used, the numbers are v0.21.0's."""
    v, p = rows_and_prototypes(140000, 16, 24, "close", 21, "cuda")    # three chunks: three refits a pass
    want = before.encode(v, p, 4)
    S._LANE_STREAMS.clear()
    S.REFIT_LANES = 2
    assert same_codes(S.encode(v, p, 4), want)
    assert len(S._LANE_STREAMS[v.device]) == 2
    S.REFIT_LANES = 4
    assert same_codes(S.encode(v, p, 4), want)
    assert len(S._LANE_STREAMS[v.device]) == 4
    assert ("lane", 2) in {key[4] for key in S._REFIT_GRAPHS}


@card
def test_21_1_a_pass_inside_a_pass_waits_for_its_lanes(library):
    """encode inside an open pass uses the pass's lanes and still returns finished numbers (each exit waits for the
    lanes used so far); after the outer pass no lane is open."""
    v, p = rows_and_prototypes(140000, 16, 24, "close", 17, "cuda")
    want = before.encode(v, p, 4)
    with S._side_by_side(v.device):
        got = S.encode(v, p, 4)
        again = S.encode(v, p, 4)
        assert S._OPEN_PASS
    assert same_codes(got, want) and same_codes(again, want)
    assert not S._OPEN_PASS


@card
def test_21_1_a_fit_with_graphs_and_lanes_equals_it_without(library):
    """The rounds and residuals of a fit (no swap step: its index_add_ sums by atomics on a card): graphs and four
    lanes, against graphs off (the steps as written), bit for bit."""
    v, p = rows_and_prototypes(80000, 32, 40, "close", 18, "cuda")
    out = {}
    for graphs in (False, True):
        S.REFIT_GRAPHS = graphs
        rec = []
        fit = S.fit_dictionary(v, 16, 4, "graph test", 3, swap=False, record=rec)
        out[graphs] = (fit, rec)
    assert same_bits(out[False][0], out[True][0]) and out[False][1] == out[True][1]


@card
def test_21_1_inside_another_capture_the_steps_run_as_written(library):
    """A caller that captures _codes in a graph of its own gets the steps as written (no graph inside a capture)."""
    v, p = rows_and_prototypes(2048, 16, 24, "random", 13, "cuda")
    b_all, gpp = products(v, p)
    want = before.codes(b_all, gpp, 4, S.REFIT_STEPS)
    S.REFIT_GRAPHS = False                      # the warm-up a capture needs runs the steps eagerly
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            S._codes(b_all, gpp, 4, S.REFIT_STEPS)
    torch.cuda.current_stream().wait_stream(side)
    S.REFIT_GRAPHS = True
    outer = torch.cuda.CUDAGraph()
    with torch.cuda.graph(outer):
        got = S._codes(b_all, gpp, 4, S.REFIT_STEPS)
    outer.replay()
    torch.cuda.synchronize()
    assert not S._REFIT_GRAPHS
    assert same_codes(got, want)


@card
def test_21_1_one_host_caller_a_card_the_others_run_the_steps(library):
    """The graphs and lanes of a card belong to the first host thread that uses them: two other threads coding at the
    same time on streams of their own run the steps as written, while this thread replays its graphs, and all three
    get v0.21.0's numbers; within one thread, two streams keep a graph each, never one graph's buffers."""
    kinds = ("random", "close", "random", "close")
    ins = [products(*rows_and_prototypes(30000, 16, 24, kind, 30 + i, "cuda")) for i, kind in enumerate(kinds)]
    want = [before.codes(*x, 8, S.REFIT_STEPS) for x in ins]
    S._codes(*ins[0], 8, S.REFIT_STEPS)                         # this thread now owns the card's graphs
    torch.cuda.synchronize()
    got, errors = {}, []

    def other(j):
        try:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.default_stream())
            with torch.cuda.stream(s):
                outs = [S._codes(*ins[i], 8, S.REFIT_STEPS) for i in range(4)]
            s.synchronize()
            got[j] = outs
        except Exception as exc:                                # reported below, not lost in the thread
            errors.append(exc)

    graphs_before = len(S._REFIT_GRAPHS)
    threads = [threading.Thread(target=other, args=(j,)) for j in range(2)]
    for t in threads:
        t.start()
    mine = [S._codes(*ins[i], 8, S.REFIT_STEPS) for i in range(4) for _ in range(3)]
    for t in threads:
        t.join()
    torch.cuda.synchronize()
    assert not errors, errors
    assert all(same_codes(got[j][i], want[i]) for j in range(2) for i in range(4))
    assert all(same_codes(mine[3 * i + r], want[i]) for i in range(4) for r in range(3))
    assert len(S._REFIT_GRAPHS) == graphs_before                # the other threads captured nothing
    known = set(S._REFIT_GRAPHS)
    for s in (torch.cuda.Stream(), torch.cuda.Stream()):
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            r = S._codes(*ins[1], 8, S.REFIT_STEPS)
        torch.cuda.current_stream().wait_stream(s)
        assert same_codes(r, want[1])
    new = [key for key in S._REFIT_GRAPHS if key not in known]
    assert len(new) == 2 and all(key[4][0] == "stream" for key in new) and new[0][4] != new[1][4]
