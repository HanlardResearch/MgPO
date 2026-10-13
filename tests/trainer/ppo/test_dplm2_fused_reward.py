"""CPU checks of the fused structural reward (DPLM2_FUSED_STRUCT=1) and the GPU lDDT kernel.

* ``lddt_ca_torch_batch`` (float64; run on the CPU device here) equals numpy ``lddt_ca`` bitwise.
* ``_iter_decode_atom37_batch`` serves a warm cache as one group without decoding.
* ``score_lddt_tm`` (lDDT on "cpu" and on the torch path) equals the two-pass ``DPLM2LddtCA`` +
  ``DPLM2TMAlign`` bitwise, with the same decode calls, including invalid rows (bad ground truth, length
  mismatch, unparsable completion), cache hits and chunking.

A fake decoder and a deterministic fake TM-align replace the CUDA decoder and the TMalign binary;
scheduling and bookkeeping are what is under test.
"""

import os
import sys
import time
import types
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "examples/mupo/dplm2_plugins"))
os.environ.setdefault("STRUCT_TOKENIZER", "/fake/tok")
import torch  # noqa: E402

swift = types.ModuleType("swift")
rewards = types.ModuleType("swift.rewards")


class _ORM:
    def __init__(self, args=None, **kwargs):
        pass


rewards.ORM, rewards.orms = _ORM, {}
swift.rewards = rewards
sys.modules.setdefault("swift", swift)
sys.modules.setdefault("swift.rewards", rewards)
import dplm2_decode_score as dscore  # noqa: E402
import dplm2_lddt_reward as plugin  # noqa: E402


@pytest.fixture(autouse=True)
def decode_settings(monkeypatch):
    monkeypatch.setenv("STRUCT_TOKENIZER", "/fake/tok")
    monkeypatch.setenv("DPLM2_DECODE_BATCH_SIZE", "4")
    monkeypatch.setenv("DPLM2_DECODE_MAX_PAIR_TOKENS", str(4 * 30 * 30))  # L>30 -> fewer rows per chunk
    monkeypatch.setenv("DPLM2_DECODE_CACHE_SIZE", "1024")
    monkeypatch.setenv("DPLM2_TMALIGN_WORKERS", "4")
    monkeypatch.delenv("DPLM2_LDDT_DEVICE", raising=False)


def walk(rng, length):
    steps = rng.normal(size=(length, 3))
    steps /= np.linalg.norm(steps, axis=1, keepdims=True)
    return np.cumsum(steps * 3.8, axis=0)


class FakeDecoder:
    device = torch.device("cpu")

    def __init__(self):
        self.calls = []

    def _coords(self, ids):
        rng = np.random.default_rng(abs(hash(tuple(ids))) % (2**32))
        length = len(ids)
        pos = np.zeros((length, 37, 3), np.float32)
        pos[:, 1, :] = walk(rng, length).astype(np.float32)
        return pos, np.ones((length, 37), bool)

    def decode_atom37(self, token_ids, aa):
        self.calls.append((1, len(token_ids)))
        return self._coords(token_ids)

    def decode_atom37_batch(self, token_ids_list, aa_list):
        self.calls.append((len(token_ids_list), len(token_ids_list[0])))
        return [self._coords(ids) for ids in token_ids_list]

    def defer_cache_release(self):
        return nullcontext()


def install():
    plugin._SHARED_DECODE_CACHE.clear()
    plugin._SHARED_DECODERS.clear()
    decoder = FakeDecoder()
    plugin._SHARED_DECODERS["/fake/tok"] = decoder
    return decoder


@pytest.fixture(autouse=True)
def fake_tm_align(monkeypatch):
    def fake_tm(self, pred37, ref37, seq, ref_key):
        time.sleep(0.002)  # force real thread interleaving
        return dscore.tm_score_ca(pred37[:, 1, :], ref37[:, 1, :])

    monkeypatch.setattr(plugin._DPLM2StructReward, "_tm_align_score", fake_tm)


def tokens(ids):
    return "".join(f"A<dplm2_{t:04d}>" for t in ids)


def make_batch(rng, n_prompts=12):
    comps, seqs, sids, sols = [], [], [], []
    for p in range(n_prompts):
        length = int(rng.choice([2, 7, 25, 25, 31, 48, 60]))
        aa = "A" * length
        gt = rng.integers(0, 8192, size=length).tolist()
        for k in range(6):
            ids = list(gt)
            for _ in range(int(rng.integers(0, 4))):
                ids[int(rng.integers(0, length))] = int(rng.integers(0, 8192))
            text = f"<protein_structure>{tokens(ids)}</protein_structure>"
            if k == 1:
                text = comps[-1]  # duplicate -> cache hit
            if k == 2 and p % 3 == 0:
                text = f"<protein_structure>{tokens(ids[:-1])}</protein_structure>"  # length mismatch
            if k == 3 and p % 4 == 0:
                text = "no structure here"  # unparsable -> 0
            comps.append(text)
            seqs.append(aa)
            sids.append(f"s{p}")
            sols.append(tokens(gt) if p != 5 else tokens(gt[:-1]))  # prompt 5: bad GT -> no reference
    return comps, dict(seq=seqs, sample_id=sids, solution=sols, messages=[[] for _ in comps], meta=[{} for _ in comps])


def test_lddt_torch_matches_numpy_bitwise():
    rng = np.random.default_rng(0)
    for length in (1, 2, 3, 17, 64, 250, 400):
        refs = [walk(rng, length) for _ in range(3)]
        preds = [r + rng.normal(scale=s, size=r.shape) for r, s in zip(refs, (0.3, 1.5, 4.0), strict=True)]
        preds = [p.astype(np.float32) for p in preds]
        refs = [r.astype(np.float32) for r in refs]
        got = dscore.lddt_ca_torch_batch(preds, refs, torch.device("cpu"))
        want = [dscore.lddt_ca(p, r) for p, r in zip(preds, refs, strict=True)]
        assert got == want, (length, got, want)
    far = [np.arange(30, dtype=np.float32)[:, None] * np.array([[20.0, 0, 0]], np.float32)]
    assert dscore.lddt_ca_torch_batch(far, far, torch.device("cpu")) == [dscore.lddt_ca(far[0], far[0])] == [0.0]


def test_warm_cache_is_one_group_without_decoding():
    rng = np.random.default_rng(1)
    lists, aas = [], []
    for _ in range(40):
        length = int(rng.choice([5, 25, 31, 60]))
        lists.append(rng.integers(0, 8192, size=length).tolist())
        aas.append("A" * length)
    lists += lists[:7]
    aas += aas[:7]
    decoder = install()
    cold = plugin._shared_decode_atom37_batch("/fake/tok", lists, aas)
    calls = len(decoder.calls)
    assert calls > 0
    groups = list(plugin._iter_decode_atom37_batch("/fake/tok", lists, aas))
    assert len(groups) == 1 and len(groups[0]) == len(lists) and len(decoder.calls) == calls
    for index, (pos, mask) in groups[0]:
        assert np.array_equal(pos, cold[index][0]) and np.array_equal(mask, cold[index][1])


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_fused_matches_two_pass(monkeypatch, device):
    rng = np.random.default_rng(2)
    comps, kwargs = make_batch(rng)
    reference_decoder = install()
    plugin.STAGE_TIMES.clear()
    want_lddt = plugin.DPLM2LddtCA()(list(comps), **kwargs)
    want_tm = plugin.DPLM2TMAlign()(list(comps), **kwargs)
    assert "lddt_ca.decode" in plugin.STAGE_TIMES and "tm_align.score" in plugin.STAGE_TIMES
    assert any(v != 0.0 for v in want_lddt) and any(v == 0.0 for v in want_lddt)
    reference_calls = list(reference_decoder.calls)

    # "gpu" runs the torch kernel on the decoder's device, which is the CPU here.
    monkeypatch.setenv("DPLM2_LDDT_DEVICE", device)
    decoder = install()
    plugin.STAGE_TIMES.clear()
    got_lddt, got_tm = plugin.score_lddt_tm(plugin.DPLM2LddtCA(), plugin.DPLM2TMAlign(), list(comps), **kwargs)
    assert decoder.calls == reference_calls
    assert got_lddt == [float(x) for x in want_lddt]
    assert got_tm == [float(x) for x in want_tm]
    stages = plugin.STAGE_TIMES
    for key in ("fused.prep", "fused.decode", "fused.lddt", "fused.tm_wait", "fused.tm_cpu_sum", "fused.total"):
        assert key in stages, key
    assert stages["fused.lddt_gpu"] == (1.0 if device == "gpu" else 0.0)
    assert stages["fused.lddt_gpu_fallbacks"] == 0.0


def load_adapter():
    import importlib.util

    spec = importlib.util.spec_from_file_location("fused_test_reward", ROOT / "examples/mupo/dplm2_reward.py")
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    return adapter


def failing_scorer(adapter):
    import threading

    def fused(*args, **kwargs):
        raise RuntimeError("injected fused failure")

    def tm_align(*args, **kwargs):
        raise RuntimeError("injected TM-align failure")

    scorer = object.__new__(adapter._StructuralScorers)
    scorer.available, scorer._score_lock = True, threading.RLock()
    scorer._module = types.SimpleNamespace(STAGE_TIMES={}, score_lddt_tm=fused)
    scorer.lddt = lambda *args, **kwargs: [0.5]
    scorer.tm_align = tm_align
    return scorer


def test_fused_failure_fails_closed_by_default(monkeypatch):
    monkeypatch.setenv("DPLM2_FUSED_STRUCT", "1")
    monkeypatch.delenv("DPLM2_FAIL_ON_STRUCTURAL_ERROR", raising=False)
    adapter = load_adapter()
    with pytest.raises(RuntimeError, match="refusing to record"):
        failing_scorer(adapter).score_batch(["a"], ["b"], [{}])


def test_fused_failure_fail_open_keeps_the_two_pass_semantics(monkeypatch):
    """A failure on one metric zeroes only that metric, as on the two-pass path."""
    adapter = load_adapter()
    monkeypatch.setenv("DPLM2_FAIL_ON_STRUCTURAL_ERROR", "0")
    monkeypatch.setenv("DPLM2_FUSED_STRUCT", "0")
    two_pass = failing_scorer(adapter).score_batch(["a"], ["b"], [{}])
    monkeypatch.setenv("DPLM2_FUSED_STRUCT", "1")
    fused = failing_scorer(adapter).score_batch(["a"], ["b"], [{}])
    assert two_pass == fused == ([0.5], [0.0], 0.0)
