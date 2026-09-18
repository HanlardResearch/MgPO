"""DPLM2_DECODE_COMPILE wiring in examples/mupo/dplm2_reward.py (no GPU, torch.compile stubbed)."""
import importlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
import torch._dynamo
import torch._inductor.config

REWARD_PATH = Path(__file__).resolve().parents[3] / "examples" / "mupo" / "dplm2_reward.py"


@pytest.fixture(scope="module")
def reward_module():
    # verl loads the reward file by path under a name it never registers in sys.modules; mimic that, because
    # dynamo imports the defining module of any function it traces (see _make_uncached_rotary_forward)
    spec = importlib.util.spec_from_file_location("custom_module_under_test", REWARD_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert "custom_module_under_test" not in sys.modules
    return module


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(x, cos, sin):
    cos = cos[:, : x.shape[-2], :]
    sin = sin[:, : x.shape[-2], :]
    return (x * cos) + (rotate_half(x) * sin)


class CachedRotary(torch.nn.Module):
    """Copy of fair-esm RotaryEmbedding (esm/rotary_embedding.py), including its length-keyed cache."""

    def __init__(self, dim):
        super().__init__()
        self.register_buffer("inv_freq", 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim)))
        self._seq_len_cached = None
        self._cos_cached = None
        self._sin_cached = None

    def _update_cos_sin_tables(self, x, seq_dimension=1):
        seq_len = x.shape[seq_dimension]
        if seq_len != self._seq_len_cached or self._cos_cached.device != x.device:
            self._seq_len_cached = seq_len
            t = torch.arange(x.shape[seq_dimension], device=x.device).type_as(self.inv_freq)
            freqs = torch.einsum("i,j->ij", t, self.inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1).to(x.device)
            self._cos_cached = emb.cos()[None, :, :]
            self._sin_cached = emb.sin()[None, :, :]
        return self._cos_cached, self._sin_cached

    def forward(self, q, k):
        self._cos_cached, self._sin_cached = self._update_cos_sin_tables(k, seq_dimension=-2)
        return (
            apply_rotary_pos_emb(q, self._cos_cached, self._sin_cached),
            apply_rotary_pos_emb(k, self._cos_cached, self._sin_cached),
        )


class FakeStructTokenizer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = torch.nn.ModuleDict({"rot_emb": CachedRotary(8)})

    def detokenize(self, struct_tokens, res_mask=None):
        return {"atom37_positions": struct_tokens}


def fake_plugin():
    decoders = {}

    def shared_decoder(tok_path):
        if tok_path not in decoders:
            decoders[tok_path] = SimpleNamespace(tok=FakeStructTokenizer())
        return decoders[tok_path]

    return SimpleNamespace(_shared_decoder=shared_decoder), decoders


@pytest.fixture
def compile_calls(monkeypatch):
    calls = []

    def fake_compile(fn, **kwargs):
        calls.append(kwargs)

        def compiled(*args, **kw):
            return fn(*args, **kw)

        return compiled

    monkeypatch.setattr(torch, "compile", fake_compile)
    monkeypatch.setattr(torch._inductor.config, "compile_threads", torch._inductor.config.compile_threads)
    # the class-level rotary patch must not leak into other tests
    monkeypatch.setattr(CachedRotary, "forward", CachedRotary.forward)
    return calls


def is_uncached(cls):
    return getattr(cls.forward, "_verl_uncached_rotary", False)


def test_disabled_by_default_leaves_plugin_untouched(reward_module, compile_calls, monkeypatch):
    monkeypatch.delenv("DPLM2_DECODE_COMPILE", raising=False)
    plugin, _ = fake_plugin()
    original = plugin._shared_decoder
    reward_module._compile_shared_decoder(plugin)
    assert plugin._shared_decoder is original
    decoder = plugin._shared_decoder("tok")
    assert decoder.tok.detokenize.__func__ is FakeStructTokenizer.detokenize
    assert not is_uncached(CachedRotary)
    assert compile_calls == []


@pytest.mark.parametrize("value", ["0", "false", "off"])
def test_explicit_off_values(reward_module, compile_calls, monkeypatch, value):
    monkeypatch.setenv("DPLM2_DECODE_COMPILE", value)
    plugin, _ = fake_plugin()
    original = plugin._shared_decoder
    reward_module._compile_shared_decoder(plugin)
    assert plugin._shared_decoder is original
    assert compile_calls == []


def test_enabled_compiles_each_decoder_once_without_global_dynamo_switches(reward_module, compile_calls, monkeypatch):
    monkeypatch.setenv("DPLM2_DECODE_COMPILE", "1")
    monkeypatch.setenv("DPLM2_DECODE_COMPILE_THREADS", "3")
    unspec_before = getattr(torch._dynamo.config, "allow_unspec_int_on_nn_module", None)
    plugin, decoders = fake_plugin()
    reward_module._compile_shared_decoder(plugin)

    first = plugin._shared_decoder("tok")
    again = plugin._shared_decoder("tok")
    assert first is again is decoders["tok"]
    assert compile_calls == [{"dynamic": True}]
    assert is_uncached(CachedRotary)
    out = first.tok.detokenize(torch.ones(1, 5), res_mask=torch.ones(1, 5))
    assert torch.equal(out["atom37_positions"], torch.ones(1, 5))

    plugin._shared_decoder("other-tok")
    assert len(compile_calls) == 2
    assert torch._inductor.config.compile_threads == 3
    # a global allow_unspec_int_on_nn_module=True breaks openfold IPA's torch.split(kv, self.c_hidden)
    assert getattr(torch._dynamo.config, "allow_unspec_int_on_nn_module", None) == unspec_before


def test_wrapping_twice_does_not_stack(reward_module, compile_calls, monkeypatch):
    monkeypatch.setenv("DPLM2_DECODE_COMPILE", "1")
    plugin, _ = fake_plugin()
    reward_module._compile_shared_decoder(plugin)
    wrapped = plugin._shared_decoder
    reward_module._compile_shared_decoder(plugin)
    assert plugin._shared_decoder is wrapped
    plugin._shared_decoder("tok")
    assert len(compile_calls) == 1


def test_patched_forward_lives_in_an_importable_module(reward_module, monkeypatch):
    """The production failure: dynamo could not import the by-path reward module of the traced function."""
    monkeypatch.setattr(CachedRotary, "forward", CachedRotary.forward)
    reward_module._uncache_rotary_embeddings(torch.nn.Sequential(CachedRotary(8)))
    forward = CachedRotary.forward
    assert forward.__globals__ is vars(sys.modules[CachedRotary.__module__])
    assert forward.__module__ == CachedRotary.__module__ != reward_module.__name__
    assert importlib.import_module(forward.__module__) is sys.modules[CachedRotary.__module__]


def test_rotary_module_without_helpers_is_rejected(reward_module):
    class Bare(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("inv_freq", torch.ones(4))
            self._seq_len_cached = None

    stub = ModuleType("rotary_stub_without_helpers")
    Bare.__module__ = stub.__name__
    sys.modules[stub.__name__] = stub
    try:
        with pytest.raises(RuntimeError, match="lacks"):
            reward_module._uncache_rotary_embeddings(torch.nn.Sequential(Bare()))
    finally:
        del sys.modules[stub.__name__]


def test_uncached_rotary_matches_cached_forward_bit_for_bit(reward_module, monkeypatch):
    monkeypatch.setattr(CachedRotary, "forward", CachedRotary.forward)
    torch.manual_seed(0)
    cached = CachedRotary(16)
    uncached = CachedRotary(16)
    assert reward_module._uncache_rotary_embeddings(torch.nn.Sequential(uncached)) == [
        f"{CachedRotary.__module__}.CachedRotary"
    ]
    # the swap is per class, so `cached` now has the new forward too; build the reference from the
    # original cached table method instead
    for length in (7, 33, 7, 120):
        q = torch.randn(2, 4, length, 16)
        k = torch.randn(2, 4, length, 16)
        expected = (apply_rotary_pos_emb(q, *cached._update_cos_sin_tables(k, seq_dimension=-2)),
                    apply_rotary_pos_emb(k, *cached._update_cos_sin_tables(k, seq_dimension=-2)))
        got = uncached(q, k)
        assert torch.equal(got[0], expected[0]) and torch.equal(got[1], expected[1])
    assert reward_module._uncache_rotary_embeddings(torch.nn.Sequential(uncached)) == []


def test_real_esm_rotary_matches_if_installed(reward_module, monkeypatch):
    esm_rotary = pytest.importorskip("esm.rotary_embedding")
    cls = esm_rotary.RotaryEmbedding
    reference = cls(32)
    candidate = cls(32)
    q = torch.randn(1, 2, 57, 32)
    k = torch.randn(1, 2, 57, 32)
    expected = reference(q, k)
    monkeypatch.setattr(cls, "forward", cls.forward)
    assert reward_module._uncache_rotary_embeddings(candidate) == ["esm.rotary_embedding.RotaryEmbedding"]
    got = candidate(q, k)
    assert torch.equal(got[0], expected[0]) and torch.equal(got[1], expected[1])


def test_compile_failure_falls_back_to_eager_once_and_logs(reward_module, capsys):
    eager_calls, compiled_calls = [], []

    def eager(x):
        eager_calls.append(x)
        return x + 1

    def broken_compile(fn):
        def compiled(x):
            compiled_calls.append(x)
            raise TypeError("object of type 'SymInt' has no len()")

        return compiled

    call = reward_module._compile_with_eager_fallback(eager, broken_compile, "unit")
    assert call(1) == 2
    assert call(2) == 3
    assert compiled_calls == [1]
    assert eager_calls == [1, 2]
    assert call.compile_failed()
    err = capsys.readouterr().err
    assert err.count("compiled unit failed") == 1
    assert "SymInt" in err
