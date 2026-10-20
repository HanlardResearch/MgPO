"""C5P reward adapter for Verl.

Mirrors the Swift MuPO configuration:
token_acc*0.20 + lddt_ca*0.10 + tm_align*1.00 + format*0.00.
Structural scorers are loaded from ``DPLM2_REWARD_PLUGIN_DIR`` and all
components are returned for W&B logging by NaiveRewardManager.
"""
from __future__ import annotations

import importlib.util
import inspect
import json
import os
import re
import sys
import threading
import time
import traceback
import types
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Sequence

STRUCT_RE = re.compile(r"<protein_structure>(.*?)</protein_structure>", re.S)
DPLM2_RE = re.compile(r"<dplm2_([0-9]{4})>")
DEFAULT_WEIGHTS = {"token_acc": 0.20, "lddt_ca": 0.10, "tm_align": 1.00, "format": 0.00}


def _text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list) and value and isinstance(value[-1], dict):
        return str(value[-1].get("content", ""))
    return str(value or "")


def _ids(value: Any) -> list[int]:
    text = _text(value)
    blocks = STRUCT_RE.findall(text)
    block = blocks[-1] if blocks else text
    return [int(token) for token in DPLM2_RE.findall(block)]


def _response_ids(value: Any) -> list[int]:
    """Extract IDs only from the last complete response structure block."""
    blocks = STRUCT_RE.findall(_text(value))
    if not blocks:
        return []
    return [int(token) for token in DPLM2_RE.findall(blocks[-1])]


def _gt_ids(value: Any) -> list[int]:
    if isinstance(value, (list, tuple)):
        return [int(token) for token in value]
    return _ids(value)


def _token_acc(pred: Sequence[int], target: Sequence[int]) -> float:
    """Swift-compatible exact positional token accuracy.

    This intentionally does *not* mean set/substring overlap: token ``i`` is
    counted only when it equals target token ``i``.  Keep this scalar stable
    for reward compatibility and expose overlap diagnostics separately below.
    """
    if not target:
        return 0.0
    return float(sum(a == b for a, b in zip(pred, target)) / len(target))


def _token_match_count(pred: Sequence[int], target: Sequence[int]) -> int:
    """Number of exact positional matches used by ``_token_acc``."""
    return int(sum(a == b for a, b in zip(pred, target)))


def _token_overlap(pred: Sequence[int], target: Sequence[int]) -> float:
    """Position-independent multiset overlap, normalized by target length.

    C5/DPLM2 token IDs can be reordered while decoding to a structurally
    similar fold.  This diagnostic answers the question "did any target token
    occur in the prediction?" without inflating repeated IDs: each occurrence
    is matched at most once.
    """
    if not target:
        return 0.0
    overlap = sum((Counter(pred) & Counter(target)).values())
    return float(overlap / len(target))


def _format_score(pred: Sequence[int], target: Sequence[int]) -> float:
    if not target:
        return 0.0
    if len(pred) == len(target):
        return 1.0
    if not pred:
        return 0.0
    return max(0.0, 1.0 - abs(len(pred) - len(target)) / len(target))


def _float_env(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _weights() -> dict[str, float]:
    return {
        "token_acc": _float_env("DPLM2_REWARD_WEIGHT_TOKEN_ACC", DEFAULT_WEIGHTS["token_acc"]),
        "lddt_ca": _float_env("DPLM2_REWARD_WEIGHT_LDDT_CA", DEFAULT_WEIGHTS["lddt_ca"]),
        "tm_align": _float_env("DPLM2_REWARD_WEIGHT_TM_ALIGN", DEFAULT_WEIGHTS["tm_align"]),
        "format": _float_env("DPLM2_REWARD_WEIGHT_FORMAT", DEFAULT_WEIGHTS["format"]),
    }


def _load_module(path: Path):
    spec = importlib.util.spec_from_file_location("verl_dplm2_struct_reward", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load reward plugin: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(spec.name, module)
    spec.loader.exec_module(module)
    return module


def _env_enabled(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off", ""}


def _uncached_rotary_forward_template(self, q, k):
    """Body of esm RotaryEmbedding.forward without its length-keyed cos/sin cache (same ops, same values).

    The cache is guarded on the Python int ``_seq_len_cached``; under torch.compile that guard fails on every
    new chain length and recompiles.  Recomputing the tables keeps module ints constant, so dynamo needs no
    global switch such as ``allow_unspec_int_on_nn_module`` (which also turns openfold IPA's ``c_hidden`` into
    a SymInt and breaks ``torch.split`` inside the Ray reward worker).

    Never called directly: _uncache_rotary_embeddings rebinds this code object onto the rotary module, so
    ``torch`` and ``apply_rotary_pos_emb`` below resolve in that module's globals, not in this file's.
    """
    positions = torch.arange(k.shape[-2], device=k.device).type_as(self.inv_freq)  # noqa: F821
    freqs = torch.einsum("i,j->ij", positions, self.inv_freq)  # noqa: F821
    emb = torch.cat((freqs, freqs), dim=-1).to(k.device)  # noqa: F821
    cos = emb.cos()[None, :, :]
    sin = emb.sin()[None, :, :]
    return apply_rotary_pos_emb(q, cos, sin), apply_rotary_pos_emb(k, cos, sin)  # noqa: F821


def _make_uncached_rotary_forward(module):
    """Build the replacement forward inside ``module``'s namespace.

    verl loads this reward file by path as ``custom_module_<hash>`` and never registers it in sys.modules
    (verl/utils/import_utils.py).  Dynamo imports the defining module of every function it inlines, so a
    function defined here fails to compile with "No module named custom_module_...".  Running the body in the
    rotary module's globals keeps the traced function inside a normally importable module.
    """
    missing = [name for name in ("torch", "apply_rotary_pos_emb") if name not in vars(module)]
    if missing:
        raise RuntimeError(f"rotary module {module.__name__} lacks {missing}")
    forward = types.FunctionType(_uncached_rotary_forward_template.__code__, vars(module), "forward")
    forward.__doc__ = _uncached_rotary_forward_template.__doc__
    forward._verl_uncached_rotary = True
    return forward


def _uncache_rotary_embeddings(root) -> list[str]:
    """Swap forward on every esm-style rotary embedding class used under ``root``; returns the class names."""
    patched = []
    for submodule in root.modules():
        cls = type(submodule)
        if getattr(cls.forward, "_verl_uncached_rotary", False):
            continue
        if not (hasattr(submodule, "_seq_len_cached") and hasattr(submodule, "inv_freq")):
            continue
        module = inspect.getmodule(cls)
        if module is None:
            raise RuntimeError(f"cannot locate the module of rotary embedding {cls.__qualname__}")
        cls.forward = _make_uncached_rotary_forward(module)
        patched.append(f"{cls.__module__}.{cls.__qualname__}")
    return patched


def _compile_with_eager_fallback(eager_fn, compile_fn, label):
    """Call the compiled function; on the first exception log it and use ``eager_fn`` from then on.

    The DPLM2 plugin turns any decode exception into reward 0 without logging, so a compile failure
    must never reach it.
    """
    compiled_fn = compile_fn(eager_fn)
    state = {"failed": False}

    def call(*args, **kwargs):
        if state["failed"]:
            return eager_fn(*args, **kwargs)
        try:
            return compiled_fn(*args, **kwargs)
        except Exception:
            state["failed"] = True
            print(
                f"[dplm2_reward] compiled {label} failed; falling back to eager decoding for this worker\n"
                f"{traceback.format_exc()}",
                file=sys.stderr,
                flush=True,
            )
            return eager_fn(*args, **kwargs)

    call.compile_failed = lambda: state["failed"]
    return call


def _compile_shared_decoder(module) -> None:
    """Route the plugin's shared DPLM2 decoder through torch.compile when DPLM2_DECODE_COMPILE is set.

    One batch=1 decode launches ~5000 small CUDA kernels, so eager decoding is bound by kernel dispatch
    rather than GPU compute; compiling fuses them without batching and lowers peak memory.  Chain lengths
    vary per sample: compile with dynamic shapes and drop the rotary length cache (see
    _uncached_rotary_forward) so new lengths do not recompile.  Compiled kernels do not reproduce eager
    floating point bit for bit (TM-score within ~2e-4), hence opt-in.
    """
    if not _env_enabled("DPLM2_DECODE_COMPILE", False):
        return
    shared_decoder = getattr(module, "_shared_decoder", None)
    if shared_decoder is None or getattr(shared_decoder, "_verl_compiles_detokenize", False):
        return
    import torch
    import torch._inductor.config

    # Every reward worker compiles once at its first scoring call; bound the compile subprocesses so eight
    # workers on one pod do not each fan out to the host core count.
    torch._inductor.config.compile_threads = max(1, int(os.environ.get("DPLM2_DECODE_COMPILE_THREADS", "4")))

    def compile_dynamic(fn):
        return torch.compile(fn, dynamic=True)

    def compiled_shared_decoder(tok_path):
        decoder = shared_decoder(tok_path)
        if not getattr(decoder, "_verl_detokenize_compiled", False):
            patched = _uncache_rotary_embeddings(decoder.tok)
            # log the module name: verl loads this file by path, and which copy runs decides whether dynamo
            # can import the traced function's module (see _make_uncached_rotary_forward)
            print(f"[dplm2_reward] ({__name__}) compiling DPLM2 detokenize; uncached rotary: {patched}",
                  file=sys.stderr, flush=True)
            decoder.tok.detokenize = _compile_with_eager_fallback(
                decoder.tok.detokenize, compile_dynamic, "DPLM2 detokenize"
            )
            decoder._verl_detokenize_compiled = True
        return decoder

    compiled_shared_decoder._verl_compiles_detokenize = True
    module._shared_decoder = compiled_shared_decoder


class _StructuralScorers:
    def _decode_request(self):
        # Older plugins remain compatible; the matching candidate decoder enables
        # request-level release for predictions AND scalar reference decodes.
        decoder_fn = getattr(self.lddt, "_decoder", None)
        if not callable(decoder_fn):
            return nullcontext()
        decoder = decoder_fn()
        scope = getattr(decoder, "defer_cache_release", None)
        return scope() if callable(scope) else nullcontext()

    def __init__(self) -> None:
        root = Path(os.environ.get(
            "DPLM2_REWARD_PLUGIN_DIR",
            "/mnt/shared-storage-user/ai4sreason/zhanghan2/test_esm/dplm/rest",
        ))
        self.available = False
        self.error = ""
        self.lddt: Callable[..., Any] | None = None
        self.tm_align: Callable[..., Any] | None = None
        # Verl's reward loop dispatches samples concurrently through a thread
        # executor.  Swift calls each ORM on a batch from one rank.  The DPLM2
        # CUDA decoder is shared but is not documented as thread-safe, so guard
        # decode/scoring to prevent concurrent mutation of one decoder object.
        self._score_lock = threading.RLock()
        self._module = None
        # Stage timings of the most recent score_batch (seconds); see
        # DPLM2_STAGE_TIMING below.  Empty for plugins without STAGE_TIMES.
        self.last_timing: dict[str, float] = {}
        try:
            plugin_path = root / "dplm2_lddt_reward.py"
            if not plugin_path.is_file():
                raise FileNotFoundError(f"DPLM2 reward plugin not found: {plugin_path}")
            tokenizer = os.environ.get("STRUCT_TOKENIZER")
            if not tokenizer or not Path(tokenizer).exists():
                raise FileNotFoundError(
                    f"STRUCT_TOKENIZER is missing or does not exist: {tokenizer!r}"
                )
            tmalign = os.environ.get("TMALIGN_BIN")
            if not tmalign or not Path(tmalign).is_file() or not os.access(tmalign, os.X_OK):
                raise FileNotFoundError(
                    f"TMALIGN_BIN is missing or not executable: {tmalign!r}"
                )
            module = _load_module(plugin_path)
            _compile_shared_decoder(module)
            self._module = module
            self.lddt = module.DPLM2LddtCA()
            self.tm_align = module.DPLM2TMAlign()
            # Constructing the ORM alone is lazy: the decoder is normally
            # built only on the first sampled structure.  Force construction
            # before training when requested so a broken CUDA/tokenizer
            # environment fails at startup instead of producing zero scores.
            if _env_enabled("DPLM2_REWARD_EAGER_INIT", True):
                decoder_fn = getattr(self.lddt, "_decoder", None)
                if callable(decoder_fn):
                    decoder_fn()
            self.available = True
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            if os.environ.get("DPLM2_ALLOW_STRUCTURAL_REWARD_FALLBACK", "0") != "1":
                raise RuntimeError(
                    "Swift-compatible structural reward is unavailable; refusing token-only training: "
                    f"{self.error}"
                ) from exc
            print(f"[dplm2_reward] structural scorers unavailable: {self.error}", file=sys.stderr)

    def score(self, completion: str, target: str, extra: dict[str, Any]) -> tuple[float, float, float]:
        lddt, tm_align, available = self.score_batch([completion], [target], [extra])
        return lddt[0], tm_align[0], available

    def score_batch(
        self, completions: Sequence[str], targets: Sequence[str], extras: Sequence[dict[str, Any]],
        skip_tmalign: bool = False,
    ) -> tuple[list[float], list[float], float]:
        if not self.available or self.lddt is None or self.tm_align is None:
            zeros = [0.0] * len(completions)
            return zeros, zeros.copy(), 0.0
        kwargs = {
            "seq": [str(extra.get("seq", "")) for extra in extras],
            "sample_id": [extra.get("sample_id") or extra.get("uid") for extra in extras],
            "solution": list(targets),
            "messages": [[] for _ in completions],
            "meta": [extra.get("meta", {}) for extra in extras],
        }
        # Scorers built without __init__ (tests, older pickles) have no plugin module recorded.
        module = getattr(self, "_module", None)
        stage_times = getattr(module, "STAGE_TIMES", None)
        fused = getattr(module, "score_lddt_tm", None)
        use_fused = callable(fused) and _env_enabled("DPLM2_FUSED_STRUCT", False)
        # STAGE_TIMES is module-global: reset and copy it under the same lock that serialises scoring.
        with self._score_lock:
            if stage_times is not None:
                stage_times.clear()
            t_start = time.perf_counter()
            with self._decode_request():
                structural_ok = True
                scored = False
                if use_fused and not skip_tmalign:
                    # One prep pass, chunked decode, TM-align overlapped with decode.
                    try:
                        lddt_raw, tm_raw = fused(self.lddt, self.tm_align, list(completions), **kwargs)
                        lddt = [float(value) for value in lddt_raw]
                        tm_align = [float(value) for value in tm_raw]
                        scored = True
                    except Exception as exc:
                        print(f"[dplm2_reward] fused structural failure: {type(exc).__name__}: {exc}",
                              file=sys.stderr)
                        if _env_enabled("DPLM2_FAIL_ON_STRUCTURAL_ERROR", True):
                            raise RuntimeError(
                                "DPLM2 structural scoring failed; refusing to record an invalid zero reward"
                            ) from exc
                        # Fail-open: rescore with the two-pass path so a failure on one metric only
                        # zeroes that metric, exactly as without the fused path.
                        use_fused = False
                if not scored:
                    try:
                        lddt = [float(value) for value in self.lddt(list(completions), **kwargs)]
                    except Exception as exc:
                        print(f"[dplm2_reward] lddt failure: {type(exc).__name__}: {exc}", file=sys.stderr)
                        if _env_enabled("DPLM2_FAIL_ON_STRUCTURAL_ERROR", True):
                            raise RuntimeError(
                                "DPLM2 lddt_ca scoring failed; refusing to record an invalid zero reward"
                            ) from exc
                        structural_ok = False
                        lddt = [0.0] * len(completions)
                    if skip_tmalign:
                        # Cheap evolution surrogate: skip the external TMalign subprocess entirely.
                        tm_align = [0.0] * len(completions)
                    else:
                        try:
                            tm_align = [float(value) for value in self.tm_align(list(completions), **kwargs)]
                        except Exception as exc:
                            print(f"[dplm2_reward] tm_align failure: {type(exc).__name__}: {exc}", file=sys.stderr)
                            if _env_enabled("DPLM2_FAIL_ON_STRUCTURAL_ERROR", True):
                                raise RuntimeError(
                                    "DPLM2 TM-align scoring failed; refusing to record an invalid zero reward"
                                ) from exc
                            structural_ok = False
                            tm_align = [0.0] * len(completions)
                t_scored = time.perf_counter()
            # Leaving _decode_request() returns cached CUDA blocks; time it separately.
            t_end = time.perf_counter()
            timing = dict(stage_times or {})
        timing.update({"mode": 1.0 if use_fused else 0.0, "rows_in": float(len(completions)),
                       "structural_s": t_scored - t_start, "release_s": t_end - t_scored})
        self.last_timing = timing
        if _env_enabled("DPLM2_STAGE_TIMING", False):
            print("[dplm2_timing] " + json.dumps({k: round(v, 4) for k, v in timing.items()}), flush=True)
        # Fallback mode is explicitly diagnostic; make it visible to the
        # reward metrics instead of claiming structural scores are valid.
        return lddt, tm_align, float(structural_ok)

    def local_lddt_batch(
        self, completions: Sequence[str], targets: Sequence[str], extras: Sequence[dict[str, Any]]
    ) -> list[list[float] | None]:
        """Return per-residue local lDDT-CA arrays when supported."""
        if not self.available or self.lddt is None:
            return [None] * len(completions)
        local_fn = getattr(self.lddt, "local_lddt_ca_batch", None)
        if local_fn is None:
            return [None] * len(completions)
        kwargs = {
            "seq": [str(extra.get("seq", "")) for extra in extras],
            "sample_id": [extra.get("sample_id") or extra.get("uid") for extra in extras],
            "solution": list(targets),
            "messages": [[] for _ in completions],
            "meta": [extra.get("meta", {}) for extra in extras],
        }
        with self._score_lock, self._decode_request():
            try:
                return local_fn(list(completions), **kwargs)
            except Exception as exc:
                print(f"[dplm2_reward] local lddt failure: {type(exc).__name__}: {exc}", file=sys.stderr)
                if _env_enabled("DPLM2_FAIL_ON_STRUCTURAL_ERROR", True):
                    raise RuntimeError("DPLM2 local lddt_ca scoring failed") from exc
                return [None] * len(completions)


_STRUCTURAL = None
_STRUCTURAL_INIT_LOCK = threading.Lock()


def compute_local_lddt_ca_batch(solution_str, ground_truth, extra_info=None):
    """Public extension point returning one local-lDDT array per sample."""
    global _STRUCTURAL
    if _STRUCTURAL is None:
        with _STRUCTURAL_INIT_LOCK:
            if _STRUCTURAL is None:
                _STRUCTURAL = _StructuralScorers()
    completions = [_text(value) for value in solution_str]
    targets = [_text(value) for value in ground_truth]
    extras = [dict(value or {}) for value in (extra_info or [{} for _ in completions])]
    return _STRUCTURAL.local_lddt_batch(completions, targets, extras)


def compute_score_batch(data_source, solution_str, ground_truth, extra_info=None):
    """Vectorized Swift-compatible reward used by Verl reward actors."""
    del data_source
    if len(solution_str) != len(ground_truth):
        raise ValueError(
            f"batched reward length mismatch: {len(solution_str)} completions vs {len(ground_truth)} targets"
        )
    if extra_info is not None and len(extra_info) != len(solution_str):
        raise ValueError(
            f"batched reward length mismatch: {len(extra_info)} metadata rows vs {len(solution_str)} completions"
        )
    global _STRUCTURAL
    if _STRUCTURAL is None:
        with _STRUCTURAL_INIT_LOCK:
            if _STRUCTURAL is None:
                _STRUCTURAL = _StructuralScorers()
    completions = [_text(value) for value in solution_str]
    targets_text = [_text(value) for value in ground_truth]
    extras = [dict(value or {}) for value in (extra_info or [{} for _ in completions])]
    skip_tmalign = bool(extras[0].get("_skip_tmalign")) if extras else False
    # Responses must contain a complete C5/C5P structure block.  ``gts`` may
    # be a raw token string, so it keeps _gt_ids' raw-string fallback.
    predictions = [_response_ids(value) for value in completions]
    targets = [_gt_ids(value) for value in ground_truth]
    response_block_counts = [len(STRUCT_RE.findall(value)) for value in completions]
    length_matches = [bool(target and len(pred) == len(target)) for pred, target in zip(predictions, targets)]
    token_accs = [_token_acc(pred, target) for pred, target in zip(predictions, targets)]
    token_match_counts = [_token_match_count(pred, target) for pred, target in zip(predictions, targets)]
    token_overlaps = [_token_overlap(pred, target) for pred, target in zip(predictions, targets)]
    format_scores = [_format_score(pred, target) for pred, target in zip(predictions, targets)]
    lddt_values, tm_values, structural_available = _STRUCTURAL.score_batch(
        completions, targets_text, extras, skip_tmalign=skip_tmalign)
    weights = _weights()
    results = []
    for pred, target, token_acc, token_match_count, token_overlap, format_score, lddt_ca, tm_align, length_match, block_count in zip(
        predictions,
        targets,
        token_accs,
        token_match_counts,
        token_overlaps,
        format_scores,
        lddt_values,
        tm_values,
        length_matches,
        response_block_counts,
    ):
        weighted_total = (
            weights["token_acc"] * token_acc
            + weights["lddt_ca"] * lddt_ca
            + weights["tm_align"] * tm_align
            + weights["format"] * format_score
        )
        results.append({
            "score": float(weighted_total),
            "weighted_total": float(weighted_total),
            "token_acc": float(token_acc),
            "token_match_count": float(token_match_count),
            "token_overlap": float(token_overlap),
            "lddt_ca": float(lddt_ca),
            "tm_align": float(tm_align),
            "format": float(format_score),
            "reward_weight_token_acc": weights["token_acc"],
            "reward_weight_lddt_ca": weights["lddt_ca"],
            "reward_weight_tm_align": weights["tm_align"],
            "reward_weight_format": weights["format"],
            "structural_reward_available": float(structural_available),
            "fullres_length_match": float(length_match),
            "structural_score_attempted": float(structural_available and length_match),
            "tm_align_zero": float(structural_available and length_match and tm_align == 0.0),
            "pred_token_count": float(len(pred)),
            "target_token_count": float(len(target)),
            "response_structure_block_count": float(block_count),
            "response_has_complete_structure": float(block_count > 0),
            # This is a diagnostic, never part of the weighted reward.  It
            # catches the exact situation where positional token accuracy is
            # zero but a structural scorer still finds a meaningful fold.
            "token_acc_zero_structural_positive": float(
                structural_available
                and length_match
                and token_acc == 0.0
                and (lddt_ca > 0.0 or tm_align > 0.0)
            ),
        })
    return results


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    """Return one weighted reward while sharing the vectorized implementation."""
    return compute_score_batch([data_source], [solution_str], [ground_truth], [extra_info or {}])[0]


compute_score.compute_batch = compute_score_batch
