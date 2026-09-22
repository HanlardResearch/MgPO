"""GRPO reward plugin: DPLM2 decoded lDDT-CA (the structural reward).

Register via:
  --external_plugins dplm/rest/dplm2_lddt_reward.py
  --reward_funcs dplm2_lddt

External TM-align reward:
  --reward_funcs dplm2_tm_align

In-process decode-in-ORM (no HTTP service): each completion's full-resolution C5
block is decoded to 3D by the DPLM2 LFQ decoder and scored by superposition-free
lDDT-CA against a per-sample reference. Validated: decoder loads in ~5.5s (ESM
loaders stubbed, no download), decode ~0.22s/protein, self_lddt==1.0.

Dataset rows must carry (passed through as reward kwargs):
  - seq        : amino-acid sequence (decoder needs length-matched aatype)
  - sample_id  : stable id, for caching the reference CA
  - solution   : full-res GT structure-token string "<dplm2_####>..." (GT-decode reference)

Reference mode (REF_MODE env):
  - "gt_decode" (default): ref_ca = decode(GT tokens). length-safe, cached once/sample,
    ceiling ~1.0 for perfect tokens. GRPO uses within-group relative reward, so the
    quantization-loss offset vs native is irrelevant to the advantage ranking.
  - "native_cif": ref_ca parsed from meta.source_path CIF (truer absolute lDDT; needs
    biotite + residue alignment). Upgrade later.

Env:
  DPLM2_DECODE_ONLY_STUB_ESM=1  (set by this module)
  STRUCT_TOKENIZER              (tokenizer path; has a default)
  TMALIGN_BIN                   (external TMalign executable; has a server default)
  PYTHONPATH must include TOKPRO/dplm2 : dplm/src : openfold  (decoder import)
"""

import hashlib
import os

os.environ.setdefault("DPLM2_DECODE_ONLY_STUB_ESM", "1")
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

# make `dplm2_decode_score` importable regardless of swift's cwd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dplm2_decode_score import (  # noqa: E402
    CA_INDEX,
    DPLM2Decoder,
    lddt_atoms,
    lddt_ca,
    local_lddt_ca,  # noqa: E402
    parse_fullres_ids,
    tm_score_ca,
)
from swift.rewards import ORM, orms  # noqa: E402

_DEFAULT_TOK = "/mnt/shared-storage-user/ai4sreason/wangaoran/airkingbd_struct_tokenizer_local_path_20260510"
_DEFAULT_TMALIGN_BIN = (
    "/mnt/shared-storage-user/ai4sreason/scireason_2/data/evals/scireasoner2/"
    "qwen35_dplm2_oracleaa_matched_20260716/cameo22/structure_metrics/"
    "checkpoint_roots/clean_maskaa_lr4e4_c1985_oracleaa/bin/TMalign"
)
_AA_RE = re.compile(r"[A-Z]{4,}")
_TMALIGN_SCORE_RE = re.compile(r"TM-score=\s*([0-9.]+)\s*\(if normalized by length of Chain_([12])")
_ONE_TO_THREE = {
    "A": "ALA",
    "R": "ARG",
    "N": "ASN",
    "D": "ASP",
    "C": "CYS",
    "Q": "GLN",
    "E": "GLU",
    "G": "GLY",
    "H": "HIS",
    "I": "ILE",
    "L": "LEU",
    "K": "LYS",
    "M": "MET",
    "F": "PHE",
    "P": "PRO",
    "S": "SER",
    "T": "THR",
    "W": "TRP",
    "Y": "TYR",
    "V": "VAL",
    "X": "UNK",
}


# All structural reward ORM instances in one rank score the same completion batch
# sequentially.  Without sharing, lDDT-CA, TMalign and TM each load a decoder and
# decode every candidate independently.  Keep one decoder and a bounded CPU-side
# atom37 cache per process so every unique structure is decoded only once.
_SHARED_DECODERS = {}
_SHARED_DECODE_CACHE = OrderedDict()
_SHARED_DECODE_LOCK = threading.RLock()


def _decode_cache_size():
    try:
        return max(0, int(os.environ.get("DPLM2_DECODE_CACHE_SIZE", "256")))
    except ValueError:
        return 256


def _shared_decoder(tok_path):
    with _SHARED_DECODE_LOCK:
        decoder = _SHARED_DECODERS.get(tok_path)
        if decoder is None:
            # RewardLoopWorker sets this per-process before importing the
            # reward function.  Honouring it makes the round-robin GPU
            # assignment explicit; the old bare "cuda" silently defaulted to
            # physical GPU 0 in every reward process.
            device = os.environ.get("DPLM2_REWARD_DEVICE", "cuda")
            decoder = DPLM2Decoder(tok_path, device=device)
            _SHARED_DECODERS[tok_path] = decoder
        return decoder


def _shared_decode_atom37(tok_path, token_ids, aa):
    token_ids = tuple(int(token_id) for token_id in token_ids)
    key = (tok_path, aa, token_ids)
    cache_size = _decode_cache_size()
    if cache_size:
        with _SHARED_DECODE_LOCK:
            cached = _SHARED_DECODE_CACHE.get(key)
            if cached is not None:
                _SHARED_DECODE_CACHE.move_to_end(key)
                return cached

    decoded = _shared_decoder(tok_path).decode_atom37(token_ids, aa)
    if cache_size:
        with _SHARED_DECODE_LOCK:
            _SHARED_DECODE_CACHE[key] = decoded
            _SHARED_DECODE_CACHE.move_to_end(key)
            while len(_SHARED_DECODE_CACHE) > cache_size:
                _SHARED_DECODE_CACHE.popitem(last=False)
    return decoded


def _shared_decode_atom37_batch(tok_path, token_ids_list, aa_list):
    """Batch decode with the shared cache and length bucketing.

    Structures are grouped by chain length so a batch never pads a short chain to a much longer
    one (ESMFold attention is O(L^2)). Bound each chunk by both the row count and
    ``DPLM2_DECODE_MAX_PAIR_TOKENS`` (B * L^2, default 750000; 0 disables).
    A chain exceeding this work budget still runs alone; this is not a hard VRAM
    limit. Returns CPU arrays in input order. Singleton chunks use scalar decode.
    """
    cache_size = _decode_cache_size()
    batch_limit = max(1, int(os.environ.get("DPLM2_DECODE_BATCH_SIZE", "16")))
    pair_limit = max(0, int(os.environ.get("DPLM2_DECODE_MAX_PAIR_TOKENS", "750000")))
    if len(token_ids_list) != len(aa_list):
        raise ValueError("token and sequence batch lengths differ")
    n = len(token_ids_list)
    results = [None] * n
    to_decode = []
    for i, (token_ids, aa) in enumerate(zip(token_ids_list, aa_list, strict=False)):
        token_ids = tuple(int(t) for t in token_ids)
        key = (tok_path, aa, token_ids)
        if cache_size:
            with _SHARED_DECODE_LOCK:
                cached = _SHARED_DECODE_CACHE.get(key)
                if cached is not None:
                    _SHARED_DECODE_CACHE.move_to_end(key)
                    results[i] = cached
                    continue
        to_decode.append((i, key, token_ids, aa))
    if not to_decode:
        return results
    decoder = _shared_decoder(tok_path)
    buckets = {}
    for item in to_decode:
        buckets.setdefault(len(item[2]), []).append(item)
    for bucket in buckets.values():
        length = len(bucket[0][2])
        chunk_limit = batch_limit
        if pair_limit:
            chunk_limit = min(chunk_limit, max(1, pair_limit // max(1, length * length)))
        for j in range(0, len(bucket), chunk_limit):
            chunk = bucket[j : j + chunk_limit]
            decoded = decoder.decode_atom37_batch([x[2] for x in chunk], [x[3] for x in chunk])
            for (idx, key, ids, aa), result in zip(chunk, decoded, strict=False):
                results[idx] = result
                if cache_size:
                    with _SHARED_DECODE_LOCK:
                        _SHARED_DECODE_CACHE[key] = result
                        _SHARED_DECODE_CACHE.move_to_end(key)
                        while len(_SHARED_DECODE_CACHE) > cache_size:
                            _SHARED_DECODE_CACHE.popitem(last=False)
    return results


def _reset_shared_decode_state_for_tests():
    """Clear module-local shared state; intended only for lightweight unit tests."""
    with _SHARED_DECODE_LOCK:
        _SHARED_DECODERS.clear()
        _SHARED_DECODE_CACHE.clear()


def _write_ca_pdb(path, ca_coords, sequence):
    """Write the CA-only PDB consumed by TMalign."""
    if len(ca_coords) != len(sequence):
        raise ValueError(f"CA/sequence length mismatch: {len(ca_coords)} != {len(sequence)}")
    lines = []
    for index, (coord, aa) in enumerate(zip(ca_coords, sequence, strict=False), 1):
        residue = _ONE_TO_THREE.get(str(aa).upper(), "UNK")
        lines.append(
            f"ATOM  {index:5d}  CA  {residue:>3s} A{index:4d}    "
            f"{coord[0]:8.3f}{coord[1]:8.3f}{coord[2]:8.3f}  1.00  0.00           C"
        )
    lines.extend(("TER", "END"))
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def _parse_tmalign_native_score(output):
    """Return the Chain_2/reference-length-normalized TM-score."""
    scores = {chain: float(score) for score, chain in _TMALIGN_SCORE_RE.findall(output)}
    if "2" not in scores:
        plain_scores = [float(value) for value in re.findall(r"TM-score=\s*([0-9.]+)", output)]
        if len(plain_scores) >= 2:
            scores["2"] = plain_scores[1]
    if "2" not in scores:
        raise ValueError("TMalign output is missing the Chain_2-normalized TM-score")
    return scores["2"]


def _run_tmalign(tmalign_bin, pred_pdb, ref_pdb):
    proc = subprocess.run(
        [tmalign_bin, pred_pdb, ref_pdb],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"TMalign failed with rc={proc.returncode}: {proc.stdout[-500:]}")
    return _parse_tmalign_native_score(proc.stdout)


def _message_content(messages, role):
    if not isinstance(messages, list):
        return ""
    for msg in messages:
        if isinstance(msg, dict) and msg.get("role") == role:
            return str(msg.get("content", ""))
    return ""


def _extract_seq(messages):
    content = _message_content(messages, "user")
    if "<protein>" in content and "</protein>" in content:
        return content.split("<protein>", 1)[1].split("</protein>", 1)[0].strip()
    matches = _AA_RE.findall(content.replace("\n", " "))
    return "".join(matches) if matches else content.strip()


def _extract_solution(messages):
    return _message_content(messages, "assistant")


def _extract_sample_id(sample_id, meta):
    if sample_id:
        return sample_id
    if isinstance(meta, dict):
        return meta.get("pdb_id") or meta.get("id")
    return None


class _DPLM2StructReward(ORM):
    """Base: decode pred + reference to atom37 once, score by `self.metric`.

    Subclasses set `metric` in {'lddt_ca','lddt','tm','tm_align'}. Reference =
    decode(GT tokens) (REF_MODE=gt_decode); native-CIF mode is a future upgrade
    in `_ref`.
    """

    metric = "lddt_ca"

    def __init__(self, args=None, **kwargs):
        super().__init__(args, **kwargs)
        self._dec = None
        self._tok_path = os.environ.get("STRUCT_TOKENIZER", _DEFAULT_TOK)
        self._ref_mode = os.environ.get("REF_MODE", "gt_decode")
        self._ref_cache = {}  # sample_id -> (ref37, refmask) or None
        configured_tmalign = os.environ.get("TMALIGN_BIN")
        self._tmalign_bin = configured_tmalign or shutil.which("TMalign") or _DEFAULT_TMALIGN_BIN
        self._tm_work_dir = None
        self._tm_ref_pdb_cache = {}
        self._tm_cache_lock = threading.Lock()
        self._tm_executor = None
        self._warned_tm_align_failure = False
        self._n_calls = 0

    def _decoder(self):
        if self._dec is None:
            self._dec = _shared_decoder(self._tok_path)
        return self._dec

    def _decode_atom37(self, token_ids, aa):
        return _shared_decode_atom37(self._tok_path, token_ids, aa)

    def _decode_atom37_batch(self, token_ids_list, aa_list):
        return _shared_decode_atom37_batch(self._tok_path, token_ids_list, aa_list)

    def _ref(self, sample_id, gt_token_str, seq):
        """Per-sample reference (atom37, mask), cached. gt_decode: decode GT tokens once."""
        cache_key = sample_id or f"{seq}:{gt_token_str}"
        if cache_key in self._ref_cache:
            return self._ref_cache[cache_key]
        ref = None
        try:
            if self._ref_mode == "gt_decode":
                gt_ids = parse_fullres_ids(gt_token_str)
                if gt_ids and len(gt_ids) == len(seq):
                    ref = self._decode_atom37(gt_ids, seq)
            # native_cif mode: parse meta.source_path CIF -> atom37 here later
        except Exception:
            ref = None
        self._ref_cache[cache_key] = ref
        return ref

    @staticmethod
    def _ref_key(sample_id, gt_token_str, seq):
        return str(sample_id) if sample_id else f"{seq}:{gt_token_str}"

    def _tm_align_score(self, pred37, ref37, seq, ref_key):
        if not os.path.isfile(self._tmalign_bin) or not os.access(self._tmalign_bin, os.X_OK):
            raise FileNotFoundError(
                f"TMalign executable not found or not executable: {self._tmalign_bin}; set TMALIGN_BIN"
            )
        with self._tm_cache_lock:
            if self._tm_work_dir is None:
                self._tm_work_dir = tempfile.mkdtemp(prefix="dplm2_tm_align_")
            ref_pdb = self._tm_ref_pdb_cache.get(ref_key)
            if ref_pdb is None:
                digest = hashlib.sha1(ref_key.encode("utf-8")).hexdigest()[:20]
                ref_pdb = os.path.join(self._tm_work_dir, f"ref_{digest}.pdb")
                _write_ca_pdb(ref_pdb, ref37[:, CA_INDEX, :], seq)
                self._tm_ref_pdb_cache[ref_key] = ref_pdb
        fd, pred_pdb = tempfile.mkstemp(prefix="pred_", suffix=".pdb", dir=self._tm_work_dir)
        os.close(fd)
        try:
            _write_ca_pdb(pred_pdb, pred37[:, CA_INDEX, :], seq)
            return _run_tmalign(self._tmalign_bin, pred_pdb, ref_pdb)
        finally:
            try:
                os.unlink(pred_pdb)
            except FileNotFoundError:
                pass

    def _score(self, pred37, pmask, ref37, rmask, *, seq="", ref_key=""):
        if self.metric == "lddt_ca":
            return lddt_ca(pred37[:, CA_INDEX, :], ref37[:, CA_INDEX, :])
        if self.metric == "tm":
            return tm_score_ca(pred37[:, CA_INDEX, :], ref37[:, CA_INDEX, :])
        if self.metric == "tm_align":
            return self._tm_align_score(pred37, ref37, seq, ref_key)
        if self.metric == "lddt":
            return lddt_atoms(pred37, pmask, ref37, rmask)
        raise ValueError(f"unknown metric {self.metric!r}")

    def _tmalign_workers(self):
        try:
            return max(1, int(os.environ.get("DPLM2_TMALIGN_WORKERS", "4")))
        except ValueError:
            return 4

    def _safe_score(self, pred37, pmask, ref37, rmask, seq, ref_key):
        try:
            return float(
                self._score(
                    pred37,
                    pmask,
                    ref37,
                    rmask,
                    seq=seq,
                    ref_key=ref_key,
                )
            )
        except Exception as exc:
            if self.metric == "tm_align" and not self._warned_tm_align_failure:
                print(f"[dplm2_tm_align] first scoring failure: {type(exc).__name__}: {exc}", file=sys.stderr)
                self._warned_tm_align_failure = True
            return 0.0

    def local_lddt_ca_batch(self, completions, seq=None, sample_id=None, solution=None, **kwargs):
        """Return residue-aligned local lDDT-CA arrays for confidence calibration.

        This mirrors the validation/decode path in ``__call__``; malformed or
        length-mismatched samples return ``None`` rather than a fabricated target.
        """
        n = len(completions)
        messages = kwargs.get("messages") or [None] * n
        meta = kwargs.get("meta") or [None] * n
        seq = seq if seq is not None else [_extract_seq(m) for m in messages]
        sample_id = sample_id if sample_id is not None else [_extract_sample_id(None, m) for m in meta]
        labels = kwargs.get("labels") or [None] * n
        solution = (
            solution
            if solution is not None
            else [label or _extract_solution(m) for label, m in zip(labels, messages, strict=False)]
        )
        outputs = []
        for comp, aa, sid, sol, msgs, mt in zip(completions, seq, sample_id, solution, messages, meta, strict=False):
            aa = aa or _extract_seq(msgs)
            sid = _extract_sample_id(sid, mt)
            sol = sol or _extract_solution(msgs)
            text = comp if isinstance(comp, str) else (comp[-1].get("content", "") if comp else "")
            try:
                ref = self._ref(sid, sol, aa)
                if ref is None:
                    outputs.append(None)
                    continue
                ref37, _ = ref
                pred_ids = parse_fullres_ids(text)
                if not pred_ids or len(pred_ids) != len(aa):
                    outputs.append(None)
                    continue
                pred37, _ = self._decode_atom37(pred_ids, aa)
                local = local_lddt_ca(pred37[:, CA_INDEX, :], ref37[:, CA_INDEX, :])
                outputs.append(local.tolist())
            except Exception:
                outputs.append(None)
        return outputs

    def __call__(self, completions, seq=None, sample_id=None, solution=None, **kwargs) -> list[float]:
        n = len(completions)
        messages = kwargs.get("messages") or [None] * n
        meta = kwargs.get("meta") or [None] * n
        seq = seq if seq is not None else [_extract_seq(m) for m in messages]
        sample_id = sample_id if sample_id is not None else [_extract_sample_id(None, m) for m in meta]
        labels = kwargs.get("labels") or [None] * n
        solution = (
            solution
            if solution is not None
            else [label or _extract_solution(m) for label, m in zip(labels, messages, strict=False)]
        )
        prepared = [None] * n
        to_decode = []  # (index, pred_ids, aa, ref37, rmask, ref_key)
        for i, (comp, aa, sid, sol, msgs, mt) in enumerate(
            zip(completions, seq, sample_id, solution, messages, meta, strict=False)
        ):
            aa = aa or _extract_seq(msgs)
            sid = _extract_sample_id(sid, mt)
            sol = sol or _extract_solution(msgs)
            text = comp if isinstance(comp, str) else (comp[-1].get("content", "") if comp else "")
            try:
                ref = self._ref(sid, sol, aa)
                if ref is None:
                    continue
                ref37, rmask = ref
                pred_ids = parse_fullres_ids(text)
                if not pred_ids or len(pred_ids) != len(aa):
                    continue  # length/parse failure -> 0
                to_decode.append((i, pred_ids, aa, ref37, rmask, self._ref_key(sid, sol, aa)))
            except Exception:
                pass  # never crash the batch

        if to_decode:
            decoded = self._decode_atom37_batch([x[1] for x in to_decode], [x[2] for x in to_decode])
            for (i, pred_ids, aa, ref37, rmask, ref_key), (pred37, pmask) in zip(to_decode, decoded, strict=False):
                prepared[i] = (pred37, pmask, ref37, rmask, aa, ref_key)

        valid = [item for item in prepared if item is not None]
        if self.metric == "tm_align" and len(valid) > 1 and self._tmalign_workers() > 1:
            if self._tm_executor is None:
                self._tm_executor = ThreadPoolExecutor(
                    max_workers=self._tmalign_workers(), thread_name_prefix="dplm2-tmalign"
                )
            valid_rewards = list(self._tm_executor.map(lambda item: self._safe_score(*item), valid))
        else:
            valid_rewards = [self._safe_score(*item) for item in valid]
        valid_iter = iter(valid_rewards)
        rewards = [0.0 if item is None else next(valid_iter) for item in prepared]
        self._n_calls += 1
        return rewards


class DPLM2LddtCA(_DPLM2StructReward):
    metric = "lddt_ca"


class DPLM2Lddt(_DPLM2StructReward):
    metric = "lddt"


class DPLM2TM(_DPLM2StructReward):
    metric = "tm"


class DPLM2TMAlign(_DPLM2StructReward):
    metric = "tm_align"


orms["dplm2_lddt_ca"] = DPLM2LddtCA  # superposition-free lDDT-CA (default reward)
orms["dplm2_lddt"] = DPLM2Lddt  # all-heavy-atom lDDT
orms["dplm2_tm"] = DPLM2TM  # Kabsch-aligned TM-score (CA)
orms["dplm2_tm_align"] = DPLM2TMAlign  # external TMalign, normalized by GT/reference length
