#!/usr/bin/env python3
"""DPLM2 structure decoder + lDDT scoring — self-contained core for the GRPO reward.

This is the in-process decode-and-score primitive (README_decoder_reward_for_RL.md §2-3).
The GRPO ORM reward imports `DPLM2Decoder`; running this file as __main__ runs the
README §8.1 sanity test (decode GT tokens, check self-consistency + discrimination +,
if a native CIF is given, the tokenizer reconstruction ceiling).

Requires the ESM/DPLM eval image and:
  PYTHONPATH = ${TOKPRO}/dplm2 : ${DPLM_ROOT}/src : ${DPLM_ROOT}/vendor/openfold
  DPLM2_DECODE_ONLY_STUB_ESM=1
"""

import os

os.environ.setdefault("DPLM2_DECODE_ONLY_STUB_ESM", "1")
import re
import traceback
from contextlib import contextmanager

import numpy as np
import torch

STRUCT_RE = re.compile(r"<protein_structure>(.*?)</protein_structure>", re.S)
DPLM2_RE = re.compile(r"<dplm2_([0-9]{4})>")
LDDT_THRESHOLDS = (0.5, 1.0, 2.0, 4.0)
CA_INDEX = 1  # atom37 layout: N=0, CA=1, C=2, ...


def parse_fullres_ids(text, c5_like=True):
    """Full-resolution structure tokens = last <protein_structure> block (C5-like formats)."""
    blocks = STRUCT_RE.findall(text or "")
    if not blocks:
        return [int(t) for t in DPLM2_RE.findall(text or "")]
    block = blocks[-1] if c5_like else blocks[0]
    return [int(t) for t in DPLM2_RE.findall(block)]


def lddt_ca(pred_ca, native_ca, cutoff=15.0):
    """Superposition-free lDDT-CA over residue-aligned CA coords (L,3). README §3."""
    return _lddt_pointset(np.asarray(pred_ca, np.float64), np.asarray(native_ca, np.float64), cutoff=cutoff)


def local_lddt_ca(pred_ca, native_ca, cutoff=15.0):
    """Return one reference-neighborhood lDDT-CA score per residue.

    The global lDDT-CA used by the structural reward is a pair-weighted mean of
    these local scores. Residues with no reference neighbors inside ``cutoff``
    are returned as ``nan`` and should be excluded from calibration rewards.
    Coordinates are residue-index matched, exactly as :func:`lddt_ca`.
    """
    pred = np.asarray(pred_ca, np.float64)
    ref = np.asarray(native_ca, np.float64)
    M = min(len(pred), len(ref))
    if M < 2:
        return np.full((M,), np.nan, dtype=np.float64)
    pred, ref = pred[:M], ref[:M]
    pred_dist = np.linalg.norm(pred[:, None] - pred[None], axis=-1)
    ref_dist = np.linalg.norm(ref[:, None] - ref[None], axis=-1)
    neighbor_mask = (ref_dist < cutoff) & ~np.eye(M, dtype=bool)
    delta = np.abs(ref_dist - pred_dist)
    pair_score = sum((delta < threshold).astype(np.float64) for threshold in LDDT_THRESHOLDS)
    pair_score /= len(LDDT_THRESHOLDS)
    result = np.full((M,), np.nan, dtype=np.float64)
    counts = neighbor_mask.sum(axis=1)
    valid = counts > 0
    result[valid] = (pair_score * neighbor_mask).sum(axis=1)[valid] / counts[valid]
    return result


def _lddt_pointset(pred, ref, res_id=None, cutoff=15.0):
    """Generic superposition-free lDDT over index-matched point sets (M,3).

    res_id: optional (M,) residue index per point; if given, pairs within the same
    residue are excluded (standard all-atom lDDT ignores intra-residue distances).
    """
    M = min(len(pred), len(ref))
    if M < 2:
        return 0.0
    pred, ref = pred[:M], ref[:M]
    pd = np.linalg.norm(pred[:, None] - pred[None], axis=-1)
    nd = np.linalg.norm(ref[:, None] - ref[None], axis=-1)
    mask = (nd < cutoff) & ~np.eye(M, dtype=bool)
    if res_id is not None:
        res_id = np.asarray(res_id[:M])
        mask &= res_id[:, None] != res_id[None]
    if mask.sum() == 0:
        return 0.0
    delta = np.abs(nd - pd)
    s = sum((delta < t).astype(np.float64) for t in LDDT_THRESHOLDS) / len(LDDT_THRESHOLDS)
    return float(s[mask].sum() / mask.sum())


def _pairwise_dist_torch(x):
    """(B,M,3) float64 -> (B,M,M) Euclidean distances.

    Mirrors ``np.linalg.norm(x[:, None] - x[None], axis=-1)``: the three squared
    components are summed left to right, then one correctly rounded sqrt.  Each
    op is a separate eager kernel, so no FMA contraction changes the rounding.
    """
    diff = x[:, :, None, :] - x[:, None, :, :]
    sq = diff * diff
    return torch.sqrt((sq[..., 0] + sq[..., 1]) + sq[..., 2])


@torch.no_grad()
def lddt_ca_torch_batch(pred_cas, ref_cas, device, cutoff=15.0):
    """GPU lDDT-CA for equal-length chains; same definition as :func:`lddt_ca`.

    ``pred_cas`` / ``ref_cas``: sequences of (L,3) arrays, all with the same L.
    Computed in float64.  Per-pair scores are multiples of 1/4, so the masked
    sums and counts are exact and only the distance rounding could differ from
    numpy.  Bitwise equality is checked on the CPU device by
    tests/trainer/ppo/test_dplm2_fused_reward.py and was observed on H200 in a
    3 x 2048-row replay against the numpy path; it relies on IEEE float64 add and
    sqrt with no FMA contraction and is not otherwise proven for other devices.
    """
    if len(pred_cas) != len(ref_cas):
        raise ValueError("pred/ref batch lengths differ")
    if not pred_cas:
        return []
    lengths = {min(len(p), len(r)) for p, r in zip(pred_cas, ref_cas, strict=False)}
    if len(lengths) != 1:
        raise ValueError(f"lddt_ca_torch_batch needs equal lengths, got {sorted(lengths)}")
    M = lengths.pop()
    if M < 2:
        return [0.0] * len(pred_cas)
    pred = torch.from_numpy(np.stack([np.asarray(p, np.float64)[:M] for p in pred_cas])).to(device)
    ref = torch.from_numpy(np.stack([np.asarray(r, np.float64)[:M] for r in ref_cas])).to(device)
    pd = _pairwise_dist_torch(pred)
    nd = _pairwise_dist_torch(ref)
    eye = torch.eye(M, dtype=torch.bool, device=pred.device)
    mask = (nd < cutoff) & ~eye
    delta = torch.abs(nd - pd)
    score = sum((delta < t).to(torch.float64) for t in LDDT_THRESHOLDS) / len(LDDT_THRESHOLDS)
    num = (score * mask).sum(dim=(1, 2))
    den = mask.sum(dim=(1, 2)).to(torch.float64)
    out = torch.where(den > 0, num / den.clamp_min(1), torch.zeros_like(num))
    return [float(v) for v in out.cpu().tolist()]


def lddt_atoms(pred37, pmask, ref37, rmask, cutoff=15.0, exclude_intra_residue=False):
    """All-(heavy-)atom lDDT over atoms valid in BOTH pred & ref.

    Matches ESM `compute_lddt` (esm/utils/structure/metrics.py): flatten all valid
    atoms, score over the full pairwise matrix; the pairwise mask is atom-existence
    only, so intra-residue pairs ARE included by default (ESM convention).
    Set exclude_intra_residue=True for the CASP/Mariani convention instead.
    pred37/ref37 (L,37,3), pmask/rmask (L,37) bool."""
    both = np.asarray(pmask, bool) & np.asarray(rmask, bool)
    if both.sum() < 2:
        return 0.0
    p = np.asarray(pred37, np.float64)[both]
    r = np.asarray(ref37, np.float64)[both]
    res_id = None
    if exclude_intra_residue:
        res_idx = np.broadcast_to(np.arange(both.shape[0])[:, None], both.shape)
        res_id = res_idx[both]
    return _lddt_pointset(p, r, res_id=res_id, cutoff=cutoff)


def _kabsch(pred, ref):
    """Rotate+translate pred onto ref (min RMSD). Returns aligned pred (L,3)."""
    pc = pred - pred.mean(0)
    rc = ref - ref.mean(0)
    H = pc.T @ rc
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return (pc @ R.T) + ref.mean(0)


def tm_score_ca(pred_ca, native_ca):
    """Index-aligned TM-score on CA (Kabsch-superposed). Pred & ref are the same
    protein (1:1 residue correspondence), so no sequence alignment is needed."""
    pred = np.asarray(pred_ca, np.float64)
    ref = np.asarray(native_ca, np.float64)
    L = min(len(pred), len(ref))
    if L < 3:
        return 0.0
    pred, ref = pred[:L], ref[:L]
    aligned = _kabsch(pred, ref)
    d = np.linalg.norm(aligned - ref, axis=-1)
    d0 = 1.24 * (L - 15) ** (1.0 / 3.0) - 1.8 if L > 21 else 0.5
    d0 = max(d0, 0.5)
    return float(np.mean(1.0 / (1.0 + (d / d0) ** 2)))


class DPLM2Decoder:
    """Lazy-loaded DPLM2 LFQ struct tokenizer; decodes token ids -> CA coords."""

    def __init__(self, tok_path, device="cuda"):
        # Reuse the eval pipeline's decode-only stubs (fakes ESM loaders so no external
        # weight download, stubs torch_scatter/attn_core, patches esmfold dataclasses).
        # MUST run before get_struct_tokenizer. Same source of truth as run_structure_metrics.
        if os.environ.get("DPLM2_DECODE_ONLY_STUB_ESM", "0") == "1":
            import decode_dplm2_struct_fasta_to_pdb as _dec  # on PYTHONPATH via TOKPRO/dplm2

            _dec.install_decoder_load_stubs()
        from byprot.models.utils import get_struct_tokenizer

        self.device = torch.device(device)
        self.tok = get_struct_tokenizer(tok_path).to(self.device).eval()
        self._defer_cache_release = False

    def _release_cuda_cache(self):
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()

    @contextmanager
    def defer_cache_release(self):
        """Reuse allocator blocks within a serialized reward request.

        The caller must hold the reward scoring lock. The outermost scope returns
        unused blocks to the driver before vLLM can wake, including on exceptions.
        Direct batch callers retain the existing per-batch release behavior.
        """
        previous = self._defer_cache_release
        self._defer_cache_release = True
        try:
            yield
        except BaseException as exc:
            # Ray/callers may retain the exception. Keep stack locations/messages,
            # but release tensor-owning locals in unwound frames before empty_cache.
            seen = set()
            pending = [exc]
            while pending:
                error = pending.pop()
                if error is None or id(error) in seen:
                    continue
                seen.add(id(error))
                traceback.clear_frames(error.__traceback__)
                pending.extend((error.__cause__, error.__context__))
            raise
        finally:
            self._defer_cache_release = previous
            if not previous:
                self._release_cuda_cache()

    @torch.no_grad()
    def decode_atom37(self, token_ids, aa):
        """Returns (atom37_positions (L,37,3) np.float32, atom37_mask (L,37) bool)."""
        if not token_ids or len(aa) != len(token_ids):
            raise ValueError(f"len mismatch: aa={len(aa)} tokens={len(token_ids)}")
        aatype, struct = self.tok.string_to_tensor(aa, ",".join(f"{x:04d}" for x in token_ids))
        out = self.tok.detokenize(struct)
        pos = out["atom37_positions"][0].float().cpu().numpy()
        mask = out["atom37_mask"][0].bool().cpu().numpy()
        return pos, mask

    @torch.no_grad()
    def decode_ca(self, token_ids, aa):
        """token_ids: list[int]; aa: sequence (len==len(token_ids)). Returns CA (L,3) np.float32."""
        pos, _ = self.decode_atom37(token_ids, aa)
        return pos[:, CA_INDEX, :]

    @torch.no_grad()
    def decode_atom37_batch(self, token_ids_list, aa_list):
        """Batch decode of multiple structures in one detokenize call.

        ``token_ids_list``: list of list[int]; ``aa_list``: list of str (same lengths).
        Different chain lengths are right-padded to the batch max and masked via ``res_mask``,
        then split back to per-sample (positions, mask) in the original order.
        Returns list of (atom37_positions (L,37,3) np.float32, atom37_mask (L,37) bool).
        """
        if len(token_ids_list) != len(aa_list):
            raise ValueError(f"batch length mismatch: {len(token_ids_list)} vs {len(aa_list)}")
        if not token_ids_list:
            return []
        if any(not ids or len(ids) != len(aa) for ids, aa in zip(token_ids_list, aa_list, strict=False)):
            raise ValueError("each structure must be nonempty and match its sequence length")
        if len(token_ids_list) == 1:
            result = self.decode_atom37(token_ids_list[0], aa_list[0])
            if not self._defer_cache_release:
                self._release_cuda_cache()
            return [result]
        device = self.device
        aatype_ids = [self.tok.seq_to_aatype(aa) for aa in aa_list]
        struct_ids = [self.tok.struct_seq_to_ids(",".join(f"{x:04d}" for x in ids)) for ids in token_ids_list]
        for aa_ids, ids, aa in zip(aatype_ids, struct_ids, aa_list, strict=False):
            if len(aa_ids) != len(ids) or len(ids) != len(aa):
                raise ValueError(f"length mismatch: aa={len(aa)} aatype={len(aa_ids)} tokens={len(ids)}")
        max_len = max(len(ids) for ids in struct_ids)
        batch = len(struct_ids)
        aatype = torch.zeros(batch, max_len, dtype=torch.int64, device=device)
        struct_tokens = torch.zeros(batch, max_len, dtype=torch.long, device=device)
        res_mask = torch.zeros(batch, max_len, dtype=torch.float32, device=device)
        for i, (aa_ids, ids) in enumerate(zip(aatype_ids, struct_ids, strict=False)):
            L = len(ids)
            aatype[i, :L] = torch.tensor(aa_ids, dtype=torch.int64, device=device)
            struct_tokens[i, :L] = torch.tensor(ids, dtype=torch.long, device=device)
            res_mask[i, :L] = 1.0
        out = self.tok.detokenize(struct_tokens, res_mask=res_mask)
        positions = out["atom37_positions"].float().cpu().numpy()
        masks = out["atom37_mask"].bool().cpu().numpy()
        del out, struct_tokens, aatype, res_mask
        if not self._defer_cache_release:
            self._release_cuda_cache()
        # Copy each cropped row so one cached short chain cannot retain a whole batch.
        return [(positions[i, : len(ids)].copy(), masks[i, : len(ids)].copy()) for i, ids in enumerate(struct_ids)]

    def decode_and_score(self, token_ids, aa, ref_ca):
        """Decode token_ids and return lDDT-CA vs ref_ca (L,3). Failures -> 0.0."""
        try:
            ca = self.decode_ca(token_ids, aa)
        except Exception:
            return 0.0
        return lddt_ca(ca, ref_ca)


# ----------------------------- self-test (__main__) -----------------------------
def _main():
    import argparse
    import glob
    import json
    import statistics as st
    import time

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--struct-tokenizer",
        default="/mnt/shared-storage-user/ai4sreason/wangaoran/airkingbd_struct_tokenizer_local_path_20260510",
    )
    ap.add_argument(
        "--gt-sidecar", required=True, help="glob for valset_*.gt_tokens.jsonl (has sample_id, gt_token_ids)"
    )
    ap.add_argument(
        "--rollout-input", required=True, help="rollout JSONL (has messages user=<protein>SEQ</protein>, sample_id)"
    )
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--perturb", type=int, default=20, help="#tokens to randomly flip for the discrimination test")
    args = ap.parse_args()

    # load GT tokens + seq, joined by sample_id
    gt = {}
    for f in sorted(glob.glob(args.gt_sidecar)):
        for line in open(f):
            d = json.loads(line)
            gt[d["sample_id"]] = d["gt_token_ids"]
    seqs = {}
    for line in open(args.rollout_input):
        r = json.loads(line)
        sid = r.get("sample_id") or (r.get("meta") or {}).get("pdb_id")
        uc = r["messages"][0]["content"]
        m = re.search(r"<protein>(.*?)</protein>", uc, re.S)
        seqs[sid] = re.sub(r"\s+", "", m.group(1) if m else uc)
    ids = [s for s in gt if s in seqs][: args.n]
    print(f"loaded {len(gt)} GT, {len(seqs)} seqs; testing {len(ids)} samples")

    print(f"loading decoder: {args.struct_tokenizer}")
    t0 = time.time()
    dec = DPLM2Decoder(args.struct_tokenizer, device="cuda")
    print(f"  decoder loaded in {time.time() - t0:.1f}s")

    rng = np.random.default_rng(0)
    decode_times = []
    print(f"\n{'sample':>14} {'L':>4} {'self_lddt':>9} {'perturb_lddt':>12} {'sec':>5}")
    for sid in ids:
        toks = gt[sid]
        aa = seqs[sid]
        if len(aa) != len(toks):
            print(f"{sid:>14}  len mismatch aa={len(aa)} tok={len(toks)} -> skip")
            continue
        t1 = time.time()
        ref_ca = dec.decode_ca(toks, aa)  # GT-decode = reference
        dt = time.time() - t1
        decode_times.append(dt)
        self_l = lddt_ca(ref_ca, ref_ca)  # sanity: must be 1.0
        # perturbation: flip `perturb` random tokens, decode, score vs ref
        pt = list(toks)
        idx = rng.choice(len(pt), size=min(args.perturb, len(pt)), replace=False)
        for i in idx:
            pt[i] = int(rng.integers(0, 8192))
        pert_ca = dec.decode_ca(pt, aa)
        pert_l = lddt_ca(pert_ca, ref_ca)
        print(f"{sid:>14} {len(toks):>4} {self_l:>9.3f} {pert_l:>12.3f} {dt:>5.1f}")

    if decode_times:
        print(
            f"\ndecode: mean={st.mean(decode_times):.2f}s/protein  "
            f"(K=8 group ≈ {8 * st.mean(decode_times):.1f}s sequential)"
        )
    print("\nexpected: self_lddt≈1.000 (sanity); perturb_lddt<1.0 (reward discriminates flips).")


if __name__ == "__main__":
    _main()
