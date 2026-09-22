"""CPU tests for packing, release ownership and exceptional request exits."""

import importlib.util
import os
import sys
import threading
import types
import unittest
import weakref
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "examples/mupo/dplm2_plugins"))
import torch  # noqa: E402
from dplm2_decode_score import DPLM2Decoder  # noqa: E402

swift = types.ModuleType("swift")
rewards = types.ModuleType("swift.rewards")
rewards.ORM, rewards.orms = object, {}
sys.modules.setdefault("swift", swift)
sys.modules.setdefault("swift.rewards", rewards)
import dplm2_lddt_reward as plugin  # noqa: E402

spec = importlib.util.spec_from_file_location("test_reward", ROOT / "examples/mupo/dplm2_reward.py")
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)


class Tokenizer:
    seq_to_aatype = staticmethod(lambda aa: [0] * len(aa))
    struct_seq_to_ids = staticmethod(lambda s: [int(v) for v in s.split(",")])

    def string_to_tensor(self, aa, ids):
        return None, torch.tensor([self.struct_seq_to_ids(ids)])

    def detokenize(self, tokens, res_mask=None):
        b, length = tokens.shape
        return {
            "atom37_positions": tokens[:, :, None, None].expand(b, length, 37, 3).float(),
            "atom37_mask": torch.ones(b, length, 37, dtype=torch.bool),
        }


def fake_decoder():
    dec = object.__new__(DPLM2Decoder)
    dec.device, dec.tok, dec._defer_cache_release = torch.device("cpu"), Tokenizer(), False
    dec._release_cuda_cache = Mock()
    return dec


class PolicyTests(unittest.TestCase):
    def test_error_traceback_does_not_keep_tensor_alive(self):
        dec = fake_decoder()
        refs, errors = [], []

        def failing_model():
            tensor = torch.ones(1024)
            refs.append(weakref.ref(tensor))
            raise ValueError("tensor allocated")

        try:
            with dec.defer_cache_release():
                try:
                    failing_model()
                except ValueError as exc:
                    raise RuntimeError("wrapped") from exc
        except RuntimeError as exc:
            errors.append(exc)
        self.assertEqual(str(errors[0].__cause__), "tensor allocated")
        self.assertIsNone(refs[0]())
        self.assertEqual(dec._release_cuda_cache.call_count, 1)

    def test_adapter_accepts_callable_without_private_decoder(self):
        scorer = object.__new__(adapter._StructuralScorers)
        scorer.available, scorer._score_lock = True, threading.RLock()
        scorer.lddt = lambda *args, **kwargs: [0.5]
        scorer.tm_align = lambda *args, **kwargs: [0.6]
        self.assertEqual(scorer.score_batch(["a"], ["b"], [{}]), ([0.5], [0.6], 1.0))

    def test_release_once_after_nested_request_and_exception(self):
        dec = fake_decoder()
        with self.assertRaisesRegex(RuntimeError, "injected"):
            with dec.defer_cache_release():
                with dec.defer_cache_release():
                    dec.decode_atom37_batch([[1, 2], [2, 3]], ["AA", "AA"])
                self.assertEqual(dec._release_cuda_cache.call_count, 0)
                raise RuntimeError("injected")
        self.assertEqual(dec._release_cuda_cache.call_count, 1)
        self.assertFalse(dec._defer_cache_release)
        dec.decode_atom37_batch([[1]], ["A"])
        self.assertEqual(dec._release_cuda_cache.call_count, 2)

    def test_mixed_lengths_own_cropped_arrays_and_validation(self):
        dec = fake_decoder()
        outputs = dec.decode_atom37_batch([[1, 2], [3, 4, 5]], ["AA", "AAA"])
        for (p, m), length in zip(outputs, [2, 3], strict=False):
            self.assertEqual(p.shape, (length, 37, 3))
            self.assertEqual(m.shape, (length, 37))
            self.assertTrue(p.flags.owndata and m.flags.owndata)
        self.assertEqual(dec.decode_atom37_batch([], []), [])
        for ids, aa in [([[]], [""]), ([[1]], []), ([[1]], ["AA"])]:
            with self.assertRaises(ValueError):
                dec.decode_atom37_batch(ids, aa)

    def test_packing_order_cache_hits_and_long_singleton(self):
        plugin._reset_shared_decode_state_for_tests()
        dec = fake_decoder()
        spy = Mock(wraps=dec.decode_atom37_batch)
        dec.decode_atom37_batch = spy
        lengths = [10, 20, 10, 20, 10, 30, 20, 10, 20]
        ids = [[i + 1] * length for i, length in enumerate(lengths)]
        aa = ["A" * length for length in lengths]
        with (
            patch.dict(
                os.environ,
                DPLM2_DECODE_BATCH_SIZE="8",
                DPLM2_DECODE_MAX_PAIR_TOKENS="800",
                DPLM2_DECODE_CACHE_SIZE="32",
            ),
            patch.object(plugin, "_shared_decoder", return_value=dec),
        ):
            out = plugin._shared_decode_atom37_batch("fake", ids, aa)
            self.assertEqual(
                [(len(c.args[0]), len(c.args[0][0])) for c in spy.call_args_list], [(4, 10), (2, 20), (2, 20), (1, 30)]
            )
            self.assertEqual([int(p[0, 0, 0]) for p, m in out], list(range(1, 10)))
            again = plugin._shared_decode_atom37_batch("fake", ids, aa)
            self.assertTrue(all(a is b for a, b in zip(out, again, strict=False)))
            self.assertEqual(spy.call_count, 4)
            with self.assertRaises(ValueError):
                plugin._shared_decode_atom37_batch("fake", ids, aa[:-1])

    def test_adapter_releases_on_success_and_failures(self):
        dec = fake_decoder()
        scorer = object.__new__(adapter._StructuralScorers)
        scorer.available, scorer._score_lock = True, threading.RLock()
        scorer.lddt = Mock(return_value=[0.5])
        scorer.lddt._decoder.return_value = dec
        scorer.tm_align = Mock(return_value=[0.6])
        scorer.score_batch(["a"], ["b"], [{}])
        scorer.tm_align.assert_called_once()
        with patch.dict(os.environ, DPLM2_FAIL_ON_STRUCTURAL_ERROR="1"):
            scorer.lddt.side_effect = ValueError("injected lddt")
            with self.assertRaises(RuntimeError):
                scorer.score_batch(["a"], ["b"], [{}])
            scorer.lddt.side_effect = None
            scorer.tm_align.side_effect = ValueError("injected tm")
            with self.assertRaises(RuntimeError):
                scorer.score_batch(["a"], ["b"], [{}])
            scorer.lddt.local_lddt_ca_batch.side_effect = ValueError("injected local")
            with self.assertRaises(RuntimeError):
                scorer.local_lddt_batch(["a"], ["b"], [{}])
        self.assertEqual(dec._release_cuda_cache.call_count, 4)


if __name__ == "__main__":
    unittest.main()
