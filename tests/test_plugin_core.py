# SPDX-License-Identifier: Apache-2.0
"""Core plugin unit tests: provenance, planner invariants, async copier, TP rank-0 logging,
selectors, and multi-slot state-transport isolation (runs on CPU and optionally CUDA).
"""
import json
import pathlib
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
for p in (str(ROOT / "src" / "agentkv_sglang_router"), str(ROOT / "src" / "pdrc_plus")):
    if p not in sys.path:
        sys.path.insert(0, p)

from agentkv.config import Config
from agentkv.planner import decode_metadata, encode_metadata, plan_edit
from agentkv.rope import rerotate_keys
from agentkv.selectors import depgraph_1hop, entity_1hop
from agentkv.sglang_plugin import emit
from agentkv.state_transport import LayerHistory, block_wy, block_wy_blocks, transport
from agentkv.store import AsyncCopier, SessionStore, snapshot


class PluginCoreTests(unittest.TestCase):
    def test_clean_room_provenance_and_license(self):
        lic_path = ROOT / "LICENSE"
        self.assertTrue(lic_path.exists(), "Missing root Apache-2.0 LICENSE file")
        lic_txt = lic_path.read_text(encoding="utf-8")
        self.assertIn("Apache License", lic_txt)
        self.assertIn("Version 2.0, January 2004", lic_txt)
        norm_lic = " ".join(lic_txt.split())
        required_clauses = [
            "1. Definitions.",
            "2. Grant of Copyright License.",
            "3. Grant of Patent License.",
            "If You institute patent litigation against any entity",
            "4. Redistribution.",
            "attribution notices cannot be construed as modifying the License.",
            "5. Submission of Contributions.",
            "6. Trademarks.",
            "7. Disclaimer of Warranty.",
            "MERCHANTABILITY, or FITNESS FOR A PARTICULAR PURPOSE.",
            "8. Limitation of Liability.",
            "even if such Contributor has been advised of the possibility of such damages.",
            "9. Accepting Warranty or Additional Liability.",
            "END OF TERMS AND CONDITIONS",
        ]
        for clause in required_clauses:
            self.assertIn(clause, norm_lic, f"Apache-2.0 clause missing or truncated in LICENSE: {clause!r}")
        sys_apache = pathlib.Path("/usr/share/common-licenses/Apache-2.0")
        if sys_apache.exists():
            self.assertEqual(lic_path.read_bytes(), sys_apache.read_bytes(), "LICENSE must match official Apache-2.0 text verbatim")
        forbidden = [
            "third" + "_party",
            "suffix_cache" + "_reuse",
            "kv" + "reuse",
            "KV" + "REUSE_",
            "overlay" + ".py",
        ]
        for path in (ROOT / "src" / "agentkv_sglang_router" / "agentkv").rglob("*.py"):
            txt = path.read_text()
            self.assertTrue(txt.startswith("# SPDX-License-Identifier: Apache-2.0"), str(path))
            for word in forbidden:
                self.assertNotIn(word, txt, str(path))

    def test_plan_partition_and_alignment_invariants(self):
        old = list(range(8192))
        new = old[:100] + [-1] * 7 + old[100:]
        for hybrid in (False, True):
            plan = plan_edit(old, new, {}, hybrid, Config(gap_merge=0))
            self.assertTrue(plan.relocations)
            self.assertEqual(plan.spans[0].new_start, 0)
            self.assertEqual(plan.spans[-1].new_end, len(new))
            for left, right in zip(plan.spans, plan.spans[1:]):
                self.assertEqual(left.new_end, right.new_start)
            for span in plan.relocations:
                self.assertEqual(old[span.old_start:span.old_end], new[span.new_start:span.new_end])
                if hybrid:
                    self.assertEqual(span.old_start % Config().stride, 0)
                    self.assertEqual(span.old_end % Config().stride, 0)
                self.assertEqual(span.shift, 7)

    def test_four_slot_isolation_cpu(self):
        torch.manual_seed(32)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        states = torch.randn(4, 3, 5, 7, device=dev)
        conv = torch.randn(4, 3, 4, device=dev)
        histories = []
        for slot in range(4):
            history = LayerHistory.create(2048, 3, dev, mode="scalar")
            gates = -torch.rand(2048, 3, device=dev) / 4096
            history.append(0, gates[:777])
            history.append(777, gates[777:])
            torch.testing.assert_close(history.prefix[1:], gates.cumsum(0)[31::32])
            history.checkpoint(0, torch.randn_like(states[slot]), torch.randn_like(conv[slot]))
            history.checkpoint(2048, torch.randn_like(states[slot]), torch.randn_like(conv[slot]))
            histories.append(history)
        for slot in (2, 0, 3, 1):
            before = states.clone()
            transport(states[slot], conv[slot], histories[slot], 0, 2048, True, mode="scalar")
            for other in set(range(4)) - {slot}:
                self.assertTrue(torch.equal(states[other], before[other]))

    def test_modes_and_checkpoint_beta_cpu(self):
        h = LayerHistory.create(256, 2, "cpu", mode="meanfield")
        h.beta_total = torch.zeros(2)
        c = torch.zeros(2, 3)
        h.checkpoint(0, torch.zeros(2, 3, 4), c)
        h.append(0, torch.full((256, 2), -0.001), torch.full((256, 2), 0.01))
        h.checkpoint(256, torch.zeros(2, 3, 4), c)
        h.operators[0] = (256, torch.eye(4).expand(2, 4, 4))
        for mode in ("scalar", "meanfield", "block_wy"):
            state = torch.ones(2, 3, 4)
            transport(state, c.clone(), h, 0, 256, verify=True, mode=mode)
            exponent = -0.256 - (0.64 if mode == "meanfield" else 0.0)
            torch.testing.assert_close(state, torch.full_like(state, exponent).exp())
        keys = torch.nn.functional.normalize(torch.randn(512, 1, 4), dim=-1)
        beta = torch.rand(512, 2)
        batch = block_wy_blocks(keys, beta, 256)
        for i in range(2):
            torch.testing.assert_close(batch[i], block_wy(keys[i * 256:(i + 1) * 256], beta[i * 256:(i + 1) * 256]))
        self.assertEqual(Config().transport_mode, "none")
        with self.assertRaises(AssertionError):
            Config(transport_mode="invalid")

    def test_async_copier_snapshot(self):
        copier = AsyncCopier()
        source = torch.arange(12).reshape(3, 4)
        saved = snapshot(source, copier)
        source.zero_()
        copier.synchronize()
        torch.testing.assert_close(saved, torch.arange(12).reshape(3, 4))

    def test_tp_metrics_only_rank_zero_writes(self):
        import io
        written_files = {}

        class _MemWriter(io.StringIO):
            def __init__(self, fname):
                super().__init__()
                self._fname = str(fname)

            def __exit__(self, exc_type, exc, tb):
                written_files[self._fname] = written_files.get(self._fname, "") + self.getvalue()
                return False

        def _fake_open(fname, mode="r", *args, **kwargs):
            self.assertEqual(mode, "a")
            return _MemWriter(fname)

        fake_path = "/virtual/events.jsonl"
        with patch.dict("os.environ", AGENTKV_METRICS_PATH=fake_path, AGENTKV_LOG_ALL_RANKS="0"):
            with patch("builtins.open", side_effect=_fake_open):
                emit({}, "installed")
                emit({"tp_rank": 1}, "installed")
                emit({"tp_rank": 1}, "splice", rid="edit")
                self.assertNotIn(fake_path, written_files)
                emit({"tp_rank": 0}, "installed")
                emit({"tp_rank": 0}, "splice", rid="edit")
        events = [json.loads(line) for line in written_files[fake_path].splitlines()]
        self.assertEqual([e["event"] for e in events], ["installed", "splice"])
        self.assertTrue(all(e["tp_rank"] == 0 for e in events))

    def test_selectors_dependency_and_entity(self):
        import importlib.util
        text_ent = "irrelevant\n" * 300 + "Asha Holm -> window-17\n" + "irrelevant\n" * 300
        spans_ent = entity_1hop(
            text_ent, [(i, i + 1) for i in range(len(text_ent))], "key: Grace Novotny", "key: Asha Holm"
        )
        pos_ent = text_ent.index("window-17")
        self.assertTrue(any(a <= pos_ent < b for a, b in spans_ent))

        if importlib.util.find_spec("tree_sitter") is not None:
            text = (
                "# filler\n" * 300
                + "def changed():\n    return 3\n\ndef caller():\n    return changed()\n"
                + "# filler\n" * 300
            )
            offsets = [(i, i + 1) for i in range(len(text))]
            spans = depgraph_1hop(text, offsets, ["changed"])
            pos = text.index("return changed")
            self.assertTrue(any(a <= pos < b for a, b in spans))


if __name__ == "__main__":
    unittest.main()
