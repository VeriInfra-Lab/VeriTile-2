"""CPU checks of the two D1 requests. The launch spy never simulates a copy."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import MagicMock, patch

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
from gpurun import run

ROOT = SCRIPTS.parent
BATCH = ROOT / "experiments/interp_gpu/batches/d1-receiver-wrap-001"
SOURCE = ROOT / "bench/dist/moe/all_to_all_single_2d/all_to_all_single_2d.py"


class ReceiverRequests(unittest.TestCase):
    def test_pin_and_shape(self):
        check = run.load_entry(str((BATCH / "harness.py").relative_to(ROOT)) + "::check_source", ROOT)
        check(SOURCE)
        with self.assertRaises(ValueError):
            check(SOURCE.with_name("all_to_all_single_2d_fixed.py"))
        shape = run.load_entry(str((BATCH / "harness.py").relative_to(ROOT)) + "::tile_shape", ROOT)
        self.assertEqual([shape(h) for h in (1, 2, 3, 2049)],
                         [(2048, 1), (1024, 2), (512, 4), (1, 4096)])
        with self.assertRaises(ValueError):
            shape(0)

    def test_requests(self):
        batch = run.load_batch(BATCH)
        self.assertEqual((batch["mode"], batch["requires"]["gpus"]), ("compare", 1))
        self.assertEqual([t["id"] for t in batch["tests"]], ["receiver/control", "receiver/candidate"])
        maximum = 2**31 - 1023
        pad = 2**30
        for test, n in zip(batch["tests"], (maximum - 1, maximum)):
            entry = run.load_entry(test["entry"], ROOT)
            self.assertEqual(test["frontend"], "triton-dist")
            self.assertEqual(test["launch"], {"count": n, "hidden_dim": 2})
            self.assertEqual({s["name"]: (s["dtype"], s["shape"]) for s in test["outputs"]}, {
                "rows": ("int64", [12]), "splits": ("int32", [2]),
                **{k: ("bf16", [12, 2]) for k in ("source", "before", "after")}})
            outputs = {s["name"]: MagicMock(device="gpu") for s in test["outputs"]}
            torch = MagicMock()
            recv, out = MagicMock(), MagicMock()
            torch.full.side_effect = [recv, out]
            kernel = MagicMock()
            module = SimpleNamespace(__file__=SOURCE, cp_from_recv_buf=kernel)
            name = "triton_dist.kernels.nvidia.all_to_all_single_2d"
            with patch.dict(sys.modules, {"torch": torch, name: module}):
                entry({}, outputs, test["launch"])
            self.assertEqual([c.args for c in torch.full.call_args_list], [
                ((pad + 2 * maximum + 1024, 2), 37), ((pad + n + 1024, 2), -127)])
            self.assertEqual(torch.tensor.call_args_list[0].args, ([n, 0],))
            self.assertIs(torch.tensor.call_args_list[0].kwargs["dtype"], torch.int32)
            offsets = torch.tensor.call_args_list[1].args[0]
            self.assertEqual(len(set(offsets)), 12)
            self.assertTrue({0, n - 1, n, pad - 1, pad, -pad, -1} <= set(offsets))
            self.assertTrue(all(0 <= pad + i < pad + n + 1024 for i in offsets))
            kernel.__getitem__.assert_called_once_with((2,))
            launch = kernel.__getitem__.return_value
            launch.assert_called_once_with(
                0, 0, 2, torch.zeros.return_value, output_ptr=out.__getitem__.return_value,
                recv_buf_ptr=recv.__getitem__.return_value, output_split_ptr=torch.tensor.return_value,
                WORLD_SIZE=2, MAX_M=maximum, HIDDEN_DIM=2, BLOCK_SIZE_M=1024, BLOCK_SIZE=2,
                IS_INTRA_NODE=False, num_warps=32)
            self.assertIn((slice(pad, pad + n),), [c.args for c in out.__getitem__.call_args_list])
            self.assertIn((slice(pad, pad + 2 * maximum),), [c.args for c in recv.__getitem__.call_args_list])
            for dst in outputs.values():
                dst.copy_.assert_called_once()
            self.assertEqual(torch.cuda.synchronize.call_count, 3)
