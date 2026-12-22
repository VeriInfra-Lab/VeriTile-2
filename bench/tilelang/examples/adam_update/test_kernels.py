"""Unit tests for TileLang AdamUpdateGridLaunch (Lion update, #2585, Part A).

Runs cleanly under stdlib Python 3 (no GPU, TVM, TileLang, or PyTorch required):
1. Verifies exact-real reference wrappers in `kernels.py` against `lion_param_spec` and
   `lion_momentum_spec` across positive, negative, and zero Lion update directions,
   commuted momentum addition, inactive tail preservation, and both negative controls
   (`adam_update_wrong_sign`, `adam_update_unmasked`).
2. Runs the AST correspondence check and all 5 negative mutation controls in
   `check_correspondence.py`.
"""
import importlib.util
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent


def _load_local(mod_name: str, filename: str):
    spec = importlib.util.spec_from_file_location(mod_name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


corr = _load_local("tl_adam_update_corr", "check_correspondence.py")
kernels = _load_local("tl_adam_update_kernels", "kernels.py")


class TileLangAdamUpdateTests(unittest.TestCase):
    def test_adam_update_witness_all_sign_branches_and_negatives(self):
        # Matches Check.lean witness: M = 4, N = 3, lr = 0.25, wd = 0.5, beta1 = 0.5, beta2 = 0.5
        lr, wd, beta1, beta2 = 0.25, 0.5, 0.5, 0.5
        p_init = [2.0, 4.0, 8.0, 99.0]
        grads = [1.0, -2.0, 2.0]
        ea_init = [3.0, -4.0, -2.0, -55.0]

        p_out, ea_out = kernels.run_adam_update_ref(p_init, grads, ea_init, lr, wd, beta1, beta2)
        p_comm, ea_comm = kernels.run_adam_update_commuted_ref(p_init, grads, ea_init, lr, wd, beta1, beta2)
        p_bad_sign, _ = kernels.run_adam_update_wrong_sign_ref(p_init, grads, ea_init, lr, wd, beta1, beta2)
        p_unmasked, ea_unmasked = kernels.run_adam_update_unmasked_ref(p_init, grads, ea_init, lr, wd, beta1, beta2)

        self.assertEqual(p_out, [1.5, 3.75, 7.0, 99.0])
        self.assertEqual(ea_out, [2.0, -3.0, 0.0, -55.0])
        self.assertEqual(p_comm, p_out)
        self.assertEqual(ea_comm, ea_out)

        # Matches closed-form Lion specs on active lanes 0..2
        for i in range(3):
            self.assertAlmostEqual(
                p_out[i],
                kernels.lion_param_spec(p_init[i], ea_init[i], grads[i], lr, wd, beta1),
                places=14,
            )
            self.assertAlmostEqual(
                ea_out[i],
                kernels.lion_momentum_spec(ea_init[i], grads[i], beta2),
                places=14,
            )

        # Wrong-sign negative control disagrees on nonzero update lanes 0 and 1
        self.assertEqual(p_bad_sign[0], 2.0)
        self.assertNotEqual(p_bad_sign[0], p_out[0])
        self.assertNotEqual(p_bad_sign[1], p_out[1])

        # Unmasked negative control corrupts tail lane 3
        self.assertEqual(p_unmasked[3], 0.0)
        self.assertEqual(ea_unmasked[3], 0.0)
        self.assertNotEqual(p_unmasked[3], p_init[3])
        self.assertNotEqual(ea_unmasked[3], ea_init[3])

    def test_source_correspondence_and_self_test(self):
        corr.run_self_test()


if __name__ == "__main__":
    unittest.main()
