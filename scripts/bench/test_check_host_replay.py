"""Mutation tests operate after pin validation to exercise the checks themselves."""
import ast
import unittest

if __package__:
    from . import check_host_replay as host
else:
    import check_host_replay as host


class HostReplay(unittest.TestCase):
    def reject(self, name, check, old, new, diagnostic):
        source = host.SOURCES[name][0].read_text()
        self.assertEqual(source.count(old), 1)
        with self.assertRaisesRegex(ValueError, diagnostic):
            check(ast.parse(source.replace(old, new)))

    def test_repeat_count(self):
        self.reject("T01", host.t01, "NUM_REPEAS = 20", "NUM_REPEAS = 1", "20 repeats")

    def test_conditional_reset(self):
        self.reject("T01", host.t01, "        signal.fill_(0)",
                    "        if iters == 0: signal.fill_(0)", "conditional")

    def test_stream(self):
        self.reject("T01", host.t01, "stream = torch.cuda.current_stream()",
                    "stream = torch.cuda.Stream()", "stream change")

    def test_signal_bank(self):
        self.reject("T04", host.t04, "act_pos = 1", "act_pos = 0", "signal sequence")

    def test_unexpected_clear(self):
        self.reject("T04", host.t04, "act_pos = 1",
                    "signal_buf.zero_()\n    act_pos = 1", "no-clear")

    def test_dispatch_count(self):
        self.reject("T04", host.t04, "for round in range(1, 4)", "for round in range(1, 3)", "round count")

    def test_disabled_quant(self):
        self.reject("T04", host.t04, 'action="store_true"', 'action="store_false"', "opt-in")

    def test_ordering(self):
        self.reject("T04", host.t04, "        act_pos ^= 1",
                    "        act_pos ^= 1; torch.cuda.synchronize()", "inter-launch")

    def test_no_sync_clear(self):
        self.reject("T05", host.t05, "symm_sync_buf.fill_(0)", "symm_sync_buf.fill_(1)", "sync buffer")

    def test_k11_stream(self):
        self.reject("T05", host.t05, "scatter_bufs, local_rank, stream)",
                    "scatter_bufs, local_rank, wrong_stream)", "scatter stream")

    def test_k10_persistence(self):
        self.reject("T05", host.t05, "num_sms=-1", "num_sms=2", "persistent branch")

    def test_d1_enabled_cas(self):
        self.reject("D1-fixed", lambda t: host.d1(host.pinned("D1"), t), "is_intra_node = False",
                    "is_intra_node = True", "K11 disabled")

    def test_d1_conditional_mid(self):
        self.reject("D1-fixed", lambda t: host.d1(host.pinned("D1"), t),
                    "is_intra_node = False\n    nvshmem_barrier_all_on_stream()",
                    "is_intra_node = False\n    if is_intra_node: nvshmem_barrier_all_on_stream()",
                    "conditional")


if __name__ == "__main__":
    unittest.main()
