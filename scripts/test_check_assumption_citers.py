#!/usr/bin/env python3
"""Mutation tests for check_assumption_citers.py and trust-report probes for A17/A18 (#1274).

`CitationCheck` needs no build. `TrustReportProbes` needs a built
`VeriTile.Dist.Meta.PrintTrustAssumptions`; its probes live in a temporary
file because a committed probe theorem would itself be a citer.
"""
import subprocess
import tempfile
import unittest
from pathlib import Path

from check_assumption_citers import (ASSUMPTIONS, EXPECTED_PYTHON, ROOT, SIGNED, check, citers,
                                     errors)

REGISTRY = (ROOT / ASSUMPTIONS).read_text(encoding="utf-8")
DOCUMENT = (ROOT / "documents/dist/PrimitiveSources.md").read_text(encoding="utf-8")
PYTHON = {name: "t08_reset_before_peer_write" for name in EXPECTED_PYTHON}
HEADER = "import VeriTile.Dist.Assumptions\nnamespace VeriTile.Tests\nopen VeriTile.Dist\n\n"
PROBES = HEADER.replace("Assumptions", "Meta.PrintTrustAssumptions") + """
example : TrustAssumptions.t08_reset_before_peer_write.sourceOrRationale = "PrimitiveSources.md §7 A17" := rfl
example : TrustAssumptions.t08_read_before_peer_write.sourceOrRationale = "PrimitiveSources.md §7 A18" := rfl
example : TrustAssumptions.t08_reset_before_peer_write.affectedKernels = ["Triton-distributed tutorial 08"] := rfl
example : TrustAssumptions.t08_read_before_peer_write.affectedKernels = ["Triton-distributed tutorial 08"] := rfl

theorem usingA17 (h : Assumption.t08_reset_before_peer_write) : Assumption.t08_reset_before_peer_write := h
theorem guardA17 (h : T08PeerWrite.resetOrdered) : T08PeerWrite.resetOrdered := h
theorem usingA18 (h : Assumption.t08_read_before_peer_write) : Assumption.t08_read_before_peer_write := h
theorem guardA18 (h : T08PeerWrite.readOrdered) : T08PeerWrite.readOrdered := h

/--
info: Trust assumptions used by usingA17:
  t08_reset_before_peer_write (semantic source)
-/
#guard_msgs in
#print_trust_assumptions usingA17

/--
info: Trust assumptions used by guardA17:
  t08_reset_before_peer_write (semantic source)
-/
#guard_msgs in
#print_trust_assumptions guardA17

/--
info: Trust assumptions used by usingA18:
  t08_read_before_peer_write (semantic source)
-/
#guard_msgs in
#print_trust_assumptions usingA18

/--
info: Trust assumptions used by guardA18:
  t08_read_before_peer_write (semantic source)
-/
#guard_msgs in
#print_trust_assumptions guardA18
"""


def run(extra=None, registry=REGISTRY, python=PYTHON, document=DOCUMENT):
    return errors({ASSUMPTIONS: registry, **(extra or {})}, python, document)


class CitationCheck(unittest.TestCase):
    def test_baseline_registry_only(self):
        self.assertEqual(run(), [])

    def test_real_repository(self):
        check()

    def assertRejects(self, extra, *keys, **kwargs):
        found = run(extra, **kwargs)
        for key in keys:
            self.assertTrue(any(key in line for line in found), (key, found))

    def test_direct_citer(self):
        self.assertRejects({"X.lean": HEADER + "theorem t (h : Assumption.t08_reset_before_peer_write) : True := trivial\n"},
                           "X.lean: VeriTile.Tests.t cites")

    def test_guard_only_citer(self):
        self.assertRejects({"X.lean": HEADER + "theorem g (h : T08PeerWrite.readOrdered) : True := trivial\n"},
                           "X.lean: VeriTile.Tests.g cites")

    def test_closure_through_carrier(self):
        # pre-review F1: the hub names only the carrier, never the assumption.
        carrier = HEADER + "structure Carrier where\n  order : Assumption.t08_read_before_peer_write\n"
        hub = HEADER + "theorem hub (c : Carrier) : True := trivial\n"
        second = HEADER + "theorem hub2 (h : hub = hub) : True := trivial\n"
        self.assertRejects({"C.lean": carrier, "H.lean": hub, "S.lean": second},
                           "C.lean: VeriTile.Tests.Carrier", "H.lean: VeriTile.Tests.hub cites",
                           "S.lean: VeriTile.Tests.hub2 cites")

    def test_mentions_outside_declarations(self):
        for text in ("local notation \"R\" => Assumption.t08_reset_before_peer_write\n",
                     "open VeriTile.Dist.T08PeerWrite renaming resetOrdered → r\n",
                     "instance : Inhabited (PLift T08PeerWrite.resetOrdered → True) := ⟨fun _ => trivial⟩\n",
                     "example (h : T08PeerWrite.readOrdered) : True := trivial\n"):
            with self.subTest(text=text):
                self.assertRejects({"X.lean": HEADER + text}, "X.lean: <line 5:")

    def test_decorated_and_arm_continuations(self):
        text = (HEADER + "set_option maxHeartbeats 0 in\n@[simp] private theorem p (h : T08PeerWrite.resetOrdered) : True := trivial\n"
                "def f : Nat → Prop\n| 0 => Assumption.t08_read_before_peer_write\n| _ => True\n")
        self.assertRejects({"X.lean": text}, "X.lean: VeriTile.Tests.p cites", "X.lean: VeriTile.Tests.f cites")

    def test_comments_strings_and_name_literals_are_not_citations(self):
        text = (HEADER + "-- Assumption.t08_reset_before_peer_write\n/-- resetOrdered -/\n"
                "def n : List Lean.Name := [`Assumption.t08_read_before_peer_write, `resetOrdered]\n"
                "def s : String := \"readOrdered\"\n")
        self.assertEqual(run({"X.lean": text}), [])

    def test_double_backtick_is_a_reference_outside_registry_arrays(self):
        # D1 option C: ``n resolves to a constant; only the two registry arrays list it as data.
        self.assertIn("``T08PeerWrite.resetOrdered", REGISTRY)
        elab = HEADER + "elab \"rpSneak\" : term => return Lean.mkConst ``VeriTile.Dist.T08PeerWrite.resetOrdered\n"
        self.assertRejects({"X.lean": elab}, "X.lean: <line 5: elab>")
        named = HEADER + "def k : Lean.Name := ``Assumption.t08_read_before_peer_write\n"
        self.assertRejects({"X.lean": named}, "X.lean: VeriTile.Tests.k cites")

    def test_indented_declaration_after_allowed_entry(self):
        entry = "def t08_read_before_peer_write : Prop := T08PeerWrite.readOrdered\n"
        registry = REGISTRY.replace(entry, entry + "  def rpHidden : Prop := T08PeerWrite.readOrdered\n")
        self.assertNotEqual(registry, REGISTRY)
        user = HEADER + "theorem rpUses (h : Assumption.rpHidden) : True := trivial\n"
        self.assertRejects({"X.lean": user}, f"{ASSUMPTIONS}: VeriTile.Dist.Assumption.rpHidden cites",
                           "X.lean: VeriTile.Tests.rpUses cites", registry=registry)

    def test_custom_hash_command_after_allowed_entry(self):
        entry = "def t08_read_before_peer_write : Prop := T08PeerWrite.readOrdered\n"
        user = HEADER + "theorem rpUses (h : Assumption.rpHid) : True := trivial\n"
        for command in ("#Mk", "#k"):
            with self.subTest(command=command):
                registry = REGISTRY.replace(entry, entry + command + " rpHid := T08PeerWrite.readOrdered\n")
                self.assertNotEqual(registry, REGISTRY)
                line = registry.count("\n", 0, registry.index(command + " rpHid")) + 1
                self.assertRejects({"X.lean": user}, f"{ASSUMPTIONS}: <line {line}: {command}> cites",
                                   registry=registry)

    def test_stale_entry(self):
        registry = REGISTRY.replace("opaque readOrdered : Prop", "opaque readOrderedGone : Prop")
        self.assertRejects({}, "listed VeriTile.Dist.T08PeerWrite.readOrdered no longer cites", registry=registry)

    def test_python_mentions(self):
        self.assertRejects({}, "gen.py: unreviewed Python", python={**PYTHON, "gen.py": "x = 'resetOrdered'"})
        missing = dict(PYTHON)
        missing.pop("scripts/test_check_assumption_citers.py")
        self.assertRejects({}, "expected Python mention missing", python=missing)

    def test_signed_statement_hash(self):
        heading = next(iter(SIGNED))
        start = DOCUMENT.index(heading)
        cell = DOCUMENT.index("| Statement | ", start)
        changed = DOCUMENT[:cell + 20] + "X" + DOCUMENT[cell + 21:]
        self.assertRejects({}, heading + ": signed Statement SHA-256", document=changed)

    def test_probes_would_be_rejected_if_committed(self):
        found = {decl for _, decl in citers({ASSUMPTIONS: REGISTRY, "P.lean": PROBES})}
        self.assertLessEqual({"VeriTile.Tests.usingA17", "VeriTile.Tests.guardA17",
                              "VeriTile.Tests.usingA18", "VeriTile.Tests.guardA18"}, found)


class TrustReportProbes(unittest.TestCase):
    def test_registry_and_guards_report_their_owner(self):
        with tempfile.TemporaryDirectory(prefix="a17-a18-probe-") as temp:
            path = Path(temp) / "Probe.lean"
            path.write_text(PROBES, encoding="utf-8")
            result = subprocess.run(["lake", "env", "lean", str(path)], cwd=ROOT,
                                    capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
