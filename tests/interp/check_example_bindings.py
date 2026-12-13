"""Exercise file-runner and example-spec binding mismatches through the driver."""
import json
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "experiments/interp_gpu/specs/examples"
EXAMPLE_PREFIX = "VeriTile.Bench.Examples."


def resolve_example_module(replacement: str, root: Path = ROOT) -> Path:
    """Resolve a qualified example Lean declaration name to its repository module path."""
    if not all(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_']*", part) for part in replacement.split(".")):
        raise ValueError(f"invalid qualified kernel.lean name: {replacement}")
    parts = replacement.removeprefix(EXAMPLE_PREFIX).split(".")
    if not replacement.startswith(EXAMPLE_PREFIX) or len(parts) < 2:
        raise ValueError(f"invalid qualified kernel.lean example name: {replacement}")
    # Match experiments/interp_gpu/specs/examples/run.py: examples may define kernels directly
    # in the family namespace (e.g. LogExp) or in a submodule (e.g. RowWiseMax.Kernels).
    module_path = (Path("bench", "examples", *parts[:-1]) if len(parts) > 2
                   else Path("bench", "examples", parts[0], "Kernels"))
    if not (root / module_path.with_suffix(".lean")).is_file():
        raise ValueError(f"kernel.lean file does not exist: {module_path}.lean")
    return module_path


def lookup_lean_kernel(module_name: str, declaration: str, root: Path = ROOT):
    """Look up a Lean kernel definition using the same helper as the example driver."""
    return subprocess.run(
        ["lake", "env", "lean", "--run", "scripts/ExampleSourceStages.lean", module_name, declaration],
        cwd=root,
        capture_output=True,
        text=True,
    )


def verify_replacement_defined(name: str, replacement: str, root: Path = ROOT, lookup=None) -> Path:
    """Ensure a replacement kernel.lean name resolves to a real Lean definition."""
    try:
        module_path = resolve_example_module(replacement, root=root)
    except ValueError as exc:
        raise ValueError(f"{name}: {exc}") from exc
    runner = lookup if lookup is not None else lookup_lean_kernel
    checked = runner(".".join(module_path.parts), replacement, root)
    if checked.returncode != 0:
        detail = (checked.stdout + checked.stderr).strip()
        raise ValueError(f"{name}: replacement kernel lookup failed for {replacement}: {detail}")
    return module_path


def load_spec(name: str, examples_dir: Path = EXAMPLES) -> dict:
    return json.loads((examples_dir / (name + ".json")).read_text())


def check_cases(cases, root: Path = ROOT, examples_dir: Path = EXAMPLES,
                verify=verify_replacement_defined, run_driver=None):
    """Verify every replacement kernel exists and is rejected by the example driver."""
    for name, replacement in cases:
        try:
            verify(name, replacement, root=root)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        document = load_spec(name, examples_dir=examples_dir)
        correct = document["kernel"]["lean"]
        document["kernel"]["lean"] = replacement
        with tempfile.TemporaryDirectory() as work:
            mutant = Path(work) / (name + ".json")
            mutant.write_text(json.dumps(document))
            if run_driver is not None:
                run = run_driver(mutant, root)
            else:
                run = subprocess.run(
                    ["uv", "run", "--no-project", "--python", "3.11", "--script",
                     str(examples_dir / "run.py"), str(mutant)],
                    cwd=root,
                    capture_output=True,
                    text=True,
                )
            expected = f"{name}: kernel.lean must name the registered mirror source {correct}, got {replacement}"
            if run.returncode != 1 or expected not in run.stderr:
                raise SystemExit(f"{name}: expected a registration mismatch; got {run.returncode}\n{run.stderr}")
        print(f"{name}: rejected {replacement}", flush=True)


def check_missing_replacement_rejected(name: str, missing: str, root: Path = ROOT,
                                       verify=verify_replacement_defined):
    """Negative self-check: a missing replacement declaration must fail verification."""
    try:
        verify(name, missing, root=root)
    except ValueError as exc:
        if "unknown kernel definition" not in str(exc):
            raise SystemExit(f"{name}: unexpected failure for missing replacement {missing}: {exc}") from exc
        print(f"{name}: missing replacement rejected ({missing})", flush=True)
        return
    raise SystemExit(f"{name}: expected missing replacement {missing} to fail lookup")


def main():
    original = load_spec("LogExp")["kernel"]["lean"]
    optimized = load_spec("LogExpOptimized")["kernel"]["lean"]
    row_max = load_spec("RowWiseMax")["kernel"]["lean"]
    cases = [
        ("LogExp", optimized),
        ("LogExpOptimized", original),
        ("RowWiseMax", row_max.rsplit(".", 1)[0] + ".row_wise_max_inlinedKernel"),
    ]
    check_cases(cases)
    check_missing_replacement_rejected("RowWiseMax", row_max.rsplit(".", 1)[0] + ".inlinedKernel")

    runner = ROOT / ".lake/build/bin/veritile-run"
    bindings = json.loads(subprocess.check_output([runner, "--example-sources"]))
    bindings["MissingExample"] = bindings["VectorAdd"]
    with tempfile.TemporaryDirectory() as work:
        extra = Path(work) / "extra-runner"
        extra.write_text("#!/usr/bin/env python3\nimport sys\n"
                         "assert sys.argv[1:] == ['--example-sources']\n"
                         f"print({json.dumps(bindings)!r})\n")
        extra.chmod(0o755)
        run = subprocess.run(["uv", "run", "--no-project", "--python", "3.11", "--script",
                              str(EXAMPLES / "run.py"), "--runner", str(extra)],
                             cwd=ROOT, capture_output=True, text=True)
        expected = "file-runner bindings without an example spec: MissingExample"
        if run.returncode != 1 or run.stderr.strip().splitlines()[-1:] != [expected]:
            raise SystemExit(f"expected the missing-spec diagnostic, got {run.returncode}\n{run.stderr}")
        print(expected, flush=True)


if __name__ == "__main__":
    main()
