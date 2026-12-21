# Automatic proof attempts

`scripts/prove.sh` runs the `lean4` Claude Code plugin's `/lean4:autoprove`
command, then uses [Lean's official comparator](https://github.com/leanprover/comparator)
to decide whether the requested theorems were proved.

## Registered Lean modules

The central gate builds every module in the root Lake package’s `lean_lib` registrations.
Dedicated library or module builds cover their registered members. The gate groups the
remaining modules into batches of up to 16 and audits the compiled objects of every
gate-built `tests.lean` and `bench` module together: test-owned axioms, a declaration that
reaches `sorryAx` through another declaration (a `def` that failed to elaborate under
`#guard_msgs` keeps the value `sorry`, #1032), and any direct `sorryAx` in `bench`. Run `bash scripts/local_gate.sh --list` to see these commands. Dedicated direct Lean checks still run where a
regression depends on re-elaborating a source file. A Lean error in any registered module
fails the gate, including registrations without a dedicated command.

A `sorry` warning in any of these modules fails the gate as well, except in a
`VeriTile/Staging/` file listed with its reason in `scripts/sorry-module-allowlist.txt`.
Each entry must be the normalised path (no `.` or `..` component) of a `.lean` file
that exists in the checkout.
The module list fails the gate when it is empty, or when it misses a module that
`lake query <lib>:modules` reports for a root library; a glob over a missing
directory makes that query fail.

## Setup

Use Linux with Landlock ABI v4 or newer and a working systemd user service. Install
Go 1.24+, the project's Lean toolchain, Python 3, and ripgrep (`rg`).
The Claude Code `lean4` plugin is needed only for agent-driven proof attempts
through `scripts/prove.sh`; the artifact and bench audits do not need it.
Build the judge tools once, outside the project (to avoid copying them into each
judging workspace):

```bash
scripts/setup-comparator.sh /tmp/veritile-proof-tools
export PATH="/tmp/veritile-proof-tools/bin:$PATH"
lake build VeriTile VeriTileFull
```

The installer pins upstream comparator commit
`2a00b30df5e9173e70c4e4ec669fdf03da3163b9`, which targets Lean 4.29.0,
its lockfile's lean4export revision, and landrun commit
`5283024a2f49b28046c3b4a06d7d775c058d4d80`. Revisit these pins when upgrading
Lean. The landrun pin preserves the CLI argument handling expected by this
comparator version. `COMPARATOR_BIN` may specify another compatible official comparator
executable; `landrun` and `lean4export` must be on `PATH`.

The prerequisite check uses comparator's `--best-effort` filesystem settings
and separately requires strict Landlock TCP mediation. This supports ABI v4
while keeping filesystem and network isolation mandatory. Run the checks from
the host shell when an enclosing workspace sandbox denies access to the
systemd user bus.

For the pinned Lean 4.29 checker, the installer backports the upstream
[string-literal replay fix](https://github.com/leanprover/lean4/commit/94e0a0e4f6f4c3fa207aa7738fdd198067b4b3de).
It checks the exact checker source before and after applying the patch. The
fix replays `String.ofList` and `Char.ofNat` before declarations that reduce
string literals; these implicit dependencies are absent from ordinary
constant traversal. Both definitions are still checked by the kernel.
Statement comparison, axiom checks, kernel replay and sandboxing remain enabled.

## Usage

```bash
scripts/prove.sh path/to/Task.lean --theorem MyKernel.correctness
scripts/prove.sh path/to/Task.lean --theorem MyKernel.correctness \
  --theorem MyKernel.equivalence --max-cycles 20 \
  --prompt "Try induction on n first."
```

Replace the schematic path and names with your task. The file must be inside
this project. **`--theorem` is required** and repeatable: the caller selects the
fully qualified declarations to judge, before the agent runs. The default
limit is five proof cycles. Only those selected theorems and their dependencies
are judged; this is not a claim that every declaration in the file is proved.

## Judgment and logs

Before proof search, the runner copies the original file, project Lean sources,
Lake configuration, and dependency/build cache into an independent temporary
workspace. This needs temporary disk space for `.lake` (reflinks are used where
supported). After the agent exits, only its resulting source file is admitted
to that workspace. The agent's build artifacts and changes to imports or
configuration are not copied back into the judge.

Comparator builds and compares `ComparatorChallenge` and `ComparatorSolution`,
checks the selected statements and their referenced definitions, checks for
unpermitted axioms, and replays the exported proof in Lean's kernel. The allowed
axioms are exactly `propext`, `Quot.sound`, and `Classical.choice`. The runner uses
upstream's systemd AF_UNIX restriction along with comparator's landrun sandbox.
It never falls back to matching agent text or compiler output.

- Exit 0: official comparator accepted all selected theorems.
- Nonzero: rejection, missing tools, unavailable sandbox, invalid arguments, or
  another execution failure. An agent's success report cannot override this.

Each attempt writes `Logs/<basename>_<unique-id>/` with the original challenge,
candidate source, comparator configuration and output, agent JSON stream,
input-source hashes, and `result.json` containing the two exit codes and the
comparator binary hash. The temporary copy of the build cache is removed.

The starting sources, dependencies, tools, and host must be trusted. This
wrapper runs a local coding agent with filesystem access; it does not isolate
a hostile agent from the host. Use separate solver/judge machines for that
threat model. Comparator compares declaration names exactly: private or
module-generated names in a statement can differ between the two modules and
be rejected even for a valid proof. Prefer public definitions for task statements
and their specification/kernel dependencies.

## Regression checks

With the judge tools on `PATH`, run:

```bash
python3 scripts/test_prove.py
```

These tests use the real comparator and a deterministic fake agent (no API
calls). They cover a valid proof, changed statements and definitions, extra
axioms, remaining `sorry`, deleted targets, and multiple requested theorems.

Proof search still depends on the installed `lean4` plugin version; record it
when reporting benchmark results. The previous benchmark setup used version
4.4.9 of the plugin.

## Source and documentation tools

`bash scripts/check-core-examples.sh` checks Python/Lean source correspondence
and both Real and FP proof entries for VectorAdd, RowWiseSum, and LogExp.
For corpus commands in this guide, use a checkout of
[VeriTileBench](https://github.com/VeriInfra-Lab/VeriTileBench) with its locked Lake dependencies.

`python3 scripts/check_docs.py` checks local file links in all tracked Markdown
documents and verifies generated reference pages. It does not fetch external
URLs. Edit references under `documents/`, then run
`python3 site/scripts/sync-docs.py` to regenerate the website copies.

`python3 scripts/spec_sheet.py` exports the current selected public declarations to
ignored `Logs/spec-sheets/`. Use `--out DIR` to change the output location or
pass Lean files to print individual cards. Full source paths distinguish
nested/repaired revisions. Generated cards are presentation aids; their lexical
flags do not establish specification independence or proof acceptance.

The declaration parser lives in `scripts/spec_sheet.py`; the standalone lexical
mask lives in `scripts/bench/lean_import_scan.py`. Source adapters and final inventory
checks share those implementations rather than keeping separate copies.

## Artifact checker

`scripts/check-artifact.sh` is the local release/CI gate for the Lean artifact.
It runs `lake build VeriTile VeriTileFull`, rejects Lean `sorry` warnings, runs
the official comparator on every proven library target in the manifest, checks declared axioms
against `scripts/artifact-axiom-whitelist.txt`, validates the per-kernel
registry in `scripts/kernel-manifest.tsv`, and checks README example links for
drift. It also resolves documented public API names with Lean through
`site/scripts/check-doc-api.py`.

`scripts/kernel-manifest.tsv` is the source of truth for public kernel/example
metadata: file, theorem symbol, theorem kind, verification status, source,
static config, label, and notes. See `documents/KernelManifest.md` before
adding a new public example or benchmark port.

```bash
scripts/check-artifact.sh
```

## Shared comparator gate

The artifact checker, `scripts/bench/check_ports.sh`, and `scripts/bench/audit_trust.sh` all
require the official comparator and the sandbox tools installed above. Missing
tools, export failures, and comparator rejections fail the gate. CI installs
the same pinned tools through `.github/actions/setup-comparator`.

The VeriTile workflow builds the library and the three worked examples on
pull requests and nightly (19:07 UTC). Its nightly or manual library audit runs
the full artifact checker. The fork targets run as one job in
`.github/workflows/targets.yml` on pull requests and nightly (18:17 UTC). No
hosted workflow except the website runs on main pushes, and hosted jobs skip
draft PRs and PRs from `coordinator/`, `agy/` and `codex/` branches, whose heads
the local gate checks (#1457; `scripts/check_workflows.py` enforces this). On the
hosted runner, the snapshot build and the fingerprint check leave out the modules in
`scripts/ci-hosted-skip.txt`, which need more memory than the runner has, and every
signed module that imports one; they print the list and report those statements as
skipped on hosted, not passed. The gate machine builds and checks them each night. A pull request whose diff touches any module in the hosted skip closure fails the hosted check in `.github/workflows/core.yml` (`check_frozen_statements.py --check-pr-diff`) and requires `local-gate`.
The variable that names the list is refused outside GitHub Actions, a list that
leaves no statement to check fails, and `check_frozen_base.py` lets the list only
shrink unless the coordinator's override names a new module (`hosted-skip:<module>`). VeriTileBench runs its full corpus build and comparator
replay daily at 04:00 Asia/Singapore (20:00 UTC) and on manual dispatch.

Local `scripts/bench/audit_tritonbench_g.sh` runs still cover all gates and the whole
corpus by default. To reproduce the CI stages separately:

```bash
scripts/bench/audit_tritonbench_g.sh --global-only
# Daily full scope (run indices 0–63):
AUDIT_TRUST_SHARD_COUNT=64 AUDIT_TRUST_SHARD_INDEX=0 scripts/bench/audit_trust.sh --final-inventory
# Optional public-entry audit (run indices 0–15):
AUDIT_TRUST_SHARD_COUNT=16 AUDIT_TRUST_SHARD_INDEX=0 scripts/bench/audit_trust.sh --ci-targets
```

Run every index for the selected shard count for a complete corpus audit. Both shard
variables are required, and sharding cannot be combined with named targets or
`--global-only`. A global-only result or a single shard is not a completed
audit. The existing sharded aggregate command also remains available: setting
the two variables on `scripts/bench/audit_tritonbench_g.sh` runs the global gates and
the selected shard together.

```bash
python3 scripts/check_comparator.py --library
python3 scripts/check_comparator.py --file bench/examples/VectorAdd/RealCorrect.lean --trust
python3 scripts/test_check_comparator.py
```

Routine checks freeze the current trusted project sources and build cache in
an independent temporary workspace. Comparator exports and replays the current
proofs against that source snapshot (`source-replay` mode). This is not a check
that statements stayed unchanged from a previous Git revision; specification
changes still require review. `prove.sh` retains its separate comparison against
the original task captured before the agent runs.

The library gate selects `proven` library rows from the manifest. Standalone
gates enumerate every theorem object retained in the file's Lean environment,
including private and macro-generated names, and expose checked aliases to
comparator. Definition-only fixtures report zero theorem targets and run a
separate trivial sentinel through comparator; this does not establish a kernel
correctness claim. Anonymous `example` commands that Lean does not retain as
theorem declarations are compilation tests, not inventoried proof targets.

The trust gate also retains its headline, statement, and circular-spec checks.
The aggregate bench audit performs compilation and comparator replay in one
trust pass. Batch workers share one independent snapshot, with separate output
modules, and concurrency accounts for export/replay memory. Raw `lake build`
remains the build step; use these gates for proof acceptance.

The final aggregate checks `scripts/bench/final_inventory.py`, source correspondence
and the imported benchmark review before the build and proof gates. Generic
source-parser regressions remain in `scripts/test_source_*.py`; they test
extraction and rejection behavior without supplying archived corpus evidence.

The allocation regressions run the production zeros/full gate and check that
dtype attributes resolve consistently while changed shapes, fill values,
precisions and reassigned pointers still fail.
The dtype regressions retain declared pointer types through self-advances and
reject unknown rebindings and arithmetic expressions that are not direct loads.
The helper regressions validate explicit same-file single-return arithmetic
JIT expansion. The helper list is bound to the exact Lean selector and argument
map; every macro argument must be fixed or explicitly listed as a symbolic
dtype (branch selectors cannot be symbolic). The expanded expression must
match its Lean assignment as an AST. Unknown
calls, side effects, rebinding, namespace aliases and ambiguous assignments
remain unresolved. This comparison neither exempts a port nor certifies its
unselected source profiles or numerical semantics.

`Source-audit materializations:` records a runtime integer binding followed by
a symbolic arange-size identity adapter. It pins the complete original Python
file, exact Lean selector and every macro argument, explicit region storage,
the integer metadata, and reviewed adapter source bytes. It preserves the
original parameter list and every original statement: the comparison Python
body gains the same two identity assignments. Mandatory extraction then compares
the complete straight-line statement/expression AST, including every `tl.rand`
argument, strict comparison, eager division, mask and store. Computed seeds or
sizes, unrecorded metadata, unsupported control flow, changed adapter sources,
and implicit profile composition are rejected. Its adapter dependency is
`VeriTile/Triton/DSL/RandomProfile.lean`; changed library bytes require renewed
review. The tests retain the actual compiled source as text fixtures and use an
explicit source-only harness, without fabricated correctness entries. All 24
original storage/seed configurations are checked by production source gates.
These comparisons do not certify native ABI admission, GPU execution or a port.

`Source-audit pointer-dtypes:` binds a direct Python pointer storage comparison
to the exact Lean selector and complete macro arguments. The reviewed registry
`bench/tritonbench_g/source_pointer_dtype_profiles.json` retains the original
full-source hash, both persistent-matmul native compile records, and their TTIR.
The profile verifies every native pointer against selected Lean region types,
and checks the actual TTIR signature and hashes. It checks all original branches
for rebinding, indirect uses and unsupported dtype guards before selecting only
an exact `pointer.dtype.element_ty == tl.<dtype>` if arm. Runtime guards remain.
No metadata means no dtype-branch selection. These profiles currently reject
composition with other Python source rewrites; they do not create boolean
constexprs, add exemptions, or certify native integer/IEEE semantics or launches.

In the same checkout, run `test_audit_gates.py` and a full corpus audit
sequentially. The regression suite creates deliberately invalid temporary ports
under `bench/tritonbench_g/`, which a concurrent full scan would also select.

Logs under `Logs/comparator-check-*` record source hashes, selected targets,
generated source, comparator configuration, diagnostics, binary hash, and exit
status. Temporary build-cache copies are removed when a batch finishes.

Explicit boolean source profiles use a `Source-audit constexpr:` JSON object with
`python` parameter values and the exact selected `lean.source`/`lean.args`. Every
key must be an original `tl.constexpr` parameter used only as an `if`/`if not`
guard. Metadata never derives a profile from defaults or dtype names. Unselected
branches remain outside that comparison view; runtime parameters and precision
differences remain checked. The profile regressions exercise production gates,
malformed metadata, mutated branches and non-guard uses.

The runtime scalar regressions cover explicit Python-float/fp32 ABI views.
Each view pins the original Python source, selected Lean macro arguments, and
reviewed Triton 3.7.1 sm90 compilation evidence in
`bench/tritonbench_g/source_runtime_abi_profiles.json`. Only supported scalar
Name loads receive the ABI conversion in the comparison view; tensor casts
remain visible. Integer objects, stale evidence, rebindings, and unsupported
uses fail extraction. The recorded offline compilations do not launch kernels
or certify other values, shapes, runtime types, or Lean numeric contracts.

The recorded extern regressions cover Pow's explicit rank-one order parameters
and its same-file helper, separately from the pure arithmetic helper whitelist.
The view binds the complete original Python source, conditional import chain,
exact Lean macro arguments and reviewed native record in
`bench/tritonbench_g/source_extern_profiles.json`. The two integer-zero order
parameters must come from the original wrapper's `(0,)` launch arguments.
Validation retains all twelve original parameters, checks both original
branches and compares the complete selected body as an AST. The helper's
existing fp32 cast remains explicit; no extra runtime ABI conversion is added.
This profile records fp32 `__nv_powf` dispatch for Triton 3.7.1/sm90 with block
size 32. It does not certify other imports, dtypes, native numerical results,
or a complete Pow contract. Invalid metadata, changed casts, pointer fields,
bindings or evidence fail the mandatory extraction gate, even for a port with
an existing translation marker.


### Merge-lane fingerprint scheduling (#969)

The default full gate still runs the complete signed fingerprint and witness
checks, including on main. The parallel section first builds all signed root
modules and interpreter executables and creates a separate comparator snapshot;
the fingerprint check, replays, interpreter regressions, and read-only Python/FP
suites may then overlap (bounded by `VERITILE_GATE_JOBS`; 1 is serial). The
default of four slots (#1456; five before) dispatches the fingerprint, the
first replay, the interpreter regressions and the FP suite in the first wave;
the plain Python suites start as soon as one of them ends. For several
simultaneous memory-constrained merge lanes, use `VERITILE_GATE_JOBS=3`; it
reduces overlap but preserves the same verdicts.
Commands are reported in the same order in both modes. The source-mutating
negative fork-target probes run exclusively after that section.

### Fixed-check experiment (#2526)

Use `scripts/local_gate.sh --parallel-fixed` to compare the candidate with the
unchanged default on the same commit. The option has no effect with
`--no-lean` or `VERITILE_GATE_JOBS=1`. After signed-root preparation, the
fingerprint and D2 elaboration checks use the prepared checkout. The witness
build and the fork probes each get a private checkout of HEAD under the
gate's temporary replay directory (`witnesses/` and `fork-tests/`). Each
checkout links `.lake/packages` to the lane's prepared packages and has a
separate copy of `.lake/build`, including the cached Lake traces. Budget for
both project build copies in addition to the comparator snapshot. The gate
checks each private tree for leftover changes before removing it.

The four commands enter the existing pool first, subject to its job bound
and per-reader Lean thread share. Their exit lines stay in manifest order.
A preparation failure fails the gate and retains the original schedule for
the remaining checks. The default awaits the paired gate comparisons.

### Read-only pools (#1456)

The full gate also runs two pools under the same `VERITILE_GATE_JOBS` bound.
Class A, the checks that run no Lean and no `lake build`, read no `.lake` and
write no source, runs first, before `check-core-examples.sh`; class B, the Lean
readers (`lake env lean`, or Python that runs it) that build nothing, runs
after the last `lake build`, when every `.olean` is final, and before the
compiled audit. Each class-B job gets `LEAN_NUM_THREADS` (else the CPUs the
gate may use) divided by the job count. Builds and the source-writing probes
stay serial. Consecutive serial `lake build` commands run as one Lake call of at
most `VERITILE_GATE_BUILD_BATCH` targets (default 16; 1 runs each command
alone); any other command ends such a call. If the call fails, or its log fails
the per-log `check_test_sorry.py` scan, each of its commands reruns alone, so
the gate still prints one exit line per command and names the failing one. `scripts/check_tree_clean.sh` runs after class A, after
`test_fork_targets.py` and after class B, and fails the gate when
`git status --porcelain` is not empty, so run the gate in a clean checkout of the commit under review.
A new check joins class A or B only if it builds nothing and writes no file
outside a temporary directory; `--no-lean` stays serial.

Only a coordinator lane cut from the pinned main commit may request
`bash scripts/local_gate.sh --lane-base=BASE_SHA`. Before passing this flag,
the coordinator must run the **trusted main** copy, not the candidate lane's
copy:
```sh
python3 "$MAIN_CHECKOUT/scripts/check_frozen_impact.py" --repo "$LANE" --base "$BASE_SHA"
```
Pass the flag only on exit 0 with an explicit `[SKIP]`.
The coordinator must treat both new scripts and the gate itself as gate
files when reviewing changes and must run the full check on any protected
change; never trust a candidate lane to authorize its own skip.
The impact check uses Lean's source-header dependency reader over the signed
modules' full local import closure. It requires a clean, distinct descendant
of the pinned main commit. A coordinator's linked `.lake/build` directory
is resolved only for mapping artifact paths; checked sources and tables
must belong to the tracked lane checkout. Any protected check script,
toolchain/Lake configuration, frozen table, deletion, aliased or uncertain
import, or other unknown input forces the complete fingerprint check. The gate explicitly prints the skip reason if it
is eligible. The frozen-base and witness checks still run. With no flag, on
main itself, or on any classification error, the complete check runs. The
fork-targets workflow additionally runs the full fingerprint check on the default
branch every four hours; that is not a skip lane. The full gate also compares
the source closure with the actual fingerprint program's imported modules
and uses a temporary built Lean fixture to check linked-build SKIP/RUN
decisions (no real frozen table is changed).
