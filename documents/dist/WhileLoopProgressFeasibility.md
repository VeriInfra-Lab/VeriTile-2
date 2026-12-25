# Feasibility of a general `while` reading in `Scale/` (#2879)

UNSIGNED NOTE. Read-only analysis for owner list 80 item 7c (reassigned by owner list 81 item 2).
Base `fork/main` `c9872e3ca`. No code, signed text or ledger value changes. Source lines are pin
lines of `bench/tilelang/deepep_v1/intranode/` (`DD` = `dispatch.py`, `DC` = `combine.py`). This
note follows owner list 81 item 10: the poll-loop progress clause is a new, separately numbered
assumption (#2882), A3 keeps its text and hash, N is a theorem parameter, and conclusions cover
only runs in which the peer makes progress within N steps.

## Answer

**Feasible, if it is built from new definitions only.** No `Exec.*` or `Scale.*` definition is
signed today: `FrozenDefinitions.tsv` has 0 rows for either namespace. The reading uses only
the signed `Statement` (line 4757), `AgentProgram` (lines 2713–2722) and `Next` (lines 3520–3525),
and it does not change them. There are three conditions:

1. **Do not edit the 527-definition closure of #2887.** Rows 7–10 of #2887 would freeze
   `Exec.counterShape`, `counterFx`, `checkCounter`, `counterBounds`, `stmtsFx`, `Cursor.site`,
   `localPrefix`, `effect`, `guardCut` and `resolveCut`. The design below adds definitions beside
   them. Neither `Nested.*`, `Unroll.*`, `Scoped.*` nor `WarpShuffle.*` is in that closure.
2. **Purely local non-counter `while` loops stay refused.** None of K25–K28 has one: every one of
   their loops contains a communication site.
3. **`break` and `continue` need a wrapper program state.** `Statement` is signed, so the design
   cannot add an "end of iteration" constructor.

**Scope correction.** The ticket counts eight loops, which are the K25/K26 loops. K25–K28 have
eleven `while` loops in all. K28 adds `DC:171`, `DC:242` and `DC:285`, and K27 has none (`DC:52`
is a `T.serial` loop).

| Loop | Kind | Has an event in every round | Leaves by |
| --- | --- | --- | --- |
| `DD:332`, `DD:601` | token (sender) | yes: `T.sync_threads(id, n)` at `DD:410` / `DD:652` | condition |
| `DD:343`, `DD:612` | token (chunk) | **no**: the `continue` paths at `DD:353–354` / `DD:623` have no site, if `T.shuffle_elect` lowers to a lane test (F6/F6b) | condition |
| `DD:451`, `DD:693` | token (receiver) | yes: `T.sync_threads(id, n)` at `DD:461` / `DD:703` | condition |
| `DC:171` | token (sender) | yes: `T.sync_threads(id, n)` at `DC:216` | condition |
| `DD:452`, `DD:694` | poll | yes: `T.ld` at `DD:453` / `DD:695` | `break` at `DD:458` / `DD:700` |
| `DC:242–265` | poll (peer = reduction warps of the same CTA) | yes: `T.ld` at `DC:253`, `T.st` at `DC:255` | `break` at `DC:249` |
| `DC:285–287` | poll (warp vote) | yes: `T.ld` at `DC:286` | `T.warp_any` false |

## 1. Design

- **W1, cursor level (the main part).** A new module `Scale/CursorWhile.lean`, following the
  F7c pattern of `Unroll.program` (`CursorLoop.lean:1–40`, `:471`). Its program is
  `Nested.program` with one more stop: a `while` whose body contains a site.
  - At the stop, the condition is tested in the post-prefix frame, as the walk tests a branch
    (`CursorNested.lean:176–186`). When it is true, the cursor continues with the body followed
    by the loop again. When it is false, it continues after the loop.
  - This is the unfolding that `guardCut` already uses for signal-guarded loops (`Cursor.lean:224–228`,
    `CursorMeta.lean:349` `guardCut_while_unfold`). It is also the signed design of
    `AgentProgram` (`Dist/Exec.lean:35–36`): "a loop whose body holds an event is a program state
    that `next` returns again".
  - The reading needs no fuel and no N. A run that polls forever is an infinite run of the
    unchanged event semantics.
- **W2, break and continue.** The wrapper PC is `Cursor × List LoopExit`. A `LoopExit` records the
  statements after the loop and the loop itself, so `break` resumes at the first and `continue`
  at the second. Leaving an iteration reuses `Unroll.exitChecked` and `scopeRefusal`
  (`CursorLoop.lean:402–411`, DL-123), which enforce the F7d per-iteration scope
  (`Scoped.lean:161–166`, `:240`).
- **W3, event-free rounds inside one segment.** This is needed for `DD:343` and `DD:612`.
  - A new `Exec.variantFx` generalises `counterFx` (`Footprint.lean:1063`). It takes an int32
    variant `V`, for example `token_end_idx − token_idx`, and runs at most the initial `V` rounds.
    After each round it checks that `V` decreased and stays `≥ 0`, and it refuses the loop
    otherwise.
  - `runCounter` (`Stmt.lean:143`) is the special case in which `V` is the bound minus the
    counter and falls by exactly 1.
  - The variant is a per-loop table entry. It replaces the per-kernel rewrite, not the proof.
- **W4, the vote condition at `DC:285`.** The test is a warp exchange, so the stop uses the
  `T.warp_any` exchange cut (F6/F6b) rather than a local test. `WarpShuffle.lean:493–518` already
  checks convergence for this loop.
- **W5, launch.** A new `While.launchAt` wraps the launch that K25/K26/K28 use. It comes with a
  lemma stating that, on a body with no site-holding `while`, it equals the existing launch, as
  `segment_eq` and `next_eq` state for F7c. This is the owner list 81 item 14 (d) pattern: a
  wrapper plus a simulation, with no change to a signed definition. K22 and K24 rows keep their
  launch.

## 2. Fit

- **Fits:**
  - the PC-machine semantics (`Dist/Exec.lean:27–39`);
  - the walk's `.cond` arm;
  - the F7c scope machinery;
  - the F7d lowering, which needs only the line "termination is the executor's counter rule" at
    `Scoped.lean:164` reworded for site-holding loops.
- **Does not fit without new code:**
  - `Cursor.code` and `localPrefix` (`Cursor.lean:110–120`) put a site-holding `while` in the local
    prefix and refuse it, so W1 must sit in the walker, as F7c does;
  - `Exec.stmtFx` maps every `while` to `counterFx` (`Footprint.lean:1138`), so W3 is reachable only
    from the new walker, never from `stmtsFx`.

## 3. Cost and saving

| Item | Estimate (agent-hours) |
| --- | --- |
| W1 and W2 (sound footprints, `next_determine`, the walk's sequential meaning, exit checks) | 14–22 (F7c is 874 lines) |
| W3 | 3–5 |
| W4 | 4–6, after F6/F6b |
| W5 and tests, plus the DL-121/DL-122 limits text | 6–10 |
| **Total** | **27–43** |

The switch saves the eleven named counter-form rewrites of option (b) and their faithfulness
lemmas and limits rows, about 25–40 agent-hours: K26 shares K25's form, and the nested pairs share
work.

So the hours are about even. The gains are of another kind:
- one reading to sign instead of eleven rewrites;
- no source rewrite between the pin and the model;
- safety conclusions (no data race) can cover all runs, including runs that never leave a poll
  loop. Only "completes" needs N. This last point is an inference: check it against the K25–K28
  statement forms.

The token-loop progress proofs of owner list 80 item 7a are needed under both designs. Under the
general reading they become variant lemmas. The work started under owner list 81 item 6c
therefore carries over, except for the counter-form rewrites themselves.

## 4. Risks

- **The new poll-loop assumption (#2882).** Its draft says each named loop "is read as a loop of
  at most N rounds".
  - Under the general reading the model already runs the loop round by round. The assumption is
    then only the run restriction: every execution of each named loop leaves within N rounds,
    which is the "peer makes progress within N steps" condition.
  - If the assumption is signed with the "is read as" wording and the switch follows, its text
    describes a reading the model does not use.
  - Either decide the switch before signing it, or phrase it as a run restriction only, which
    fits both designs. The content is unchanged: four loops, including `DC:242–265`, and N a
    theorem parameter. A3 and rows 166 and 378 are unaffected either way.
- **Token-loop progress.**
  - `DD:332`, `DD:343`, `DD:601`, `DD:612`: `V = token_end_idx − token_idx` falls on every path
    (`DD:353`, `DD:406`). This follows from the loop body.
  - `DC:171`: `V` falls only if `num_max_send_tokens ≥ 1`, which is a launch value.
  - `DD:451` and `DD:693`: the body gives only `tail ≠ head` (`DD:456`). That the decrement
    `tail − head` is positive needs the sender's queue invariant. Under item 7a this goes back to
    the owner if it cannot be proved, under either design.
- **Simulation to the hand models.** The plan maps `DD:452` to one blocking wait
  (`K25-K26.md:124`, F8). Under the general reading, failed rounds must be stutter steps. Those
  rounds are acquire loads, which are atomic. In `DC:242–265`, however, failed rounds store at
  `DC:255` and may store at `DC:265`, so the K28 hand model needs a step for them. Not checked.
- **Schedule.** W1–W5 are on the K25/K26/K28 critical path, after F6/F6b.

## 5. Decision for the owner

Switch to the general reading before the K25/K26/K28 rows sign, or keep option (b).

If switching:
- keep the #2887 closure unedited;
- phrase the #2882 assumption as a run restriction;
- keep the item 7a progress proofs as variant lemmas.
