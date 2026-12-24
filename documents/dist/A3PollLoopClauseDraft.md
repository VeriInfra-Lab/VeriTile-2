# A3 clause (c): bounded poll loops of K25, K26 and K28 (draft for signature)

UNSIGNED DRAFT. Owner list 80 item 7 chose (b). Item 7b asks for the poll-loop fairness
assumption as an extension of A3 `spin_wait_one_blocking_event`, written as a before/after for
pre-review and signature. Conclusions read "runs where the peer makes progress within N steps".
Base: `fork/main` `4f887a0fd6efca254ae8e69324f02a35e54af1cc`. This branch changes only this file.
The edits in section 3 are applied after signature.

## 1. What changes

- **The signed A3 Statement changes.** Its SHA-256 goes from
  `1433c77ce98d17b03f54c3b5004e251bffe04216254f36f52b4957afb85d7dda` to
  `8e139afd2dbceaf160bbbb252145c25639bdd05459442ae01de54509113022a5` (UTF-8, no trailing LF). The
  edit makes two narrowing word changes and appends clause (c). Clauses (a) and (b) keep their text.
- **Frozen rows.** No statement text and no frozen definition hash changes. The opaque
  `VeriTile.Dist.Assumption.spin_wait_one_blocking_event` (`FrozenDefinitions.tsv` line 2741) stays
  as it is. Two signed rows take it as a Lean premise: row 166 `T05.BF16.source_ordered_launch` and
  row 378 `T05.BF16.OwnRank.source_ordered_launch` (K11). After the edit their premise names an
  entry that also has clause (c), which no T05 kernel reaches. Their statements are the same bytes.
- **Not covered: token loops (owner list 80 item 7a).** Their progress must be proved from the loop
  body, and is not registered here (section 2).

## 2. The loops

All lines are pin lines of the vendored `bench/tilelang/deepep_v1/intranode/` (TileScale `9ba8a605`).
K22, K23, K24 and K27 have no `while`.

| Kernel | Poll loop covered by (c) | Leaves when | Peer whose progress the run needs |
| --- | --- | --- | --- |
| K25 `dispatch_main` | `DD:452–458`, `while recv_thread_id_in_rank == 0` (receiver) | `break` at `DD:458` once the tail loaded at `DD:453` (`sys`, `acquire`) differs from the cached head (`DD:456`) | the sender group on rank `responsible_rank`, tail store `DD:412–418` |
| K26 `cached_dispatch_main` | `DD:694–700`, the same form | `break` at `DD:700` (load `DD:695`, test `DD:698`) | sender tail store `DD:654–660` |
| K28 `combine_main` | `DC:285–287`, `while T.warp_any(condvar <= expected_head and expected_head >= 0)` (reduction warps) | the warp vote is false over the `cta` acquire loads `DC:284` / `DC:286` | the lanes of warp 0, store `DC:255` to `shared_channel_tail_idx` |
| K28 `combine_main` | `DC:242–265`, `while lane_id < num_ranks` (warp 0, lanes `< num_ranks`) | `break` at `DC:249` once every reduction warp has set `warp_retired` (`DC:350`) | the reduction warps of the same block. Each round stores at `DC:255` and may store at `DC:265`, so rounds have effects |

Not covered: the token loops `DD:332`, `DD:343`, `DD:451` (K25), `DD:601`, `DD:612`, `DD:693` (K26)
and `DC:171` (K28). Their bodies advance their own counter: `token_idx += 1` at `DD:353`/`DD:406`
and `DD:622`/`DD:648`, `token_idx += num_round_tokens` at `DC:212`, and
`num_tokens_to_recv -= num_cur_recv_tokens` at `DD:514`/`DD:743`.

## 3. Before and after

**A3 Statement (`documents/dist/PrimitiveSources.md` line 1575).** Two in-place edits:

| Before | After |
| --- | --- |
| `Not covered: a loop whose body does anything` | `Not covered by (a) or (b): a loop whose body does anything` |
| `Nothing is assumed about termination: that the event ever fires is the forward-progress assumption of ticket #20` | `For (a) and (b) nothing is assumed about termination: that the event ever fires is the forward-progress assumption of ticket #20` |

The rest of the Statement keeps its text. This is appended at its end (the cell has no final period):

```text
. (c) Poll loop, bounded. Only for the poll loops that the Affected kernels cell of this entry names under clause (c), all in kernel code of the DeepEP version 1 port (TileScale at `9ba8a605`, directory `examples/distributed/deepseek_deepep/intranode/`): a `while` loop whose leave test, by its condition or by a `break`, becomes true only through a store of another agent, a peer rank or another warp of the same block, is read as a loop of at most `N` rounds, `N` being a parameter of the theorem that uses this clause. Each of these rounds runs the loop body with the semantics of its statements; unlike (a) and (b), no round is merged with another and a failed round keeps its effects. A theorem that uses this clause states its conclusion only for runs in which the peer makes progress within `N` steps: at every execution of such a loop, the store that the leave test needs is read by the polling thread in one of the first `N` rounds, so that the loop leaves within `N` rounds. Runs in which some execution of such a loop has not left after `N` rounds are outside the conclusion, and for them nothing is claimed, neither a result nor a hang. That the peer makes progress within `N` steps is this restriction of the runs and is not claimed of any platform. The clause adds no atomicity, scope, order or visibility: each access of the body has the mode that the row of its primitive gives it (D5, A1, A6, A7, A11, or W1). Not covered by (c): any loop that the Affected kernels cell does not name under (c), and every loop whose leave test its own body makes true, such as a loop that counts tokens; its progress is proved from the loop body and is not assumed here
```

**A3 `Affected kernels` cell (line 1577).** Before, verbatim (the DeepEP sentences):

```text
DeepEP version 1 port: none. Its three spin forms have a body: in `DD:452–458` and `DD:694–700` the `T.ld` is a statement of the body and the leaving branch stores to CTA-shared memory before `break`; in `DC:285–287` the body repeats the `T.ld` and the condition is the warp vote `T.warp_any`. Decision of 2026-11-21: these forms are not covered by A3 and are left to the per-agent continuation of the segment interface.
```

After:

```text
DeepEP version 1 port: none under (a) or (b). Its three spin forms have a body: in `DD:452–458` and `DD:694–700` the `T.ld` is a statement of the body and the leaving branch stores to CTA-shared memory before `break`; in `DC:285–287` the body repeats the `T.ld` and the condition is the warp vote `T.warp_any`. Decision of 2026-11-21: these forms are not covered by (a) or (b). Clause (c), by the owner's decision of 2026-12-24 (owner list 80 item 7b), covers these four poll loops and no other: K25 `dispatch_main`, `DD:452–458` (peer store `DD:412–418`); K26 `cached_dispatch_main`, `DD:694–700` (peer store `DD:654–660`); K28 `combine_main`, `DC:285–287` (peer store `DC:255`) and `DC:242–265` (peers: the `warp_retired` stores `DC:350` of the reduction warps). Not covered by (c), whose progress is proved from the loop body (owner list 80 item 7a): the token loops `DD:332`, `DD:343`, `DD:451`, `DD:601`, `DD:612`, `DD:693` and `DC:171`. K22, K23, K24 and K27 have no `while`.
```

**Other cells of A3.**

- `Status`: replace the SHA with `8e139afd…22a5` and append "Clause (c) added by the owner's decision of 2026-12-24 (owner list 80 item 7b)."
- `Beyond documentation`: append "(c): nothing beyond the run restriction. On a run in which the loop leaves within `N` rounds, the `N`-round reading is the loop itself. No document says that every run is such a run (forward progress, #20)."
- `Event interface`: append "(c) No constructor. Each round is the events of its body statements, and `N` bounds the rounds."
- Claim boundary DL-12 (line 1590): append "Theorems relying on A3 (c) (the K25, K26 and K28 poll loops named in the Affected kernels cell) hold only for runs in which the peer makes progress within `N` steps, that is, every execution of each named poll loop leaves within `N` rounds. They claim nothing for other runs, and they do not prove that the peer makes progress or that such an `N` exists on hardware."

**Follow-up edits after signature (no signed text):** `STATEMENT_HASHES["A3"]` in
`scripts/check_registry_affected_kernels.py`. In `VeriTile/Dist/Assumptions.lean`, the list
`["K11", "K15", "K16"]` gains K25, K26 and K28, and the same row of `scripts/test_trust_kernel_labels.py`
changes (51 to 54 labels). This is a Lean change and needs a build. In the `documents/TargetLedger.md`
DL-24 table, A3 is no longer excluded and gets a row: kernels K25, K26 and K28 (clause (c)); cited by
rows 166 and 378 (T05); class "cited by a main row". The counts go to 16 entries, 4 of them cited by a main row.

## 4. What this does not do

It proves nothing and changes no ledger result. It does not make `Exec` read a general `while`
(owner list 80 item 7c is Codex's feasibility note). It does not read the three pure polls as one wait
(the #2804 F8 wording). It assumes no fairness of the hardware: N is a parameter of the conclusion.
