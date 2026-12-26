# A26 `deepep_v1_poll_loop_bounded`: bounded poll loops of K25, K26 and K28 (signed)

SIGNED. Owner list 84 item 2 (2026-12-26): "#2882 A26：[签。]Lean 注册、DL 编号、DL-24 计数按"要你看的地方"第 10 条在落地时跟进。" (signed; the Lean registration, the DL number and the DL-24 count follow at landing, per item 10 below). The sign commit inserts section 3 in §7 of `PrimitiveSources.md` with Statement SHA-256 `9f41b713873f7e868e2ec264b659c57cb3f48124fb8b8eb320460d25266b384b`, gives the claim boundary DL-174, pins the hash in `scripts/check_registry_affected_kernels.py`, registers the opaque in `VeriTile/Dist/Assumptions.lean` (`["K25", "K26", "K28"]`; A3's `["K11", "K15", "K16"]` unchanged), adds the trust-print pin and the label row (51 to 54), and adds the A26 row to the DL-24 table (16 entries, 6 unused).

History of the draft: Owner list 80 item 7 chose (b), and item 7b asked for the poll-loop assumption.
Owner list 81 item 10 returned the first version, which appended a clause (c) to A3, for a change of
structure. This version makes the same content a new, separately numbered entry, A26. A3 is not touched.
Base: `fork/main` `559a76b3064db403a27f0f580eeec10e9a3ea8a0` (merged at signature; the draft was written on `d20bb43da`).
The sign commit applies section 3 and the edits in section 4.

### 要你看的地方

1. 新编号 A26 `deepep_v1_poll_loop_bounded`，§7 下一个空号。A3 一个字不改：Statement 哈希前后都是 `1433c77c…7dda`，整个 A3 小节字节相同。
2. 第 166、378 行和它们引用的 `spin_wait_one_blocking_event`（FrozenDefinitions 第 2741 行）字节不变。
3. Statement 就是原来的 (c)：指代改成 A26 自己（“clause”→“entry”，“unlike A3”，删掉 “(c)”），加一句“A26 不改也不扩 A3”。
4. 按 #2911 删掉“is read as a loop of at most `N` rounds”，只写成对运行的限制，`N` 仍是定理参数。
5. 预审第 1 条（唯一阻塞项）：对端补上同一 rank 的情形。K25/K26 在 `responsible_rank == rank` 时，等的是本 rank 发送块的写（`DD:303/306`、`DD:573/576`）。改成“a block of a peer rank or of the same rank, or another warp of the same block”。新哈希 `9f41b713…384b`。
6. 四个轮询循环都在（含 `DC:242–265`），结论只覆盖“对端在 `N` 步内有进展的运行”，不声称硬件公平；token 循环不在内（第 80 批第 7a 条）。
7. Claim boundary 是 A26 自己的段落，新 DL 号落地时给；并写明 A26 不支持“无死锁”结论（预审第 4 条）。
8. Lean 落地要求，不进签字文字（预审第 3 条）：每条定理对 `N` 全称量化，并有一个见证运行；`N = 1` 时 `DC:242–265` 的运行集合是空的。
9. 跟进（预审第 2 条）：main 上的 `rWaitTail` 把 `DD:453`/`DD:695` 建成一次合并的 `.wait .ge`，用 A26 的定理要逐圈读法或证明到它的模拟。
10. 签字后新增 Lean `opaque`，A3 的 `["K11", "K15", "K16"]` 不变；Source 一格引用 A3 的 2026-11-21 决定（预审第 5 条，只是编辑性的）。

## 1. What changes

- **A new registry entry, A26.** It is appended to §7 of `documents/dist/PrimitiveSources.md` after A25,
  with its own Statement, Affected kernels and claim boundary (section 3). Its Statement SHA-256 is
  `9f41b713873f7e868e2ec264b659c57cb3f48124fb8b8eb320460d25266b384b` (UTF-8, no trailing LF), computed from the text in section 3.
- **A3 is unchanged.** The Statement of A3 `spin_wait_one_blocking_event` keeps its bytes and its SHA-256
  `1433c77ce98d17b03f54c3b5004e251bffe04216254f36f52b4957afb85d7dda`, and so do its other cells and its
  DL-12 claim boundary. Its Affected kernels cell keeps "DeepEP version 1 port: none" and "these forms
  are not covered by A3". Both stay true, because the poll loops are read by A26, not by A3.
- **Frozen rows.** No statement text and no frozen definition hash changes. The opaque
  `VeriTile.Dist.Assumption.spin_wait_one_blocking_event` (`FrozenDefinitions.tsv` line 2741) stays as it
  is. Rows 166 `T05.BF16.source_ordered_launch` and 378 `T05.BF16.OwnRank.source_ordered_launch` (K11)
  take it as a Lean premise. The entry they name stays A3 with the same text, so nothing they cite changes.
- **Not covered: token loops (owner list 80 item 7a).** Their progress must be proved from the loop
  body, and is not registered here (section 2).

## 2. The loops

All lines are pin lines of the vendored `bench/tilelang/deepep_v1/intranode/` (TileScale `9ba8a605`).
K22, K23, K24 and K27 have no `while`.

| Kernel | Poll loop covered by A26 | Leaves when | Peer whose progress the run needs |
| --- | --- | --- | --- |
| K25 `dispatch_main` | `DD:452–458`, `while recv_thread_id_in_rank == 0` (receiver) | `break` at `DD:458` once the tail loaded at `DD:453` (`sys`, `acquire`) differs from the cached head (`DD:456`) | the sender group on rank `responsible_rank`, tail store `DD:412–418` |
| K26 `cached_dispatch_main` | `DD:694–700`, the same form | `break` at `DD:700` (load `DD:695`, test `DD:698`) | sender tail store `DD:654–660` |
| K28 `combine_main` | `DC:285–287`, `while T.warp_any(condvar <= expected_head and expected_head >= 0)` (reduction warps) | the warp vote is false over the `cta` acquire loads `DC:284` / `DC:286` | the lanes of warp 0, store `DC:255` to `shared_channel_tail_idx` |
| K28 `combine_main` | `DC:242–265`, `while lane_id < num_ranks` (warp 0, lanes `< num_ranks`) | `break` at `DC:249` once every reduction warp has set `warp_retired` (`DC:350`) | the reduction warps of the same block. Each round stores at `DC:255` and may store at `DC:265`, so rounds have effects |

Not covered: the token loops `DD:332`, `DD:343`, `DD:451` (K25), `DD:601`, `DD:612`, `DD:693` (K26)
and `DC:171` (K28). Their bodies advance their own counter: `token_idx += 1` at `DD:353`/`DD:406`
and `DD:622`/`DD:648`, `token_idx += num_round_tokens` at `DC:212`, and
`num_tokens_to_recv -= num_cur_recv_tokens` at `DD:514`/`DD:743`.

## 3. The new entry

This section is inserted in `documents/dist/PrimitiveSources.md` after the A25 section and before
`## 8. Counts`, as `### A26 ` followed by the backticked name.

**Name.** `deepep_v1_poll_loop_bounded`. **Class.** semantic source.

**Status.** "Signed by the owner on <date> (owner list <n>; drafted under #2882, owner list 80 item 7b,
restructured as a separate entry by owner list 81 item 10). Statement SHA-256 `9f41b713873f7e868e2ec264b659c57cb3f48124fb8b8eb320460d25266b384b` (pinned by
`scripts/check_registry_affected_kernels.py`)."

**Statement** (the signed text, the cell's bytes):

```text
Poll loop, bounded. Scope: only the poll loops that the Affected kernels cell of this entry names, all in kernel code of the DeepEP version 1 port (TileScale at `9ba8a605`, directory `examples/distributed/deepseek_deepep/intranode/`); each is a `while` loop whose leave test, by its condition or by a `break`, becomes true only through a store of another agent: a block of a peer rank or of the same rank, or another warp of the same block. `N` is a parameter of the theorem that uses this entry. Each round of such a loop runs the loop body with the semantics of its statements; unlike A3, no round is merged with another and a failed round keeps its effects. A theorem that uses this entry states its conclusion only for runs in which the peer makes progress within `N` steps: at every execution of such a loop, the store that the leave test needs is read by the polling thread in one of the first `N` rounds, so that the loop leaves within `N` rounds. Runs in which some execution of such a loop has not left after `N` rounds are outside the conclusion, and for them nothing is claimed, neither a result nor a hang. That the peer makes progress within `N` steps is this restriction of the runs and is not claimed of any platform. The entry adds no atomicity, scope, order or visibility: each access of the body has the mode that the row of its primitive gives it (D5, A1, A6, A7, A11, or W1). This entry neither changes nor extends A3: A3 reads only loops with an empty body, and a loop that this entry names is not read by A3. Not covered: any loop that the Affected kernels cell does not name, and every loop whose leave test its own body makes true, such as a loop that counts tokens; its progress is proved from the loop body and is not assumed here
```

**Source or rationale.** "Owner list 80 item 7b and owner list 81 item 10. These are the forms that A3's Affected kernels cell, by the decision of 2026-11-21, leaves to the per-agent continuation of the segment interface; A26 is that reading for them. TileScale documents no
progress of a peer rank or of another warp, and no document bounds the rounds of a poll loop (forward
progress, #20). The entry restricts the runs instead of assuming a platform property."

**Affected kernels.** "DeepEP version 1 port, these four poll loops and no other: K25 `dispatch_main`,
`DD:452–458` (peer store `DD:412–418`); K26 `cached_dispatch_main`, `DD:694–700` (peer store `DD:654–660`);
K28 `combine_main`, `DC:285–287` (peer store `DC:255`) and `DC:242–265` (peers: the `warp_retired` stores
`DC:350` of the reduction warps). Not covered, whose progress is proved from the loop body (owner list 80
item 7a): the token loops `DD:332`, `DD:343`, `DD:451`, `DD:601`, `DD:612`, `DD:693` and `DC:171`.
K22, K23, K24 and K27 have no `while`."

**Beyond documentation.** "Nothing beyond the run restriction. On a run in which the loop leaves within
`N` rounds, the conclusion is about the loop itself: no round is merged with another or dropped. No document says that every run is such a run
(forward progress, #20)."

**Event interface.** "No constructor. Each round is the events of its body statements; `N` appears only
in the run restriction."

**Claim boundary** (a paragraph under the table, as A3 has DL-12). "Theorems relying on A26 (the K25, K26
and K28 poll loops named in the Affected kernels cell) hold only for runs in which the peer makes
progress within `N` steps, that is, every execution of each named poll loop leaves within `N` rounds.
They claim nothing for other runs, and they do not prove that the peer makes progress or that such an
`N` exists on hardware. A26 supports no claim of freedom from deadlock: in a configuration where the kernel always hangs, the restricted run set is empty." The coordinator gives it a new DL number in the #1 limits table when it lands.

## 4. Follow-up edits after signature (no signed text)

- `scripts/check_registry_affected_kernels.py`: add the A26 pin `9f41b713…384b` to `STATEMENT_HASHES`.
  The A3 pin stays `1433c77c…7dda`.
- `VeriTile/Dist/Assumptions.lean`: a new `opaque deepep_v1_poll_loop_bounded : Prop` with an "A26" doc
  comment, a `TrustAssumption` registration `semantic … "PrimitiveSources.md §7 A26" ["K25", "K26", "K28"]`,
  and a new pair in `builtinTrustAssumptionDeclarations`. The A3 registration and its
  `["K11", "K15", "K16"]` stay as they are. This is a Lean change and needs a build; the trust-print pins
  in `tests/lean/dist/` gain the entry.
- `scripts/test_trust_kernel_labels.py`: a new row `["K25", "K26", "K28"]`, 51 to 54 labels.
- `documents/TargetLedger.md` DL-24 table: A3 stays excluded. A26 gets a row: kernels K25, K26 and K28;
  no landed row cites it; class "unused" until a K25, K26 or K28 theorem takes it as a premise. The counts
  go to 16 entries, 6 of them unused.
- No Lean statement cites A3 (c): the first version was never applied, and no Lean file on `fork/main`
  or on the 120 most recently updated fork branches names it. So no statement moves from A3 to A26. The
  K25, K26 and K28 theorems that need the poll loops take `Assumption.deepep_v1_poll_loop_bounded` as a
  premise and `N` as a parameter.
- Lean-landing requirements for every theorem that takes A26 (pre-review finding 3; not signed text):
  `N` is universally quantified and the conclusion holds for every `N`; the run predicate follows the
  exclusion sentence (no execution of a named loop has done `N` rounds without leaving), not "every
  execution leaves within `N` rounds" over complete runs only; and the theorem has a committed witness
  run in which the restriction holds for some `N` with at least one token per named loop. With `N = 1`
  the run set of `DC:242–265` is empty. A "completes" conclusion states its configuration domain and
  keeps the witness in it (finding 4).
- Follow-up (pre-review finding 2): on `main`, the K25/K26 site `rWaitTail`
  (`bench/tilelang/deepep_v1/ParametricDispatchSiteLink.lean`, lines 28, 89–91 and 155–157) reads the polls
  `DD:453`/`DD:695` as one merged `.wait … .ge` with `sys` `acquire`. Neither A3 nor A26 licenses that,
  and the source test is `cached_head != tail`. A K25 or K26 theorem that takes A26 needs the per-round
  reading, or a proved simulation onto the one-wait model. Nothing there is frozen today.

## 5. What this does not do

It proves nothing and changes no ledger result. It does not make `Exec` read a general `while`
(owner list 80 item 7c is Codex's feasibility note). It does not read the three pure polls as one wait
(the #2804 F8 wording). It assumes no fairness of the hardware: `N` is a parameter of the conclusion.
