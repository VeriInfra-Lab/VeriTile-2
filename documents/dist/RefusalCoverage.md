# DL-76 · Refusal checks for the 26 main results

[#2258](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2258) inventories
the [target ledger](../TargetLedger.md) on the [#1752](https://github.com/VeriInfra-Lab/VeriTile-2/pull/1752)
joint branch. The roster and frozen line numbers follow the ledger's platform
table at `77b6008fe`. K15 and K16 are findings, and K20 is outside that table.

The three columns concern a zero **range step**, a zero **integer divisor**
(including remainder), and a **natural** subtraction below zero. A floating
division, signed subtraction or zero trip count is a different operation.
This is a source and proof audit. It does not change the hypotheses or certify
the hardware. In particular, a premise that a run completed cannot establish
that the original source never refused an input.

- **Excluded** names the existing bound, activation condition or fixed binding
  that rules out refusal. The declaration in column two scopes all three cells.
- **Absent** means no such operation in the cited execution path. It requires
  no input hypothesis. A constructor in the transitive closure alone does not
  mean the kernel executes it.
- **Not excluded** means the result does not establish the corresponding
  source guarantee. This includes arithmetic replaced by supplied events or
  values. It does not imply an observed failing run. The ledger repeats these
  limitations on the corresponding rows.

| Row | Result and scope | Zero step | Zero divisor | Natural underflow |
| --- | --- | --- | --- | --- |
| K1 | 173–178, 297–302 · `WholeJudgment.hostLocal_judgment`, symbolic `hostLocal_judgment` | Excluded by `Fixed.body` producer and consumer counts 16 and 4 | Excluded by `Fixed.slots = 32` and two ranks, or `Cfg.hRanks` | Excluded by the consumer branch of `producer_consumer_kernel_fixed`, reached only at PID ≥ 16 before subtracting 16 |
| K2 | 164 · `RouteB.launch_implementsAll_completes`, source bridge `source_trace` | Absent in the put body | Excluded by `source_trace.hr` (rank < n) on an active CTA. No active rank at n = 0 | Absent in the body. The host's repaired bound is a separate Nat expression |
| K3 | 207–209, 294–296 · `K3Grid.k3_implementsAll`, direct intra-node transfer | Absent | Absent | Absent |
| K4 | 210–212, 294–296 · `K4Grid.k4_implementsAll`, `RoundOrder.Grid.grid_implementsAll` | Absent | Excluded by fixed world 4, nodes 2 and local size 2. An active symbolic `World` rank has node and local indices in `Fin n` and `Fin l` | Absent |
| K5 | 201–203 · `k5_ceil_div_int_correct`, `k5_ceil_div_nat_correct` | Absent | Excluded by `hb : 0 < b` and register equality `hB`. The caller quotation alone (201) is syntactic | Absent in execution (signed subtraction). For the Nat formula, `hb` gives 1 ≤ a+b |
| K6 | 186–190 · `hostReturn_dispatch_correct`, `hostReturn_combine_correct` and `hostReturn_roundTrip_correct` | Absent in `Params.ctaCode`. The quoted copy loops use the default step 1 | **Not excluded** for the omitted copy loop. The staging premise does not prove positive BM for its ceil division. Active routes have positive W and `RoutedLaunch.kernel` fixes FP8 group size 128 | Absent in the staged events. The quoted row and cumulative offsets use signed differences |
| K7 | 204–206 · `k7_program_exec`, `k7_grid_correct`, `k7_host_launch_correct` | Absent (`tl.arange` is a tile) | Excluded by `hTopk` and the binding `hTopkReg` in the program proof | Absent. Scatter index minus row start is signed |
| K8 | 222–224 · `quant_fixed_launch_final_memory` | Excluded by fixed unroll 4 in the quantizer | Excluded by `hG`, `hBM` (host 128, 16). FP scale division is outside this check | Excluded by `hG`, `hGN` and the active group bound i < N/G, hence i·G < N |
| K9 | 225–227 · `dequant_launch_final_memory` | Excluded by fixed unroll 4 in the dequantizer | Excluded by `hG`, `hBM` (host 128, 16) | Excluded by `hG`, `hGN` and i < N/G before the remaining-width mask |
| K10 | 163, 166 · `BF16.source_model`, `source_ordered_launch` via `SourceSegment.source_kernel_output` | Excluded by `grid` and active `pid : Fin (Whole.tiles rows cols)`. Inner step 1 | Excluded by active `r : Fin n`, positive tile count from `pid` (hence positive tile columns), and fixed 256, 64 | Ceil arithmetic is safe by the same positive block sizes. No other natural predecessor |
| K11 | 213, 323 · `BarrierSpec.k11BarrierLaunch_correct` and symbolic variant | Absent in the CAS while loop | Absent | Absent. `barrierAt` binds rank and local rank alike and uses signed subtraction |
| K12 | 191–200, 241–246 · `Shard.emitted_general`, `Nodes.emitted_general` | Absent | Excluded by local size 2 in the fixed launch. Symbolically `r : Fin (N*L)` implies positive L and N, `node_count r` gives world/L = N. Byte divisor 8 | Absent in the emitted transfer |
| K13 | 191–200, 241–246 · `ShardBarrier.shard_implements_all`, TMA path via `ShardReaders.execute` | Excluded by active `Coordinate` or `WholeGrid` tile index, positive reader grid, unit inner step. Local TMA grid 1 | Excluded by tile membership (positive column count), blocks 256×64, two splits or active `Fin (N*L)` for N splits | Absent in the reader |
| K14 | 191–200, 241–246 · `ShardBarrier.shard_implements_all`, non-TMA reader | Excluded by reader binding 16 programs, local 15/16 and inner step 1 | Excluded by block 32768 and split count 2, or active `Fin (N*L)` for N splits | Absent in the reader |
| K15 | 214–216 · `k15CursorLaunch_barrier_hb`, `k15TwoRound_barrier_hb` | Absent in the two inlined banks of `k15Body` | Absent | Absent. The rank difference is signed |
| K16 | 214–216 · one-bank store and poll in `k15CursorLaunch_barrier_hb` | Absent in the poll | Absent | Absent. The two-bank allocation finding is independent |
| K17 | 217–220 · `t07_implementsAll (g : GlobalShape)` | Excluded by unit range steps and `g.accepts` for the persistent increment | Excluded by `g.accepts` (positive block sizes and SMS), `posNodes`, `posL`, `posRows`, `posN`, `posK` and active tile (`grouped_from_source`) | Absent at the signed cursor and interval differences (`signed_turn`, `interval_from_source`) |
| K18 | 217–220 · `t07_implementsAll`, producer via `Routing.source_peer` | Excluded by `valid : i < w/l-1`, which forces a positive program count. No single-node producer iteration | Excluded by the same `valid` implying l > 0 and w/l ≥ 2 | Node predecessor is signed and `valid` also guards the Nat index |
| K19 | 179–185 · `RingHandoff.ring_gemm_reduce_scatter`, `prodProg` | **Not excluded** for the full GEMM. The launch supplies the producer value | **Not excluded** for full producer tiling. `hClr` and `hEnv` govern flags and ring registers | **Not excluded** for omitted producer arithmetic. The modeled store, increment and publication use no such subtraction |
| K21 | 179–185 · `RingHandoff.ring_gemm_reduce_scatter`, `ringK21Seg` | Excluded by `hEnv.numPidOne` and unit stage step | Excluded by `hEnv.nTwo`, block 2 and four ranks | Absent at rank and stage differences (signed) |
| D1 | 221 · `single_call_correct` on the event launch | **Not excluded** for the whole source. `Sender.compiled_correct.pos` supplies positive SMS for the sender separately | **Not excluded** for omitted code. No such division in the sender slice | **Not excluded** outside the model. The sender guards target rank before decrement, and cumulative differences are signed |
| D2 | 247–248, 293, 324 · `v1_executed_scan_allToAllV` and abstract headlines | Excluded on the scan by `hnp` and literal step 1. **Not excluded** for omitted paths | Excluded on the scan by `hWpos` and literal 32. **Not excluded** for omitted paths | Absent in `scanSpecLoopBody` (signed). **Not excluded** for omitted paths |
| D3 | 315–322 · `d3Lowered_R1_safe_onModel` through `d3LoweredCaller_R4_canComplete_onCaller` | **Not excluded** for source loops | **Not excluded** for source divisors | **Not excluded** for source arithmetic. The lowered protocol has none of these evaluator sites |
| D4 | 272–277, 303–310 · `ring_implements_all`, `a2a_implements_all` | Excluded by `hstart` (two ring programs, one A2A program). **Not excluded** by abstract geometry alone | Excluded by `hstart` via `setRingRegs` and `consumerRegs` (two ranks, positive unit dimensions). **Not excluded** beyond the compiled slices | Signed counter differences. **Not excluded** by the parametric event model for omitted source |
| D5 | 228–238, 311–314 · `unified_implements_all`, `scaled_implements_all`, `scaledSource_drf` | Excluded by `hv : UnifiedValidInit` (2) or `hP : 0 < P`. **Not excluded** by abstract multi-rank events alone | Excluded by `hv` or `ScaledValidInit` with `hP`, one or two chunks and unit blocks. In the [guarded SourceRace fixture](https://github.com/VeriInfra-Lab/VeriTile-2/blob/99b6dfd068d39d7cebc2ae8b31c363426a7fdf43/bench/dist/moe/moe_reduce_ar/Proofs/SourceRace.lean#L471-L477), `localInner_exec` and [`arCode0_exec`](https://github.com/VeriInfra-Lab/VeriTile-2/blob/99b6dfd068d39d7cebc2ae8b31c363426a7fdf43/bench/dist/moe/moe_reduce_ar/Proofs/SourceRace.lean#L1055-L1057) both require `h_bn` fixing `blocks_n_per_chunk` to 2 for division and remainder. **Not excluded** for omitted paths | Signed tile predecessors. **Not excluded** outside the compiled slices |
| D6 | 239–240 · `consumer_launch`, `source_launch_body` | Excluded by unit step in `postStmts` | Excluded by `host : HostLaunch` (`posN`, `posBN`, `posG`), `Shape.posTopk`, `posBk` and active group size in `top_run` | Absent at signed `topStmts` and `kRest` differences. The syntax equality alone supplies no execution premises |

The declaration names above identify the source of each bound. Soundness-only
and quotation-only companions do not independently prove success. A model that
never calls a guarded evaluator can still prove properties of its event histories.
For such rows, the source omissions above remain outside the result. D3 was
checked through its ledger and signed dependency inventory only.
