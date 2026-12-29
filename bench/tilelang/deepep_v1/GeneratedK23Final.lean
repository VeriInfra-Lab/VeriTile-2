import bench.tilelang.deepep_v1.GeneratedK23Sim5
import bench.tilelang.deepep_v1.GeneratedK23ChanPost2
import bench.tilelang.deepep_v1.GeneratedK23Completes
import bench.tilelang.deepep_v1.GeneratedK23Roster0

/-! # #2597 K23, round 92M: the joint K23 statement

UNSIGNED, CANDIDATE, NO CLAIM. Every declaration here is new, and every name starts with
`genK23F_`, `k23F` or `K23F`. No earlier statement, signed text, frozen definition, ledger value or
limits state changes. It joins round 95E's `hout` (`genK23S5_out`, `GeneratedK23Sim5.lean`),
round 91H's `hch` (`genK23Q2_chanOut`, `GeneratedK23ChanPost2.lean`), 91G's whole-history DRF
(`genK23DR2_drf`), 90D's whole-trace rosters (`genK23_rostersR0`) and 91M's `Completes`
(`genK23CM_completes`).

**One DL-158 premise.** The two copies of the DL-158 channel-count premise, 92E's `K23S2Shfl`
(`GeneratedK23Sim2.lean`) and 90H's `K23QShfl` (`GeneratedK23ChanPost.lean`), are not premises
here. The statements take 91H's `K23Q2Sum` (DL-172 `SumUniform` at `DD:111`) alone; it gives
`K23QShfl` (`genK23Q2_shfl`) and also 91's `K23ExchCounts` (`genK23F_exch`), so `Completes` needs
no separate `hX`.

**The premise list** (one list for all statements):

| premise | meaning | status |
|---|---|---|
| `R : MoERouting N T`, `hC : 0 < C` | the hand routing and at least one channel | parameters |
| `hg : K23GridRank env N` | every rank has a one-dimensional grid | named (launch) |
| `hS : K23Sizes N E C A T` | `0 < N` and the launch sizes are int32 (`hN : N < int32Limit` follows) | named (input) |
| `hσ : σ₀.numRanks = N` | the launch state has `N` ranks | tier A accepted |
| `hP : K23Plan plan N C` | the copy and the four clears get the thread range `[0, 128)` | named (plan) |
| `hNE : N ≤ E` | at least one expert per rank | configuration |
| `hTC : T + C + 32 < 2^31` | the token/channel bound of the `bx ≥ 1` CTAs | configuration |
| `hsym : K23SymmUsed env` | `per_rank_buffer`, `per_expert_buffer`, `barrier_signal` are symmetric | named (environment) |
| `hcl : K23S5CellsNR env` | the environment's cell writes keep `numRanks`; holds for the canonical store (`genK23F_cellsNR`) | named (environment), decision 8186694508 option (a) |
| `hro : K23Roster N (genK23Launch …)` | the named barrier rosters | named |
| `h128 : K23RanksLe128 N` | `N ≤ 128` | named (configuration) |
| `hR : K23Range N E A B σI` | the int32 range of the input | named (input) |
| `hWI : K23WordInit N σI` | every `barrier_signal` word is a `nat` below `2^32 - 2` | named (input) |
| `hσI : σI.numRanks = N` | the initial memory has `N` ranks | named (configuration) |
| `hin : K23IInput N (k23ICount R) σI` | `num_tokens_per_rank[d]` on rank `s` holds the int32 of `R`'s count | input (relates `σI` to `R`) |
| `hcr : K23SmCountRange N (k23ICount R)` | every column total of the counts is below `2^31` | named (input) |
| `hsu : K23Q2Sum N C T σI` | DL-172 `SumUniform` at `DD:111` | named (DL-158/DL-172) |
| `hb` | every `is_token_in_rank` cell a `bx ≥ 1` CTA reads is a `bool` | input typing |
| `hx` | every exchange cell of a `bx ≥ 1` thread reads as an `int` | input typing |
| `hf` | no run from `σI` reaches a `Fault` | **OPEN** (only in `genK23F_implementsAll`) |

Discharged: `hros` (`genK23_rostersR0`, 90D), `hd` (`genK23DR2_drf`, 91G), `hout`
(`genK23S5_out`, 95E), `hch` (`genK23Q2_chanOut`, 91H), `hX` (`genK23F_exch`). `hin` is kept: it
is the input relation between `σI` and `R`. `hf` is open: no K23 module proves `¬ Fault`.

**Statements.**
- `genK23F_cellsNR`: `K23S5CellsNR` for every environment whose cells are the canonical store
  `Protocol.Examples.writes` (`put := DistState.putCell`).
- `genK23F_post`: no `hf`: every complete run ends in the mapped post, and the launch `Completes`.
- `genK23F_implementsAll`: `k23Wrap_implementsAll_mapped` with no `hout`/`hch`/`hros`/`hd` hole,
  and `Completes`; `hf` stays a premise.
- `genK23F_witness`: at `N = 2` every premise above but `hf` holds, on the canonical store, at a
  memory whose `channel_prefix_matrix` cells start at int `0` while the channel count is `1`, and a
  complete, race-free run ends in the post with those cells at int `1`.
-/

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap
open VeriTile.Bench.TileScaleDeepEPV1 VeriTile.Bench.TileScaleDeepEPV1Combine

/-! ## 1. `K23S5CellsNR` for the canonical cell store -/

/-- CANDIDATE (round 92M). **The canonical cell store keeps the number of ranks**: an environment
whose `cells` are `Protocol.Examples.writes` (`put := DistState.putCell`) meets `K23S5CellsNR`. -/
theorem genK23F_cellsNR (e : Dist.Launch Unit) (h : e.cells = VeriTile.Dist.Protocol.Examples.writes) :
    K23S5CellsNR e := by
  intro s p v
  rw [h]
  rfl

/-! ## 2. `K23ExchCounts` from `K23Q2Sum` -/

/-- CANDIDATE (round 92M). **`K23Q2Sum` gives 91's `K23ExchCounts`** at every CTA `bx ≥ 1`: the
elected lanes' exchange cells hold the channel counts (`genK23Q2_shfl`), which total at most `T`
(`genK23Q_prefix_le`), and `T < 2^31` (`K23Sizes`). -/
theorem genK23F_exch {N E C A T : Nat} (hS : K23Sizes N E C A T) {σ : DistState} (hsu : K23Q2Sum N C T σ) :
    ∀ r bx, r < N → 1 ≤ bx → bx < N + 1 → K23ExchCounts C T r bx σ := by
  intro r bx hr h1 hbx
  obtain ⟨d, rfl⟩ : ∃ d, bx = d + 1 := ⟨bx - 1, by omega⟩
  refine ⟨fun c => k23IChCount N C T σ r d c, fun c hc => genK23Q2_shfl hsu r d c hr (by omega) hc, ?_,
    hS.2.2.2.2.2⟩
  rw [genK23Q_psum_cast]
  exact_mod_cast (genK23Q_prefix_le N C T σ r d C).trans (Nat.min_le_right _ _)

/-! ## 3. The joint statements -/

section Joint
variable (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)

/-- CANDIDATE, NO CLAIM (round 92M). **K23's post on every complete run, and `Completes`**, with
no `Fault` premise: every complete run of the generated launch from `σI` ends in the hand post
`AfterNotifyDispatchState` through `k23IAddr`, and in main's `channel_prefix_matrix` conjunct
through `deepepChainAddrMap` (the spec of `k23Wrap_implementsAll_mapped`), and the generated launch
`Completes` from `σI`. Premises: the table of the module docstring without `hg` and `hf`. -/
theorem genK23F_post {N E C A T B : Nat} (R : MoERouting N T) (hC : 0 < C) {σI : DistState}
    (hS : K23Sizes N E C A T) (hσ : σ₀.numRanks = N) (hP : K23Plan plan N C) (hNE : N ≤ E)
    (hTC : T + C + 32 < 2^31) (hsym : K23SymmUsed env) (hcl : K23S5CellsNR env)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) (h128 : K23RanksLe128 N)
    (hR : K23Range N E A B σI) (hWI : K23WordInit N σI) (hσI : σI.numRanks = N)
    (hin : K23IInput N (k23ICount R) σI) (hcr : K23SmCountRange N (k23ICount R))
    (hsu : K23Q2Sum N C T σI)
    (hb : ∀ s d, s < N → d < N → ∀ j < T, ∃ b, (σI.cell (itrAddr N s j d)).readAs .bool = some b)
    (hx : ∀ r bx tx, r < N → 1 ≤ bx → bx < N + 1 → tx < 128 → ∀ k, ∃ z, (σI.cell (exA r bx tx k)).readAs .int = some z) :
    (∀ sched f, Run (genK23Launch plan env σ₀ N E C A T)
        ((genK23Launch plan env σ₀ N E C A T).initial σI) sched f → Complete f →
      NotifyRepairContract.AfterNotifyDispatchState N T R (k23IView (k23IAddr N C) f.mem) ∧
      ∀ (c : Fin C) (s d : Fin N),
        (k23IView (MemoryRoutedK23K25.deepepChainAddrMap N C) f.mem).cell
            (MemoryRoutedK23K25.chPrefixAddr s.val d.val c.val) =
          .of .nat (MemoryRoutedK23K25.memK23ChPrefixSum
            (k23IView (MemoryRoutedK23K25.deepepChainAddrMap N C) σI) C T s.val d.val c.val)) ∧
    Completes (genK23Launch plan env σ₀ N E C A T) σI := by
  have hN : N < int32Limit := by have := hS.2.1; unfold int32Limit; omega
  refine ⟨fun sched f run hc => ⟨genK23I_post_mapped R hC
      (genK23S5_out plan env σ₀ hN hS hP hNE hσ hro h128 hR hWI hσI hcl hcr hin sched f run hc),
    genK23I_g1_memK23 (genK23Q2_chanOut plan env σ₀ hS hσ hP hNE hro hTC hR hsu hb sched f run hc)⟩, ?_⟩
  exact genK23CM_completes plan env σ₀ hN hS hσ hP hNE hTC hsym hro h128 hR hWI
    (fun r bx hr h1 hbx => hb r (bx - 1) hr (by omega)) hx (genK23F_exch hS hsu)

/-- CANDIDATE, NO CLAIM (round 92M). **K23's `implementsAll_mapped` and `Completes`, joint**:
`k23Wrap_implementsAll_mapped` with `hros` (`genK23_rostersR0`), `hd` (`genK23DR2_drf`), `hout`
(`genK23S5_out`) and `hch` (`genK23Q2_chanOut`) discharged, together with 91M's `Completes`. The
one premise not discharged is `hf` (no run from `σI` reaches a `Fault`), which no K23 module
proves. Premises: the table of the module docstring. -/
theorem genK23F_implementsAll {N E C A T B : Nat} (R : MoERouting N T) (hC : 0 < C) {σI : DistState}
    (hg : K23GridRank env N)
    (hS : K23Sizes N E C A T) (hσ : σ₀.numRanks = N) (hP : K23Plan plan N C) (hNE : N ≤ E)
    (hTC : T + C + 32 < 2^31) (hsym : K23SymmUsed env) (hcl : K23S5CellsNR env)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) (h128 : K23RanksLe128 N)
    (hR : K23Range N E A B σI) (hWI : K23WordInit N σI) (hσI : σI.numRanks = N)
    (hin : K23IInput N (k23ICount R) σI) (hcr : K23SmCountRange N (k23ICount R))
    (hsu : K23Q2Sum N C T σI)
    (hb : ∀ s d, s < N → d < N → ∀ j < T, ∃ b, (σI.cell (itrAddr N s j d)).readAs .bool = some b)
    (hx : ∀ r bx tx, r < N → 1 ≤ bx → bx < N + 1 → tx < 128 → ∀ k, ∃ z, (σI.cell (exA r bx tx k)).readAs .int = some z)
    (hf : ∀ sched f, Run (genK23Launch plan env σ₀ N E C A T)
      ((genK23Launch plan env σ₀ N E C A T).initial σI) sched f →
      ¬ Fault (genK23Launch plan env σ₀ N E C A T) f) :
    ImplementsAll (k23WrapLaunch plan env σ₀ N E C A T) σI (fun f =>
      NotifyRepairContract.AfterNotifyDispatchState N T R (k23IView (k23IAddr N C) f.mem) ∧
      ∀ (c : Fin C) (s d : Fin N),
        (k23IView (MemoryRoutedK23K25.deepepChainAddrMap N C) f.mem).cell
            (MemoryRoutedK23K25.chPrefixAddr s.val d.val c.val) =
          .of .nat (MemoryRoutedK23K25.memK23ChPrefixSum
            (k23IView (MemoryRoutedK23K25.deepepChainAddrMap N C) σI) C T s.val d.val c.val)) ∧
    Completes (genK23Launch plan env σ₀ N E C A T) σI := by
  have hN : N < int32Limit := by have := hS.2.1; unfold int32Limit; omega
  refine ⟨k23Wrap_implementsAll_mapped plan env σ₀ R hC hg (genK23_rostersR0 plan env σ₀ hS hP hNE hro)
    (genK23DR2_drf plan env σ₀ hN hS hP hNE hro h128 hR) hf hin
    (genK23S5_out plan env σ₀ hN hS hP hNE hσ hro h128 hR hWI hσI hcl hcr)
    (genK23Q2_chanOut plan env σ₀ hS hσ hP hNE hro hTC hR hsu hb), ?_⟩
  exact (genK23F_post plan env σ₀ R hC hS hσ hP hNE hTC hsym hcl hro h128 hR hWI hσI hin hcr hsu hb hx).2

end Joint

/-! ## 4. The witness at `N = 2` -/

/-- Round 92M. `σ` with every `channel_prefix_matrix` cell the int `0`. -/
def k23FCpm0 (σ : DistState) : DistState :=
  {σ with cell := fun a => if a.region = ⟨"channel_prefix_matrix"⟩ then VeriTile.Triton.MemCell.of .int 0
    else σ.cell a}

/-- Round 92M. **The witness memory**: two ranks, `barrier_signal` words the `nat` `0`,
`is_token_in_rank` cells `bool true`, `channel_prefix_matrix` cells int `0`, every other cell
(exchange cells and `num_tokens_*` included) int `1`. The channel count is `1`, so the
`channel_prefix_matrix` cells must change. -/
def k23FMem : DistState := {sigNat (k23FCpm0 (itrBool oneMem)) with numRanks := 2}

/-- Round 92M. The witness environment: the `N = 2` rosters, the host's symmetric buffers and the
canonical cell store, and a one-dimensional grid on every rank. -/
noncomputable def k23FEnv (e : Dist.Launch Unit) : Dist.Launch Unit :=
  k23N2Env {{e with cells := VeriTile.Dist.Protocol.Examples.writes, gridRank := fun _ => 1} with
    symm := k23HostSymm}

/-- Round 92M. The routing that sends the one token of each rank to both ranks. -/
noncomputable def k23FRouting : MoERouting 2 1 := ⟨fun _ _ => Finset.univ, fun _ _ _ => 0⟩

theorem k23FMem_ne {a : Addr} (h : a.region ≠ ⟨"channel_prefix_matrix"⟩) :
    k23FMem.cell a = (sigNat (itrBool oneMem)).cell a := by
  simp [k23FMem, k23FCpm0, sigNat, h]

theorem k23FMem_cpm (C r d c : Nat) : k23FMem.cell (cpmA C r d c) = VeriTile.Triton.MemCell.of .int 0 := by
  simp [k23FMem, k23FCpm0, sigNat, cpmA]

theorem k23FRouting_count {s d : Nat} (hs : s < 2) (hd : d < 2) : k23ICount k23FRouting s d = 1 := by
  simp [k23ICount, hs, hd, NotifyRepairContract.count, NotifyRepairContract.pos, k23FRouting]

theorem k23FMem_range : K23Range 2 2 1 1 k23FMem := by
  obtain ⟨h1, h2, h3, h4⟩ := k23N2_sigOneRange
  have hcol : ∀ {a : Addr}, a.region ∈ k23ColRegions → a.region ≠ ⟨"channel_prefix_matrix"⟩ := fun h he => by
    rw [he] at h; simp [k23ColRegions] at h
  have hnt : ∀ {a : Addr}, ¬ NotNT a → a.region ≠ ⟨"channel_prefix_matrix"⟩ := fun h he =>
    h (.inr (by rw [he]; simp [k23NT]))
  exact ⟨fun r tx q hr htx hq => by rw [k23FMem_ne (hcol (k23Col_region hq))]; exact h1 r tx q hr htx hq,
    fun q hq => by rw [k23FMem_ne (hnt hq)]; exact h2 q hq, h3, h4⟩

theorem k23FMem_hb : ∀ s d, s < 2 → d < 2 → ∀ j < 1, ∃ b, (k23FMem.cell (itrAddr 2 s j d)).readAs .bool = some b :=
  fun s d _ _ j hj => by
    rw [k23FMem_ne (by simp [itrAddr]), sigNat_ne _ (by simp [itrAddr])]; exact itrBool_hb oneMem 2 s 1 d j hj

theorem k23FMem_hx (r bx tx k : Nat) : (k23FMem.cell (exA r bx tx k)).readAs .int = some (1 : Int) := by
  rw [k23FMem_ne (by simp [exA]), sigNat_ne _ (by simp [exA]), itrBool_ne _ (by simp [exA])]; rfl

theorem k23FMem_count (s d : Nat) : k23IChCount 2 1 1 k23FMem s d 0 = 1 := by
  rw [genK23Q2_count21, k23FMem_ne (by simp [itrAddr]), sigNat_ne _ (by simp [itrAddr])]
  simp [itrBool, itrAddr]

theorem k23FMem_sum : K23Q2Sum 2 1 1 k23FMem :=
  genK23Q2_sum_of fun s d t k _ _ _ h => by
    obtain ⟨h1, h2⟩ : t / 32 = 0 ∧ k = 0 := by omega
    rw [h1, h2, Nat.mul_zero, Nat.add_zero, k23FMem_count, k23FMem_hx]
    rfl

theorem k23FMem_input : K23IInput 2 (k23ICount k23FRouting) k23FMem := by
  intro s d hs hd
  rw [k23FRouting_count hs hd, k23FMem_ne (by simp [Layout.numTokensPerRankAddr]),
    sigNat_ne _ (by simp [Layout.numTokensPerRankAddr]), itrBool_ne _ (by simp [Layout.numTokensPerRankAddr])]
  rfl

theorem k23FRouting_range : K23SmCountRange 2 (k23ICount k23FRouting) := by
  intro d hd
  rw [Finset.sum_range_succ, Finset.sum_range_one, k23FRouting_count (by norm_num) hd,
    k23FRouting_count (by norm_num) hd]
  norm_num

/-- CANDIDATE (round 92M). **The joint `N = 2` witness** (extends `genK23CM_completes_witness`): at
`N = E = 2`, `C = A = T = B = 1`, the plan `k23N2Plan`, the environment `k23FEnv e` (the canonical
cell store, the host's symmetric buffers, the `N = 2` rosters), the launch state `k23Mem2`, the
routing `k23FRouting` and the initial memory `k23FMem`, every premise of `genK23F_implementsAll`
except the open `hf` holds, and one run reaches `Complete`, has a non-empty history and no data
race, ends in the post of `genK23F_post`, and changes every `channel_prefix_matrix` cell
`[d, 0]` from its initial int `0` to the channel count int `1`. -/
theorem genK23F_witness (e : Dist.Launch Unit) :
    K23GridRank (k23FEnv e) 2 ∧ K23Sizes 2 2 1 1 1 ∧ k23Mem2.numRanks = 2 ∧ K23Plan k23N2Plan 2 1 ∧ (2 : Nat) ≤ 2 ∧
      1 + 1 + 32 < 2^31 ∧ K23SymmUsed (k23FEnv e) ∧ K23S5CellsNR (k23FEnv e) ∧
      K23Roster 2 (genK23Launch k23N2Plan (k23FEnv e) k23Mem2 2 2 1 1 1) ∧ K23RanksLe128 2 ∧
      K23Range 2 2 1 1 k23FMem ∧ K23WordInit 2 k23FMem ∧ k23FMem.numRanks = 2 ∧
      K23IInput 2 (k23ICount k23FRouting) k23FMem ∧ K23SmCountRange 2 (k23ICount k23FRouting) ∧
      K23Q2Sum 2 1 1 k23FMem ∧
      (∀ s d, s < 2 → d < 2 → ∀ j < 1, ∃ b, (k23FMem.cell (itrAddr 2 s j d)).readAs .bool = some b) ∧
      (∀ r bx tx, r < 2 → 1 ≤ bx → bx < 2 + 1 → tx < 128 →
        ∀ k, ∃ z, (k23FMem.cell (exA r bx tx k)).readAs .int = some z) ∧
      ∃ sched f, Run (genK23Launch k23N2Plan (k23FEnv e) k23Mem2 2 2 1 1 1)
          ((genK23Launch k23N2Plan (k23FEnv e) k23Mem2 2 2 1 1 1).initial k23FMem) sched f ∧
        Complete f ∧ f.history ≠ [] ∧
        ¬ DataRace (genK23Launch k23N2Plan (k23FEnv e) k23Mem2 2 2 1 1 1) f.history ∧
        NotifyRepairContract.AfterNotifyDispatchState 2 1 k23FRouting (k23IView (k23IAddr 2 1) f.mem) ∧
        ∀ r d, r < 2 → d < 2 → k23FMem.cell (cpmA 1 r d 0) = VeriTile.Triton.MemCell.of .int 0 ∧
          f.mem.cell (cpmA 1 r d 0) = VeriTile.Triton.MemCell.of .int 1 := by
  have h1 : (2 : Nat) < int32Limit := by norm_num [int32Limit]
  have h2 : K23Sizes 2 2 1 1 1 := by norm_num [K23Sizes]
  have hTC : 1 + 1 + 32 < 2^31 := by norm_num
  have hsym : K23SymmUsed (k23FEnv e) :=
    k23HostSymm_used {e with cells := VeriTile.Dist.Protocol.Examples.writes, gridRank := fun _ => 1}
  have hcl : K23S5CellsNR (k23FEnv e) := genK23F_cellsNR _ rfl
  have h128 : K23RanksLe128 2 := by norm_num [K23RanksLe128]
  have hro : K23Roster 2 (genK23Launch k23N2Plan (k23FEnv e) k23Mem2 2 2 1 1 1) := by
    unfold k23FEnv; exact k23N2_roster_sat _ _
  have hWI : K23WordInit 2 k23FMem := sigNat_wordInit 2 (k23FCpm0 (itrBool oneMem))
  have hx : ∀ r bx tx, r < 2 → 1 ≤ bx → bx < 2 + 1 → tx < 128 →
      ∀ k, ∃ z, (k23FMem.cell (exA r bx tx k)).readAs .int = some z :=
    fun r bx tx _ _ _ _ k => ⟨1, k23FMem_hx r bx tx k⟩
  obtain ⟨hpost, -⟩ := genK23F_post k23N2Plan (k23FEnv e) k23Mem2 k23FRouting (by norm_num : 0 < 1) h2
    k23Mem2_ranks (k23Plan_sat 2 1 1) le_rfl hTC hsym hcl hro h128 k23FMem_range hWI rfl k23FMem_input
    k23FRouting_range k23FMem_sum k23FMem_hb hx
  obtain ⟨sched, f, run, hc, hne, hdr⟩ := genK23CM_completes_ne k23N2Plan (k23FEnv e) k23Mem2 h1 h2
    k23Mem2_ranks (k23Plan_sat 2 1 1) le_rfl hTC hsym hro h128 k23FMem_range hWI
    (fun r bx hr _ hbx => k23FMem_hb r (bx - 1) hr (by omega)) hx (genK23F_exch h2 k23FMem_sum)
  have hch := genK23Q2_chanOut k23N2Plan (k23FEnv e) k23Mem2 h2 k23Mem2_ranks (k23Plan_sat 2 1 1) le_rfl hro hTC
    k23FMem_range k23FMem_sum k23FMem_hb sched f run hc
  refine ⟨fun _ _ => rfl, h2, k23Mem2_ranks, k23Plan_sat 2 1 1, le_refl _, hTC, hsym, hcl, hro, h128,
    k23FMem_range, hWI, rfl, k23FMem_input, k23FRouting_range, k23FMem_sum, k23FMem_hb, hx,
    sched, f, run, hc, hne, hdr, (hpost sched f run hc).1, fun r d hr hd => ⟨k23FMem_cpm 1 r d 0, ?_⟩⟩
  rw [hch r d 0 hr hd (by norm_num)]
  unfold k23IChPrefix
  rw [Finset.sum_range_one, k23FMem_count]
  rfl

/-! ## Axioms -/

#axiomsClean genK23F_cellsNR
#axiomsClean genK23F_exch
#axiomsClean genK23F_post
#axiomsClean genK23F_implementsAll
#axiomsClean k23FMem_ne
#axiomsClean k23FMem_cpm
#axiomsClean k23FRouting_count
#axiomsClean k23FMem_range
#axiomsClean k23FMem_hb
#axiomsClean k23FMem_hx
#axiomsClean k23FMem_count
#axiomsClean k23FMem_sum
#axiomsClean k23FMem_input
#axiomsClean k23FRouting_range
#axiomsClean genK23F_witness
#print axioms genK23F_implementsAll
#print axioms genK23F_witness

end VeriTile.Bench.DeepEP.GeneratedK23
