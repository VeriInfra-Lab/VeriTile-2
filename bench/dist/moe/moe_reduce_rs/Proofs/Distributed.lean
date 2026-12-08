import bench.dist.moe.moe_reduce_rs.Proofs.InvFire
import bench.dist.moe.moe_reduce_rs.Proofs.Reference
import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# D4 (`moe_reduce_rs`) Full-Mesh Distributed Judgment, BF16 Exactness, and Two-Call Reuse (`#187`)

Proves the complete all-schedules distributed judgment for the hand-built 14-actor
repaired D4 full-mesh model `launch Bool.true reach w vals` (decision `cs` GPU
`acq_rel` counter repair + K11 self-reset, taking `ClearedD4Flags s₀` as a
precondition; the host `:945`-before-`:920` reset order is checked separately by
`Proofs/check_host_rounds.py` on the basis of signed B3(b) stream-join clauses).
`#print_trust_assumptions` prints `none` on these model theorems because the hand-built
model takes its primitives as given; representing the source rests on registered
assumptions A1 (a)/(b), A3 (b), A8, A9, and A14 (see `Contract.lean` and `REPORT.md`).

1. `d4_drf`: Data-race freedom on every reachable prefix, including the plain
   counter reset (`tl.store(counter_ptr + group_id, 0)` at `:246`/`:327`).
2. `d4_no_fault`: Fault freedom on every reachable prefix (zero pending transfers,
   every segment succeeds, every emission is accessible and not in-flight).
3. `d4_can_complete_from_every_prefix`: Progress from every reachable prefix.
4. `d4_post`, `d4_implements_all`, `d4_completes`, `d4_moe_reduce_rs`: Full
   distributed judgment on the 14-actor model over every schedule, every
   `reach : ShmemReach`, every `w : CellWrites`, and arbitrary real post-GEMM inputs
   `vals`, matching signed `Reference.output`, restoring every `cntAddr` and
   `k11Addr` to `0`, and preserving every non-D4 cell (tight frame).
5. `d4_bf16_exact_coordinate`: Explicit BF16 exactness corollary (decision `w B1 (a)`)
   linking `outAddr r col` to software nearest-even BF16 arithmetic.
6. `d4_two_call_reuse`: Model-level composition of two consecutive invocations
   (`call 1 → resetHostFlags → call 2` from `Launch.initial`) under an assumed global
   quiescent point between calls: clearing only `flagAddr` and `gridFlagAddr` via
   `resetHostFlags` while relying on call 1's kernel self-resets (`cntAddr = 0`,
   `k11Addr = 0`) re-establishes `ClearedD4Flags` for call 2. This is a model-level
   composition and does not prove repeated-call correctness of the source (whose
   inter-call cross-rank orderings correspond to `#1274`'s unsigned A17/A18).
-/
namespace VeriTile.Bench.MoeReduceRS.Distributed

open VeriTile.Triton VeriTile.Dist
open scoped BigOperators

private theorem fin2_cases (x : Fin 2) : x = 0 ∨ x = 1 := by
  fin_cases x <;> simp

private def occWrites : Occurrence → Set Addr
  | .segment _ _ w => w
  | _ => ∅

private theorem occ_atReset_done {vals s₀ ph c r g s i} (hInv : InvAt vals s₀ ph c)
    (h : atReset c.history i r g s) : ph.stP r g s = .p7_winDone := by
  have hk := hInv.hist_kind i _ h
  generalize heq : Occurrence.segment (prod r g s) ∅ {cntAddr r g} = x at hk
  cases hk with
  | prodReset r' g' s' hDone =>
    have hOwn := congrArg Occurrence.owner heq
    simp only [Occurrence.owner] at hOwn
    obtain ⟨rfl, rfl, rfl⟩ := prod_inj hOwn
    exact hDone
  | idle a =>
    have hw := congrArg occWrites heq
    dsimp [occWrites] at hw
    have hmem : cntAddr r g ∈ (∅ : Set Addr) := by rw [← hw]; exact Set.mem_singleton _
    exact hmem.elim
  | prodStore r' g' s' _ =>
    have hw := congrArg occWrites heq
    dsimp [occWrites] at hw
    have hmem : cntAddr r g ∈ ({gemmAddr r' g' s' 0, gemmAddr r' g' s' 1} : Set Addr) := by
      rw [← hw]; exact Set.mem_singleton _
    rcases hmem with h0 | h1
    · have := congrArg Addr.region h0; simp [cntAddr, gemmAddr] at this
    · have := congrArg Addr.region h1; simp [cntAddr, gemmAddr] at this
  | consScatter r' g' _ =>
    have hOwn := congrArg Occurrence.owner heq
    simp only [Occurrence.owner] at hOwn
    exact (prod_ne_cons r g s r' g' hOwn).elim
  | redSum r' _ =>
    have hOwn := congrArg Occurrence.owner heq
    simp only [Occurrence.owner] at hOwn
    exact (prod_ne_red r g s r' hOwn).elim
  | _ => cases heq

private theorem readBF16Real?_of (x : ℝ) : readBF16Real? (.of .bf16 (some x)) = some x := by
  simp [readBF16Real?, MemCell.readAs, MemCell.of]

private theorem count?_word_of (l : Launch PC) (m : Machine) (p : Addr) (n : Nat)
    (h : m.mem.cell p = .of .nat n) :
    m.count? l.initialCount (.word p) = some n := by
  dsimp [Machine.count?]
  rw [h]
  rfl

private theorem agent_within_self_cta (c : Cta) : Agent.within (.cta c) (.cta c) := rfl

/-! ## 1. `d4_drf`: Data-race freedom across all 14 actors (including plain counter reset) -/

private theorem mode_atomic_same_rank {a b : Agent} {s s' : Scope} {o o' : MemOrder}
    (hr : a.rankOf = b.rankOf)
    (hs : s = .gpu ∨ s = .sys) (hs' : s' = .gpu ∨ s' = .sys) :
    Mode.AtomicFor a b (.atomic s o) (.atomic s' o') := by
  refine ⟨?_, ?_⟩
  · rcases hs with rfl | rfl
    · simpa [Scope.covers] using hr
    · trivial
  · rcases hs' with rfl | rfl
    · simpa [Scope.covers] using hr
    · trivial

private theorem mode_atomic_sys (a b : Agent) (o o' : MemOrder) :
    Mode.AtomicFor a b (.atomic .sys o) (.atomic .sys o') :=
  ⟨trivial, trivial⟩

/-- Classification of every access that can appear in an `OccKind ph x`. -/
private inductive OccAccessClass (x : Occurrence) (p : Addr) (k : AccessKind) (m : Mode) : Prop
  | gemmStore (r g s c : Fin 2)
      (hp : p = gemmAddr r g s c) (hk : k = .store) (hm : m = .plain)
      (hx : x = .segment (prod r g s) ∅ {gemmAddr r g s 0, gemmAddr r g s 1})
  | gemmLoad (r g s c : Fin 2)
      (hp : p = gemmAddr r g s c) (hk : k = .load) (hm : m = .plain)
      (hx : x = .segment (cons r g)
        {gemmAddr r g 0 0, gemmAddr r g 1 0, gemmAddr r g 0 1, gemmAddr r g 1 1}
        {symmAddr g r 0, symmAddr g r 1})
  | cntRmw (r g s : Fin 2)
      (hp : p = cntAddr r g) (hk : k = .update) (hm : m = .atomic .gpu .acqRel)
      (hx : x = .issued (prod r g s) (prodRmwEmit Bool.true r g s))
  | cntReset (r g s : Fin 2)
      (hp : p = cntAddr r g) (hk : k = .store) (hm : m = .plain)
      (hx : x = .segment (prod r g s) ∅ {cntAddr r g})
  | flagAtomic (r g : Fin 2) (s : Scope) (o : MemOrder)
      (hp : p = flagAddr r g) (hm : m = .atomic s o)
      (hs : s = .gpu ∨ s = .sys) (hr : x.owner.rankOf = r.val)
  | symmStore (r g c : Fin 2)
      (hp : p = symmAddr g r c) (hk : k = .store) (hm : m = .plain)
      (hx : x = .segment (cons r g)
        {gemmAddr r g 0 0, gemmAddr r g 1 0, gemmAddr r g 0 1, gemmAddr r g 1 1}
        {symmAddr g r 0, symmAddr g r 1})
  | symmLoad (src r c : Fin 2)
      (hp : p = symmAddr r src c) (hk : k = .load) (hm : m = .plain)
      (hx : x = .segment (reduce r)
        {symmAddr r 0 0, symmAddr r 1 0, symmAddr r 0 1, symmAddr r 1 1}
        {outAddr r 0, outAddr r 1})
  | gridFlagAtomic (r g : Fin 2) (o : MemOrder)
      (hp : p = gridFlagAddr r g) (hm : m = .atomic .gpu o) (hr : x.owner.rankOf = r.val)
  | k11Atomic (d src : Fin 2) (o : MemOrder)
      (hp : p = k11Addr d src) (hm : m = .atomic .sys o)
  | outStore (r c : Fin 2)
      (hp : p = outAddr r c) (hk : k = .store) (hm : m = .plain)
      (hx : x = .segment (reduce r)
        {symmAddr r 0 0, symmAddr r 1 0, symmAddr r 0 1, symmAddr r 1 1}
        {outAddr r 0, outAddr r 1})

private theorem occ_access_classify {ph : PhaseState} {x : Occurrence} (hk : OccKind ph x)
    {p : Addr} {k : AccessKind} {m : Mode} (hacc : x.access p k m) :
    OccAccessClass x p k m := by
  cases hk with
  | idle _ => cases k <;> cases m <;> simp [Occurrence.access] at hacc
  | prodStore r g s _ =>
    cases k <;> cases m <;> simp [Occurrence.access] at hacc
    rcases hacc with rfl | rfl
    · exact .gemmStore r g s 0 rfl rfl rfl rfl
    · exact .gemmStore r g s 1 rfl rfl rfl rfl
  | prodRmw r g s _ =>
    simp [Occurrence.access, prodRmwEmit, Event.accesses] at hacc
    obtain ⟨rfl, rfl, rfl⟩ := hacc
    exact .cntRmw r g s rfl rfl rfl rfl
  | prodSet r g s _ =>
    simp [Occurrence.access, prodSetEmit, Event.accesses, Bump.accesses] at hacc
    obtain ⟨rfl, rfl, rfl⟩ := hacc
    exact .flagAtomic r g .sys .release rfl rfl (Or.inr rfl) rfl
  | prodReset r g s _ =>
    cases k <;> cases m <;> simp [Occurrence.access] at hacc
    subst hacc
    exact .cntReset r g s rfl rfl rfl rfl
  | consWait r g _ =>
    simp [Occurrence.access, consWaitEmit, Event.accesses] at hacc
    obtain ⟨rfl, rfl, rfl⟩ := hacc
    exact .flagAtomic r g .gpu .acquire rfl rfl (Or.inl rfl) rfl
  | consScatter r g _ =>
    cases k <;> cases m <;> simp [Occurrence.access] at hacc
    · rcases hacc with rfl | rfl | rfl | rfl
      · exact .gemmLoad r g 0 0 rfl rfl rfl rfl
      · exact .gemmLoad r g 1 0 rfl rfl rfl rfl
      · exact .gemmLoad r g 0 1 rfl rfl rfl rfl
      · exact .gemmLoad r g 1 1 rfl rfl rfl rfl
    · rcases hacc with rfl | rfl
      · exact .symmStore r g 0 rfl rfl rfl rfl
      · exact .symmStore r g 1 rfl rfl rfl rfl
  | gridSig r g _ =>
    simp [Occurrence.access, gridSigEmit, Event.accesses, Bump.accesses] at hacc
    obtain ⟨rfl, rfl, rfl⟩ := hacc
    exact .gridFlagAtomic r g .release rfl rfl rfl
  | redWaitGrid r g _ =>
    simp [Occurrence.access, redWaitGridEmit, Event.accesses] at hacc
    obtain ⟨rfl, rfl, rfl⟩ := hacc
    exact .gridFlagAtomic r g .acquire rfl rfl rfl
  | k11RelWait r _ =>
    simp [Occurrence.access, k11RelWait, Event.accesses] at hacc
    obtain ⟨rfl, rfl, rfl⟩ := hacc
    exact .k11Atomic (otherRank r) r .relaxed rfl rfl
  | k11RelSet r _ =>
    simp [Occurrence.access, k11RelSet, Event.accesses, Bump.accesses] at hacc
    obtain ⟨rfl, rfl, rfl⟩ := hacc
    exact .k11Atomic (otherRank r) r .release rfl rfl
  | k11AcqWait r _ =>
    simp [Occurrence.access, k11AcqWait, Event.accesses] at hacc
    obtain ⟨rfl, rfl, rfl⟩ := hacc
    exact .k11Atomic r (otherRank r) .acquire rfl rfl
  | k11AcqReset r _ =>
    simp [Occurrence.access, k11AcqReset, Event.accesses, Bump.accesses] at hacc
    obtain ⟨rfl, rfl, rfl⟩ := hacc
    exact .k11Atomic r (otherRank r) .relaxed rfl rfl
  | redSum r _ =>
    cases k <;> cases m <;> simp [Occurrence.access] at hacc
    · rcases hacc with rfl | rfl | rfl | rfl
      · exact .symmLoad 0 r 0 rfl rfl rfl rfl
      · exact .symmLoad 1 r 0 rfl rfl rfl rfl
      · exact .symmLoad 0 r 1 rfl rfl rfl rfl
      · exact .symmLoad 1 r 1 rfl rfl rfl rfl
    · rcases hacc with rfl | rfl
      · exact .outStore r 0 rfl rfl rfl rfl
      · exact .outStore r 1 rfl rfl rfl rfl

/-- Every pair of accesses to the same cell in a reachable prefix of
`launch Bool.true reach w vals` is either mutually atomic or ordered by `D4HB`
(hence signed `HB`), including the plain counter reset `:246`/`:327`. -/
theorem d4_no_race_of_inv {reach : ShmemReach} {w : CellWrites}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ} {s₀ : DistState}
    {ph : PhaseState} {c : Config PC} (hInv : InvAt vals s₀ ph c) :
    ¬ DataRace (launch Bool.true reach w vals) c.history := by
  intro ⟨i, j, x, y, p, k, k', m, m', hlt, hx, hy, haccX, haccY, hw, hNotAt, hNotHB⟩
  have hcx := occ_access_classify (hInv.hist_kind i x hx) haccX
  have hcy := occ_access_classify (hInv.hist_kind j y hy) haccY
  have hSameProg : ∀ a, x.program? = some a → y.program? = some a → False := fun a hpx hpy =>
    hNotHB (D4HB.toHB (.po hlt hx hy hpx hpy) p)
  cases hcx with
  | gemmStore r1 g1 s1 c1 hp1 hk1 hm1 hx1 =>
    subst hk1 hm1 hx1
    cases hcy with
    | gemmStore r2 g2 s2 c2 hp2 hk2 hm2 hy2 =>
      subst hk2 hm2 hy2
      obtain ⟨rfl, rfl, rfl, rfl⟩ := gemmAddr_inj (hp1.symm.trans hp2)
      exact hSameProg (prod r1 g1 s1) rfl rfl
    | gemmLoad r2 g2 s2 c2 hp2 hk2 hm2 hy2 =>
      subst hk2 hm2 hy2
      obtain ⟨rfl, rfl, rfl, rfl⟩ := gemmAddr_inj (hp1.symm.trans hp2)
      exact hNotHB (D4HB.toHB (hInv.hb_store_scatter r1 g1 s1 i j hx hy) p)
    | _ =>
      have hreg := congrArg Addr.region (hp1.symm.trans (by assumption))
      simp [gemmAddr, cntAddr, flagAddr, symmAddr, gridFlagAddr, k11Addr, outAddr] at hreg
  | gemmLoad r1 g1 s1 c1 hp1 hk1 hm1 hx1 =>
    subst hk1 hm1 hx1
    cases hcy with
    | gemmStore r2 g2 s2 c2 hp2 hk2 hm2 hy2 =>
      subst hk2 hm2 hy2
      obtain ⟨rfl, rfl, rfl, rfl⟩ := gemmAddr_inj (hp1.symm.trans hp2)
      have hji := (hInv.hb_store_scatter r1 g1 s1 j i hy hx).lt; omega
    | gemmLoad r2 g2 s2 c2 hp2 hk2 hm2 hy2 =>
      subst hk2; simp [AccessKind.writes] at hw
    | _ =>
      have hreg := congrArg Addr.region (hp1.symm.trans (by assumption))
      simp [gemmAddr, cntAddr, flagAddr, symmAddr, gridFlagAddr, k11Addr, outAddr] at hreg
  | cntRmw r1 g1 s1 hp1 hk1 hm1 hx1 =>
    subst hk1 hm1 hx1
    cases hcy with
    | cntRmw r2 g2 s2 hp2 hk2 hm2 hy2 =>
      subst hk2 hm2 hy2
      obtain ⟨rfl, rfl⟩ := cntAddr_inj (hp1.symm.trans hp2)
      exact hNotAt (mode_atomic_same_rank (by simp [Occurrence.owner, prodRmwEmit, prod, prodCta, Agent.rankOf])
        (Or.inl rfl) (Or.inl rfl))
    | cntReset r2 g2 s2 hp2 hk2 hm2 hy2 =>
      subst hk2 hm2 hy2
      obtain ⟨rfl, rfl⟩ := cntAddr_inj (hp1.symm.trans hp2)
      exact hNotHB (D4HB.toHB (hInv.hb_rmw_reset r1 g1 s2 s1 i j hx hy) p)
    | _ =>
      have hreg := congrArg Addr.region (hp1.symm.trans (by assumption))
      simp [gemmAddr, cntAddr, flagAddr, symmAddr, gridFlagAddr, k11Addr, outAddr] at hreg
  | cntReset r1 g1 s1 hp1 hk1 hm1 hx1 =>
    subst hk1 hm1 hx1
    cases hcy with
    | cntRmw r2 g2 s2 hp2 hk2 hm2 hy2 =>
      subst hk2 hm2 hy2
      obtain ⟨rfl, rfl⟩ := cntAddr_inj (hp1.symm.trans hp2)
      have hji := (hInv.hb_rmw_reset r1 g1 s1 s2 j i hy hx).lt; omega
    | cntReset r2 g2 s2 hp2 hk2 hm2 hy2 =>
      subst hk2 hm2 hy2
      obtain ⟨rfl, rfl⟩ := cntAddr_inj (hp1.symm.trans hp2)
      by_cases hss : s1 = s2
      · subst hss; exact hSameProg (prod r1 g1 s1) rfl rfl
      · have h1 : ph.stP r1 g1 s1 = .p7_winDone := occ_atReset_done hInv hx
        have h2 : ph.stP r1 g1 s2 = .p7_winDone := occ_atReset_done hInv hy
        have hw1 : (ph.stP r1 g1 s1).isWinner = true := by rw [h1]; rfl
        have hl2 := hInv.prod_win_other_loser r1 g1 s1 hw1
        have hOther : otherFin s1 = s2 := otherFin_of_ne (Ne.symm hss)
        rw [hOther, h2] at hl2; cases hl2
    | _ =>
      have hreg := congrArg Addr.region (hp1.symm.trans (by assumption))
      simp [gemmAddr, cntAddr, flagAddr, symmAddr, gridFlagAddr, k11Addr, outAddr] at hreg
  | flagAtomic r1 g1 sc1 o1 hp1 hm1 hsc1 hr1 =>
    subst hm1
    cases hcy with
    | flagAtomic r2 g2 sc2 o2 hp2 hm2 hsc2 hr2 =>
      subst hm2
      obtain ⟨rfl, rfl⟩ := flagAddr_inj (hp1.symm.trans hp2)
      exact hNotAt (mode_atomic_same_rank (hr1.trans hr2.symm) hsc1 hsc2)
    | _ =>
      have hreg := congrArg Addr.region (hp1.symm.trans (by assumption))
      simp [gemmAddr, cntAddr, flagAddr, symmAddr, gridFlagAddr, k11Addr, outAddr] at hreg
  | symmStore r1 g1 c1 hp1 hk1 hm1 hx1 =>
    subst hk1 hm1 hx1
    cases hcy with
    | symmStore r2 g2 c2 hp2 hk2 hm2 hy2 =>
      subst hk2 hm2 hy2
      obtain ⟨rfl, rfl, rfl⟩ := symmAddr_inj (hp1.symm.trans hp2)
      exact hSameProg (cons r1 g1) rfl rfl
    | symmLoad src2 r2 c2 hp2 hk2 hm2 hy2 =>
      subst hk2 hm2 hy2
      obtain ⟨rfl, rfl, rfl⟩ := symmAddr_inj (hp1.symm.trans hp2)
      exact hNotHB (D4HB.toHB (hInv.hb_scatter_redSum r1 g1 i j hx hy) p)
    | _ =>
      have hreg := congrArg Addr.region (hp1.symm.trans (by assumption))
      simp [gemmAddr, cntAddr, flagAddr, symmAddr, gridFlagAddr, k11Addr, outAddr] at hreg
  | symmLoad src1 r1 c1 hp1 hk1 hm1 hx1 =>
    subst hk1 hm1 hx1
    cases hcy with
    | symmStore r2 g2 c2 hp2 hk2 hm2 hy2 =>
      subst hk2 hm2 hy2
      obtain ⟨rfl, rfl, rfl⟩ := symmAddr_inj (hp1.symm.trans hp2)
      have hji := (hInv.hb_scatter_redSum src1 r1 j i hy hx).lt; omega
    | symmLoad src2 r2 c2 hp2 hk2 hm2 hy2 =>
      subst hk2; simp [AccessKind.writes] at hw
    | _ =>
      have hreg := congrArg Addr.region (hp1.symm.trans (by assumption))
      simp [gemmAddr, cntAddr, flagAddr, symmAddr, gridFlagAddr, k11Addr, outAddr] at hreg
  | gridFlagAtomic r1 g1 o1 hp1 hm1 hr1 =>
    subst hm1
    cases hcy with
    | gridFlagAtomic r2 g2 o2 hp2 hm2 hr2 =>
      subst hm2
      obtain ⟨rfl, rfl⟩ := gridFlagAddr_inj (hp1.symm.trans hp2)
      exact hNotAt (mode_atomic_same_rank (hr1.trans hr2.symm) (Or.inl rfl) (Or.inl rfl))
    | _ =>
      have hreg := congrArg Addr.region (hp1.symm.trans (by assumption))
      simp [gemmAddr, cntAddr, flagAddr, symmAddr, gridFlagAddr, k11Addr, outAddr] at hreg
  | k11Atomic d1 src1 o1 hp1 hm1 =>
    subst hm1
    cases hcy with
    | k11Atomic d2 src2 o2 hp2 hm2 =>
      subst hm2
      exact hNotAt (mode_atomic_sys _ _ o1 o2)
    | _ =>
      have hreg := congrArg Addr.region (hp1.symm.trans (by assumption))
      simp [gemmAddr, cntAddr, flagAddr, symmAddr, gridFlagAddr, k11Addr, outAddr] at hreg
  | outStore r1 c1 hp1 hk1 hm1 hx1 =>
    subst hk1 hm1 hx1
    cases hcy with
    | outStore r2 c2 hp2 hk2 hm2 hy2 =>
      subst hk2 hm2 hy2
      obtain ⟨rfl, rfl⟩ := outAddr_inj (hp1.symm.trans hp2)
      exact hSameProg (reduce r1) rfl rfl
    | _ =>
      have hreg := congrArg Addr.region (hp1.symm.trans (by assumption))
      simp [gemmAddr, cntAddr, flagAddr, symmAddr, gridFlagAddr, k11Addr, outAddr] at hreg

theorem d4_drf (reach : ShmemReach) (w : CellWrites)
    (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ) (s₀ : DistState)
    (hClr : ClearedD4Flags s₀) :
    DRF (launch Bool.true reach w vals) s₀ := by
  intro sched f hRun
  obtain ⟨ph, hInv⟩ := run_inv hClr hRun
  exact d4_no_race_of_inv hInv

/-! ## 2. `d4_no_fault`: Fault freedom on every reachable prefix -/

private theorem occKind_no_initiate {ph : PhaseState} {x : Occurrence} (hk : OccKind ph x) :
    ∀ t, x.event? ≠ some (x.owner, .initiate t) := by
  cases hk <;> intro t <;> simp [Occurrence.event?, prodRmwEmit, prodSetEmit, consWaitEmit,
    gridSigEmit, redWaitGridEmit, k11RelWait, k11RelSet, k11AcqWait, k11AcqReset]

private theorem not_inFlight_of_no_initiate {h : List Occurrence}
    (hNo : ∀ x ∈ h, ∀ t, x.event? ≠ some (x.owner, .initiate t))
    (p : Addr) : ¬ InFlight (h.filterMap Occurrence.event?) p := by
  rintro ⟨t, hpos, _⟩
  have hzero : (h.filterMap Occurrence.event?).countP (fun x => x.2 = .initiate t) = 0 := by
    rw [List.countP_eq_zero]
    intro y hy
    rw [List.mem_filterMap] at hy
    obtain ⟨x, hx, hxe⟩ := hy
    have howner : y.1 = x.owner := by
      cases x <;> simp [Occurrence.event?, Occurrence.owner] at hxe ⊢
      · exact (congrArg Prod.fst hxe).symm
      · exact (congrArg Prod.fst hxe).symm
    intro heq
    have hye : y = (x.owner, .initiate t) := Prod.ext howner (by simpa using heq)
    rw [hye] at hxe
    exact hNo x hx t hxe
  simp [Transfer.pending, hzero] at hpos

private theorem not_inFlight_of_inv {vals s₀ ph c} (hInv : InvAt vals s₀ ph c) (p : Addr) :
    ¬ InFlight c.toMachine.trace p :=
  not_inFlight_of_no_initiate (fun x hx => by
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hx
    exact occKind_no_initiate (hInv.hist_kind i _ (List.getElem?_eq_getElem hi))) p

private theorem not_inFlight_append_nonInit {vals s₀ ph c} (hInv : InvAt vals s₀ ph c)
    {a : Agent} {e : Emission} (hNoE : ∀ t, e.event ≠ .initiate t) (p : Addr) :
    ¬ InFlight (Machine.trace ⟨c.mem, c.history ++ [.issued a e], c.pending⟩) p := by
  apply not_inFlight_of_no_initiate
  intro x hx t
  rw [List.mem_append] at hx
  rcases hx with hx | hx
  · obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hx
    exact occKind_no_initiate (hInv.hist_kind i _ (List.getElem?_eq_getElem hi)) t
  · rw [List.mem_singleton] at hx
    subst hx
    simp [Occurrence.event?, Occurrence.owner, hNoE t]

private theorem not_pendingFence_of_pending_nil {m : Machine} (hNil : m.pending = [])
    (x : Emission) : ¬ PendingFence m x := by
  simp [PendingFence, hNil]

private theorem acc_local {a : Agent} {p : Addr} {r : Fin 2}
    (hr : a.rankOf = r.val) (hp : p.space = .global r.val) :
    AccessibleAt isSymm a p := by
  simp [AccessibleAt, Accessible, hp, hr]

private theorem acc_symm_addr (a : Agent) (d src c : Fin 2) :
    AccessibleAt isSymm a (symmAddr d src c) := by
  simp [AccessibleAt, Accessible, symmAddr, isSymm]

private theorem acc_k11_addr (a : Agent) (d src : Fin 2) :
    AccessibleAt isSymm a (k11Addr d src) := by
  simp [AccessibleAt, Accessible, k11Addr, isSymm]

private theorem step_idle_exists {reach : ShmemReach} {w : CellWrites}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ} {c : Config PC}
    {a : Agent} {pc : PC}
    (hat : c.pc a = some (.ready pc))
    (hseg : ((launch Bool.true reach w vals).program a).segment pc = idleSeg a) :
    ∃ next, step (launch Bool.true reach w vals) c (.agent a) next := by
  refine ⟨_, step.segment (a := a) (pc := pc) (seg := idleSeg a) (mem := c.mem)
    hat hseg.symm rfl ?_ rfl⟩
  intro p hp
  simp [idleSeg] at hp

/-- Step-existence helper for every non-done producer phase (all 6 are unconditionally enabled!). -/
private theorem prod_step_exists {reach : ShmemReach} {w : CellWrites}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ} {s₀ : DistState}
    {ph : PhaseState} {c : Config PC} (hInv : InvAt vals s₀ ph c)
    (r g s : Fin 2)
    (hNotDone : ph.stP r g s ≠ .p3_loserDone ∧ ph.stP r g s ≠ .p7_winDone) :
    ∃ next, step (launch Bool.true reach w vals) c (.agent (prod r g s)) next := by
  have hat := hInv.pc_prod r g s
  cases hp : ph.stP r g s
  · -- p0_store: prodStoreSeg
    rw [hp] at hat; dsimp [ProdPhase.cursor] at hat
    have hrun : (prodStoreSeg r g s (vals r g s 0) (vals r g s 1)).run c.mem =
        some ((c.mem.putCell (gemmAddr r g s 0) (.of .bf16 (some (vals r g s 0)))).putCell
          (gemmAddr r g s 1) (.of .bf16 (some (vals r g s 1)))) := rfl
    refine ⟨_, step.segment (a := prod r g s) (pc := .prodStore)
      (seg := prodStoreSeg r g s (vals r g s 0) (vals r g s 1)) hat
      (by simp [launch, prodLookup_prod, prodProg]) rfl ?_ hrun⟩
    intro p hpMem
    simp [prodStoreSeg] at hpMem
    rcases hpMem with rfl | rfl
    · exact ⟨acc_local (r := r) rfl rfl, not_inFlight_of_inv hInv _⟩
    · exact ⟨acc_local (r := r) rfl rfl, not_inFlight_of_inv hInv _⟩
  · -- p1_rmw: Fire.update on cntAddr r g
    rw [hp] at hat; dsimp [ProdPhase.cursor] at hat
    have hFG : FireGroup (launch Bool.true reach w vals) (prod r g s) c.toMachine
        [prodRmwEmit Bool.true r g s] _ _ :=
      FireGroup.cons
        (by intro k p m hmem; simp [prodRmwEmit, Event.accesses] at hmem; obtain ⟨rfl, rfl, rfl⟩ := hmem; exact acc_local (r := r) rfl rfl)
        (fun k p m _ => not_inFlight_of_inv hInv p)
        (not_pendingFence_of_pending_nil hInv.pending_nil _)
        (Fire.update _ _ _ _)
        (FireGroup.nil _)
    exact ⟨_, step.fire hat (by intro x hx; simp at hx; subst hx; exact agent_within_self_cta _) hFG⟩
  · -- p2_loserFin: idleSeg
    rw [hp] at hat; dsimp [ProdPhase.cursor] at hat
    exact step_idle_exists hat (by simp [launch, prodLookup_prod, prodProg])
  · exact (hNotDone.1 hp).elim
  · -- p4_winSet: idleSeg at .prodSet
    rw [hp] at hat; dsimp [ProdPhase.cursor] at hat
    exact step_idle_exists hat (by simp [launch, prodLookup_prod, prodProg])
  · -- p5_winWaitSet: Fire.bump (.set) on flagAddr r g
    rw [hp] at hat; dsimp [ProdPhase.cursor] at hat
    have hFG : FireGroup (launch Bool.true reach w vals) (prod r g s) c.toMachine
        [prodSetEmit r g s] _ _ :=
      FireGroup.cons
        (by intro k p m hmem; simp [prodSetEmit, Event.accesses, Bump.accesses] at hmem; obtain ⟨rfl, rfl, rfl⟩ := hmem; exact acc_local (r := r) rfl rfl)
        (fun k p m _ => not_inFlight_of_inv hInv p)
        (not_pendingFence_of_pending_nil hInv.pending_nil _)
        (Fire.bump _ _ 0 (fun h => by cases h))
        (FireGroup.nil _)
    exact ⟨_, step.fire hat (by intro x hx; simp at hx; subst hx; exact agent_within_self_cta _) hFG⟩
  · -- p6_winReset: prodResetSeg
    rw [hp] at hat; dsimp [ProdPhase.cursor] at hat
    have hrun : (prodResetSeg r g s).run c.mem =
        some (c.mem.putCell (cntAddr r g) (.of .nat 0)) := rfl
    refine ⟨_, step.segment (a := prod r g s) (pc := .prodReset)
      (seg := prodResetSeg r g s) hat (by simp [launch, prodLookup_prod, prodProg]) rfl ?_ hrun⟩
    intro p hpMem
    simp [prodResetSeg] at hpMem
    subst hpMem
    exact ⟨acc_local (r := r) rfl rfl, not_inFlight_of_inv hInv _⟩
  · exact (hNotDone.2 hp).elim

/-- Step-existence helper for `cons r g` when ready or enabled. -/
private theorem cons_step_exists {reach : ShmemReach} {w : CellWrites}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ} {s₀ : DistState}
    {ph : PhaseState} {c : Config PC} (hInv : InvAt vals s₀ ph c)
    (r g : Fin 2)
    (hNotDone : ph.stC r g ≠ .c5_done)
    (hReady : ph.stC r g = .c1_waitFlag →
      ((ph.stP r g 0).isPostSet || (ph.stP r g 1).isPostSet) = true) :
    ∃ next, step (launch Bool.true reach w vals) c (.agent (cons r g)) next := by
  have hat := hInv.pc_cons r g
  cases hc : ph.stC r g
  · rw [hc] at hat; dsimp [ConsPhase.cursor] at hat
    exact step_idle_exists hat (by simp [launch, prodLookup_cons, consLookup_cons, consProg])
  · -- c1_waitFlag with flag set
    rw [hc] at hat; dsimp [ConsPhase.cursor] at hat
    have hFlag := hReady hc
    have hRead : c.toMachine.count? (launch Bool.true reach w vals).initialCount (.word (flagAddr r g)) = some 1 :=
      count?_word_of _ _ _ _ (by rw [hInv.mem_flag r g, hFlag]; rfl)
    have hFG : FireGroup (launch Bool.true reach w vals) (cons r g) c.toMachine
        [consWaitEmit r g] _ _ :=
      FireGroup.cons
        (by intro k p m hmem; simp [consWaitEmit, Event.accesses] at hmem; obtain ⟨rfl, rfl, rfl⟩ := hmem; exact acc_local (r := r) rfl rfl)
        (fun k p m _ => not_inFlight_of_inv hInv p)
        (not_pendingFence_of_pending_nil hInv.pending_nil _)
        (Fire.wait _ _ _ _ _ 1 hRead rfl)
        (FireGroup.nil _)
    exact ⟨_, step.fire hat (by intro x hx; simp at hx; subst hx; exact agent_within_self_cta _) hFG⟩
  · -- c2_scatter: all 4 gemmAddr cells hold .of .bf16 (some (vals r g s c))
    rw [hc] at hat; dsimp [ConsPhase.cursor] at hat
    have hFlag := hInv.cons_wait_requires_set r g (by simp [hc, ConsPhase.isPostWait])
    have hPostStore : ∀ s : Fin 2, (ph.stP r g s).isPostStore = true := by
      intro s
      rcases hFlag with h0 | h1
      · have hw0 : (ph.stP r g 0).isWinner = true := by
          cases h : ph.stP r g 0 <;> simp [h, ProdPhase.isPostSet, ProdPhase.isWinner] at h0 ⊢
        have hl1 := hInv.prod_win_other_loser r g 0 hw0
        rcases fin2_cases s with rfl | rfl
        · cases h : ph.stP r g 0 <;> simp [h, ProdPhase.isWinner, ProdPhase.isPostStore] at hw0 ⊢
        · have hl1' : (ph.stP r g 1).isLoser = true := by simpa [otherFin] using hl1
          cases h : ph.stP r g 1 <;> simp [h, ProdPhase.isLoser, ProdPhase.isPostStore] at hl1' ⊢
      · have hw1 : (ph.stP r g 1).isWinner = true := by
          cases h : ph.stP r g 1 <;> simp [h, ProdPhase.isPostSet, ProdPhase.isWinner] at h1 ⊢
        have hl0 := hInv.prod_win_other_loser r g 1 hw1
        rcases fin2_cases s with rfl | rfl
        · have hl0' : (ph.stP r g 0).isLoser = true := by simpa [otherFin] using hl0
          cases h : ph.stP r g 0 <;> simp [h, ProdPhase.isLoser, ProdPhase.isPostStore] at hl0' ⊢
        · cases h : ph.stP r g 1 <;> simp [h, ProdPhase.isWinner, ProdPhase.isPostStore] at hw1 ⊢
    have h00 := hInv.mem_gemm r g 0 0 (hPostStore 0)
    have h10 := hInv.mem_gemm r g 1 0 (hPostStore 1)
    have h01 := hInv.mem_gemm r g 0 1 (hPostStore 0)
    have h11 := hInv.mem_gemm r g 1 1 (hPostStore 1)
    have hrun : (consScatterSeg r g).run c.mem = some
        ((c.mem.putCell (symmAddr g r 0)
            (.of .bf16 (some (vals r g 0 0 + vals r g 1 0)))).putCell
          (symmAddr g r 1)
            (.of .bf16 (some (vals r g 0 1 + vals r g 1 1)))) := by
      simp [consScatterSeg, h00, h10, h01, h11, readBF16Real?_of]
    refine ⟨_, step.segment (a := cons r g) (pc := .consScatter)
      (seg := consScatterSeg r g) hat (by simp [launch, prodLookup_cons, consLookup_cons, consProg]) rfl ?_ hrun⟩
    intro p hpMem
    simp only [consScatterSeg, Set.mem_union, Set.mem_insert_iff, Set.mem_singleton_iff] at hpMem
    rcases hpMem with (rfl | rfl | rfl | rfl) | (rfl | rfl)
    · exact ⟨acc_local (r := r) rfl rfl, not_inFlight_of_inv hInv _⟩
    · exact ⟨acc_local (r := r) rfl rfl, not_inFlight_of_inv hInv _⟩
    · exact ⟨acc_local (r := r) rfl rfl, not_inFlight_of_inv hInv _⟩
    · exact ⟨acc_local (r := r) rfl rfl, not_inFlight_of_inv hInv _⟩
    · exact ⟨acc_symm_addr _ _ _ _, not_inFlight_of_inv hInv _⟩
    · exact ⟨acc_symm_addr _ _ _ _, not_inFlight_of_inv hInv _⟩
  · -- c3_sig: Fire.bump (.set) on gridFlagAddr r g
    rw [hc] at hat; dsimp [ConsPhase.cursor] at hat
    have hFG : FireGroup (launch Bool.true reach w vals) (cons r g) c.toMachine
        [gridSigEmit r g] _ _ :=
      FireGroup.cons
        (by intro k p m hmem; simp [gridSigEmit, Event.accesses, Bump.accesses] at hmem; obtain ⟨rfl, rfl, rfl⟩ := hmem; exact acc_local (r := r) rfl rfl)
        (fun k p m _ => not_inFlight_of_inv hInv p)
        (not_pendingFence_of_pending_nil hInv.pending_nil _)
        (Fire.bump _ _ 0 (fun h => by cases h))
        (FireGroup.nil _)
    exact ⟨_, step.fire hat (by intro x hx; simp at hx; subst hx; exact agent_within_self_cta _) hFG⟩
  · rw [hc] at hat; dsimp [ConsPhase.cursor] at hat
    exact step_idle_exists hat (by simp [launch, prodLookup_cons, consLookup_cons, consProg])
  · exact (hNotDone hc).elim

/-- Step-existence helper for `reduce r` when ready or enabled. -/
private theorem red_step_exists {reach : ShmemReach} {w : CellWrites}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ} {s₀ : DistState}
    {ph : PhaseState} {c : Config PC} (hInv : InvAt vals s₀ ph c)
    (r : Fin 2)
    (hNotDone : ph.stR r ≠ .r9_done)
    (hG0 : ph.stR r = .r1_wait0Emit → (ph.stC r 0).isPostSig = true)
    (hG1 : ph.stR r = .r3_wait1Emit → (ph.stC r 1).isPostSig = true)
    (hK11 : ph.stR r = .r7_k11AcqEmit → (ph.stR (otherRank r)).isPostK11Rel = true) :
    ∃ next, step (launch Bool.true reach w vals) c (.agent (reduce r)) next := by
  have hat := hInv.pc_red r
  cases hr : ph.stR r
  · rw [hr] at hat; dsimp [RedPhase.cursor] at hat
    exact step_idle_exists hat (by simp [launch, prodLookup_red, consLookup_red, redLookup_red, redProg])
  · -- r1_wait0Emit
    rw [hr] at hat; dsimp [RedPhase.cursor] at hat
    have hSig := hG0 hr
    have hRead : c.toMachine.count? (launch Bool.true reach w vals).initialCount (.word (gridFlagAddr r 0)) = some 1 :=
      count?_word_of _ _ _ _ (by rw [hInv.mem_gridFlag r 0, hSig]; rfl)
    have hFG : FireGroup (launch Bool.true reach w vals) (reduce r) c.toMachine
        [redWaitGridEmit r 0] _ _ :=
      FireGroup.cons
        (by intro k p m hmem; simp [redWaitGridEmit, Event.accesses] at hmem; obtain ⟨rfl, rfl, rfl⟩ := hmem; exact acc_local (r := r) rfl rfl)
        (fun k p m _ => not_inFlight_of_inv hInv p)
        (not_pendingFence_of_pending_nil hInv.pending_nil _)
        (Fire.wait _ _ _ _ _ 1 hRead rfl)
        (FireGroup.nil _)
    exact ⟨_, step.fire hat (by intro x hx; simp at hx; subst hx; exact agent_within_self_cta _) hFG⟩
  · rw [hr] at hat; dsimp [RedPhase.cursor] at hat
    exact step_idle_exists hat (by simp [launch, prodLookup_red, consLookup_red, redLookup_red, redProg])
  · -- r3_wait1Emit
    rw [hr] at hat; dsimp [RedPhase.cursor] at hat
    have hSig := hG1 hr
    have hRead : c.toMachine.count? (launch Bool.true reach w vals).initialCount (.word (gridFlagAddr r 1)) = some 1 :=
      count?_word_of _ _ _ _ (by rw [hInv.mem_gridFlag r 1, hSig]; rfl)
    have hFG : FireGroup (launch Bool.true reach w vals) (reduce r) c.toMachine
        [redWaitGridEmit r 1] _ _ :=
      FireGroup.cons
        (by intro k p m hmem; simp [redWaitGridEmit, Event.accesses] at hmem; obtain ⟨rfl, rfl, rfl⟩ := hmem; exact acc_local (r := r) rfl rfl)
        (fun k p m _ => not_inFlight_of_inv hInv p)
        (not_pendingFence_of_pending_nil hInv.pending_nil _)
        (Fire.wait _ _ _ _ _ 1 hRead rfl)
        (FireGroup.nil _)
    exact ⟨_, step.fire hat (by intro x hx; simp at hx; subst hx; exact agent_within_self_cta _) hFG⟩
  · rw [hr] at hat; dsimp [RedPhase.cursor] at hat
    exact step_idle_exists hat (by simp [launch, prodLookup_red, consLookup_red, redLookup_red, redProg])
  · -- r5_k11RelEmit: 2-event CAS [k11RelWait r, k11RelSet r] — always enabled since isPostK11Rel = false!
    rw [hr] at hat; dsimp [RedPhase.cursor] at hat
    have hRead : c.toMachine.count? (launch Bool.true reach w vals).initialCount
        (.word (k11Addr (otherRank r) r)) = some 0 :=
      count?_word_of _ _ _ _ (by have hk := hInv.mem_k11_off r; rw [hr] at hk; exact hk)
    have hFG2 : FireGroup (launch Bool.true reach w vals) (reduce r)
        ⟨c.mem, c.history ++ [.issued (reduce r) (k11RelWait r)], c.pending⟩
        [k11RelSet r] _ _ :=
      FireGroup.cons
        (by intro k p m hmem; simp [k11RelSet, Event.accesses, Bump.accesses] at hmem; obtain ⟨rfl, rfl, rfl⟩ := hmem; exact acc_k11_addr _ _ _)
        (fun k p m _ => not_inFlight_append_nonInit hInv (fun t => by simp [k11RelWait]) p)
        (not_pendingFence_of_pending_nil (m := ⟨c.mem, c.history ++ [.issued (reduce r) (k11RelWait r)], c.pending⟩) hInv.pending_nil _)
        (Fire.bump _ _ 0 (fun h => by cases h))
        (FireGroup.nil _)
    have hFG : FireGroup (launch Bool.true reach w vals) (reduce r) c.toMachine
        [k11RelWait r, k11RelSet r] _ _ :=
      FireGroup.cons
        (by intro k p m hmem; simp [k11RelWait, Event.accesses] at hmem; obtain ⟨rfl, rfl, rfl⟩ := hmem; exact acc_k11_addr _ _ _)
        (fun k p m _ => not_inFlight_of_inv hInv p)
        (not_pendingFence_of_pending_nil hInv.pending_nil _)
        (Fire.wait _ _ _ _ _ 0 hRead rfl)
        hFG2
    exact ⟨_, step.fire hat (by intro x hx; simp at hx; rcases hx with rfl | rfl <;> exact agent_within_self_cta _) hFG⟩
  · rw [hr] at hat; dsimp [RedPhase.cursor] at hat
    exact step_idle_exists hat (by simp [launch, prodLookup_red, consLookup_red, redLookup_red, redProg])
  · -- r7_k11AcqEmit: 2-event CAS [k11AcqWait r, k11AcqReset r] with peer isPostK11Rel = true!
    rw [hr] at hat; dsimp [RedPhase.cursor] at hat
    have hPeer := hK11 hr
    have hRead : c.toMachine.count? (launch Bool.true reach w vals).initialCount
        (.word (k11Addr r (otherRank r))) = some 1 :=
      count?_word_of _ _ _ _ (by
        have hk := hInv.mem_k11_off (otherRank r)
        rw [otherRank_invol, hr, hPeer] at hk; exact hk)
    have hFG2 : FireGroup (launch Bool.true reach w vals) (reduce r)
        ⟨c.mem, c.history ++ [.issued (reduce r) (k11AcqWait r)], c.pending⟩
        [k11AcqReset r] _ _ :=
      FireGroup.cons
        (by intro k p m hmem; simp [k11AcqReset, Event.accesses, Bump.accesses] at hmem; obtain ⟨rfl, rfl, rfl⟩ := hmem; exact acc_k11_addr _ _ _)
        (fun k p m _ => not_inFlight_append_nonInit hInv (fun t => by simp [k11AcqWait]) p)
        (not_pendingFence_of_pending_nil (m := ⟨c.mem, c.history ++ [.issued (reduce r) (k11AcqWait r)], c.pending⟩) hInv.pending_nil _)
        (Fire.bump _ _ 0 (fun h => by cases h))
        (FireGroup.nil _)
    have hFG : FireGroup (launch Bool.true reach w vals) (reduce r) c.toMachine
        [k11AcqWait r, k11AcqReset r] _ _ :=
      FireGroup.cons
        (by intro k p m hmem; simp [k11AcqWait, Event.accesses] at hmem; obtain ⟨rfl, rfl, rfl⟩ := hmem; exact acc_k11_addr _ _ _)
        (fun k p m _ => not_inFlight_of_inv hInv p)
        (not_pendingFence_of_pending_nil hInv.pending_nil _)
        (Fire.wait _ _ _ _ _ 1 hRead rfl)
        hFG2
    exact ⟨_, step.fire hat (by intro x hx; simp at hx; rcases hx with rfl | rfl <;> exact agent_within_self_cta _) hFG⟩
  · -- r8_sum: all 4 symmAddr r src col cells hold expected sums!
    rw [hr] at hat; dsimp [RedPhase.cursor] at hat
    have hSelfGrid0 : (ph.stC r 0).isPostSig = true :=
      hInv.red_grid0_requires_sig r (by simp [hr, RedPhase.isPostGrid0])
    have hSelfGrid1 : (ph.stC r 1).isPostSig = true :=
      hInv.red_grid1_requires_sig r (by simp [hr, RedPhase.isPostGrid1])
    have hPeerK11 : (ph.stR (otherRank r)).isPostK11Rel = true :=
      hInv.red_k11Acq_requires_peerRel r (by simp [hr, RedPhase.isPostK11Acq])
    have hPeerGrid0 : (ph.stC (otherRank r) 0).isPostSig = true :=
      hInv.red_grid0_requires_sig (otherRank r) (by
        cases h : ph.stR (otherRank r) <;> simp [h, RedPhase.isPostK11Rel, RedPhase.isPostGrid0] at hPeerK11 ⊢)
    have hPeerGrid1 : (ph.stC (otherRank r) 1).isPostSig = true :=
      hInv.red_grid1_requires_sig (otherRank r) (by
        cases h : ph.stR (otherRank r) <;> simp [h, RedPhase.isPostK11Rel, RedPhase.isPostGrid1] at hPeerK11 ⊢)
    have hAllScatter : ∀ src : Fin 2, (ph.stC src r).isPostScatter = true := by
      intro src
      have hGridSig : (ph.stC src r).isPostSig = true := by
        by_cases hsr : src = r
        · subst hsr; rcases fin2_cases src with rfl | rfl <;> assumption
        · have hs' : src = otherRank r := (otherRank_of_ne hsr).symm
          subst hs'; rcases fin2_cases r with rfl | rfl <;> assumption
      cases h : ph.stC src r <;> simp [h, ConsPhase.isPostSig, ConsPhase.isPostScatter] at hGridSig ⊢
    have h00 := hInv.mem_symm 0 r 0 (hAllScatter 0)
    have h10 := hInv.mem_symm 1 r 0 (hAllScatter 1)
    have h01 := hInv.mem_symm 0 r 1 (hAllScatter 0)
    have h11 := hInv.mem_symm 1 r 1 (hAllScatter 1)
    have hrun : (redSumSeg r).run c.mem = some
        ((c.mem.putCell (outAddr r 0)
            (.of .bf16 (some ((vals 0 r 0 0 + vals 0 r 1 0) + (vals 1 r 0 0 + vals 1 r 1 0))))).putCell
          (outAddr r 1)
            (.of .bf16 (some ((vals 0 r 0 1 + vals 0 r 1 1) + (vals 1 r 0 1 + vals 1 r 1 1))))) := by
      simp [redSumSeg, h00, h10, h01, h11, readBF16Real?_of]
    refine ⟨_, step.segment (a := reduce r) (pc := .redSum)
      (seg := redSumSeg r) hat (by simp [launch, prodLookup_red, consLookup_red, redLookup_red, redProg]) rfl ?_ hrun⟩
    intro p hpMem
    simp only [redSumSeg, Set.mem_union, Set.mem_insert_iff, Set.mem_singleton_iff] at hpMem
    rcases hpMem with (rfl | rfl | rfl | rfl) | (rfl | rfl)
    · exact ⟨acc_symm_addr _ _ _ _, not_inFlight_of_inv hInv _⟩
    · exact ⟨acc_symm_addr _ _ _ _, not_inFlight_of_inv hInv _⟩
    · exact ⟨acc_symm_addr _ _ _ _, not_inFlight_of_inv hInv _⟩
    · exact ⟨acc_symm_addr _ _ _ _, not_inFlight_of_inv hInv _⟩
    · exact ⟨acc_local (r := r) rfl rfl, not_inFlight_of_inv hInv _⟩
    · exact ⟨acc_local (r := r) rfl rfl, not_inFlight_of_inv hInv _⟩
  · exact (hNotDone hr).elim

theorem d4_no_fault_of_inv {reach : ShmemReach} {w : CellWrites}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ} {s₀ : DistState}
    {ph : PhaseState} {c : Config PC} (hInv : InvAt vals s₀ ph c) :
    ¬ Fault (launch Bool.true reach w vals) c := by
  rintro (⟨a, cursor, hat, hNoStep, hBad⟩ | ⟨o, hMem, _⟩)
  · by_cases hp : ∃ r g s, a = prod r g s
    · obtain ⟨r, g, s, rfl⟩ := hp
      have hNotDone : ph.stP r g s ≠ .p3_loserDone ∧ ph.stP r g s ≠ .p7_winDone := by
        rw [hInv.pc_prod r g s] at hat
        constructor <;> (intro h; rw [h] at hat; cases hat)
      exact hNoStep (prod_step_exists hInv r g s hNotDone)
    · by_cases hc : ∃ r g, a = cons r g
      · obtain ⟨r, g, rfl⟩ := hc
        have hNotDone : ph.stC r g ≠ .c5_done := by
          rw [hInv.pc_cons r g] at hat; intro h; rw [h] at hat; cases hat
        by_cases hWait : ph.stC r g = .c1_waitFlag ∧
            ((ph.stP r g 0).isPostSet || (ph.stP r g 1).isPostSet) = false
        · obtain ⟨hEq, hFalse⟩ := hWait
          rw [hInv.pc_cons r g, hEq] at hat
          cases hat
          apply hBad
          refine ⟨by intro x hx; simp at hx; subst hx; exact agent_within_self_cta _, [], consWaitEmit r g, [], c.toMachine, [], rfl,
            FireGroup.nil _, ?_, fun k p m _ => not_inFlight_of_inv hInv p, Or.inr ?_⟩
          · intro k p m hmem; simp [consWaitEmit, Event.accesses] at hmem
            obtain ⟨rfl, rfl, rfl⟩ := hmem; exact acc_local (r := r) rfl rfl
          · exact ⟨.word (flagAddr r g), .eq, 1, .atomic .gpu .acquire, 0, rfl, rfl,
              count?_word_of _ _ _ _ (by rw [hInv.mem_flag r g, hFalse]; rfl), by simp [Cmp.holds]⟩
        · exact hNoStep (cons_step_exists hInv r g hNotDone (fun hEq => by
            cases hf : ((ph.stP r g 0).isPostSet || (ph.stP r g 1).isPostSet)
            · exact (hWait ⟨hEq, hf⟩).elim
            · rfl))
      · by_cases hr : ∃ r, a = reduce r
        · obtain ⟨r, rfl⟩ := hr
          have hNotDone : ph.stR r ≠ .r9_done := by
            rw [hInv.pc_red r] at hat; intro h; rw [h] at hat; cases hat
          by_cases hW0 : ph.stR r = .r1_wait0Emit ∧ (ph.stC r 0).isPostSig = false
          · obtain ⟨hEq, hFalse⟩ := hW0
            rw [hInv.pc_red r, hEq] at hat; cases hat
            apply hBad
            refine ⟨by intro x hx; simp at hx; subst hx; exact agent_within_self_cta _, [], redWaitGridEmit r 0, [], c.toMachine, [], rfl,
              FireGroup.nil _, ?_, fun k p m _ => not_inFlight_of_inv hInv p, Or.inr ?_⟩
            · intro k p m hmem; simp [redWaitGridEmit, Event.accesses] at hmem
              obtain ⟨rfl, rfl, rfl⟩ := hmem; exact acc_local (r := r) rfl rfl
            · exact ⟨.word (gridFlagAddr r 0), .eq, 1, .atomic .gpu .acquire, 0, rfl, rfl,
                count?_word_of _ _ _ _ (by rw [hInv.mem_gridFlag r 0, hFalse]; rfl), by simp [Cmp.holds]⟩
          · by_cases hW1 : ph.stR r = .r3_wait1Emit ∧ (ph.stC r 1).isPostSig = false
            · obtain ⟨hEq, hFalse⟩ := hW1
              rw [hInv.pc_red r, hEq] at hat; cases hat
              apply hBad
              refine ⟨by intro x hx; simp at hx; subst hx; exact agent_within_self_cta _, [], redWaitGridEmit r 1, [], c.toMachine, [], rfl,
                FireGroup.nil _, ?_, fun k p m _ => not_inFlight_of_inv hInv p, Or.inr ?_⟩
              · intro k p m hmem; simp [redWaitGridEmit, Event.accesses] at hmem
                obtain ⟨rfl, rfl, rfl⟩ := hmem; exact acc_local (r := r) rfl rfl
              · exact ⟨.word (gridFlagAddr r 1), .eq, 1, .atomic .gpu .acquire, 0, rfl, rfl,
                  count?_word_of _ _ _ _ (by rw [hInv.mem_gridFlag r 1, hFalse]; rfl), by simp [Cmp.holds]⟩
            · by_cases hWK : ph.stR r = .r7_k11AcqEmit ∧ (ph.stR (otherRank r)).isPostK11Rel = false
              · obtain ⟨hEq, hFalse⟩ := hWK
                rw [hInv.pc_red r, hEq] at hat; cases hat
                apply hBad
                refine ⟨by intro x hx; simp at hx; rcases hx with rfl | rfl <;> exact agent_within_self_cta _, [], k11AcqWait r, [k11AcqReset r],
                  c.toMachine, [], rfl, FireGroup.nil _, ?_, fun k p m _ => not_inFlight_of_inv hInv p, Or.inr ?_⟩
                · intro k p m hmem; simp [k11AcqWait, Event.accesses] at hmem
                  obtain ⟨rfl, rfl, rfl⟩ := hmem; exact acc_k11_addr _ _ _
                · have hk := hInv.mem_k11_off (otherRank r)
                  rw [otherRank_invol, hEq, hFalse] at hk
                  exact ⟨.word (k11Addr r (otherRank r)), .eq, 1, .atomic .sys .acquire, 0, rfl, rfl,
                    count?_word_of _ _ _ _ hk, by simp [Cmp.holds]⟩
              · exact hNoStep (red_step_exists hInv r hNotDone
                  (fun hEq => by cases h : (ph.stC r 0).isPostSig; exact (hW0 ⟨hEq, h⟩).elim; rfl)
                  (fun hEq => by cases h : (ph.stC r 1).isPostSig; exact (hW1 ⟨hEq, h⟩).elim; rfl)
                  (fun hEq => by cases h : (ph.stR (otherRank r)).isPostK11Rel; exact (hWK ⟨hEq, h⟩).elim; rfl))
        · rw [hInv.pc_other a (fun r g s h => hp ⟨r, g, s, h⟩) (fun r g h => hc ⟨r, g, h⟩) (fun r h => hr ⟨r, h⟩)] at hat
          cases hat
  · rw [hInv.pending_nil] at hMem; cases hMem

theorem d4_no_fault (reach : ShmemReach) (w : CellWrites)
    (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ) (s₀ : DistState)
    (hClr : ClearedD4Flags s₀) :
    ∀ sched final, Run (launch Bool.true reach w vals) ((launch Bool.true reach w vals).initial s₀) sched final →
      ¬ Fault (launch Bool.true reach w vals) final := by
  intro sched final hRun
  obtain ⟨ph, hInv⟩ := run_inv hClr hRun
  exact d4_no_fault_of_inv hInv

/-! ## 3. `d4_can_complete_from_every_prefix`: Progress from every reachable prefix -/

private def ProdPhase.rem : ProdPhase → Nat
  | .p0_store => 5
  | .p1_rmw => 4
  | .p2_loserFin => 1
  | .p3_loserDone => 0
  | .p4_winSet => 3
  | .p5_winWaitSet => 2
  | .p6_winReset => 1
  | .p7_winDone => 0

private def ConsPhase.rem : ConsPhase → Nat
  | .c0_wait => 5
  | .c1_waitFlag => 4
  | .c2_scatter => 3
  | .c3_sig => 2
  | .c4_fin => 1
  | .c5_done => 0

private def RedPhase.rem : RedPhase → Nat
  | .r0_wait0 => 9
  | .r1_wait0Emit => 8
  | .r2_wait1 => 7
  | .r3_wait1Emit => 6
  | .r4_k11Rel => 5
  | .r5_k11RelEmit => 4
  | .r6_k11Acq => 3
  | .r7_k11AcqEmit => 2
  | .r8_sum => 1
  | .r9_done => 0

private theorem prodPhase_rem_eq_of_cursor_eq {r g s : Fin 2} {p q : ProdPhase}
    (h : p.cursor r g s = q.cursor r g s) : p.rem = q.rem := by
  cases p <;> cases q <;> simp [ProdPhase.cursor, ProdPhase.rem, prodRmwEmit, prodSetEmit] at h ⊢

private theorem consPhase_eq_of_cursor_eq {r g : Fin 2} {p q : ConsPhase}
    (h : p.cursor r g = q.cursor r g) : p = q := by
  cases p <;> cases q <;> simp [ConsPhase.cursor, consWaitEmit, gridSigEmit] at h ⊢

private theorem redPhase_eq_of_cursor_eq {r : Fin 2} {p q : RedPhase}
    (h : p.cursor r = q.cursor r) : p = q := by
  cases p <;> cases q <;> simp [RedPhase.cursor, redWaitGridEmit, k11RelWait, k11AcqWait, gridFlagAddr] at h ⊢

private def phaseMeasure (ph : PhaseState) : Nat :=
  (∑ r : Fin 2, ∑ g : Fin 2, ∑ s : Fin 2, (ph.stP r g s).rem) +
  (∑ r : Fin 2, ∑ g : Fin 2, (ph.stC r g).rem) +
  (∑ r : Fin 2, (ph.stR r).rem)

private theorem phaseMeasure_lt_of_le_and_lt {ph ph' : PhaseState}
    (hP : ∀ r g s, (ph'.stP r g s).rem ≤ (ph.stP r g s).rem)
    (hC : ∀ r g, (ph'.stC r g).rem ≤ (ph.stC r g).rem)
    (hR : ∀ r, (ph'.stR r).rem ≤ (ph.stR r).rem)
    (hStrict : (∃ r g s, (ph'.stP r g s).rem < (ph.stP r g s).rem) ∨
      (∃ r g, (ph'.stC r g).rem < (ph.stC r g).rem) ∨
      (∃ r, (ph'.stR r).rem < (ph.stR r).rem)) :
    phaseMeasure ph' < phaseMeasure ph := by
  have h000 := hP 0 0 0; have h001 := hP 0 0 1; have h010 := hP 0 1 0; have h011 := hP 0 1 1
  have h100 := hP 1 0 0; have h101 := hP 1 0 1; have h110 := hP 1 1 0; have h111 := hP 1 1 1
  have hc00 := hC 0 0; have hc01 := hC 0 1; have hc10 := hC 1 0; have hc11 := hC 1 1
  have hr0 := hR 0; have hr1 := hR 1
  unfold phaseMeasure
  simp only [Fin.sum_univ_two]
  rcases hStrict with ⟨r, g, s, hlt⟩ | ⟨r, g, hlt⟩ | ⟨r, hlt⟩
  · rcases fin2_cases r with rfl | rfl <;> rcases fin2_cases g with rfl | rfl <;>
      rcases fin2_cases s with rfl | rfl <;> omega
  · rcases fin2_cases r with rfl | rfl <;> rcases fin2_cases g with rfl | rfl <;> omega
  · rcases fin2_cases r with rfl | rfl <;> omega

/-- Every `step` of `launch Bool.true` from an `InvAt` preserves `InvAt` and strictly
decreases `phaseMeasure`. -/
private theorem inv_step_dec {reach : ShmemReach} {w : CellWrites}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ} {s₀ : DistState}
    {ph : PhaseState} {c next : Config PC} {act : Choice}
    (hInv : InvAt vals s₀ ph c)
    (hStep : step (launch Bool.true reach w vals) c act next) :
    ∃ ph', InvAt vals s₀ ph' next ∧ phaseMeasure ph' < phaseMeasure ph := by
  obtain ⟨ph', hInv'⟩ := inv_step hInv hStep
  refine ⟨ph', hInv', ?_⟩
  have hOtherP : ∀ (a : Agent) (hPc : ∀ b, b ≠ a → next.pc b = c.pc b) (r g s : Fin 2),
      prod r g s ≠ a → (ph'.stP r g s).rem = (ph.stP r g s).rem := by
    intro a hPc r g s hne
    have h := hPc (prod r g s) hne
    rw [hInv'.pc_prod, hInv.pc_prod] at h
    exact prodPhase_rem_eq_of_cursor_eq h
  have hOtherC : ∀ (a : Agent) (hPc : ∀ b, b ≠ a → next.pc b = c.pc b) (r g : Fin 2),
      cons r g ≠ a → (ph'.stC r g).rem = (ph.stC r g).rem := by
    intro a hPc r g hne
    have h := hPc (cons r g) hne
    rw [hInv'.pc_cons, hInv.pc_cons] at h
    rw [consPhase_eq_of_cursor_eq h]
  have hOtherR : ∀ (a : Agent) (hPc : ∀ b, b ≠ a → next.pc b = c.pc b) (r : Fin 2),
      reduce r ≠ a → (ph'.stR r).rem = (ph.stR r).rem := by
    intro a hPc r hne
    have h := hPc (reduce r) hne
    rw [hInv'.pc_red, hInv.pc_red] at h
    rw [redPhase_eq_of_cursor_eq h]
  cases hStep with
  | @segment a pc seg mem hat _ _ _ _ =>
    have hPcOther : ∀ b, b ≠ a → ({ c with
        mem := mem, history := c.history ++ [.segment a (seg.reads c.mem) (seg.writes c.mem)],
        pc := Function.update c.pc a (((launch Bool.true reach w vals).program a).next pc c.mem).cursor } : Config PC).pc b = c.pc b :=
      fun b hne => Function.update_of_ne hne _ _
    have hPcSelf : ({ c with
        mem := mem, history := c.history ++ [.segment a (seg.reads c.mem) (seg.writes c.mem)],
        pc := Function.update c.pc a (((launch Bool.true reach w vals).program a).next pc c.mem).cursor } : Config PC).pc a =
        (((launch Bool.true reach w vals).program a).next pc c.mem).cursor :=
      Function.update_self a _ _
    by_cases hp : ∃ r g s, a = prod r g s
    · obtain ⟨r, g, s, rfl⟩ := hp
      have hlt : (ph'.stP r g s).rem < (ph.stP r g s).rem := by
        rw [hInv.pc_prod] at hat
        rw [hInv'.pc_prod] at hPcSelf
        cases h1 : ph.stP r g s <;> rw [h1] at hat <;> simp [ProdPhase.cursor] at hat
        · subst hat; simp [launch, prodLookup_prod, prodProg, Next.cursor] at hPcSelf
          cases h2 : ph'.stP r g s <;> rw [h2] at hPcSelf <;> simp [ProdPhase.cursor, prodRmwEmit, prodSetEmit] at hPcSelf
          decide
        · subst hat; simp [launch, prodLookup_prod, prodProg, Next.cursor] at hPcSelf
          cases h2 : ph'.stP r g s <;> rw [h2] at hPcSelf <;> simp [ProdPhase.cursor, prodRmwEmit, prodSetEmit] at hPcSelf <;> decide
        · subst hat; simp [launch, prodLookup_prod, prodProg, Next.cursor] at hPcSelf
          cases h2 : ph'.stP r g s <;> rw [h2] at hPcSelf <;> simp [ProdPhase.cursor, prodRmwEmit, prodSetEmit] at hPcSelf
          decide
        · subst hat; simp [launch, prodLookup_prod, prodProg, Next.cursor] at hPcSelf
          cases h2 : ph'.stP r g s <;> rw [h2] at hPcSelf <;> simp [ProdPhase.cursor, prodRmwEmit, prodSetEmit] at hPcSelf <;> decide
      exact phaseMeasure_lt_of_le_and_lt
        (fun r' g' s' => by
          by_cases heq : prod r' g' s' = prod r g s
          · obtain ⟨rfl, rfl, rfl⟩ := prod_inj heq; exact Nat.le_of_lt hlt
          · exact Nat.le_of_eq (hOtherP _ hPcOther r' g' s' heq))
        (fun r' g' => Nat.le_of_eq (hOtherC _ hPcOther r' g' (prod_ne_cons r g s r' g').symm))
        (fun r' => Nat.le_of_eq (hOtherR _ hPcOther r' (prod_ne_red r g s r').symm))
        (Or.inl ⟨r, g, s, hlt⟩)
    · by_cases hc : ∃ r g, a = cons r g
      · obtain ⟨r, g, rfl⟩ := hc
        have hlt : (ph'.stC r g).rem < (ph.stC r g).rem := by
          rw [hInv.pc_cons] at hat
          rw [hInv'.pc_cons] at hPcSelf
          cases h1 : ph.stC r g <;> rw [h1] at hat <;> simp [ConsPhase.cursor] at hat
          · subst hat; simp [launch, prodLookup_cons, consLookup_cons, consProg, Next.cursor] at hPcSelf
            cases h2 : ph'.stC r g <;> rw [h2] at hPcSelf <;> simp [ConsPhase.cursor, consWaitEmit, gridSigEmit] at hPcSelf
            decide
          · subst hat; simp [launch, prodLookup_cons, consLookup_cons, consProg, Next.cursor] at hPcSelf
            cases h2 : ph'.stC r g <;> rw [h2] at hPcSelf <;> simp [ConsPhase.cursor, consWaitEmit, gridSigEmit] at hPcSelf
            decide
          · subst hat; simp [launch, prodLookup_cons, consLookup_cons, consProg, Next.cursor] at hPcSelf
            cases h2 : ph'.stC r g <;> rw [h2] at hPcSelf <;> simp [ConsPhase.cursor, consWaitEmit, gridSigEmit] at hPcSelf
            decide
        exact phaseMeasure_lt_of_le_and_lt
          (fun r' g' s' => Nat.le_of_eq (hOtherP _ hPcOther r' g' s' (prod_ne_cons r' g' s' r g)))
          (fun r' g' => by
            by_cases heq : cons r' g' = cons r g
            · obtain ⟨rfl, rfl⟩ := cons_inj heq; exact Nat.le_of_lt hlt
            · exact Nat.le_of_eq (hOtherC _ hPcOther r' g' heq))
          (fun r' => Nat.le_of_eq (hOtherR _ hPcOther r' (cons_ne_red r g r').symm))
          (Or.inr (Or.inl ⟨r, g, hlt⟩))
      · by_cases hr : ∃ r, a = reduce r
        · obtain ⟨r, rfl⟩ := hr
          have hlt : (ph'.stR r).rem < (ph.stR r).rem := by
            rw [hInv.pc_red] at hat
            rw [hInv'.pc_red] at hPcSelf
            cases h1 : ph.stR r <;> rw [h1] at hat <;> simp [RedPhase.cursor] at hat
            · subst hat; simp [launch, prodLookup_red, consLookup_red, redLookup_red, redProg, Next.cursor] at hPcSelf
              cases h2 : ph'.stR r <;> rw [h2] at hPcSelf <;> simp [RedPhase.cursor, redWaitGridEmit, k11RelWait, k11AcqWait, gridFlagAddr] at hPcSelf
              decide
            · subst hat; simp [launch, prodLookup_red, consLookup_red, redLookup_red, redProg, Next.cursor] at hPcSelf
              cases h2 : ph'.stR r <;> rw [h2] at hPcSelf <;> simp [RedPhase.cursor, redWaitGridEmit, k11RelWait, k11AcqWait, gridFlagAddr] at hPcSelf
              decide
            · subst hat; simp [launch, prodLookup_red, consLookup_red, redLookup_red, redProg, Next.cursor] at hPcSelf
              cases h2 : ph'.stR r <;> rw [h2] at hPcSelf <;> simp [RedPhase.cursor, redWaitGridEmit, k11RelWait, k11AcqWait, gridFlagAddr] at hPcSelf
              decide
            · subst hat; simp [launch, prodLookup_red, consLookup_red, redLookup_red, redProg, Next.cursor] at hPcSelf
              cases h2 : ph'.stR r <;> rw [h2] at hPcSelf <;> simp [RedPhase.cursor, redWaitGridEmit, k11RelWait, k11AcqWait, gridFlagAddr] at hPcSelf
              decide
            · subst hat; simp [launch, prodLookup_red, consLookup_red, redLookup_red, redProg, Next.cursor] at hPcSelf
              cases h2 : ph'.stR r <;> rw [h2] at hPcSelf <;> simp [RedPhase.cursor, redWaitGridEmit, k11RelWait, k11AcqWait, gridFlagAddr] at hPcSelf
              decide
          exact phaseMeasure_lt_of_le_and_lt
            (fun r' g' s' => Nat.le_of_eq (hOtherP _ hPcOther r' g' s' (prod_ne_red r' g' s' r)))
            (fun r' g' => Nat.le_of_eq (hOtherC _ hPcOther r' g' (cons_ne_red r' g' r)))
            (fun r' => by
              by_cases heq : reduce r' = reduce r
              · obtain rfl := red_inj heq; exact Nat.le_of_lt hlt
              · exact Nat.le_of_eq (hOtherR _ hPcOther r' heq))
            (Or.inr (Or.inr ⟨r, hlt⟩))
        · rw [hInv.pc_other a (fun r g s h => hp ⟨r, g, s, h⟩) (fun r g h => hc ⟨r, g, h⟩) (fun r h => hr ⟨r, h⟩)] at hat
          cases hat
  | @fire a h t k final values hat _ _ =>
    have hPcOther : ∀ b, b ≠ a → ({ final with pc := Function.update c.pc a (some (.ready (k values))) } : Config PC).pc b = c.pc b :=
      fun b hne => Function.update_of_ne hne _ _
    have hPcSelf : ({ final with pc := Function.update c.pc a (some (.ready (k values))) } : Config PC).pc a =
        some (.ready (k values)) :=
      Function.update_self a _ _
    by_cases hp : ∃ r g s, a = prod r g s
    · obtain ⟨r, g, s, rfl⟩ := hp
      have hlt : (ph'.stP r g s).rem < (ph.stP r g s).rem := by
        rw [hInv.pc_prod] at hat
        rw [hInv'.pc_prod] at hPcSelf
        cases h1 : ph.stP r g s <;> rw [h1] at hat <;> simp [ProdPhase.cursor] at hat
        · obtain ⟨_, _, rfl⟩ := hat
          cases h2 : ph'.stP r g s <;> rw [h2] at hPcSelf <;> simp [ProdPhase.cursor] at hPcSelf
          · exfalso; unfold prodAfterRmw at hPcSelf
            split at hPcSelf
            · split at hPcSelf <;> cases hPcSelf
            · cases hPcSelf
          · decide
          · decide
          · exfalso; unfold prodAfterRmw at hPcSelf
            split at hPcSelf
            · split at hPcSelf <;> cases hPcSelf
            · cases hPcSelf
        · obtain ⟨_, _, rfl⟩ := hat
          cases h2 : ph'.stP r g s <;> rw [h2] at hPcSelf <;> simp [ProdPhase.cursor] at hPcSelf
          decide
      exact phaseMeasure_lt_of_le_and_lt
        (fun r' g' s' => by
          by_cases heq : prod r' g' s' = prod r g s
          · obtain ⟨rfl, rfl, rfl⟩ := prod_inj heq; exact Nat.le_of_lt hlt
          · exact Nat.le_of_eq (hOtherP _ hPcOther r' g' s' heq))
        (fun r' g' => Nat.le_of_eq (hOtherC _ hPcOther r' g' (prod_ne_cons r g s r' g').symm))
        (fun r' => Nat.le_of_eq (hOtherR _ hPcOther r' (prod_ne_red r g s r').symm))
        (Or.inl ⟨r, g, s, hlt⟩)
    · by_cases hc : ∃ r g, a = cons r g
      · obtain ⟨r, g, rfl⟩ := hc
        have hlt : (ph'.stC r g).rem < (ph.stC r g).rem := by
          rw [hInv.pc_cons] at hat
          rw [hInv'.pc_cons] at hPcSelf
          cases h1 : ph.stC r g <;> rw [h1] at hat <;> simp [ConsPhase.cursor] at hat
          · obtain ⟨_, _, rfl⟩ := hat
            cases h2 : ph'.stC r g <;> rw [h2] at hPcSelf <;> simp [ConsPhase.cursor] at hPcSelf
            decide
          · obtain ⟨_, _, rfl⟩ := hat
            cases h2 : ph'.stC r g <;> rw [h2] at hPcSelf <;> simp [ConsPhase.cursor] at hPcSelf
            decide
        exact phaseMeasure_lt_of_le_and_lt
          (fun r' g' s' => Nat.le_of_eq (hOtherP _ hPcOther r' g' s' (prod_ne_cons r' g' s' r g)))
          (fun r' g' => by
            by_cases heq : cons r' g' = cons r g
            · obtain ⟨rfl, rfl⟩ := cons_inj heq; exact Nat.le_of_lt hlt
            · exact Nat.le_of_eq (hOtherC _ hPcOther r' g' heq))
          (fun r' => Nat.le_of_eq (hOtherR _ hPcOther r' (cons_ne_red r g r').symm))
          (Or.inr (Or.inl ⟨r, g, hlt⟩))
      · by_cases hr : ∃ r, a = reduce r
        · obtain ⟨r, rfl⟩ := hr
          have hlt : (ph'.stR r).rem < (ph.stR r).rem := by
            rw [hInv.pc_red] at hat
            rw [hInv'.pc_red] at hPcSelf
            cases h1 : ph.stR r <;> rw [h1] at hat <;> simp [RedPhase.cursor] at hat
            · obtain ⟨_, _, rfl⟩ := hat
              cases h2 : ph'.stR r <;> rw [h2] at hPcSelf <;> simp [RedPhase.cursor] at hPcSelf
              decide
            · obtain ⟨_, _, rfl⟩ := hat
              cases h2 : ph'.stR r <;> rw [h2] at hPcSelf <;> simp [RedPhase.cursor] at hPcSelf
              decide
            · obtain ⟨_, _, rfl⟩ := hat
              cases h2 : ph'.stR r <;> rw [h2] at hPcSelf <;> simp [RedPhase.cursor] at hPcSelf
              decide
            · obtain ⟨_, _, rfl⟩ := hat
              cases h2 : ph'.stR r <;> rw [h2] at hPcSelf <;> simp [RedPhase.cursor] at hPcSelf
              decide
          exact phaseMeasure_lt_of_le_and_lt
            (fun r' g' s' => Nat.le_of_eq (hOtherP _ hPcOther r' g' s' (prod_ne_red r' g' s' r)))
            (fun r' g' => Nat.le_of_eq (hOtherC _ hPcOther r' g' (cons_ne_red r' g' r)))
            (fun r' => by
              by_cases heq : reduce r' = reduce r
              · obtain rfl := red_inj heq; exact Nat.le_of_lt hlt
              · exact Nat.le_of_eq (hOtherR _ hPcOther r' heq))
            (Or.inr (Or.inr ⟨r, hlt⟩))
        · rw [hInv.pc_other a (fun r g s h => hp ⟨r, g, s, h⟩) (fun r g h => hc ⟨r, g, h⟩) (fun r h => hr ⟨r, h⟩)] at hat
          cases hat
  | deliver hOut =>
    rw [hInv.pending_nil] at hOut
    exact (List.append_ne_nil_of_right_ne_nil _ (List.cons_ne_nil _ _) hOut.symm).elim

/-- From any `InvAt` configuration, either the configuration is `Complete`, or some
actor has an enabled `step`. -/
private theorem complete_or_step {reach : ShmemReach} {w : CellWrites}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ} {s₀ : DistState}
    {ph : PhaseState} {c : Config PC} (hInv : InvAt vals s₀ ph c) :
    Complete c ∨ ∃ act next, step (launch Bool.true reach w vals) c act next := by
  by_cases hP : ∃ r g s, ph.stP r g s ≠ .p3_loserDone ∧ ph.stP r g s ≠ .p7_winDone
  · obtain ⟨r, g, s, hnd⟩ := hP
    obtain ⟨next, hStep⟩ := prod_step_exists hInv r g s hnd
    exact Or.inr ⟨.agent (prod r g s), next, hStep⟩
  · have hAllP : ∀ r g s, ph.stP r g s = .p3_loserDone ∨ ph.stP r g s = .p7_winDone := by
      intro r g s
      by_cases h3 : ph.stP r g s = .p3_loserDone
      · exact Or.inl h3
      · by_cases h7 : ph.stP r g s = .p7_winDone
        · exact Or.inr h7
        · exact (hP ⟨r, g, s, h3, h7⟩).elim
    have hAllFlag : ∀ r g, ((ph.stP r g 0).isPostSet || (ph.stP r g 1).isPostSet) = true := by
      intro r g
      rcases hAllP r g 0 with h0 | h0 <;> rcases hAllP r g 1 with h1 | h1
      · exfalso; exact hInv.prod_not_both_loser r g ⟨by simp [h0, ProdPhase.isLoser], by simp [h1, ProdPhase.isLoser]⟩
      · simp [h1, ProdPhase.isPostSet]
      · simp [h0, ProdPhase.isPostSet]
      · simp [h0, ProdPhase.isPostSet]
    by_cases hC : ∃ r g, ph.stC r g ≠ .c5_done
    · obtain ⟨r, g, hnd⟩ := hC
      obtain ⟨next, hStep⟩ := cons_step_exists hInv r g hnd (fun _ => hAllFlag r g)
      exact Or.inr ⟨.agent (cons r g), next, hStep⟩
    · have hAllC : ∀ r g, ph.stC r g = .c5_done := by
        intro r g; by_contra h; exact hC ⟨r, g, h⟩
      by_cases hRpre : ∃ r, (ph.stR r).isPostK11Rel = false
      · obtain ⟨r, hpre⟩ := hRpre
        have hnd : ph.stR r ≠ .r9_done := by intro h; rw [h] at hpre; cases hpre
        have hNotAcq : ph.stR r ≠ .r7_k11AcqEmit := by intro h; rw [h] at hpre; cases hpre
        obtain ⟨next, hStep⟩ := red_step_exists hInv r hnd
          (fun _ => by simp [hAllC r 0, ConsPhase.isPostSig])
          (fun _ => by simp [hAllC r 1, ConsPhase.isPostSig])
          (fun h => (hNotAcq h).elim)
        exact Or.inr ⟨.agent (reduce r), next, hStep⟩
      · have hAllRel : ∀ r, (ph.stR r).isPostK11Rel = true := by
          intro r; cases h : (ph.stR r).isPostK11Rel; exact (hRpre ⟨r, h⟩).elim; rfl
        by_cases hR : ∃ r, ph.stR r ≠ .r9_done
        · obtain ⟨r, hnd⟩ := hR
          obtain ⟨next, hStep⟩ := red_step_exists hInv r hnd
            (fun _ => by simp [hAllC r 0, ConsPhase.isPostSig])
            (fun _ => by simp [hAllC r 1, ConsPhase.isPostSig])
            (fun _ => hAllRel (otherRank r))
          exact Or.inr ⟨.agent (reduce r), next, hStep⟩
        · have hAllR : ∀ r, ph.stR r = .r9_done := by
            intro r; by_contra h; exact hR ⟨r, h⟩
          left
          refine ⟨fun a => ?_, fun o ho => by rw [hInv.pending_nil] at ho; cases ho⟩
          by_cases hp : ∃ r g s, a = prod r g s
          · obtain ⟨r, g, s, rfl⟩ := hp
            rw [hInv.pc_prod]
            rcases hAllP r g s with h | h <;> rw [h] <;> rfl
          · by_cases hc : ∃ r g, a = cons r g
            · obtain ⟨r, g, rfl⟩ := hc
              rw [hInv.pc_cons, hAllC r g]; rfl
            · by_cases hr : ∃ r, a = reduce r
              · obtain ⟨r, rfl⟩ := hr
                rw [hInv.pc_red, hAllR r]; rfl
              · exact hInv.pc_other a (fun r g s h => hp ⟨r, g, s, h⟩)
                  (fun r g h => hc ⟨r, g, h⟩) (fun r h => hr ⟨r, h⟩)

private theorem can_complete_of_inv_aux {reach : ShmemReach} {w : CellWrites}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ} {s₀ : DistState} :
    ∀ n : Nat, ∀ ph c, phaseMeasure ph ≤ n → InvAt vals s₀ ph c →
      ∃ rest g, Run (launch Bool.true reach w vals) c rest g ∧ Complete g
  | 0, ph, c, hle, hInv => by
    rcases complete_or_step (reach := reach) (w := w) hInv with hDone | ⟨act, next, hStep⟩
    · exact ⟨[], c, .nil c, hDone⟩
    · obtain ⟨ph', _, hlt⟩ := inv_step_dec (reach := reach) (w := w) hInv hStep
      omega
  | n + 1, ph, c, hle, hInv => by
    rcases complete_or_step (reach := reach) (w := w) hInv with hDone | ⟨act, next, hStep⟩
    · exact ⟨[], c, .nil c, hDone⟩
    · obtain ⟨ph', hInv', hlt⟩ := inv_step_dec (reach := reach) (w := w) hInv hStep
      obtain ⟨rest, g, hRun, hDone⟩ := can_complete_of_inv_aux n ph' next (by omega) hInv'
      exact ⟨act :: rest, g, .cons hStep hRun, hDone⟩

/-- Every reachable prefix of `launch Bool.true reach w vals` from `ClearedD4Flags s₀`
admits a finite continuation to `Complete`. -/
theorem d4_can_complete_from_every_prefix (reach : ShmemReach) (w : CellWrites)
    (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ) (s₀ : DistState)
    (hClr : ClearedD4Flags s₀) :
    CanCompleteFromEveryPrefix (launch Bool.true reach w vals) s₀ := by
  intro sched f hRun
  obtain ⟨ph, hInv⟩ := run_inv hClr hRun
  exact can_complete_of_inv_aux (phaseMeasure ph) ph f (Nat.le_refl _) hInv

/-! ## 4. `d4_post`, `d4_implements_all`, `d4_completes`, `d4_moe_reduce_rs` -/

/-- Exact postcondition of a completed repaired D4 full-mesh execution:
1. Every `outAddr r col` holds `Reference.output` (sum over both PEs and both expert slots).
2. Every `cntAddr r g` is reset to `0` by the winner's plain store (`:246`/`:327`).
3. Every `k11Addr d src` is reset to `0` by the K11 acquire-reset CAS (`bq Q3 (a)`).
4. Every non-D4 cell is untouched (tight frame). -/
def D4Post (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ) (s₀ : DistState) (f : Config PC) : Prop :=
  (∀ r col : Fin 2,
    f.mem.cell (outAddr r col) =
      .of .bf16 (some (Reference.output (chunk := 1)
        (fun _ _ => .add (.input 0) (.input 1))
        vals r (0, col)))) ∧
  (∀ r g : Fin 2, f.mem.cell (cntAddr r g) = .of .nat 0) ∧
  (∀ d src : Fin 2, f.mem.cell (k11Addr d src) = .of .nat 0) ∧
  (∀ p : Addr, ¬ IsD4Cell p → f.mem.cell p = s₀.cell p)

theorem d4_post {reach : ShmemReach} {w : CellWrites}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ} {s₀ : DistState}
    (hClr : ClearedD4Flags s₀) {sched : Schedule} {f : Config PC}
    (hRun : Run (launch Bool.true reach w vals) ((launch Bool.true reach w vals).initial s₀) sched f)
    (hDone : Complete f) :
    D4Post vals s₀ f := by
  obtain ⟨ph, hInv⟩ := run_inv hClr hRun
  have hPdone : ∀ r g s, ph.stP r g s = .p3_loserDone ∨ ph.stP r g s = .p7_winDone := by
    intro r g s
    have hpc := hDone.1 (prod r g s)
    rw [hInv.pc_prod] at hpc
    cases h : ph.stP r g s <;> simp [h, ProdPhase.cursor] at hpc ⊢
  have hRdone : ∀ r, ph.stR r = .r9_done := by
    intro r
    have hpc := hDone.1 (reduce r)
    rw [hInv.pc_red] at hpc
    cases h : ph.stR r <;> simp [h, RedPhase.cursor] at hpc ⊢
  refine ⟨fun r col => ?_, fun r g => ?_, fun d src => ?_, hInv.mem_frame⟩
  · rw [hInv.mem_out r col (hRdone r)]
    congr 2
    unfold Reference.output
    rw [reduceScatter_twoRanks]
    simp [Fin.sum_univ_two, finProdFinEquiv]
  · rw [hInv.mem_cnt r g]
    rcases hPdone r g 0 with h0 | h0 <;> rcases hPdone r g 1 with h1 | h1
    · exfalso; exact hInv.prod_not_both_loser r g ⟨by simp [h0, ProdPhase.isLoser], by simp [h1, ProdPhase.isLoser]⟩
    · simp [expectedCnt, h0, h1]
    · simp [expectedCnt, h0, h1]
    · simp [expectedCnt, h0, h1]
  · by_cases heq : d = src
    · subst heq; exact hInv.mem_k11_diag d
    · have hd : d = otherRank src := (otherRank_of_ne heq).symm
      subst hd
      rw [hInv.mem_k11_off src, hRdone src, hRdone (otherRank src)]
      simp [RedPhase.isPostK11Rel, RedPhase.isPostK11Acq]

theorem d4_implements_all (reach : ShmemReach) (w : CellWrites)
    (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ) (s₀ : DistState)
    (hClr : ClearedD4Flags s₀) :
    ImplementsAll (launch Bool.true reach w vals) s₀ (D4Post vals s₀) :=
  ⟨⟨sound_launch Bool.true reach w vals,
    d4_drf reach w vals s₀ hClr,
    d4_no_fault reach w vals s₀ hClr⟩,
   fun _ _ hRun hDone => d4_post hClr hRun hDone⟩

theorem d4_completes (reach : ShmemReach) (w : CellWrites)
    (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ) (s₀ : DistState)
    (hClr : ClearedD4Flags s₀) :
    Completes (launch Bool.true reach w vals) s₀ := by
  obtain ⟨sched, final, hRun, hDone⟩ :=
    d4_can_complete_from_every_prefix reach w vals s₀ hClr [] _ (.nil _)
  exact ⟨sched, final, hRun, hDone, d4_drf reach w vals s₀ hClr sched final hRun⟩

/-- Main D4 (`moe_reduce_rs`) 14-actor full-mesh model judgment (`#187`):
for `launch Bool.true reach w vals` (decision `cs` GPU `acq_rel` counter + K11
self-reset) under the precondition `ClearedD4Flags s₀` (the host `:945`-before-`:920`
reset order is checked separately by `Proofs/check_host_rounds.py` using signed B3(b)
stream-join clauses), proves `ImplementsAll`, `Completes`, and
`CanCompleteFromEveryPrefix` for every `reach`, `w`, and `vals`. `#print_trust_assumptions`
prints `none` on this model theorem; representing the source rests on A1, A3, A8, A9, A14. -/
theorem d4_moe_reduce_rs (reach : ShmemReach) (w : CellWrites)
    (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ) (s₀ : DistState)
    (hClr : ClearedD4Flags s₀) :
    ImplementsAll (launch Bool.true reach w vals) s₀ (D4Post vals s₀) ∧
    Completes (launch Bool.true reach w vals) s₀ ∧
    CanCompleteFromEveryPrefix (launch Bool.true reach w vals) s₀ :=
  ⟨d4_implements_all reach w vals s₀ hClr,
   d4_completes reach w vals s₀ hClr,
   d4_can_complete_from_every_prefix reach w vals s₀ hClr⟩

/-! ## 5. `d4_bf16_exact_coordinate`: Explicit BF16 exactness corollary (`w B1 (a)`) -/

/-- Explicit BF16 exactness corollary (decision `w B1 (a)`): when the post-GEMM
values are exact BF16 words whose local two-slot sums and cross-rank sum are BF16-
representable, the completed D4 output cell `outAddr dst col` matches the exact
software nearest-even BF16 sum of those words. -/
theorem d4_bf16_exact_coordinate {reach : ShmemReach} {w : CellWrites}
    (values : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Rat)
    (s₀ : DistState) (hClr : ClearedD4Flags s₀)
    {sched : Schedule} {f : Config PC}
    (hRun : Run (launch Bool.true reach w (fun r g s c => (values r g s c : ℝ)))
      ((launch Bool.true reach w (fun r g s c => (values r g s c : ℝ))).initial s₀) sched f)
    (hDone : Complete f)
    (dst col : Fin 2)
    (words : Fin 2 → Fin 2 → T05.BF16.Word)
    (hFin : ∀ q j, (words q j).toRat? = some (values q dst j col))
    (hLocal : ∀ q, T05.BF16.Representable (values q dst 0 col + values q dst 1 col))
    (hRank : T05.BF16.Representable
      ((values 0 dst 0 col + values 0 dst 1 col) + (values 1 dst 0 col + values 1 dst 1 col))) :
    ∃ z : Rat,
      (FP.add .ieeeValue (FP.add .ieeeValue (words 0 0) (words 0 1))
        (FP.add .ieeeValue (words 1 0) (words 1 1))).toRat? = some z ∧
      f.mem.cell (outAddr dst col) = .of .bf16 (some (z : ℝ)) := by
  have hPost := (d4_post hClr hRun hDone).1 dst col
  have hToken : finProdFinEquiv (dst, (0 : Fin 1)) = dst := by
    fin_cases dst <;> rfl
  obtain ⟨z, hz, hEq⟩ := Reference.exact_bf16_coordinate (chunk := 1) values dst 0 col words
    (fun q j => by simpa [hToken] using hFin q j)
    (fun q => by simpa [hToken] using hLocal q)
    (by simpa [hToken] using hRank)
  exact ⟨z, hz, by rw [hPost, ← hEq]⟩

/-! ## 6. `d4_two_call_reuse`: Model-level two-call composition -/

/-- Model-level inter-call flag clear: zeroes `flagAddr r g` and `gridFlagAddr r g`,
leaving `cntAddr r g` and `k11Addr d src` untouched so call 2 relies on call 1's
model self-resets. Note: the pinned source never clears `grid_barrier`, and does clear
`symm_barrier` at `:922` (omitted in this model); see `REPORT.md`. -/
noncomputable def resetHostFlags (w : CellWrites) (s : DistState) : DistState :=
  let s1 := w.put (w.put (w.put (w.put s (flagAddr 0 0) (.of .nat 0))
    (flagAddr 0 1) (.of .nat 0)) (flagAddr 1 0) (.of .nat 0)) (flagAddr 1 1) (.of .nat 0)
  w.put (w.put (w.put (w.put s1 (gridFlagAddr 0 0) (.of .nat 0))
    (gridFlagAddr 0 1) (.of .nat 0)) (gridFlagAddr 1 0) (.of .nat 0)) (gridFlagAddr 1 1) (.of .nat 0)

private theorem resetHostFlags_other (w : CellWrites) (s : DistState) {p : Addr}
    (hNF : ∀ r g, p ≠ flagAddr r g) (hNG : ∀ r g, p ≠ gridFlagAddr r g) :
    (resetHostFlags w s).cell p = s.cell p := by
  unfold resetHostFlags
  dsimp only
  rw [w.read_other _ _ _ _ (hNG 1 1), w.read_other _ _ _ _ (hNG 1 0),
      w.read_other _ _ _ _ (hNG 0 1), w.read_other _ _ _ _ (hNG 0 0),
      w.read_other _ _ _ _ (hNF 1 1), w.read_other _ _ _ _ (hNF 1 0),
      w.read_other _ _ _ _ (hNF 0 1), w.read_other _ _ _ _ (hNF 0 0)]

private theorem resetHostFlags_flag (w : CellWrites) (s : DistState) (r g : Fin 2) :
    (resetHostFlags w s).cell (flagAddr r g) = .of .nat 0 := by
  unfold resetHostFlags
  dsimp only
  have hNG : ∀ r' g', flagAddr r g ≠ gridFlagAddr r' g' := fun r' g' h => by
    have hreg := congrArg Addr.region h; simp [flagAddr, gridFlagAddr] at hreg
  rw [w.read_other _ _ _ _ (hNG 1 1), w.read_other _ _ _ _ (hNG 1 0),
      w.read_other _ _ _ _ (hNG 0 1), w.read_other _ _ _ _ (hNG 0 0)]
  rcases fin2_cases r with rfl | rfl <;> rcases fin2_cases g with rfl | rfl
  · rw [w.read_other _ _ _ _ (by intro h; have := (flagAddr_inj h).1; cases this),
        w.read_other _ _ _ _ (by intro h; have := (flagAddr_inj h).1; cases this),
        w.read_other _ _ _ _ (by intro h; have := (flagAddr_inj h).2; cases this),
        w.read_same]
  · rw [w.read_other _ _ _ _ (by intro h; have := (flagAddr_inj h).1; cases this),
        w.read_other _ _ _ _ (by intro h; have := (flagAddr_inj h).1; cases this),
        w.read_same]
  · rw [w.read_other _ _ _ _ (by intro h; have := (flagAddr_inj h).2; cases this),
        w.read_same]
  · rw [w.read_same]

private theorem resetHostFlags_gridFlag (w : CellWrites) (s : DistState) (r g : Fin 2) :
    (resetHostFlags w s).cell (gridFlagAddr r g) = .of .nat 0 := by
  unfold resetHostFlags
  dsimp only
  rcases fin2_cases r with rfl | rfl <;> rcases fin2_cases g with rfl | rfl
  · rw [w.read_other _ _ _ _ (by intro h; have := (gridFlagAddr_inj h).1; cases this),
        w.read_other _ _ _ _ (by intro h; have := (gridFlagAddr_inj h).1; cases this),
        w.read_other _ _ _ _ (by intro h; have := (gridFlagAddr_inj h).2; cases this),
        w.read_same]
  · rw [w.read_other _ _ _ _ (by intro h; have := (gridFlagAddr_inj h).1; cases this),
        w.read_other _ _ _ _ (by intro h; have := (gridFlagAddr_inj h).1; cases this),
        w.read_same]
  · rw [w.read_other _ _ _ _ (by intro h; have := (gridFlagAddr_inj h).2; cases this),
        w.read_same]
  · rw [w.read_same]

/-- After any completed call 1, clearing only `flagAddr` and `gridFlagAddr` restores
`ClearedD4Flags` because call 1's kernels already self-reset `cntAddr` and `k11Addr` to `0`. -/
theorem clearedD4Flags_resetHostFlags {w : CellWrites}
    {vals₁ : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ} {s₀ : DistState} {f₁ : Config PC}
    (hPost₁ : D4Post vals₁ s₀ f₁) :
    ClearedD4Flags (resetHostFlags w f₁.mem) := by
  refine ⟨fun r g => ?_, fun r g => resetHostFlags_flag w f₁.mem r g,
    fun r g => resetHostFlags_gridFlag w f₁.mem r g, fun d src => ?_⟩
  · rw [resetHostFlags_other w f₁.mem
      (fun r' g' h => by have := congrArg Addr.region h; simp [cntAddr, flagAddr] at this)
      (fun r' g' h => by have := congrArg Addr.region h; simp [cntAddr, gridFlagAddr] at this)]
    exact hPost₁.2.1 r g
  · rw [resetHostFlags_other w f₁.mem
      (fun r' g' h => by have := congrArg Addr.region h; simp [k11Addr, flagAddr] at this)
      (fun r' g' h => by have := congrArg Addr.region h; simp [k11Addr, gridFlagAddr] at this)]
    exact hPost₁.2.2.1 d src

/-- Model-level two-call composition (coordinator tier-A decision 1, option (A)):
after any completed call 1 on `vals₁`, applying the pure state update `resetHostFlags`
(clearing `flagAddr` and `gridFlagAddr`, leaving `cntAddr` and `k11Addr` to call 1's
model self-resets) under an assumed global quiescent point re-establishes
`ClearedD4Flags`, so a second model invocation from `Launch.initial` on fresh `vals₂`
satisfies the model judgment and preserves non-D4 cells from `s₀`. Does not prove
source-level repeated-call correctness across ranks (inter-call cross-rank orderings
correspond to `#1274`'s unsigned A17/A18 read/write halves and §5.9's single-call scope). -/
theorem d4_two_call_reuse (reach : ShmemReach) (w : CellWrites)
    (vals₁ vals₂ : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ) (s₀ : DistState)
    (hClr₀ : ClearedD4Flags s₀)
    {sched₁ : Schedule} {f₁ : Config PC}
    (hRun₁ : Run (launch Bool.true reach w vals₁) ((launch Bool.true reach w vals₁).initial s₀) sched₁ f₁)
    (hDone₁ : Complete f₁) :
    let s₁ := resetHostFlags w f₁.mem
    D4Post vals₁ s₀ f₁ ∧
    ClearedD4Flags s₁ ∧
    ImplementsAll (launch Bool.true reach w vals₂) s₁ (D4Post vals₂ s₁) ∧
    Completes (launch Bool.true reach w vals₂) s₁ ∧
    CanCompleteFromEveryPrefix (launch Bool.true reach w vals₂) s₁ ∧
    (∀ p, ¬ IsD4Cell p → s₁.cell p = s₀.cell p) := by
  have hPost₁ := d4_post hClr₀ hRun₁ hDone₁
  have hClr₁ := clearedD4Flags_resetHostFlags (w := w) hPost₁
  have hMain₂ := d4_moe_reduce_rs reach w vals₂ (resetHostFlags w f₁.mem) hClr₁
  refine ⟨hPost₁, hClr₁, hMain₂.1, hMain₂.2.1, hMain₂.2.2, fun p hNotD4 => ?_⟩
  rw [resetHostFlags_other w f₁.mem
    (fun r g h => hNotD4 (by subst h; simp [IsD4Cell, flagAddr]))
    (fun r g h => hNotD4 (by subst h; simp [IsD4Cell, gridFlagAddr]))]
  exact hPost₁.2.2.2 p hNotD4

#axiomsClean d4_drf
#axiomsClean d4_no_fault
#axiomsClean d4_post
#axiomsClean d4_can_complete_from_every_prefix
#axiomsClean d4_implements_all
#axiomsClean d4_completes
#axiomsClean d4_moe_reduce_rs
#axiomsClean d4_bf16_exact_coordinate
#axiomsClean d4_two_call_reuse
#print_trust_assumptions d4_moe_reduce_rs
#print_trust_assumptions d4_bf16_exact_coordinate
#print_trust_assumptions d4_two_call_reuse

end VeriTile.Bench.MoeReduceRS.Distributed
