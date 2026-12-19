import bench.dist.tutorials.T08.Proofs.RingHandoffN

/-! #1941. An exact symbolic-`N` (`2 ≤ N`) scheduler-choice run-length bound for the
repaired Tutorial 08 single-node ring launch (`RingHandoffN.launch`), sitting beside
the signed fixed-configuration `N = 4` bound (`RingHandoff.ring_step_bound`, at most
`256` choices).

One step is one scheduler choice (`step.segment`, `step.fire`, or `step.deliver`).
Accounting for the shared per-`(r, s)` K19 counter `cntAddr r s` (at most one of the
two producers on `(r, s)` observes old value `1` and executes `.prodSet`):
- The `2 * N * N` K19 producer CTAs take at most `8 * N * N` choices (`3` base choices
  each plus `2` ready-SET choices per `(r, s)` pair).
- The `N` ring consumer CTAs take `7 * N - 4` choices each across `N` stages (including
  `N - 1` NBI deliveries per rank, `N * (N - 1)` NBI deliveries total), giving
  `7 * N * N - 4 * N` choices.
Every finite run of `RingHandoffN.launch hN w vals` from any initial state has length
at most `15 * N * N - 4 * N`, and every completed run starting from `ClearedRingFlags`
has length **exactly** `15 * N * N - 4 * N`.
At `N = 4`, `15 * 4 * 4 - 4 * 4 = 224 ≤ 256` (exact arithmetic gap `32 = 2 * 4 * 4`
below `#1802`'s fixed-4-rank unconditional bound `256`, which budgets `5` choices for
both producers of every pair). No fairness or trust assumption is required. -/

namespace VeriTile.Bench.T08.RingHandoffN
open VeriTile VeriTile.Triton VeriTile.Dist

private abbrev Worker (N : Nat) := (Fin N × Fin N × Bool) ⊕ Fin N

private def actor {N : Nat} : Worker N → Agent
  | .inl (r, s, q) => prod r s q
  | .inr r => ring r

private theorem actor_inj {N : Nat} {i j : Worker N} (h : actor i = actor j) : i = j := by
  cases i with
  | inl a =>
    cases j with
    | inl b =>
      rcases a with ⟨r1, s1, q1⟩; rcases b with ⟨r2, s2, q2⟩
      obtain ⟨rfl, rfl, rfl⟩ := prod_inj h; rfl
    | inr r2 => rcases a with ⟨r1, s1, q1⟩; exact (prod_ne_ring r1 s1 r2 q1 h).elim
  | inr r1 =>
    cases j with
    | inl b => rcases b with ⟨r2, s2, q2⟩; exact (prod_ne_ring r2 s2 r1 q2 h.symm).elim
    | inr r2 => rw [ring_inj h]

/-- Base remaining scheduler choices at each program point of `launch hN w vals`,
including one future delivery per NBI `putmem_signal_nbi_block` initiation.
Each producer's `.prodStore` carries base budget `3` (`prodStore` segment, RMW fire,
`prodStop` segment); the `2` extra choices of `.prodSet` are accounted per `(r, s)`
counter in `cntBonus`. Each ring consumer carries `10 + 7 * (N - 2) = 7 * N - 4`. -/
private def remaining {N : Nat} : PC N → Nat
  | .prodStore => 3
  | .prodSet => 3
  | .prodStop => 1
  | .ringWaitIn k => if k.val = 0 then 10 + 7 * (N - 2) else 5 + 7 * (N - 1 - k.val)
  | .ringPut0 => 8 + 7 * (N - 2)
  | .ringWaitRed k => 3 + 7 * (N - 2 - k.val)
  | .ringRunK21 k => 1 + 7 * (N - 2 - k.val)

private def delivery (x : Emission) : Nat :=
  match x.event with
  | .initiate _ => 1
  | _ => 0

/-- Cursor base cost: `remaining (k [])` equals `1` for `prodAfterRmw` (the `.prodStop`
branch) and the constant continuation cost for every other emission in the launch. -/
private def cost {N : Nat} : Option (Cursor (PC N)) → Nat
  | some (.ready pc) => remaining pc
  | some (.waiting x _ k) => 1 + delivery x + remaining (k [])
  | none => 0

/-- Per-`(r, s)` counter bonus: `2` while `cntAddr r s` can still yield old value `1`
on a future `addOne` RMW (i.e. holds `0` or `1`), and `0` thereafter. -/
private noncomputable def cntBonus {N : Nat} (r s : Fin N) (m : DistState) : Nat :=
  by
    classical
    exact if m.cell (cntAddr r s) = .of .nat 0 ∨ m.cell (cntAddr r s) = .of .nat 1 then 2 else 0

private theorem cntBonus_le_two {N : Nat} (r s : Fin N) (m : DistState) :
    cntBonus r s m ≤ 2 := by
  unfold cntBonus; split <;> omega

private theorem cntBonus_of_zero {N : Nat} (r s : Fin N) (m : DistState)
    (h : m.cell (cntAddr r s) = .of .nat 0) : cntBonus r s m = 2 := by
  unfold cntBonus; simp [h]

private theorem cntBonus_of_one {N : Nat} (r s : Fin N) (m : DistState)
    (h : m.cell (cntAddr r s) = .of .nat 1) : cntBonus r s m = 2 := by
  unfold cntBonus; simp [h]

private theorem cntBonus_of_two {N : Nat} (r s : Fin N) (m : DistState)
    (h : m.cell (cntAddr r s) = .of .nat 2) : cntBonus r s m = 0 := by
  unfold cntBonus
  have h0 : m.cell (cntAddr r s) ≠ .of .nat 0 := by
    rw [h]; intro heq; cases heq
  have h1 : m.cell (cntAddr r s) ≠ .of .nat 1 := by
    rw [h]; intro heq; cases heq
  simp [h0, h1]

private def IsProdPC {N : Nat} : PC N → Prop
  | .prodStore | .prodSet | .prodStop => True
  | _ => False

private def IsRingPC {N : Nat} : PC N → Prop
  | .ringWaitIn _ | .ringPut0 | .ringWaitRed _ | .ringRunK21 _ => True
  | _ => False

private def IsRingTransfer (N : Nat) (t : Transfer) : Prop :=
  ∃ (r : Fin N) (h : Fin (N - 1)), t = ringTransfer r h

private def legalFor {N : Nat} : Worker N → Option (Cursor (PC N)) → Prop
  | .inl _, some (.ready pc) => IsProdPC pc
  | .inl (r, s, q), some (.waiting x xs k) =>
      xs = [] ∧ ((x = prodRmwEmit r s q ∧ k = prodAfterRmw) ∨
        (x = prodSetEmit r s q ∧ k = fun _ => .prodStop))
  | .inl _, none => True
  | .inr _, some (.ready pc) => IsRingPC pc
  | .inr r, some (.waiting x xs k) =>
      xs = [] ∧ ((∃ s, x = waitInEmit r s ∨ x = waitRedEmit r s) ∨ (∃ h, x = putEmit r h)) ∧
      (∀ vs, k vs = k []) ∧ IsRingPC (k [])
  | .inr _, none => True

private def Supported {N : Nat} (s : Config (PC N)) : Prop :=
  (∀ i : Worker N, legalFor i (s.pc (actor i))) ∧
  (∀ a, (∀ i : Worker N, actor i ≠ a) → s.pc a = none) ∧
  (∀ o ∈ s.pending, IsRingTransfer N o.transfer)

private noncomputable def exactWeight {N : Nat} (s : Config (PC N)) : Nat :=
  (∑ i : Worker N, cost (s.pc (actor i))) +
  (∑ p : Fin N × Fin N, cntBonus p.1 p.2 s.mem) +
  s.pending.length

/-- Indicator (`0` before firing `prodRmwEmit`, `1` after) for tracking exact counter
values under `ClearedRingFlags`. -/
private def prodRmwDone {N : Nat} : Option (Cursor (PC N)) → Nat
  | some (.ready .prodStore) => 0
  | some (.waiting x _ _) =>
      match x.event with
      | .access .update _ _ => 0
      | _ => 1
  | _ => 1

private def CntExact {N : Nat} (s : Config (PC N)) : Prop :=
  ∀ r s' : Fin N, s.mem.cell (cntAddr r s') =
    .of .nat (prodRmwDone (s.pc (prod r s' Bool.false)) + prodRmwDone (s.pc (prod r s' Bool.true)))

/-! ### Counter-cell preservation by non-RMW operations -/

private theorem inFlagAddr_ne_cntAddr {N : Nat} (r1 s1 r2 s2 : Fin N) :
    inFlagAddr r1 s1 ≠ cntAddr r2 s2 := by
  intro h
  have hreg := congrArg Addr.region h
  simp [inFlagAddr, cntAddr] at hreg

private theorem redFlagAddr_ne_cntAddr {N : Nat} (r1 s1 r2 s2 : Fin N) :
    redFlagAddr r1 s1 ≠ cntAddr r2 s2 := by
  intro h
  have hreg := congrArg Addr.region h
  simp [redFlagAddr, cntAddr] at hreg

private def StmtWritesOnly (out : RegionName) : Stmt → Prop
  | .assign _ _ _ _ => True
  | .store _ _ (.region reg _) _ _ => reg.cast = out
  | .forRangeInt _ _ _ _ body => ∀ st ∈ body, StmtWritesOnly out st
  | _ => False

private theorem rangeIntFoot_writes_only (idx : RegName) (out : RegionName) (body : List Stmt)
    (hbody : ∀ s c, c ∈ (stmtsFoot body s).2 → c.1 = out)
    (cur stop : Int) (step : Nat) (s : BlockState) :
    ∀ c, c ∈ (rangeIntFoot idx cur stop step body s).2 → c.1 = out := by
  induction hn : (stop - cur).toNat using Nat.strong_induction_on generalizing cur s with
  | h fuel ih =>
    intro c hc
    rw [rangeIntFoot] at hc
    split_ifs at hc with h0 hlt
    · exact hc.elim
    · simp only [Foot.seq, Set.mem_union] at hc
      rcases hc with hc | hc
      · exact hbody _ _ hc
      · cases hstep : stepStmts body (s.setReg idx .int [] (Tile.scalar cur)) with
        | none => rw [hstep] at hc; exact hc.elim
        | some s' =>
          rw [hstep] at hc
          exact ih (stop - (cur + ↑step)).toNat (by omega) (cur + ↑step) s' rfl c hc
    · exact hc.elim

mutual
private theorem stmtFoot_writes_only (out : RegionName) (st : Stmt)
    (hw : StmtWritesOnly out st) (s : BlockState) :
    ∀ c, c ∈ (stmtFoot st s).2 → c.1 = out := by
  intro c hc
  cases st with
  | assign _ _ _ _ =>
    simp only [stmtFoot] at hc
    exact hc.elim
  | store dt sh mem val mask =>
    cases mem with
    | region reg off =>
      simp only [StmtWritesOnly] at hw
      simp only [stmtFoot, accessCells, Set.mem_setOf_eq] at hc
      rcases hc with ⟨_, _, _, _, hce⟩
      rw [hce, hw]
    | ptr _ => simp only [StmtWritesOnly] at hw
    | blockPtr _ => simp only [StmtWritesOnly] at hw
  | forRangeInt idx start stop step body =>
    simp only [StmtWritesOnly] at hw
    simp only [stmtFoot, Foot.seq, Set.empty_union] at hc
    cases hs1 : evalOp start s <;> cases hs2 : evalOp stop s <;> cases hs3 : evalOp step s <;>
      simp only [hs1, hs2, hs3] at hc
    · exact hc.elim
    · exact hc.elim
    · exact hc.elim
    · exact hc.elim
    · exact hc.elim
    · exact hc.elim
    · exact hc.elim
    · exact rangeIntFoot_writes_only idx out body
        (fun sb cb hcb => stmtsFoot_writes_only out body hw sb cb hcb) _ _ _ _ c hc
  | atomicAdd _ _ _ _ _ => simp only [StmtWritesOnly] at hw
  | atomicRMW _ _ _ _ _ _ _ _ => simp only [StmtWritesOnly] at hw
  | forLoop _ _ _ => simp only [StmtWritesOnly] at hw
  | forRange _ _ _ _ _ => simp only [StmtWritesOnly] at hw
  | forRangeDyn _ _ _ _ _ => simp only [StmtWritesOnly] at hw
  | ifThen _ _ => simp only [StmtWritesOnly] at hw
  | ifThenElse _ _ _ => simp only [StmtWritesOnly] at hw
termination_by sizeOf st

private theorem stmtsFoot_writes_only (out : RegionName) (ss : List Stmt)
    (hw : ∀ st ∈ ss, StmtWritesOnly out st) (s : BlockState) :
    ∀ c, c ∈ (stmtsFoot ss s).2 → c.1 = out := by
  intro c hc
  cases ss with
  | nil => simp only [stmtsFoot] at hc; exact hc.elim
  | cons st rest =>
    simp only [stmtsFoot, Foot.seq, Set.mem_union] at hc
    rcases hc with hc | hc
    · exact stmtFoot_writes_only out st (hw st List.mem_cons_self) s c hc
    · cases hstep : stepStmt st s with
      | none => rw [hstep] at hc; exact hc.elim
      | some s' =>
        rw [hstep] at hc
        exact stmtsFoot_writes_only out rest (fun st' h' => hw st' (List.mem_cons_of_mem _ h')) s' c hc
termination_by sizeOf ss
end

private theorem k21_stmts_writes_only (lhs rhs out : RegionName) (bs : Nat) (s : BlockState) :
    ∀ c, c ∈ (stmtsFoot (K21.stmts lhs rhs out bs) s).2 → c.1 = out := by
  apply stmtsFoot_writes_only out (K21.stmts lhs rhs out bs)
  have hcode : K21.stmts lhs rhs out bs = [
    .assign .nat [] "pid" (.programId 0),
    .assign .int [] "n_blocks" (Op.tritonDiv .int .nil
      (.add .int .nil (.ref .int [] "N") (.sub .int .nil (.castNatToInt (.constNat bs)) (.constInt 1)))
      (let d := Op.castNatToInt (.constNat bs)
       .intRequire (.ne .int .nil d (.constInt 0)) d)),
    .assign .nat [] "num_pid" (.numPrograms 0),
    .forRangeInt "n" (.castNatToInt (.ref .nat [] "pid")) (.ref .int [] "n_blocks") (.ref .nat [] "num_pid") [
      .assign .int [bs] "offs" (.add .int .scalarL (.mul .int .nil (.ref .int [] "n") (.castNatToInt (.constNat bs))) (.castNatToInt (.arange bs))),
      .assign .bool [bs] "mask" (.lt .int .scalarR (.ref .int [bs] "offs") (.ref .int [] "N")),
      .assign .bf16 [bs] "lhs" (.load .bf16 (.region (.cast lhs) (.castIntToNat (.ref .int [bs] "offs"))) (.mask (.ref .bool [bs] "mask"))),
      .assign .bf16 [bs] "rhs" (.load .bf16 (.region (.cast rhs) (.castIntToNat (.ref .int [bs] "offs"))) (.mask (.ref .bool [bs] "mask"))),
      .store .bf16 [bs] (.region (.cast out) (.castIntToNat (.ref .int [bs] "offs"))) (.add .bf16 (.consSame .nil) (.ref .bf16 [bs] "lhs") (.ref .bf16 [bs] "rhs")) (.mask (.ref .bool [bs] "mask"))
    ]] := rfl
  rw [hcode]
  intro st hmem
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
  rcases hmem with rfl | rfl | rfl | rfl
  · simp [StmtWritesOnly]
  · simp [StmtWritesOnly]
  · simp [StmtWritesOnly]
  · simp only [StmtWritesOnly]
    intro st' hmem'
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem'
    rcases hmem' with rfl | rfl | rfl | rfl | rfl
    · simp [StmtWritesOnly]
    · simp [StmtWritesOnly]
    · simp [StmtWritesOnly]
    · simp [StmtWritesOnly]
    · simp [StmtWritesOnly]

private theorem ringK21Seg_preserves_cnt {N : Nat} (r : Fin N) (k : Fin (N - 1))
    {σ σ' : DistState} (hrun : (ringK21Seg r k).run σ = some σ') (r' s' : Fin N) :
    σ'.cell (cntAddr r' s') = σ.cell (cntAddr r' s') := by
  let s := segOf r ⟨k.val + 1, by omega⟩
  let out := if k.val + 2 = N then outReg else redReg s
  have hsound : (K21.segment (ringCta r) (inReg s) (redReg s) out 2).FootprintSound :=
    K21.segment_footprintSound (ringCta r) (inReg s) (redReg s) out 2
  apply hsound.frame σ σ' hrun (cntAddr r' s')
  rintro ⟨q, hq, haddr⟩
  have hreg : q.1 = out := k21_stmts_writes_only (inReg s) (redReg s) out 2 _ q hq
  rw [hreg] at haddr
  dsimp only [out] at haddr
  split_ifs at haddr
  · change ViewName.address (ring r) outReg q.2 = cntAddr r' s' at haddr
    rw [viewAddr_outReg r q.2] at haddr
    have := congrArg Addr.region haddr
    simp [outReg, cntAddr] at this
  · change ViewName.address (ring r) (redReg s) q.2 = cntAddr r' s' at haddr
    rw [viewAddr_redReg r s q.2] at haddr
    have := congrArg (fun a : Addr => a.region.name.toList) haddr
    simp [redReg, cntAddr] at this

private theorem foldl_put_other (w : CellWrites) (pairs : List (Addr × MemCell))
    (m : DistState) (q : Addr) (hne : ∀ p ∈ pairs, p.1 ≠ q) :
    (pairs.foldl (fun acc (pv : Addr × MemCell) => w.put acc pv.1 pv.2) m).cell q = m.cell q := by
  induction pairs generalizing m with
  | nil => rfl
  | cons hd tl ih =>
    simp only [List.foldl_cons]
    rw [ih (w.put m hd.1 hd.2) (fun p hp => hne p (List.mem_cons_of_mem _ hp))]
    exact w.read_other m hd.1 q hd.2 (hne hd List.mem_cons_self).symm

private theorem deliver_ringTransfer_preserves_cnt {N : Nat} (w : CellWrites) (m : DistState)
    (r0 : Fin N) (h0 : Fin (N - 1)) (data : List MemCell) (old : Nat) (r' s' : Fin N) :
    (let copied := ((ringTransfer r0 h0).dst.zip data).foldl
      (fun acc (pv : Addr × MemCell) => w.put acc pv.1 pv.2) m
     w.put copied (redFlagAddr (toRank r0) (segOf r0 ⟨h0.val, by omega⟩))
       (.of .nat (SignalOp.set.apply old 1))).cell (cntAddr r' s') =
    m.cell (cntAddr r' s') := by
  dsimp only
  rw [w.read_other _ _ _ _ (redFlagAddr_ne_cntAddr _ _ r' s').symm]
  apply foldl_put_other
  intro p hp
  have hmem : p.1 ∈ (ringTransfer r0 h0).dst := (List.of_mem_zip hp).1
  simp only [ringTransfer, List.mem_cons, List.not_mem_nil, or_false] at hmem
  rcases hmem with h1 | h2
  · rw [h1]; exact redAddr_ne_cntAddr _ _ r' s' Bool.false
  · rw [h2]; exact redAddr_ne_cntAddr _ _ r' s' Bool.true

/-! ### Exact single-step potential decrease -/

private theorem next_step_exact {N : Nat} (hN : 2 ≤ N) (w : CellWrites)
    (vals : Fin N → Fin N → Bool → ℝ) (i : Worker N) (pc : PC N) (mem : DistState)
    (hleg : legalFor i (some (.ready pc))) :
    let after := (((launch hN w vals).program (actor i)).next pc mem).cursor
    legalFor i after ∧ cost after + 1 = remaining pc := by
  rcases i with ⟨r, s, q⟩ | r
  · simp only [actor, launch_prog_prod]
    cases pc with
    | prodStore =>
      refine ⟨⟨rfl, Or.inl ⟨rfl, rfl⟩⟩, ?_⟩
      simp [prodProg, Next.cursor, cost, delivery, prodRmwEmit, prodAfterRmw, remaining]
    | prodSet =>
      refine ⟨⟨rfl, Or.inr ⟨rfl, rfl⟩⟩, ?_⟩
      simp [prodProg, Next.cursor, cost, delivery, prodSetEmit, remaining]
    | prodStop =>
      simp [prodProg, Next.cursor, cost, remaining, legalFor]
    | ringWaitIn _ | ringPut0 | ringWaitRed _ | ringRunK21 _ => cases hleg
  · simp only [actor, launch_prog_ring]
    cases pc with
    | ringWaitIn k =>
      simp only [ringProg, Next.cursor, cost, delivery, waitInEmit]
      refine ⟨?_, ?_⟩
      · refine ⟨rfl, Or.inl ⟨segOf r k, Or.inl rfl⟩, fun _ => rfl, ?_⟩
        split_ifs <;> trivial
      · split_ifs with hk
        · simp only [remaining, hk, ↓reduceIte]; omega
        · simp only [remaining, hk, ↓reduceIte]; have := k.isLt; omega
    | ringPut0 =>
      simp only [ringProg, Next.cursor, cost, delivery, putEmit]
      refine ⟨⟨rfl, Or.inr ⟨⟨0, by omega⟩, rfl⟩, fun _ => rfl, trivial⟩, ?_⟩
      simp only [remaining]
      have hne : ¬ (1 = 0) := by omega
      simp only [hne, ↓reduceIte]; omega
    | ringWaitRed k =>
      simp only [ringProg, Next.cursor, cost, delivery, waitRedEmit]
      refine ⟨⟨rfl, Or.inl ⟨segOf r ⟨k.val + 1, by omega⟩, Or.inr rfl⟩, fun _ => rfl, trivial⟩, ?_⟩
      simp only [remaining]; omega
    | ringRunK21 k =>
      simp only [ringProg]
      split_ifs with hk
      · simp only [Next.cursor, cost, delivery, putEmit]
        refine ⟨⟨rfl, Or.inr ⟨⟨k.val + 1, by omega⟩, rfl⟩, fun _ => rfl, trivial⟩, ?_⟩
        simp only [remaining]
        have hne : ¬ (k.val + 2 = 0) := by omega
        simp only [hne, ↓reduceIte]; omega
      · refine ⟨trivial, ?_⟩
        simp only [Next.cursor, cost, remaining]
        have hlt := k.isLt
        omega
    | prodStore | prodSet | prodStop => cases hleg

private theorem sum_update_worker {N : Nat} (f : Agent → Option (Cursor (PC N)))
    (i : Worker N) (after : Option (Cursor (PC N))) :
    (∑ j : Worker N, cost (Function.update f (actor i) after (actor j))) + cost (f (actor i)) =
      (∑ j : Worker N, cost (f (actor j))) + cost after := by
  have h1 := Finset.add_sum_erase Finset.univ
    (fun j : Worker N => cost (Function.update f (actor i) after (actor j))) (Finset.mem_univ i)
  have h2 := Finset.add_sum_erase Finset.univ
    (fun j : Worker N => cost (f (actor j))) (Finset.mem_univ i)
  dsimp only at h1 h2
  have hrest :
      (∑ j ∈ Finset.univ.erase i, cost (Function.update f (actor i) after (actor j))) =
        ∑ j ∈ Finset.univ.erase i, cost (f (actor j)) := by
    apply Finset.sum_congr rfl
    intro j hj
    have hne : j ≠ i := Finset.ne_of_mem_erase hj
    rw [Function.update_of_ne (fun h => hne (actor_inj h))]
  rw [Function.update_self, hrest] at h1
  omega

private theorem sum_cntBonus_eq_of_mem_eq {N : Nat} {m1 m2 : DistState}
    (h : ∀ r s : Fin N, m1.cell (cntAddr r s) = m2.cell (cntAddr r s)) :
    (∑ p : Fin N × Fin N, cntBonus p.1 p.2 m1) = ∑ p : Fin N × Fin N, cntBonus p.1 p.2 m2 := by
  apply Finset.sum_congr rfl
  intro p _
  unfold cntBonus
  rw [h p.1 p.2]

private theorem sum_cntBonus_update {N : Nat} (r s : Fin N) {m1 m2 : DistState}
    (hother : ∀ r' s' : Fin N, (r', s') ≠ (r, s) → m2.cell (cntAddr r' s') = m1.cell (cntAddr r' s')) :
    (∑ p : Fin N × Fin N, cntBonus p.1 p.2 m2) + cntBonus r s m1 =
      (∑ p : Fin N × Fin N, cntBonus p.1 p.2 m1) + cntBonus r s m2 := by
  have h1 := Finset.add_sum_erase Finset.univ
    (fun p : Fin N × Fin N => cntBonus p.1 p.2 m2) (Finset.mem_univ (r, s))
  have h2 := Finset.add_sum_erase Finset.univ
    (fun p : Fin N × Fin N => cntBonus p.1 p.2 m1) (Finset.mem_univ (r, s))
  dsimp only at h1 h2
  have hrest :
      (∑ p ∈ Finset.univ.erase (r, s), cntBonus p.1 p.2 m2) =
        ∑ p ∈ Finset.univ.erase (r, s), cntBonus p.1 p.2 m1 := by
    apply Finset.sum_congr rfl
    intro p hp
    unfold cntBonus
    rw [hother p.1 p.2 (Finset.ne_of_mem_erase hp)]
  rw [hrest] at h1
  omega

private theorem rmw_cost_plus_bonus {N : Nat} (c : MemCell) (r s : Fin N)
    (w : CellWrites) (m : DistState) (hcell : m.cell (cntAddr r s) = c) :
    let m' := w.put m (cntAddr r s) (addOne c)
    remaining (N := N) (prodAfterRmw [some c]) + cntBonus r s m' + 1 =
      2 + cntBonus r s m := by
  dsimp only
  have hm' : (w.put m (cntAddr r s) (addOne c)).cell (cntAddr r s) = addOne c :=
    w.read_same m (cntAddr r s) (addOne c)
  by_cases h0 : c = .of .nat 0
  · subst h0
    have hb1 : cntBonus r s m = 2 := cntBonus_of_zero r s m hcell
    have hb2 : cntBonus r s (w.put m (cntAddr r s) (addOne (.of .nat 0))) = 2 :=
      cntBonus_of_one r s _ hm'
    rw [hb1, hb2]
    have hpa : prodAfterRmw (N := N) [some (.of .nat 0)] = .prodStop := by
      unfold prodAfterRmw
      split
      · rename_i heq; cases heq
      · rfl
    rw [hpa]; simp [remaining]
  · by_cases h1 : c = .of .nat 1
    · subst h1
      have hb1 : cntBonus r s m = 2 := cntBonus_of_one r s m hcell
      have hb2 : cntBonus r s (w.put m (cntAddr r s) (addOne (.of .nat 1))) = 0 :=
        cntBonus_of_two r s _ hm'
      rw [hb1, hb2]
      have hpa : prodAfterRmw (N := N) [some (.of .nat 1)] = .prodSet := rfl
      rw [hpa]; simp [remaining]
    · have hb1 : cntBonus r s m = 0 := by unfold cntBonus; simp [hcell, h0, h1]
      have hadd0 : addOne c ≠ .of .nat 0 := by
        rcases c with ⟨dt, v⟩
        cases dt with
        | nat => intro heq; change MemCell.of .nat (v + 1) = MemCell.of .nat 0 at heq; cases heq
        | _ => exact h0
      have hadd1 : addOne c ≠ .of .nat 1 := by
        rcases c with ⟨dt, v⟩
        cases dt with
        | nat =>
          intro heq
          change Nat at v
          change MemCell.of .nat (v + 1) = MemCell.of .nat 1 at heq
          have hv : v + 1 = 1 := by cases heq; rfl
          have hv0 : v = 0 := by omega
          subst hv0; exact h0 rfl
        | _ => exact h1
      have hb2 : cntBonus r s (w.put m (cntAddr r s) (addOne c)) = 0 := by
        unfold cntBonus; rw [hm']; simp [hadd0, hadd1]
      rw [hb1, hb2]
      have hpa : prodAfterRmw (N := N) [some c] = .prodStop := by
        unfold prodAfterRmw
        split
        · rename_i heq
          have : c = .of .nat 1 := by cases heq; rfl
          exact (h1 this).elim
        · rfl
      rw [hpa]; simp [remaining]

private theorem step_exact_segment {N : Nat} {hN : 2 ≤ N} {w : CellWrites}
    {vals : Fin N → Fin N → Bool → ℝ} {s : Config (PC N)}
    {a : Agent} {pc : PC N} {seg : Segment} {mem : DistState}
    (good : Supported s)
    (atPC : s.pc a = some (.ready pc))
    (code : seg = ((launch hN w vals).program a).segment pc)
    (success : seg.run s.mem = some mem) :
    let t : Config (PC N) := { s with
      mem := mem
      history := s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)]
      pc := Function.update s.pc a (((launch hN w vals).program a).next pc s.mem).cursor }
    Supported t ∧ exactWeight t + 1 = exactWeight s ∧ (CntExact s → CntExact t) := by
  dsimp only
  rcases good with ⟨hleg, hother, hpend⟩
  have hact : ∃ i : Worker N, actor i = a := by
    by_contra hnone
    push Not at hnone
    rw [hother a hnone] at atPC; cases atPC
  obtain ⟨i, rfl⟩ := hact
  have hli : legalFor i (some (.ready pc)) := by simpa [atPC] using hleg i
  have hnext := next_step_exact hN w vals i pc s.mem hli
  have hmemCnt : ∀ r' s' : Fin N, mem.cell (cntAddr r' s') = s.mem.cell (cntAddr r' s') := by
    intro r' s'
    rcases i with ⟨r, s0, q⟩ | r
    · simp only [actor, launch_prog_prod] at code
      cases pc with
      | prodStore =>
        simp only [prodProg] at code; subst code
        obtain ⟨σ', hrun, _, _, _, hframe, _⟩ := prodStoreSeg_run r s0 q (vals r s0 q) s.mem
        rw [hrun] at success; cases success
        exact hframe _ (inAddr_ne_cntAddr r s0 r' s' q).symm
      | prodSet | prodStop =>
        simp only [prodProg, idleSeg] at code; subst code
        cases success; rfl
      | ringWaitIn _ | ringPut0 | ringWaitRed _ | ringRunK21 _ => cases hli
    · simp only [actor, launch_prog_ring] at code
      cases pc with
      | ringRunK21 k =>
        simp only [ringProg] at code; subst code
        exact ringK21Seg_preserves_cnt r k success r' s'
      | ringWaitIn _ | ringPut0 | ringWaitRed _ =>
        simp only [ringProg, idleSeg] at code; subst code
        cases success; rfl
      | prodStore | prodSet | prodStop => cases hli
  refine ⟨⟨?_, ?_, hpend⟩, ?_, ?_⟩
  · intro j
    simp only
    by_cases hj : j = i
    · subst hj; simpa [Function.update_self] using hnext.1
    · have hne : actor j ≠ actor i := fun h => hj (actor_inj h)
      simpa [Function.update_of_ne hne] using hleg j
  · intro b hb
    simp only
    rw [Function.update_of_ne (hb i).symm]
    exact hother b hb
  · unfold exactWeight
    simp only
    have hsum := sum_update_worker s.pc i (((launch hN w vals).program (actor i)).next pc s.mem).cursor
    have hcb := sum_cntBonus_eq_of_mem_eq hmemCnt
    rw [atPC] at hsum
    have hdrop := hnext.2
    change (∑ j, cost (Function.update s.pc (actor i)
        (((launch hN w vals).program (actor i)).next pc s.mem).cursor (actor j))) +
      remaining pc =
      (∑ j, cost (s.pc (actor j))) +
        cost (((launch hN w vals).program (actor i)).next pc s.mem).cursor at hsum
    rw [hcb]
    omega
  · intro hcnt r' s'
    simp only
    rw [hmemCnt r' s', hcnt r' s']
    have hdoneEq : ∀ q' : Bool,
        prodRmwDone (Function.update s.pc (actor i)
          (((launch hN w vals).program (actor i)).next pc s.mem).cursor (prod r' s' q')) =
        prodRmwDone (s.pc (prod r' s' q')) := by
      intro q'
      by_cases heq : prod r' s' q' = actor i
      · rw [heq, Function.update_self]
        rcases i with ⟨r, s0, q⟩ | r
        · simp only [actor, launch_prog_prod]
          rw [show prod r s0 q = actor (.inl (r, s0, q)) from rfl, atPC]
          cases pc with
          | prodStore => simp [prodProg, Next.cursor, prodRmwDone, prodRmwEmit]
          | prodSet => simp [prodProg, Next.cursor, prodRmwDone, prodSetEmit]
          | prodStop => simp [prodProg, Next.cursor, prodRmwDone]
          | ringWaitIn _ | ringPut0 | ringWaitRed _ | ringRunK21 _ => cases hli
        · exact (prod_ne_ring r' s' r q' heq).elim
      · rw [Function.update_of_ne heq]
    rw [hdoneEq Bool.false, hdoneEq Bool.true]

private theorem step_exact_fire_prod {N : Nat} {hN : 2 ≤ N} {w : CellWrites}
    {vals : Fin N → Fin N → Bool → ℝ} {s : Config (PC N)}
    {r s0 : Fin N} {q : Bool} {x : Emission} {xs : List Emission}
    {k : List (Option MemCell) → PC N} {final : Machine} {vs : List (Option MemCell)}
    (good : Supported s)
    (atPC : s.pc (actor (.inl (r, s0, q))) = some (.waiting x xs k))
    (grp : FireGroup (launch hN w vals) (actor (.inl (r, s0, q))) s.toMachine (x :: xs) final vs) :
    let t : Config (PC N) :=
      { final with pc := Function.update s.pc (actor (.inl (r, s0, q))) (some (.ready (k vs))) }
    Supported t ∧ exactWeight t + 1 = exactWeight s ∧ (CntExact s → CntExact t) := by
  dsimp only
  rcases good with ⟨hleg, hother, hpend⟩
  have hli := hleg (.inl (r, s0, q))
  rw [atPC] at hli
  obtain ⟨rfl, hcases⟩ := hli
  cases grp with
  | cons _ _ _ one tail =>
    cases tail
    rcases hcases with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · cases one
      have hotherCnt : ∀ r' s' : Fin N, (r', s') ≠ (r, s0) →
          (w.put s.mem (cntAddr r s0) (addOne (s.mem.cell (cntAddr r s0)))).cell (cntAddr r' s') =
            s.mem.cell (cntAddr r' s') := by
        intro r' s' hne
        apply w.read_other
        intro heq
        obtain ⟨rfl, rfl⟩ := cntAddr_inj heq
        exact hne rfl
      refine ⟨⟨?_, ?_, hpend⟩, ?_, ?_⟩
      · intro j
        simp only
        by_cases hj : j = .inl (r, s0, q)
        · subst hj
          simp only [Function.update_self, legalFor]
          unfold prodAfterRmw
          split <;> trivial
        · have hne : actor j ≠ actor (.inl (r, s0, q)) := fun h => hj (actor_inj h)
          simpa [Function.update_of_ne hne] using hleg j
      · intro b hb
        simp only
        rw [Function.update_of_ne (hb (.inl (r, s0, q))).symm]
        exact hother b hb
      · unfold exactWeight
        simp only
        have hsum := sum_update_worker s.pc (.inl (r, s0, q))
          (some (.ready (prodAfterRmw [some (s.mem.cell (cntAddr r s0))])))
        have hcb := sum_cntBonus_update r s0 hotherCnt
        have hrmw := rmw_cost_plus_bonus (N := N) (s.mem.cell (cntAddr r s0)) r s0 w s.mem rfl
        rw [atPC] at hsum
        have hcostW : cost (some (.waiting (prodRmwEmit r s0 q) [] (prodAfterRmw (N := N)))) = 2 := by
          simp [cost, delivery, prodRmwEmit, prodAfterRmw, remaining]
        have hcostR : cost (some (.ready (prodAfterRmw (N := N) [some (s.mem.cell (cntAddr r s0))]))) =
            remaining (prodAfterRmw (N := N) [some (s.mem.cell (cntAddr r s0))]) := rfl
        rw [hcostW, hcostR] at hsum
        change (∑ j : Worker N, cost (Function.update s.pc (actor (.inl (r, s0, q)))
            (some (.ready (prodAfterRmw [some (s.mem.cell (cntAddr r s0))]))) (actor j))) +
          (∑ p : Fin N × Fin N, cntBonus p.1 p.2 (w.put s.mem (cntAddr r s0) (addOne (s.mem.cell (cntAddr r s0))))) +
          s.pending.length + 1 =
          (∑ j : Worker N, cost (s.pc (actor j))) + (∑ p : Fin N × Fin N, cntBonus p.1 p.2 s.mem) + s.pending.length
        omega
      · intro hcnt r' s'
        simp only [launch]
        by_cases hrs : (r', s') = (r, s0)
        · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hrs.symm
          rw [w.read_same, hcnt r s0]
          simp only [addOne]
          have h1 : ∀ c : MemCell, prodRmwDone (some (.ready (prodAfterRmw (N := N) [some c]))) = 1 := by
            intro c; unfold prodAfterRmw; split <;> rfl
          cases q
          · have hne : prod r s0 Bool.true ≠ prod r s0 Bool.false := fun h => by
              obtain ⟨_, _, hq⟩ := prod_inj h; cases hq
            rw [show actor (.inl (r, s0, Bool.false)) = prod r s0 Bool.false from rfl]
            rw [Function.update_self, Function.update_of_ne hne, h1]
            have h0 : prodRmwDone (s.pc (prod r s0 Bool.false)) = 0 := by
              rw [show prod r s0 Bool.false = actor (.inl (r, s0, Bool.false)) from rfl, atPC]
              rfl
            rw [h0]
            exact congrArg (fun n : Nat => MemCell.of .nat n) (by omega)
          · have hne : prod r s0 Bool.false ≠ prod r s0 Bool.true := fun h => by
              obtain ⟨_, _, hq⟩ := prod_inj h; cases hq
            rw [show actor (.inl (r, s0, Bool.true)) = prod r s0 Bool.true from rfl]
            rw [Function.update_self, Function.update_of_ne hne, h1]
            have h0 : prodRmwDone (s.pc (prod r s0 Bool.true)) = 0 := by
              rw [show prod r s0 Bool.true = actor (.inl (r, s0, Bool.true)) from rfl, atPC]
              rfl
            rw [h0]
            exact congrArg (fun n : Nat => MemCell.of .nat n) (by omega)
        · rw [hotherCnt r' s' hrs, hcnt r' s']
          have hneF : prod r' s' Bool.false ≠ actor (.inl (r, s0, q)) := fun h => by
            obtain ⟨rfl, rfl, _⟩ := prod_inj h; exact hrs rfl
          have hneT : prod r' s' Bool.true ≠ actor (.inl (r, s0, q)) := fun h => by
            obtain ⟨rfl, rfl, _⟩ := prod_inj h; exact hrs rfl
          rw [Function.update_of_ne hneF, Function.update_of_ne hneT]
    · cases one with
      | bump _ _ old _ =>
        have hmemCnt : ∀ r' s' : Fin N,
            (w.put s.mem (inFlagAddr r s0) (.of .nat (SignalOp.set.apply old 1))).cell (cntAddr r' s') =
              s.mem.cell (cntAddr r' s') := by
          intro r' s'
          exact w.read_other _ _ _ _ (inFlagAddr_ne_cntAddr r s0 r' s').symm
        refine ⟨⟨?_, ?_, hpend⟩, ?_, ?_⟩
        · intro j
          simp only
          by_cases hj : j = .inl (r, s0, q)
          · subst hj; simp [Function.update_self, legalFor, IsProdPC]
          · have hne : actor j ≠ actor (.inl (r, s0, q)) := fun h => hj (actor_inj h)
            simpa [Function.update_of_ne hne] using hleg j
        · intro b hb
          simp only
          rw [Function.update_of_ne (hb (.inl (r, s0, q))).symm]
          exact hother b hb
        · unfold exactWeight
          simp only
          have hsum := sum_update_worker s.pc (.inl (r, s0, q)) (some (.ready .prodStop))
          have hcb := sum_cntBonus_eq_of_mem_eq hmemCnt
          rw [atPC] at hsum
          have hcostW : cost (some (.waiting (prodSetEmit r s0 q) [] (fun _ => PC.prodStop (N := N)))) = 2 := by
            simp [cost, delivery, prodSetEmit, remaining]
          have hcostR : cost (some (.ready (PC.prodStop (N := N)))) = 1 := rfl
          rw [hcostW, hcostR] at hsum
          change (∑ j : Worker N, cost (Function.update s.pc (actor (.inl (r, s0, q)))
              (some (.ready .prodStop)) (actor j))) +
            (∑ p : Fin N × Fin N, cntBonus p.1 p.2 (w.put s.mem (inFlagAddr r s0) (.of .nat (SignalOp.set.apply old 1)))) +
            s.pending.length + 1 =
            (∑ j : Worker N, cost (s.pc (actor j))) + (∑ p : Fin N × Fin N, cntBonus p.1 p.2 s.mem) + s.pending.length
          rw [hcb]
          omega
        · intro hcnt r' s'
          change (w.put s.mem (inFlagAddr r s0) (.of .nat (SignalOp.set.apply old 1))).cell (cntAddr r' s') = _
          rw [hmemCnt r' s', hcnt r' s']
          have hdoneEq : ∀ q' : Bool,
              prodRmwDone (Function.update s.pc (actor (.inl (r, s0, q)))
                (some (.ready .prodStop)) (prod r' s' q')) =
              prodRmwDone (s.pc (prod r' s' q')) := by
            intro q'
            by_cases heq : prod r' s' q' = actor (.inl (r, s0, q))
            · rw [heq, Function.update_self, atPC]; rfl
            · rw [Function.update_of_ne heq]
          rw [hdoneEq Bool.false, hdoneEq Bool.true]

private theorem step_exact_fire_ring {N : Nat} {hN : 2 ≤ N} {w : CellWrites}
    {vals : Fin N → Fin N → Bool → ℝ} {s : Config (PC N)}
    {r : Fin N} {x : Emission} {xs : List Emission}
    {k : List (Option MemCell) → PC N} {final : Machine} {vs : List (Option MemCell)}
    (good : Supported s)
    (atPC : s.pc (actor (.inr r)) = some (.waiting x xs k))
    (grp : FireGroup (launch hN w vals) (actor (.inr r)) s.toMachine (x :: xs) final vs) :
    let t : Config (PC N) :=
      { final with pc := Function.update s.pc (actor (.inr r)) (some (.ready (k vs))) }
    Supported t ∧ exactWeight t + 1 = exactWeight s ∧ (CntExact s → CntExact t) := by
  dsimp only
  rcases good with ⟨hleg, hother, hpend⟩
  have hli := hleg (.inr r)
  rw [atPC] at hli
  obtain ⟨rfl, hx, hkConst, hkRing⟩ := hli
  cases grp with
  | cons _ _ _ one tail =>
    cases tail
    rcases hx with ⟨s0, rfl | rfl⟩ | ⟨h0, rfl⟩
    · cases one with
      | wait _ _ _ _ _ old _ _ =>
        refine ⟨⟨?_, ?_, hpend⟩, ?_, ?_⟩
        · intro j
          simp only
          by_cases hj : j = .inr r
          · subst hj; simpa [Function.update_self, legalFor, hkConst] using hkRing
          · have hne : actor j ≠ actor (.inr r) := fun h => hj (actor_inj h)
            simpa [Function.update_of_ne hne] using hleg j
        · intro b hb
          simp only
          rw [Function.update_of_ne (hb (.inr r)).symm]
          exact hother b hb
        · unfold exactWeight
          simp only
          rw [hkConst [some (.of .nat old)]]
          have hsum := sum_update_worker s.pc (.inr r) (some (.ready (k [])))
          rw [atPC] at hsum
          have hcostW : cost (some (.waiting (waitInEmit r s0) [] k)) = 1 + remaining (k []) := by
            simp [cost, delivery, waitInEmit]
          have hcostR : cost (some (.ready (k []))) = remaining (k []) := rfl
          rw [hcostW, hcostR] at hsum
          omega
        · intro hcnt r' s'
          simp only
          rw [hcnt r' s']
          have hneF : prod r' s' Bool.false ≠ actor (.inr r) := prod_ne_ring r' s' r Bool.false
          have hneT : prod r' s' Bool.true ≠ actor (.inr r) := prod_ne_ring r' s' r Bool.true
          rw [Function.update_of_ne hneF, Function.update_of_ne hneT]
    · cases one with
      | wait _ _ _ _ _ old _ _ =>
        refine ⟨⟨?_, ?_, hpend⟩, ?_, ?_⟩
        · intro j
          simp only
          by_cases hj : j = .inr r
          · subst hj; simpa [Function.update_self, legalFor, hkConst] using hkRing
          · have hne : actor j ≠ actor (.inr r) := fun h => hj (actor_inj h)
            simpa [Function.update_of_ne hne] using hleg j
        · intro b hb
          simp only
          rw [Function.update_of_ne (hb (.inr r)).symm]
          exact hother b hb
        · unfold exactWeight
          simp only
          rw [hkConst [some (.of .nat old)]]
          have hsum := sum_update_worker s.pc (.inr r) (some (.ready (k [])))
          rw [atPC] at hsum
          have hcostW : cost (some (.waiting (waitRedEmit r s0) [] k)) = 1 + remaining (k []) := by
            simp [cost, delivery, waitRedEmit]
          have hcostR : cost (some (.ready (k []))) = remaining (k []) := rfl
          rw [hcostW, hcostR] at hsum
          omega
        · intro hcnt r' s'
          simp only
          rw [hcnt r' s']
          have hneF : prod r' s' Bool.false ≠ actor (.inr r) := prod_ne_ring r' s' r Bool.false
          have hneT : prod r' s' Bool.true ≠ actor (.inr r) := prod_ne_ring r' s' r Bool.true
          rw [Function.update_of_ne hneF, Function.update_of_ne hneT]
    · cases one
      refine ⟨⟨?_, ?_, ?_⟩, ?_, ?_⟩
      · intro j
        simp only
        by_cases hj : j = .inr r
        · subst hj; simpa [Function.update_self, legalFor, hkConst] using hkRing
        · have hne : actor j ≠ actor (.inr r) := fun h => hj (actor_inj h)
          simpa [Function.update_of_ne hne] using hleg j
      · intro b hb
        simp only
        rw [Function.update_of_ne (hb (.inr r)).symm]
        exact hother b hb
      · intro o ho
        simp only [List.mem_cons] at ho
        rcases ho with rfl | ho
        · exact ⟨r, h0, rfl⟩
        · exact hpend o ho
      · unfold exactWeight
        simp only [List.length_cons]
        rw [hkConst [none]]
        have hsum := sum_update_worker s.pc (.inr r) (some (.ready (k [])))
        rw [atPC] at hsum
        have hcostW : cost (some (.waiting (putEmit r h0) [] k)) = 2 + remaining (k []) := by
          simp [cost, delivery, putEmit]
        have hcostR : cost (some (.ready (k []))) = remaining (k []) := rfl
        rw [hcostW, hcostR] at hsum
        omega
      · intro hcnt r' s'
        simp only
        rw [hcnt r' s']
        have hneF : prod r' s' Bool.false ≠ actor (.inr r) := prod_ne_ring r' s' r Bool.false
        have hneT : prod r' s' Bool.true ≠ actor (.inr r) := prod_ne_ring r' s' r Bool.true
        rw [Function.update_of_ne hneF, Function.update_of_ne hneT]

private theorem step_exact {N : Nat} {hN : 2 ≤ N} {w : CellWrites}
    {vals : Fin N → Fin N → Bool → ℝ} {s t : Config (PC N)} {ch}
    (good : Supported s) (mv : step (launch hN w vals) s ch t) :
    Supported t ∧ exactWeight t + 1 = exactWeight s ∧ (CntExact s → CntExact t) := by
  cases mv with
  | @segment a pc seg mem atPC code _ _ success =>
    exact step_exact_segment good atPC code success
  | @fire a x xs k final vs atPC _ grp =>
    have hact : ∃ i : Worker N, actor i = a := by
      by_contra hnone
      push Not at hnone
      rw [good.2.1 a hnone] at atPC; cases atPC
    obtain ⟨i, rfl⟩ := hact
    rcases i with ⟨r, s0, q⟩ | r
    · exact step_exact_fire_prod good atPC grp
    · exact step_exact_fire_ring good atPC grp
  | @deliver pre post o b old pend bound _ _ _ _ _ =>
    rcases good with ⟨hleg, hother, hpend⟩
    have hoMem : o ∈ s.pending := by rw [pend]; exact List.mem_append_right _ List.mem_cons_self
    obtain ⟨r0, h0, hoEq⟩ := hpend o hoMem
    have hbEq : b = ⟨.word (redFlagAddr (toRank r0) (segOf r0 ⟨h0.val, by omega⟩)), .set, 1, .shmem .release⟩ := by
      rw [hoEq] at bound
      simp only [ringTransfer, Option.some.injEq] at bound
      exact bound.symm
    have hmemCnt : ∀ r' s' : Fin N,
        (let data := o.values.getD (o.transfer.src.map s.mem.cell)
         let copied := (o.transfer.dst.zip data).foldl (fun acc (pv : Addr × MemCell) => w.put acc pv.1 pv.2) s.mem
         match b.counter with
         | .word p => w.put copied p (.of .nat (b.op.apply old b.amount))
         | _ => copied).cell (cntAddr r' s') = s.mem.cell (cntAddr r' s') := by
      intro r' s'
      rw [hoEq, hbEq]
      exact deliver_ringTransfer_preserves_cnt w s.mem r0 h0 _ old r' s'
    refine ⟨⟨hleg, hother, ?_⟩, ?_, ?_⟩
    · intro o' ho'
      apply hpend o'
      rw [pend]
      rcases List.mem_append.mp ho' with h1 | h2
      · exact List.mem_append_left _ h1
      · exact List.mem_append_right _ (List.mem_cons_of_mem _ h2)
    · unfold exactWeight
      simp only
      have hcb := sum_cntBonus_eq_of_mem_eq hmemCnt
      have hlen : s.pending.length = (pre ++ post).length + 1 := by
        rw [pend]; simp [List.length_append]; omega
      change (∑ i : Worker N, cost (s.pc (actor i))) +
        (∑ p : Fin N × Fin N, cntBonus p.1 p.2
          (let data := o.values.getD (o.transfer.src.map s.mem.cell)
           let copied := (o.transfer.dst.zip data).foldl (fun acc (pv : Addr × MemCell) => w.put acc pv.1 pv.2) s.mem
           match b.counter with
           | .word p => w.put copied p (.of .nat (b.op.apply old b.amount))
           | _ => copied)) + (pre ++ post).length + 1 =
        (∑ i : Worker N, cost (s.pc (actor i))) + (∑ p : Fin N × Fin N, cntBonus p.1 p.2 s.mem) + s.pending.length
      rw [hcb, hlen]; omega
    · intro hcnt r' s'
      exact (hmemCnt r' s').trans (hcnt r' s')

private theorem run_exact {N : Nat} {hN : 2 ≤ N} {w : CellWrites}
    {vals : Fin N → Fin N → Bool → ℝ} {s f : Config (PC N)} {cs : Schedule}
    (good : Supported s) (run : Run (launch hN w vals) s cs f) :
    Supported f ∧ cs.length + exactWeight f = exactWeight s ∧ (CntExact s → CntExact f) := by
  induction run with
  | nil => exact ⟨good, by simp only [List.length_nil]; omega, fun h => h⟩
  | cons first _ ih =>
    obtain ⟨g1, h1, hc1⟩ := step_exact good first
    obtain ⟨gf, hf, hcf⟩ := ih g1
    exact ⟨gf, by simp only [List.length_cons]; omega, fun h => hcf (hc1 h)⟩

private theorem start_supported {N : Nat} (hN : 2 ≤ N) (w : CellWrites)
    (vals : Fin N → Fin N → Bool → ℝ) (init : DistState) :
    Supported ((launch hN w vals).initial init) := by
  refine ⟨?_, ?_, ?_⟩
  · intro i
    rcases i with ⟨r, s, q⟩ | r
    · simp [Launch.initial, actor, launch_start_prod, legalFor, IsProdPC]
    · simp [Launch.initial, actor, launch_start_ring, legalFor, IsRingPC]
  · intro a ha
    have off := launch_start_other hN w vals a
      (fun r s q eq => ha (.inl (r, s, q)) eq.symm)
      (fun r eq => ha (.inr r) eq.symm)
    simp [Launch.initial, off]
  · intro o ho; cases ho

private theorem start_weight_le {N : Nat} (hN : 2 ≤ N) (w : CellWrites)
    (vals : Fin N → Fin N → Bool → ℝ) (init : DistState) :
    exactWeight ((launch hN w vals).initial init) ≤ 15 * N * N - 4 * N := by
  have prodCost (i : Fin N × Fin N × Bool) :
      cost (((launch hN w vals).initial init).pc (actor (.inl i))) = 3 := by
    rcases i with ⟨r, s, q⟩
    simp [Launch.initial, actor, launch_start_prod, cost, remaining]
  have ringCost (r : Fin N) :
      cost (((launch hN w vals).initial init).pc (actor (.inr r))) = 10 + 7 * (N - 2) := by
    simp [Launch.initial, actor, launch_start_ring, cost, remaining]
  have hbonus : (∑ p : Fin N × Fin N, cntBonus p.1 p.2 init) ≤ 2 * (N * N) := by
    calc (∑ p : Fin N × Fin N, cntBonus p.1 p.2 init)
        ≤ ∑ _p : Fin N × Fin N, 2 := Finset.sum_le_sum (fun p _ => cntBonus_le_two p.1 p.2 init)
      _ = 2 * (N * N) := by
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_prod, Fintype.card_fin,
          smul_eq_mul]
        ring
  unfold exactWeight Worker
  rw [Fintype.sum_sum_type]
  have h1 : (∑ i : Fin N × Fin N × Bool, cost (((launch hN w vals).initial init).pc (actor (.inl i)))) =
      N * (N * 2) * 3 := by
    simp [prodCost, Fintype.card_prod]
  have h2 : (∑ r : Fin N, cost (((launch hN w vals).initial init).pc (actor (.inr r)))) =
      N * (10 + 7 * (N - 2)) := by
    simp [ringCost]
  have empty : ((launch hN w vals).initial init).pending.length = 0 := rfl
  rw [h1, h2, empty, Nat.add_zero]
  change N * (N * 2) * 3 + N * (10 + 7 * (N - 2)) + (∑ p : Fin N × Fin N, cntBonus p.1 p.2 init) ≤
    15 * N * N - 4 * N
  obtain ⟨M, rfl⟩ : ∃ M, N = M + 2 := ⟨N - 2, by omega⟩
  have hEq : (M + 2) * ((M + 2) * 2) * 3 + (M + 2) * (10 + 7 * M) + 2 * ((M + 2) * (M + 2)) + 4 * (M + 2) =
      15 * (M + 2) * (M + 2) := by ring
  have hsub : M + 2 - 2 = M := by omega
  rw [hsub]
  omega

private theorem start_weight_cleared {N : Nat} (hN : 2 ≤ N) (w : CellWrites)
    (vals : Fin N → Fin N → Bool → ℝ) (init : DistState) (hClr : ClearedRingFlags N init) :
    exactWeight ((launch hN w vals).initial init) = 15 * N * N - 4 * N := by
  have prodCost (i : Fin N × Fin N × Bool) :
      cost (((launch hN w vals).initial init).pc (actor (.inl i))) = 3 := by
    rcases i with ⟨r, s, q⟩
    simp [Launch.initial, actor, launch_start_prod, cost, remaining]
  have ringCost (r : Fin N) :
      cost (((launch hN w vals).initial init).pc (actor (.inr r))) = 10 + 7 * (N - 2) := by
    simp [Launch.initial, actor, launch_start_ring, cost, remaining]
  have hbonus : (∑ p : Fin N × Fin N, cntBonus p.1 p.2 init) = 2 * (N * N) := by
    calc (∑ p : Fin N × Fin N, cntBonus p.1 p.2 init)
        = ∑ _p : Fin N × Fin N, 2 :=
          Finset.sum_congr rfl (fun p _ => cntBonus_of_zero p.1 p.2 init (hClr.cntZero p.1 p.2))
      _ = 2 * (N * N) := by
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_prod, Fintype.card_fin,
          smul_eq_mul]
        ring
  unfold exactWeight Worker
  rw [Fintype.sum_sum_type]
  have h1 : (∑ i : Fin N × Fin N × Bool, cost (((launch hN w vals).initial init).pc (actor (.inl i)))) =
      N * (N * 2) * 3 := by
    simp [prodCost, Fintype.card_prod]
  have h2 : (∑ r : Fin N, cost (((launch hN w vals).initial init).pc (actor (.inr r)))) =
      N * (10 + 7 * (N - 2)) := by
    simp [ringCost]
  have empty : ((launch hN w vals).initial init).pending.length = 0 := rfl
  rw [h1, h2, empty, Nat.add_zero]
  change N * (N * 2) * 3 + N * (10 + 7 * (N - 2)) + (∑ p : Fin N × Fin N, cntBonus p.1 p.2 init) =
    15 * N * N - 4 * N
  rw [hbonus]
  obtain ⟨M, rfl⟩ : ∃ M, N = M + 2 := ⟨N - 2, by omega⟩
  have hEq : (M + 2) * ((M + 2) * 2) * 3 + (M + 2) * (10 + 7 * M) + 2 * ((M + 2) * (M + 2)) + 4 * (M + 2) =
      15 * (M + 2) * (M + 2) := by ring
  have hsub : M + 2 - 2 = M := by omega
  rw [hsub]
  omega

/-- Every finite prefix of one repaired symbolic-`N` (`2 ≤ N`) single-node ring
launch takes at most `15 * N * N - 4 * N` scheduler choices (`8 * N * N` across the
`2 * N * N` K19 producers from their post-GEMM stores, knowing at most one producer per
`(r, s)` counter observes old value `1` and takes the 2 `.prodSet` choices, plus
`7 * N * N - 4 * N` across the `N` ring consumers, including all `N * (N - 1)` NBI
deliveries). No initialization, cleared-flag, fairness, or trust assumption is required.
At `N = 4`, `15 * 4 * 4 - 4 * 4 = 224 ≤ 256` (exact gap `32 = 2 * 4 * 4` below
`RingHandoff.ring_step_bound`). -/
theorem ringN_step_bound {N : Nat} (hN : 2 ≤ N) (w : CellWrites)
    (vals : Fin N → Fin N → Bool → ℝ) (init : DistState)
    {cs f} (run : Run (launch hN w vals) ((launch hN w vals).initial init) cs f) :
    cs.length ≤ 15 * N * N - 4 * N := by
  obtain ⟨_, hlen, _⟩ := run_exact (start_supported hN w vals init) run
  have hle := start_weight_le hN w vals init
  omega

/-- Exactness under `ClearedRingFlags`: every completed run of the repaired
symbolic-`N` (`2 ≤ N`) single-node ring launch takes **exactly** `15 * N * N - 4 * N`
scheduler choices (attaining `ringN_step_bound` with equality). -/
theorem ringN_completed_length {N : Nat} (hN : 2 ≤ N) (w : CellWrites)
    (vals : Fin N → Fin N → Bool → ℝ) (init : DistState)
    (hClr : ClearedRingFlags N init)
    {cs f} (run : Run (launch hN w vals) ((launch hN w vals).initial init) cs f)
    (done : Complete f) :
    cs.length = 15 * N * N - 4 * N := by
  have hcnt0 : CntExact ((launch hN w vals).initial init) := by
    intro r s
    simp [Launch.initial, launch_start_prod, prodRmwDone, hClr.cntZero r s]
  obtain ⟨hsup, hlen, hcnt⟩ := run_exact (start_supported hN w vals init) run
  have hcntf := hcnt hcnt0
  have hstart := start_weight_cleared hN w vals init hClr
  have hpendEmpty : f.pending = [] := by
    cases hp : f.pending with
    | nil => rfl
    | cons o rest =>
      have hmem : o ∈ f.pending := by rw [hp]; exact List.mem_cons_self
      obtain ⟨r0, h0, hoEq⟩ := hsup.2.2 o hmem
      have hnone := done.2 o hmem
      rw [hoEq] at hnone
      simp [ringTransfer] at hnone
  have hwf : exactWeight f = 0 := by
    unfold exactWeight
    have h1 : (∑ i : Worker N, cost (f.pc (actor i))) = 0 := by
      apply Finset.sum_eq_zero
      intro i _
      rw [done.1 (actor i)]; rfl
    have h2 : (∑ p : Fin N × Fin N, cntBonus p.1 p.2 f.mem) = 0 := by
      apply Finset.sum_eq_zero
      intro p _
      apply cntBonus_of_two
      have hc := hcntf p.1 p.2
      rw [done.1 (prod p.1 p.2 Bool.false), done.1 (prod p.1 p.2 Bool.true)] at hc
      exact hc
    rw [h1, h2, hpendEmpty]; rfl
  omega

/-- Symbolic attainment under `ClearedRingFlags` and `RingK21Env`: for every `N ≥ 2`,
there exists a completed run of `launch hN w vals` from `(launch hN w vals).initial init`
whose length attains `15 * N * N - 4 * N` with equality (from `#1833`'s
`ringN_can_complete_from_every_prefix` applied to `Run.nil`, followed by
`ringN_completed_length`). -/
theorem ringN_step_bound_attained {N : Nat} (hN : 2 ≤ N) (w : CellWrites)
    (vals : Fin N → Fin N → Bool → ℝ) (init : DistState)
    (hClr : ClearedRingFlags N init) (hEnv : RingK21Env N init) :
    ∃ cs f,
      Run (launch hN w vals) ((launch hN w vals).initial init) cs f ∧
      Complete f ∧ cs.length = 15 * N * N - 4 * N := by
  obtain ⟨cs, f, hrun, hdone⟩ :=
    ringN_can_complete_from_every_prefix (hN := hN) (w := w) (vals := vals) hClr hEnv [] _ (.nil _)
  exact ⟨cs, f, hrun, hdone, ringN_completed_length hN w vals init hClr hrun hdone⟩

/-- Symbolic sharpness under `ClearedRingFlags` and `RingK21Env`: for every `N ≥ 2`,
no uniform bound `≤ 15 * N * N - 4 * N - 1` holds for all runs of `launch hN w vals`
from `(launch hN w vals).initial init`. -/
theorem ringN_step_bound_sharp {N : Nat} (hN : 2 ≤ N) (w : CellWrites)
    (vals : Fin N → Fin N → Bool → ℝ) (init : DistState)
    (hClr : ClearedRingFlags N init) (hEnv : RingK21Env N init) :
    ¬ (∀ cs f,
        Run (launch hN w vals) ((launch hN w vals).initial init) cs f →
        cs.length ≤ 15 * N * N - 4 * N - 1) := by
  intro hall
  obtain ⟨cs, f, hrun, _, heq⟩ := ringN_step_bound_attained hN w vals init hClr hEnv
  have hle := hall cs f hrun
  have hsq : 15 * N * 2 ≤ 15 * N * N := Nat.mul_le_mul_left (15 * N) hN
  omega

/-- Concrete specialization at `N = 4`: `15 * 4 * 4 - 4 * 4 = 224`. -/
theorem ringN_step_bound_four (w : CellWrites)
    (vals : Fin 4 → Fin 4 → Bool → ℝ) (init : DistState)
    {cs f} (run : Run (launch (N := 4) (by decide) w vals)
      ((launch (N := 4) (by decide) w vals).initial init) cs f) :
    cs.length ≤ 224 :=
  ringN_step_bound (N := 4) (by decide) w vals init run

/-- Comparison with `#1802`'s fixed four-rank bound (`256`): `224 ≤ 256` (exact gap
`32 = 2 * 4 * 4` because at most one producer per `(r, s)` counter takes `.prodSet`). -/
theorem ringN_step_bound_four_le_256 (w : CellWrites)
    (vals : Fin 4 → Fin 4 → Bool → ℝ) (init : DistState)
    {cs f} (run : Run (launch (N := 4) (by decide) w vals)
      ((launch (N := 4) (by decide) w vals).initial init) cs f) :
    cs.length ≤ 256 :=
  Nat.le_trans (ringN_step_bound_four w vals init run) (by decide)

#axiomsClean actor_inj
#axiomsClean cntBonus_le_two
#axiomsClean cntBonus_of_zero
#axiomsClean cntBonus_of_one
#axiomsClean cntBonus_of_two
#axiomsClean ringK21Seg_preserves_cnt
#axiomsClean deliver_ringTransfer_preserves_cnt
#axiomsClean next_step_exact
#axiomsClean rmw_cost_plus_bonus
#axiomsClean step_exact_segment
#axiomsClean step_exact_fire_prod
#axiomsClean step_exact_fire_ring
#axiomsClean step_exact
#axiomsClean run_exact
#axiomsClean ringN_step_bound
#axiomsClean ringN_completed_length
#axiomsClean ringN_step_bound_attained
#axiomsClean ringN_step_bound_sharp
#axiomsClean ringN_step_bound_four
#axiomsClean ringN_step_bound_four_le_256

/--
info: Trust assumptions used by ringN_step_bound:
  none
-/
#guard_msgs in
#print_trust_assumptions ringN_step_bound

/--
info: Trust assumptions used by ringN_completed_length:
  none
-/
#guard_msgs in
#print_trust_assumptions ringN_completed_length

/--
info: Trust assumptions used by ringN_step_bound_attained:
  none
-/
#guard_msgs in
#print_trust_assumptions ringN_step_bound_attained

/--
info: Trust assumptions used by ringN_step_bound_sharp:
  none
-/
#guard_msgs in
#print_trust_assumptions ringN_step_bound_sharp

/--
info: Trust assumptions used by ringN_step_bound_four:
  none
-/
#guard_msgs in
#print_trust_assumptions ringN_step_bound_four

/--
info: Trust assumptions used by ringN_step_bound_four_le_256:
  none
-/
#guard_msgs in
#print_trust_assumptions ringN_step_bound_four_le_256

end VeriTile.Bench.T08.RingHandoffN

#stmtSurfaceSubset VeriTile.Bench.T08.RingHandoffN.ringN_step_bound ⊆
  [VeriTile.Bench.T08.RingHandoffN.PC, VeriTile.Bench.T08.RingHandoffN.launch,
   VeriTile.Dist.CellWrites, VeriTile.Dist.Choice, VeriTile.Dist.Config,
   VeriTile.Dist.DistState, VeriTile.Dist.Launch.initial, VeriTile.Dist.Run,
   VeriTile.Dist.Schedule]
