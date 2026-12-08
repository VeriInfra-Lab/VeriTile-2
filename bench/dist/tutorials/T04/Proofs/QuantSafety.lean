import bench.dist.tutorials.T04.QuantKernels
import VeriTile.Dist.Footprint.Stmt
import VeriTile.Triton.Memory.Bounds
import VeriTile.Triton.Semantics.BroadcastReshape
import VeriTile.Meta.StatementAudit

/-! Memory safety of T04's FP8 quantizer K8 and dequantizer K9 (#1290; owner
decision c2 (a): no floating-point claims).

`AccessesWithin ok body s` says that every cell the run of `body` from `s`
reads or writes lies below its region's bound. The cells are
`VeriTile.Dist.stmtsFoot`: it follows the actual run (the iterations executed,
the state each statement runs in), counts only active lanes, and stops at a
failing statement. Values are never inspected: the theorems hold whatever the
loaded payloads and whatever the floating-point statements compute.

- `k9_memory_safe`: every program of K9 (`_dequant_kernel`, T04:375–408), for
  every `m`, `N`, `FP8_GSIZE`, `BM` and program id, reads `input` below `m * N`
  (FP8 cells, that is bytes: the host passes a BF16 `(m, N / 2)` tensor) and
  `scales` below `m * (N / FP8_GSIZE)`, and writes `out` below `m * N`.
- `k8_fixed_memory_safe`: the same for K8 with the row-bounded scale mask
  (`_quant_kernel_fixed`): `t` and `out` below `m * N`, `out_scale` below
  `m * (N / FP8_GSIZE)`.
- `k8_original_stores_past_out_scale`: the pinned K8 (`_quant_kernel`) writes
  `out_scale[m * (N / FP8_GSIZE)]` in the program holding row `m`, whenever
  `m` is not a multiple of `BM` and `FP8_GSIZE ≤ N`; for the host launch of
  T04:410–418 (`BM = 16`, `FP8_GSIZE = 128`) that is every `m` not a multiple
  of 16 and every `N ≥ 128`. -/

namespace VeriTile.Bench.T04.Proofs.QuantSafety
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Bench.T04

/-- The cells of a footprint, read or written. -/
def cells (f : Foot) : Set BlockCell := f.1 ∪ f.2

/-- Every cell the run of `body` from `s` reads or writes satisfies `ok`. -/
def AccessesWithin (ok : BlockCell → Prop) (body : List Stmt) (s : BlockState) : Prop :=
  ∀ c ∈ cells (stmtsFoot body s), ok c

/-- The run of `body` from `s` accesses only cells satisfying `ok`, and every final state satisfies `Q`. -/
def Sound (ok : BlockCell → Prop) (body : List Stmt) (s : BlockState) (Q : BlockState → Prop) : Prop :=
  AccessesWithin ok body s ∧ ∀ s', stepStmts body s = some s' → Q s'

theorem sound_nil {ok : BlockCell → Prop} {s : BlockState} {Q : BlockState → Prop} (h : Q s) : Sound ok [] s Q := by
  refine ⟨?_, ?_⟩
  · intro c hc
    rw [stmtsFoot] at hc
    simp [cells] at hc
  · intro s' hs
    rw [stepStmts] at hs
    cases hs
    exact h

theorem sound_cons {ok : BlockCell → Prop} {st : Stmt} {rest : List Stmt} {s : BlockState} {Q : BlockState → Prop}
    (h1 : ∀ c ∈ cells (stmtFoot st s), ok c)
    (h2 : ∀ s1, stepStmt st s = some s1 → Sound ok rest s1 Q) : Sound ok (st :: rest) s Q := by
  refine ⟨?_, ?_⟩
  · intro c hc
    rw [stmtsFoot] at hc
    cases hst : stepStmt st s with
    | none =>
      simp only [hst, cells, Foot.seq] at hc
      simp only [Set.union_empty] at hc
      exact h1 c (by simpa [cells] using hc)
    | some s1 =>
      simp only [hst, cells, Foot.seq, Set.mem_union] at hc
      rcases hc with (hc | hc) | (hc | hc)
      · exact h1 c (Or.inl hc)
      · exact (h2 s1 hst).1 c (Or.inl hc)
      · exact h1 c (Or.inr hc)
      · exact (h2 s1 hst).1 c (Or.inr hc)
  · intro s' hs
    rw [stepStmts] at hs
    cases hst : stepStmt st s with
    | none => simp [hst] at hs
    | some s1 =>
      simp only [hst] at hs
      exact (h2 s1 hst).2 s' hs

theorem assign_cells (d : TileDType) (sh : TileShape) (n : RegName) (e : Op d sh) (s : BlockState) :
    cells (stmtFoot (.assign d sh n e) s) = opReads e s := by
  rw [stmtFoot]; simp [cells]

theorem step_assign {d : TileDType} {sh : TileShape} {n : RegName} {e : Op d sh} {s s1 : BlockState}
    (h : stepStmt (.assign d sh n e) s = some s1) : ∃ v, evalOp e s = some v ∧ s1 = s.setReg n d sh v := by
  rw [stepStmt] at h
  cases hv : evalOp e s with
  | none => simp [hv] at h
  | some v => simp [hv] at h; exact ⟨v, rfl, h.symm⟩

/-- A pure assignment (no load) accesses nothing. -/
theorem sound_pure {ok : BlockCell → Prop} {d : TileDType} {sh : TileShape} {n : RegName} {e : Op d sh}
    {rest : List Stmt} {s : BlockState} {Q : BlockState → Prop} (hpure : opReads e s = ∅)
    (h2 : ∀ v, evalOp e s = some v → Sound ok rest (s.setReg n d sh v) Q) :
    Sound ok (.assign d sh n e :: rest) s Q := by
  refine sound_cons ?_ ?_
  · intro c hc; rw [assign_cells, hpure] at hc; exact absurd hc (Set.notMem_empty c)
  · intro s1 hs1
    obtain ⟨v, hv, rfl⟩ := step_assign hs1
    exact h2 v hv

private theorem foldl_write_regs {α : Type} (d : TileDType) (f : α → RegionName × Nat) (val : α → TileCarrier d)
    (act : α → Bool) : ∀ (l : List α) (s : BlockState),
    (l.foldl (fun acc i => if act i then acc.writeMemTyped d (f i).1 (f i).2 (val i) else acc) s).regs = s.regs
  | [], _ => rfl
  | a :: l, s => by
    rw [List.foldl_cons, foldl_write_regs d f val act l]
    by_cases h : act a
    · simp only [h, ↓reduceIte]; funext d' sh' n'; exact BlockState.writeMemTyped_regs ..
    · simp [h]

/-- A masked pointer store leaves every register as it was. -/
theorem step_store_regs {d : TileDType} {sh : TileShape} {p : Op .ptr sh} {v : Op d sh} {mk : Op .bool sh}
    {s s1 : BlockState} (h : stepStmt (.store d sh (.ptr p) v (.mask mk)) s = some s1) : s1.regs = s.regs := by
  rw [stepStmt] at h
  cases hv : evalOp v s <;> cases hm : evalOp mk s <;> cases hp : evalOp p s <;> simp [hv, hm, hp] at h
  subst h
  exact foldl_write_regs d _ _ _ _ s

/-- Below `stop`, a `forRangeDyn` over constants runs `rangeFoot` from the start. -/
theorem forRangeDyn_cells (idx : RegName) (a n k : Nat) (body : List Stmt) (s : BlockState) :
    cells (stmtFoot (.forRangeDyn idx (.constNat a) (.constNat n) (.constNat k) body) s) =
      cells (rangeFoot idx a n k body s) := by
  rw [stmtFoot]; simp [cells, Foot.seq, opReads]

/-- An invariant `P cur` carried by every iteration bounds the cells of the whole loop. -/
theorem rangeFoot_within {ok : BlockCell → Prop} (idx : RegName) (stop step : Nat) (body : List Stmt)
    (P : Nat → BlockState → Prop)
    (hbody : ∀ cur t, cur < stop → P cur t →
      Sound ok body (t.setReg idx .nat [] (Tile.scalar cur)) (P (cur + step))) :
    ∀ k cur t, stop - cur ≤ k → P cur t → ∀ c ∈ cells (rangeFoot idx cur stop step body t), ok c := by
  intro k
  induction k with
  | zero =>
    intro cur t hk _ c hc
    rw [rangeFoot] at hc
    have : ¬ cur < stop := by omega
    split_ifs at hc <;> simp_all [cells]
  | succ k ih =>
    intro cur t hk hP c hc
    rw [rangeFoot] at hc
    split_ifs at hc with h0 hlt
    · simp [cells] at hc
    · have hs := hbody cur t hlt hP
      cases hrun : stepStmts body (t.setReg idx .nat [] (Tile.scalar cur)) with
      | none =>
        simp only [hrun, cells, Foot.seq, Set.union_empty, Set.mem_union] at hc
        exact hs.1 c (by simpa [cells] using hc)
      | some t' =>
        simp only [hrun, cells, Foot.seq, Set.mem_union] at hc
        rcases hc with (hc | hc) | (hc | hc)
        · exact hs.1 c (Or.inl hc)
        · exact ih (cur + step) t' (by omega) (hs.2 t' hrun) c (Or.inl hc)
        · exact hs.1 c (Or.inr hc)
        · exact ih (cur + step) t' (by omega) (hs.2 t' hrun) c (Or.inr hc)
    · simp [cells] at hc

theorem evalOp_col {d : TileDType} {n : Nat} (a : Op d [n]) (s : BlockState) :
    @evalOp d [n, 1] (Op.expandDim 1 a) s = (evalOp a s).map (fun x => ⟨fun i => x.data (i.1, ())⟩) :=
  (evalOp_expandDim _ a s).trans (by cases evalOp a s <;> rfl)

theorem evalOp_row {d : TileDType} {n : Nat} (a : Op d [n]) (s : BlockState) :
    @evalOp d [1, n] (Op.expandDim 0 a) s = (evalOp a s).map (fun x => ⟨fun i => x.data (i.2.1, ())⟩) :=
  (evalOp_expandDim _ a s).trans (by cases evalOp a s <;> rfl)

theorem opReads_col {d : TileDType} {n : Nat} (a : Op d [n]) (s : BlockState) :
    @opReads d [n, 1] (Op.expandDim 1 a) s = opReads a s :=
  (by simp [opReads] : opReads (Op.expandDim _ a) s = opReads a s)

theorem opReads_row {d : TileDType} {n : Nat} (a : Op d [n]) (s : BlockState) :
    @opReads d [1, n] (Op.expandDim 0 a) s = opReads a s :=
  (by simp [opReads] : opReads (Op.expandDim _ a) s = opReads a s)

theorem opReads_castFloat_const (x : ℝ) (s : BlockState) :
    @opReads .f8e4 [] (Op.castFloat .real .f8e4 (Op.const x)) s = ∅ := by
  unfold opReads; unfold opReads; rfl

theorem opReads_castFloat_const_bf16 (x : ℝ) (s : BlockState) :
    @opReads .bf16 [] (Op.castFloat .real .bf16 (Op.const x)) s = ∅ := by
  unfold opReads; unfold opReads; rfl

/-- Row `row < m` of a row-major `m × n` block, column `x < n`, is below `m * n`. -/
theorem row_major_lt {row m n x : Nat} (hr : row < m) (hx : x < n) : row * n + x < m * n :=
  calc row * n + x < row * n + n := by omega
    _ = (row + 1) * n := by ring
    _ ≤ m * n := Nat.mul_le_mul_right n hr

/-! ## K9 `_dequant_kernel` -/

section K9
variable (out input scales : RegionName) (N G BM : Nat)

/-- The loop body of K9 (T04:393–408) after dtype erasure. -/
def k9Loop : List Stmt :=
  [.assign .bool [BM, 4 * G] "group_mask"
      (.boolAnd Broadcast.nil.consL.consR
        (.lt .int .scalarR (Op.castNatToInt (shape := [BM, 1]) (Op.expandDim 1 (.ref .nat [BM] "off_m"))) (.ref .int [] "m"))
        (.lt .nat .scalarR (Op.expandDim 0 (.ref .nat [4 * G] "off_n"))
          (.sub .nat .nil (.constNat N) (.mul .nat .nil (.ref .nat [] "i") (.constNat G))))),
    .assign .bool [BM, 4] "scale_mask"
      (.boolAnd Broadcast.nil.consL.consR
        (.lt .int .scalarR (Op.castNatToInt (shape := [BM, 1]) (Op.expandDim 1 (.ref .nat [BM] "off_m"))) (.ref .int [] "m"))
        (.lt .nat .scalarR (Op.expandDim 0 (.arange 4))
          (.sub .nat .nil (.constNat (N / G)) (.ref .nat [] "i")))),
    .assign .f8e4 [BM, 4 * G] "__veritile_load_0"
      (.load .f8e4 (.ptr (.ref .ptr [BM, 4 * G] "input_ptrs"))
        (.maskOther (.ref .bool [BM, 4 * G] "group_mask")
          ((Op.castFloat .real .f8e4 (.const 0.0)).broadcast [BM, 4 * G]))),
    .assign .f8e4 [BM * 4, G] "group" (.reshape [BM * 4, G] (.ref .f8e4 [BM, 4 * G] "__veritile_load_0")),
    .assign .real [BM, 4] "__veritile_load_1"
      (.load ComputeDType.fp32.eraseDType (.ptr (.ref .ptr [BM, 4] "input_scale_ptrs"))
        (.maskOther (.ref .bool [BM, 4] "scale_mask") ((Op.const 0.0).broadcast [BM, 4]))),
    .assign .real [BM * 4, 1] "scale" (.reshape [BM * 4, 1] (.ref .real [BM, 4] "__veritile_load_1")),
    .assign .bf16 [BM * 4, G] "deq"
      (.castFloat .real .bf16 (.withPrecision .real .fp32
        (.mul .real Broadcast.nil.consR.consSame
          (.castFloat .f8e4 .real (.ref .f8e4 [BM * 4, G] "group")) (.ref .real [BM * 4, 1] "scale")))),
    .store .bf16 [BM, 4 * G] (.ptr (.ref .ptr [BM, 4 * G] "out_ptrs"))
      (.reshape [BM, 4 * G] (.ref .bf16 [BM * 4, G] "deq")) (.mask (.ref .bool [BM, 4 * G] "group_mask")),
    .assign .ptr [BM, 4 * G] "input_ptrs"
      (.ptrAdd .scalarR (.ref .ptr [BM, 4 * G] "input_ptrs") (.mul .nat .nil (.constNat 4) (.constNat G))),
    .assign .ptr [BM, 4] "input_scale_ptrs" (.ptrAdd .scalarR (.ref .ptr [BM, 4] "input_scale_ptrs") (.constNat 4)),
    .assign .ptr [BM, 4 * G] "out_ptrs"
      (.ptrAdd .scalarR (.ref .ptr [BM, 4 * G] "out_ptrs") (.mul .nat .nil (.constNat 4) (.constNat G)))]

/-- K9's body after dtype erasure (T04:384–408). -/
def k9Body : List Stmt :=
  [.assign .nat [] "pid" (.programId 0),
    .assign .nat [BM] "off_m" (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "pid") (.constNat BM)) (.arange BM)),
    .assign .nat [4 * G] "off_n" (.arange (4 * G)),
    .assign .ptr [BM, 4 * G] "input_ptrs"
      (.ptrAdd .scalarL (.ptrBase input)
        (.add .nat Broadcast.nil.consL.consR
          (.mul .nat .scalarR (Op.expandDim 1 (.ref .nat [BM] "off_m")) (.constNat N))
          (Op.expandDim 0 (.ref .nat [4 * G] "off_n")))),
    .assign .ptr [BM, 4] "input_scale_ptrs"
      (.ptrAdd .scalarL (.ptrBase scales)
        (.add .nat Broadcast.nil.consL.consR
          (.mul .nat .scalarR (Op.expandDim 1 (.ref .nat [BM] "off_m")) (.constNat (N / G)))
          (Op.expandDim 0 (.arange 4)))),
    .assign .ptr [BM, 4 * G] "out_ptrs"
      (.ptrAdd .scalarL (.ptrBase out)
        (.add .nat Broadcast.nil.consL.consR
          (.mul .nat .scalarR (Op.expandDim 1 (.ref .nat [BM] "off_m")) (.constNat N))
          (Op.expandDim 0 (.ref .nat [4 * G] "off_n")))),
    .forRangeDyn "i" (.constNat 0) (.constNat (N / G)) (.constNat 4) (k9Loop N G BM)]

theorem k9_body : (_dequant_kernel out input scales N G BM).toAlgKernel.body = k9Body out input scales N G BM := rfl

variable (m p : Nat)

/-- The cells K9 may touch for `m` rows: `input` and `out` below `m * N`, `scales` below `m * (N / G)`. -/
def k9Ok (c : BlockCell) : Prop :=
  (c.1 = input ∧ c.2 < m * N) ∨ (c.1 = scales ∧ c.2 < m * (N / G)) ∨ (c.1 = out ∧ c.2 < m * N)

/-- The loop invariant of K9 in program `p` before the iteration with `i = cur`. -/
def k9Inv (cur : Nat) (t : BlockState) : Prop :=
  t.regs .int [] "m" = some (Tile.scalar (m : Int)) ∧
  (∃ v, t.regs .nat [BM] "off_m" = some v ∧ ∀ r, v.data (r, ()) = p * BM + r.1) ∧
  (∃ v, t.regs .nat [4 * G] "off_n" = some v ∧ ∀ j, v.data (j, ()) = j.1) ∧
  (∃ v, t.regs .ptr [BM, 4 * G] "input_ptrs" = some v ∧
    ∀ r j, v.data (r, (j, ())) = (input, (p * BM + r.1) * N + (j.1 + cur * G))) ∧
  (∃ v, t.regs .ptr [BM, 4] "input_scale_ptrs" = some v ∧
    ∀ r j, v.data (r, (j, ())) = (scales, (p * BM + r.1) * (N / G) + (j.1 + cur))) ∧
  (∃ v, t.regs .ptr [BM, 4 * G] "out_ptrs" = some v ∧
    ∀ r j, v.data (r, (j, ())) = (out, (p * BM + r.1) * N + (j.1 + cur * G)))

theorem k9_loop_sound (cur : Nat) (t : BlockState) (hI : k9Inv out input scales N G BM m p cur t) :
    Sound (k9Ok out input scales N G m) (k9Loop N G BM) (t.setReg "i" .nat [] (Tile.scalar cur))
      (k9Inv out input scales N G BM m p (cur + 4)) := by
  obtain ⟨hm, ⟨vr, hvr, hvrd⟩, ⟨vc, hvc, hvcd⟩, ⟨vi, hvi, hvid⟩, ⟨vs, hvs, hvsd⟩, ⟨vo, hvo, hvod⟩⟩ := hI
  unfold k9Loop
  refine sound_pure (by simp [opReads, opReads_col, opReads_row]) (fun gm hgm => ?_)
  have hgm' : ∀ r j, gm.data (r, (j, ())) = Bool.true →
      ((p * BM + r.1 : Nat) : Int) < m ∧ j.1 < N - cur * G := by
    simp [evalOp, evalOp_col, evalOp_row, hm, hvr, hvc] at hgm
    subst hgm
    intro r j hg
    simpa [tile_elementwise, Broadcast.leftIndex, Broadcast.rightIndex, hvrd, hvcd] using hg
  refine sound_pure (by simp [opReads, opReads_col, opReads_row]) (fun sm hsm => ?_)
  have hsm' : ∀ r j, sm.data (r, (j, ())) = Bool.true →
      ((p * BM + r.1 : Nat) : Int) < m ∧ j.1 < N / G - cur := by
    simp [evalOp, evalOp_col, evalOp_row, hm, hvr] at hsm
    subst hsm
    intro r j hg
    simpa [tile_elementwise, Broadcast.leftIndex, Broadcast.rightIndex, hvrd] using hg
  refine sound_cons ?_ (fun s1 hs1 => ?_)
  · intro c hc
    rw [assign_cells] at hc
    simp [opReads, opReads_castFloat_const, accessCells, MaskOpt.Active, hvi] at hc
    obtain ⟨r, j, u, hg, rfl⟩ := hc
    cases u
    obtain ⟨h1, h2⟩ := hgm' r j hg
    rw [hvid]
    exact Or.inl ⟨rfl, row_major_lt (by omega) (by omega)⟩
  obtain ⟨l0, -, rfl⟩ := step_assign hs1
  refine sound_pure (by simp [opReads]) (fun g _ => ?_)
  refine sound_cons ?_ (fun s1 hs1 => ?_)
  · intro c hc
    rw [assign_cells] at hc
    simp [opReads.eq_def, accessCells, MaskOpt.Active, hvs] at hc
    obtain ⟨r, j, u, hg, rfl⟩ := hc
    cases u
    obtain ⟨h1, h2⟩ := hsm' r j hg
    rw [hvsd]
    exact Or.inr (Or.inl ⟨rfl, row_major_lt (by omega) (by omega)⟩)
  obtain ⟨l1, -, rfl⟩ := step_assign hs1
  refine sound_pure (by simp [opReads]) (fun sc _ => ?_)
  refine sound_pure (by simp [opReads.eq_def]) (fun dq _ => ?_)
  refine sound_cons ?_ (fun s1 hs1 => ?_)
  · intro c hc
    simp [stmtFoot, cells, memReads, maskReads, opReads, accessCells, MaskOpt.Active, hvo] at hc
    obtain ⟨r, j, u, hg, rfl⟩ := hc
    cases u
    obtain ⟨h1, h2⟩ := hgm' r j hg
    rw [hvod]
    exact Or.inr (Or.inr ⟨rfl, row_major_lt (by omega) (by omega)⟩)
  have hreg := step_store_regs hs1
  refine sound_pure (by simp [opReads]) (fun ni hni => ?_)
  refine sound_pure (by simp [opReads]) (fun ns hns => ?_)
  refine sound_pure (by simp [opReads]) (fun no hno => ?_)
  simp [evalOp, hreg, hvi] at hni
  simp [evalOp, hreg, hvs] at hns
  simp [evalOp, hreg, hvo] at hno
  refine sound_nil ⟨by simp [hreg, hm], ⟨vr, by simp [hreg, hvr], hvrd⟩, ⟨vc, by simp [hreg, hvc], hvcd⟩,
    ⟨ni, by simp, fun r j => ?_⟩, ⟨ns, by simp, fun r j => ?_⟩, ⟨no, by simp, fun r j => ?_⟩⟩
  · rw [← hni]; simp [Broadcast.leftIndex, Broadcast.rightIndex, hvid, NumericDType.nat_mul]; ring
  · rw [← hns]; simp [Broadcast.leftIndex, Broadcast.rightIndex, hvsd]; ring
  · rw [← hno]; simp [Broadcast.leftIndex, Broadcast.rightIndex, hvod, NumericDType.nat_mul]; ring

/-- **K9 memory safety.** Every program of `_dequant_kernel`, for every `m`, reads `input` below
`m * N`, `scales` below `m * (N / FP8_GSIZE)` and writes `out` below `m * N`. -/
theorem k9_memory_safe (s : BlockState) (hm : s.regs .int [] "m" = some (Tile.scalar (m : Int))) :
    AccessesWithin (k9Ok out input scales N G m) (k9Body out input scales N G BM) s := by
  refine (?_ : Sound _ _ s (fun _ => True)).1
  unfold k9Body
  refine sound_pure (by simp [opReads]) (fun vp hvp => ?_)
  refine sound_pure (by simp [opReads]) (fun vr hvr => ?_)
  refine sound_pure (by simp [opReads]) (fun vc hvc => ?_)
  refine sound_pure (by simp [opReads, opReads_col, opReads_row]) (fun vi hvi => ?_)
  refine sound_pure (by simp [opReads, opReads_col, opReads_row]) (fun vs hvs => ?_)
  refine sound_pure (by simp [opReads, opReads_col, opReads_row]) (fun vo hvo => ?_)
  refine sound_cons ?_ (fun _ _ => sound_nil trivial)
  intro c hc
  rw [forRangeDyn_cells] at hc
  refine rangeFoot_within "i" (N / G) 4 _ (k9Inv out input scales N G BM m (s.pids 0))
    (fun cur t _ hI => k9_loop_sound out input scales N G BM m (s.pids 0) cur t hI) (N / G) 0 _ (Nat.sub_le _ _) ?_ c hc
  simp at hvp
  subst hvp
  simp at hvr hvc
  simp [evalOp, evalOp_col, evalOp_row, ← hvr, ← hvc] at hvi hvs hvo
  refine ⟨by simp [hm], ⟨vr, by simp, fun r => ?_⟩, ⟨vc, by simp, fun j => ?_⟩, ⟨vi, by simp, fun r j => ?_⟩,
    ⟨vs, by simp, fun r j => ?_⟩, ⟨vo, by simp, fun r j => ?_⟩⟩
  · rw [← hvr]; simp [tile_elementwise, Broadcast.leftIndex, Broadcast.rightIndex]
  · rw [← hvc]; simp [tile_elementwise]
  all_goals first | rw [← hvi] | rw [← hvs] | rw [← hvo]
  all_goals simp [tile_elementwise, Broadcast.leftIndex, Broadcast.rightIndex]

end K9

/-! ## K8 `_quant_kernel`, pinned and fixed -/

section K8
variable (out outScale t : RegionName) (N G BM : Nat)

/-- The scale mask of the pinned K8 (T04:357): only the group bound, shape `[1, 4]`. -/
def k8MaskPinned : Stmt :=
  .assign .bool [1, 4] "scale_mask"
    (.lt .nat .scalarR (Op.expandDim 0 (.arange 4)) (.sub .nat .nil (.constNat (N / G)) (.ref .nat [] "i")))

/-- The scale mask of the fixed K8: the row bound added, as in K9 (T04:395–396). -/
def k8MaskFixed : Stmt :=
  .assign .bool [BM, 4] "scale_mask"
    (.boolAnd Broadcast.nil.consL.consR
      (.lt .int .scalarR (Op.castNatToInt (shape := [BM, 1]) (Op.expandDim 1 (.ref .nat [BM] "off_m"))) (.ref .int [] "m"))
      (.lt .nat .scalarR (Op.expandDim 0 (.arange 4)) (.sub .nat .nil (.constNat (N / G)) (.ref .nat [] "i"))))

/-- The loop body of K8 (T04:353–372) after dtype erasure, with a given scale mask
statement and scale store mask. -/
def k8Loop (scaleMask : Stmt) (storeMask : Op .bool [BM, 4]) : List Stmt :=
  [.assign .bool [BM, 4 * G] "group_mask"
      (.boolAnd Broadcast.nil.consL.consR
        (.lt .int .scalarR (Op.castNatToInt (shape := [BM, 1]) (Op.expandDim 1 (.ref .nat [BM] "off_m"))) (.ref .int [] "m"))
        (.lt .nat .scalarR (Op.expandDim 0 (.ref .nat [4 * G] "off_n"))
          (.sub .nat .nil (.constNat N) (.mul .nat .nil (.ref .nat [] "i") (.constNat G))))),
    scaleMask,
    .assign .bf16 [BM, 4 * G] "__veritile_load_0"
      (.load .bf16 (.ptr (.ref .ptr [BM, 4 * G] "input_ptrs"))
        (.maskOther (.ref .bool [BM, 4 * G] "group_mask")
          ((Op.castFloat .real .bf16 (.const 0.0)).broadcast [BM, 4 * G]))),
    .assign .bf16 [BM * 4, G] "group" (.reshape [BM * 4, G] (.ref .bf16 [BM, 4 * G] "__veritile_load_0")),
    .assign .real [BM * 4, 1] "scale"
      (.mul .real .scalarR
        (.castFloat .real .real (.reduceMax 1 Bool.true
          (.castFloat .bf16 .real (.absFloat .bf16 (.ref .bf16 [BM * 4, G] "group")))))
        (.ref .real [] "FP8_MAX_INV")),
    .assign .f8e4 [BM * 4, G] "quant"
      (.castFloat .real .f8e4 (.withPrecision .real .fp32
        (.div .real Broadcast.nil.consR.consSame
          (.castFloat .bf16 .real (.ref .bf16 [BM * 4, G] "group")) (.ref .real [BM * 4, 1] "scale")))),
    .store .f8e4 [BM, 4 * G] (.ptr (.ref .ptr [BM, 4 * G] "out_ptrs"))
      (.reshape [BM, 4 * G] (.ref .f8e4 [BM * 4, G] "quant")) (.mask (.ref .bool [BM, 4 * G] "group_mask")),
    .store .real [BM, 4] (.ptr (.ref .ptr [BM, 4] "out_scale_ptrs"))
      (.reshape [BM, 4] (.ref .real [BM * 4, 1] "scale")) (.mask storeMask),
    .assign .ptr [BM, 4 * G] "input_ptrs"
      (.ptrAdd .scalarR (.ref .ptr [BM, 4 * G] "input_ptrs") (.mul .nat .nil (.constNat 4) (.constNat G))),
    .assign .ptr [BM, 4 * G] "out_ptrs"
      (.ptrAdd .scalarR (.ref .ptr [BM, 4 * G] "out_ptrs") (.mul .nat .nil (.constNat 4) (.constNat G))),
    .assign .ptr [BM, 4] "out_scale_ptrs" (.ptrAdd .scalarR (.ref .ptr [BM, 4] "out_scale_ptrs") (.constNat 4))]

/-- K8's body after dtype erasure (T04:336–372), around a given loop body. -/
def k8Body (loop : List Stmt) : List Stmt :=
  [.assign .nat [] "pid" (.programId 0),
    .assign .real [] "FP8_MAX_INV" (.div .real .nil (.const 1) (.const 448.0)),
    .assign .nat [BM] "off_m" (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "pid") (.constNat BM)) (.arange BM)),
    .assign .nat [4 * G] "off_n" (.arange (4 * G)),
    .assign .ptr [BM, 4 * G] "input_ptrs"
      (.ptrAdd .scalarL (.ptrBase t)
        (.add .nat Broadcast.nil.consL.consR
          (.mul .nat .scalarR (Op.expandDim 1 (.ref .nat [BM] "off_m")) (.constNat N))
          (Op.expandDim 0 (.ref .nat [4 * G] "off_n")))),
    .assign .ptr [BM, 4 * G] "out_ptrs"
      (.ptrAdd .scalarL (.ptrBase out)
        (.add .nat Broadcast.nil.consL.consR
          (.mul .nat .scalarR (Op.expandDim 1 (.ref .nat [BM] "off_m")) (.constNat N))
          (Op.expandDim 0 (.ref .nat [4 * G] "off_n")))),
    .assign .ptr [BM, 4] "out_scale_ptrs"
      (.ptrAdd .scalarL (.ptrBase outScale)
        (.add .nat Broadcast.nil.consL.consR
          (.mul .nat .scalarR (Op.expandDim 1 (.ref .nat [BM] "off_m")) (.constNat (N / G)))
          (Op.expandDim 0 (.arange 4)))),
    .forRangeDyn "i" (.constNat 0) (.constNat (N / G)) (.constNat 4) loop]

/-- The pinned K8 loop: the `[1, 4]` scale mask broadcast over the rows. -/
abbrev k8PinnedLoop : List Stmt :=
  k8Loop N G BM (k8MaskPinned N G)
    (.remap [BM, 4] Broadcast.nil.consSame.consL.leftIndex (.ref .bool [1, 4] "scale_mask"))

/-- The fixed K8 loop: the `[BM, 4]` row-bounded scale mask. -/
abbrev k8FixedLoop : List Stmt :=
  k8Loop N G BM (k8MaskFixed N G BM) (.ref .bool [BM, 4] "scale_mask")

theorem k8_pinned_body :
    (_quant_kernel out outScale t N G BM).toAlgKernel.body = k8Body out outScale t N G BM (k8PinnedLoop N G BM) :=
  rfl

theorem k8_fixed_body :
    (_quant_kernel_fixed out outScale t N G BM).toAlgKernel.body = k8Body out outScale t N G BM (k8FixedLoop N G BM) :=
  rfl

variable (m p : Nat)

/-- The cells K8 may touch for `m` rows: `t` and `out` below `m * N`, `out_scale` below `m * (N / G)`. -/
def k8Ok (c : BlockCell) : Prop :=
  (c.1 = t ∧ c.2 < m * N) ∨ (c.1 = outScale ∧ c.2 < m * (N / G)) ∨ (c.1 = out ∧ c.2 < m * N)

/-- The loop invariant of K8 in program `p` before the iteration with `i = cur`. -/
def k8Inv (cur : Nat) (s : BlockState) : Prop :=
  s.regs .int [] "m" = some (Tile.scalar (m : Int)) ∧
  (∃ v, s.regs .nat [BM] "off_m" = some v ∧ ∀ r, v.data (r, ()) = p * BM + r.1) ∧
  (∃ v, s.regs .nat [4 * G] "off_n" = some v ∧ ∀ j, v.data (j, ()) = j.1) ∧
  (∃ v, s.regs .ptr [BM, 4 * G] "input_ptrs" = some v ∧
    ∀ r j, v.data (r, (j, ())) = (t, (p * BM + r.1) * N + (j.1 + cur * G))) ∧
  (∃ v, s.regs .ptr [BM, 4 * G] "out_ptrs" = some v ∧
    ∀ r j, v.data (r, (j, ())) = (out, (p * BM + r.1) * N + (j.1 + cur * G))) ∧
  (∃ v, s.regs .ptr [BM, 4] "out_scale_ptrs" = some v ∧
    ∀ r j, v.data (r, (j, ())) = (outScale, (p * BM + r.1) * (N / G) + (j.1 + cur)))

theorem k8_fixed_loop_sound (cur : Nat) (s : BlockState) (hI : k8Inv out outScale t N G BM m p cur s) :
    Sound (k8Ok out outScale t N G m) (k8FixedLoop N G BM) (s.setReg "i" .nat [] (Tile.scalar cur))
      (k8Inv out outScale t N G BM m p (cur + 4)) := by
  obtain ⟨hm, ⟨vr, hvr, hvrd⟩, ⟨vc, hvc, hvcd⟩, ⟨vi, hvi, hvid⟩, ⟨vo, hvo, hvod⟩, ⟨vs, hvs, hvsd⟩⟩ := hI
  unfold k8FixedLoop k8Loop k8MaskFixed
  refine sound_pure (by simp [opReads, opReads_col, opReads_row]) (fun gm hgm => ?_)
  have hgm' : ∀ r j, gm.data (r, (j, ())) = Bool.true →
      ((p * BM + r.1 : Nat) : Int) < m ∧ j.1 < N - cur * G := by
    simp [evalOp, evalOp_col, evalOp_row, hm, hvr, hvc] at hgm
    subst hgm
    intro r j hg
    simpa [tile_elementwise, Broadcast.leftIndex, Broadcast.rightIndex, hvrd, hvcd] using hg
  refine sound_pure (by simp [opReads, opReads_col, opReads_row]) (fun sm hsm => ?_)
  have hsm' : ∀ r j, sm.data (r, (j, ())) = Bool.true →
      ((p * BM + r.1 : Nat) : Int) < m ∧ j.1 < N / G - cur := by
    simp [evalOp, evalOp_col, evalOp_row, hm, hvr] at hsm
    subst hsm
    intro r j hg
    simpa [tile_elementwise, Broadcast.leftIndex, Broadcast.rightIndex, hvrd] using hg
  refine sound_cons ?_ (fun s1 hs1 => ?_)
  · intro c hc
    rw [assign_cells] at hc
    simp [opReads, opReads_castFloat_const_bf16, accessCells, MaskOpt.Active, hvi] at hc
    obtain ⟨r, j, u, hg, rfl⟩ := hc
    cases u
    obtain ⟨h1, h2⟩ := hgm' r j hg
    rw [hvid]
    exact Or.inl ⟨rfl, row_major_lt (by omega) (by omega)⟩
  obtain ⟨l0, -, rfl⟩ := step_assign hs1
  refine sound_pure (by simp [opReads]) (fun g _ => ?_)
  refine sound_pure (by simp [opReads.eq_def]) (fun sc _ => ?_)
  refine sound_pure (by simp [opReads.eq_def]) (fun q _ => ?_)
  refine sound_cons ?_ (fun s1 hs1 => ?_)
  · intro c hc
    simp [stmtFoot, cells, memReads, maskReads, opReads, accessCells, MaskOpt.Active, hvo] at hc
    obtain ⟨r, j, u, hg, rfl⟩ := hc
    cases u
    obtain ⟨h1, h2⟩ := hgm' r j hg
    rw [hvod]
    exact Or.inr (Or.inr ⟨rfl, row_major_lt (by omega) (by omega)⟩)
  have hreg1 := step_store_regs hs1
  refine sound_cons ?_ (fun s2 hs2 => ?_)
  · intro c hc
    simp [stmtFoot, cells, memReads, maskReads, opReads, accessCells, MaskOpt.Active, hreg1, hvs] at hc
    obtain ⟨r, j, u, hg, rfl⟩ := hc
    cases u
    obtain ⟨h1, h2⟩ := hsm' r j hg
    rw [hvsd]
    exact Or.inr (Or.inl ⟨rfl, row_major_lt (by omega) (by omega)⟩)
  have hreg2 := step_store_regs hs2
  refine sound_pure (by simp [opReads]) (fun ni hni => ?_)
  refine sound_pure (by simp [opReads]) (fun no hno => ?_)
  refine sound_pure (by simp [opReads]) (fun ns hns => ?_)
  simp [evalOp, hreg1, hreg2, hvi] at hni
  simp [evalOp, hreg1, hreg2, hvo] at hno
  simp [evalOp, hreg1, hreg2, hvs] at hns
  refine sound_nil ⟨by simp [hreg1, hreg2, hm], ⟨vr, by simp [hreg1, hreg2, hvr], hvrd⟩,
    ⟨vc, by simp [hreg1, hreg2, hvc], hvcd⟩,
    ⟨ni, by simp, fun r j => ?_⟩, ⟨no, by simp, fun r j => ?_⟩, ⟨ns, by simp, fun r j => ?_⟩⟩
  · rw [← hni]; simp [Broadcast.leftIndex, Broadcast.rightIndex, hvid, NumericDType.nat_mul]; ring
  · rw [← hno]; simp [Broadcast.leftIndex, Broadcast.rightIndex, hvod, NumericDType.nat_mul]; ring
  · rw [← hns]; simp [Broadcast.leftIndex, Broadcast.rightIndex, hvsd]; ring

/-- **Fixed K8 memory safety.** With the row bound in the scale mask, every program of
`_quant_kernel_fixed`, for every `m`, reads `t` below `m * N` and writes `out` below
`m * N` and `out_scale` below `m * (N / FP8_GSIZE)`. -/
theorem k8_fixed_memory_safe (s : BlockState) (hm : s.regs .int [] "m" = some (Tile.scalar (m : Int))) :
    AccessesWithin (k8Ok out outScale t N G m) (k8Body out outScale t N G BM (k8FixedLoop N G BM)) s := by
  refine (?_ : Sound _ _ s (fun _ => True)).1
  unfold k8Body
  refine sound_pure (by simp [opReads]) (fun vp hvp => ?_)
  refine sound_pure (by simp [opReads]) (fun _ _ => ?_)
  refine sound_pure (by simp [opReads]) (fun vr hvr => ?_)
  refine sound_pure (by simp [opReads]) (fun vc hvc => ?_)
  refine sound_pure (by simp [opReads, opReads_col, opReads_row]) (fun vi hvi => ?_)
  refine sound_pure (by simp [opReads, opReads_col, opReads_row]) (fun vo hvo => ?_)
  refine sound_pure (by simp [opReads, opReads_col, opReads_row]) (fun vs hvs => ?_)
  refine sound_cons ?_ (fun _ _ => sound_nil trivial)
  intro c hc
  rw [forRangeDyn_cells] at hc
  refine rangeFoot_within "i" (N / G) 4 _ (k8Inv out outScale t N G BM m (s.pids 0))
    (fun cur u _ hI => k8_fixed_loop_sound out outScale t N G BM m (s.pids 0) cur u hI) (N / G) 0 _
    (Nat.sub_le _ _) ?_ c hc
  simp at hvp
  subst hvp
  simp at hvr hvc
  simp [evalOp, evalOp_col, evalOp_row, ← hvr, ← hvc] at hvi hvs hvo
  refine ⟨by simp [hm], ⟨vr, by simp, fun r => ?_⟩, ⟨vc, by simp, fun j => ?_⟩, ⟨vi, by simp, fun r j => ?_⟩,
    ⟨vo, by simp, fun r j => ?_⟩, ⟨vs, by simp, fun r j => ?_⟩⟩
  · rw [← hvr]; simp [tile_elementwise, Broadcast.leftIndex, Broadcast.rightIndex]
  · rw [← hvc]; simp [tile_elementwise]
  all_goals first | rw [← hvi] | rw [← hvs] | rw [← hvo]
  all_goals simp [tile_elementwise, Broadcast.leftIndex, Broadcast.rightIndex]

end K8

end VeriTile.Bench.T04.Proofs.QuantSafety
