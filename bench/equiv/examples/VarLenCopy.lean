import bench.nanogpt.embedding.triton.Forward
import bench.tritonbench_g.var_len_copy.Kernels

/-! UNSIGNED (#2686). Repaired variable-length segment copy, one ordinary grid
program per segment. The front end lowers the quoted body to a signed `for`
loop over 256-element blocks with a dynamic trip count; the proof inducts over
that loop, so lengths are arbitrary and the last block may be partial. FP32
payloads are copied as opaque reals, with no arithmetic. Named premises: starts
are nonnegative on rows with positive length, and destination segments are
disjoint (both host checks). No claim about allocation sizes, int32 overflow,
host checks or execution on a device. -/

namespace VeriTile.Bench.Repairs.VarLenCopy.Structural
open VeriTile.Triton NanoGPT.Embedding Source
set_option maxHeartbeats 4000000
set_option maxRecDepth 8000
attribute [local simp] ComputeExpr.toAlgorithm? ComputeOp.toAlgorithm? ComputeDType.eraseDType

private theorem intLoop {idx : RegName} {stop : Int} {step : Nat} {body : List Stmt}
    {P : Int → BlockState → Prop} (hstep : step ≠ 0)
    (h : ∀ c s, c < stop → P c s →
      ∃ s', stepStmts body (s.setReg idx .int [] (Tile.scalar c)) = some s' ∧ P (c + step) s') :
    ∀ n : Nat, ∀ c s, (stop - c).toNat = n → P c s →
      ∃ c' s', stepForRangeIntAux idx c stop step body s = some s' ∧ stop ≤ c' ∧ P c' s' := by
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro c s hn hP
    rw [stepForRangeIntAux.eq_1]
    simp only [hstep, if_false]
    by_cases hc : c < stop
    · obtain ⟨s', hb, hP'⟩ := h c s hc hP
      rw [if_pos hc, hb]
      exact ih _ (by omega) _ _ rfl hP'
    · rw [if_neg hc]; exact ⟨c, s, rfl, by omega, hP⟩

private def body : List Stmt :=
    [Stmt.assign TileDType.real [256] "v"
        (Op.load TileDType.real
          (MemAccess.region { name := "source" }
            (Op.add NumericDType.int Broadcast.scalarL
                (Op.add NumericDType.int Broadcast.nil (Op.ref TileDType.int [] "old_start")
                  (Op.ref TileDType.int [] "i"))
                (Op.ref TileDType.int [256] "old_offset")).castIntToNat)
          (MaskOpt.mask
            (Op.lt ComparableDType.int Broadcast.scalarR
              (Op.add NumericDType.int Broadcast.scalarL (Op.ref TileDType.int [] "i")
                (Op.ref TileDType.int [256] "old_offset"))
              (Op.ref TileDType.int [] "length")))),
      Stmt.store TileDType.real [256]
        (MemAccess.region { name := "output" }
          (Op.add NumericDType.int Broadcast.scalarL
              (Op.add NumericDType.int Broadcast.nil (Op.ref TileDType.int [] "new_start")
                (Op.ref TileDType.int [] "i"))
              (Op.ref TileDType.int [256] "new_offset")).castIntToNat)
        (Op.ref TileDType.real [256] "v")
        (MaskOpt.mask
          (Op.lt ComparableDType.int Broadcast.scalarR
            (Op.add NumericDType.int Broadcast.scalarL (Op.ref TileDType.int [] "i")
              (Op.ref TileDType.int [256] "new_offset"))
            (Op.ref TileDType.int [] "length")))]

/-- The front end lowers the quoted body to this prelude and one signed loop. -/
theorem lowered : originalKernel.toAlgKernel.body =
  [Stmt.assign TileDType.int [] "a_id" (Op.programId 0).castNatToInt,
  Stmt.assign TileDType.int [] "__veritile_load_0"
    (Op.load TileDType.int (MemAccess.region { name := "length" } (Op.ref TileDType.int [] "a_id").castIntToNat)
      MaskOpt.none),
  Stmt.assign TileDType.int [] "length" (Op.ref TileDType.int [] "__veritile_load_0"),
  Stmt.assign TileDType.int [] "__veritile_load_1"
    (Op.load TileDType.int (MemAccess.region { name := "old" } (Op.ref TileDType.int [] "a_id").castIntToNat)
      MaskOpt.none),
  Stmt.assign TileDType.int [] "old_start" (Op.ref TileDType.int [] "__veritile_load_1"),
  Stmt.assign TileDType.int [] "__veritile_load_2"
    (Op.load TileDType.int (MemAccess.region { name := "new" } (Op.ref TileDType.int [] "a_id").castIntToNat)
      MaskOpt.none),
  Stmt.assign TileDType.int [] "new_start" (Op.ref TileDType.int [] "__veritile_load_2"),
  Stmt.assign TileDType.int [256] "old_offset" (Op.arange 256).castNatToInt,
  Stmt.assign TileDType.int [256] "new_offset" (Op.arange 256).castNatToInt,
  Stmt.forRangeInt "i" (Op.constInt (Int.ofNat 0)) (Op.ref TileDType.int [] "length") (Op.constNat 256) body] := rfl

abbrev src : RegionName := "source"
abbrev out : RegionName := "output"

structure Inv (s : BlockState) (L os ns c : ℤ) (t : BlockState) : Prop where
  len : t.regs .int [] "length" = some ⟨fun _ => L⟩
  old : t.regs .int [] "old_start" = some ⟨fun _ => os⟩
  new : t.regs .int [] "new_start" = some ⟨fun _ => ns⟩
  oo : t.regs .int [256] "old_offset" = some ⟨fun i => ((i.1 : Nat) : ℤ)⟩
  no : t.regs .int [256] "new_offset" = some ⟨fun i => ((i.1 : Nat) : ℤ)⟩
  nonneg : 0 ≤ c
  hit : ∀ j : Nat, (j : ℤ) < L → (j : ℤ) < c →
    t.mem out (ns.toNat + j) = .real (s.readMem src (os.toNat + j))
  frame : ∀ b o, ¬(b = out ∧ ∃ j : Nat, (j : ℤ) < L ∧ (j : ℤ) < c ∧ o = ns.toNat + j) →
    t.mem b o = s.mem b o

private theorem foldl_regs {α : Type} (l : List α) (P : α → Prop) [DecidablePred P]
    (r : RegionName) (f : α → Nat) (v : α → ℝ) (s : BlockState) :
    (l.foldl (fun acc i => if P i then acc.writeMem r (f i) (v i) else acc) s).regs = s.regs := by
  induction l generalizing s with
  | nil => rfl
  | cons a l ih => rw [List.foldl_cons, ih]; split <;> rfl

private theorem readMem_congr {t s : BlockState} {r : RegionName} (h : ∀ o, t.mem r o = s.mem r o) (o : Nat) :
    t.readMem r o = s.readMem r o := by
  simp only [BlockState.readMem, h]

private theorem step (s t : BlockState) (L os ns c : ℤ) (h : Inv s L os ns c t) (hlt : c < L)
    (hos : 0 ≤ os) (hns : 0 ≤ ns) :
    ∃ t', stepStmts body (t.setReg "i" .int [] (Tile.scalar c)) = some t' ∧
      Inv s L os ns (c + (256 : Nat)) t' := by
  have rd : ∀ o, t.readMem src o = s.readMem src o :=
    readMem_congr fun o => h.frame _ _ (by simp)
  simp (config := {maxSteps := 20000000}) [body, stepStmts, stepStmt, evalOp,
    Tile.bop, Tile.cop, NumericDType.add, ComparableDType.lt,
    Broadcast.leftIndex, Broadcast.rightIndex,
    Tile.scalar, -Tile.scalar_eta, h.len, h.old, h.new, h.oo, h.no]
  have hc := h.nonneg
  let P (i : TileIndex [256]) := c + ((i.1 : Nat) : ℤ) < L
  let f (i : TileIndex [256]) := Int.toNat (ns + c + ((i.1 : Nat) : ℤ))
  have fval : ∀ i : TileIndex [256], f i = ns.toNat + (c.toNat + i.1) := fun i => by simp only [f]; omega
  constructor
  all_goals first
    | (rw [foldl_regs]; simp [h.len, h.old, h.new, h.oo, h.no])
    | skip
  · omega
  · intro j hj hjc
    by_cases old : (j : ℤ) < c
    · erw [foldl_store_preserve _ P out f _ _ _ ?_]
      · simpa using h.hit j hj old
      · rintro i _ hi ⟨-, he⟩
        rw [fval] at he
        omega
    · have hk : j - c.toNat < 256 := by omega
      let i₀ : TileIndex [256] := (⟨j - c.toNat, hk⟩, ())
      have e : ns.toNat + j = f i₀ := by rw [fval]; simp only [i₀]; omega
      have hP : P i₀ := by simp only [P, i₀]; omega
      rw [e]
      erw [foldl_store_hit _ P out f _ i₀ (TileShape.mem_allIndices _ _) hP
        (TileShape.allIndices_nodup _) ?_]
      · simp only [P] at hP
        simp only [hP, if_true, rd, i₀]
        rw [show Int.toNat (os + c + ((j - c.toNat : Nat) : ℤ)) = os.toNat + j by omega]
        rfl
      · intro i _ _ he
        rw [fval, fval] at he
        exact Prod.ext (Fin.ext (by omega)) rfl
  · intro b o hn
    erw [foldl_store_preserve _ P out f _ b o ?_]
    · simp only [BlockState.setReg_mem]
      exact h.frame b o fun ⟨hb, j, hj, hjc, ho⟩ => hn ⟨hb, j, hj, by push_cast; omega, ho⟩
    · rintro i _ hi ⟨hb, he⟩
      rw [fval] at he
      exact hn ⟨hb, c.toNat + i.1, by simp only [P] at hi; omega, by push_cast; omega, by omega⟩

abbrev lenR : Region .int := ⟨"length"⟩
abbrev oldR : Region .int := ⟨"old"⟩
abbrev newR : Region .int := ⟨"new"⟩

/-- Row `r` of a metadata vector, read as a signed integer. -/
def field (R : Region .int) (s : BlockState) (r : Nat) : ℤ := s.readMemValue .int R.cast r

/-- The cells row `r` may write: its destination segment of the stored length. -/
def footprint (s : BlockState) (r : Nat) : WriteFootprint :=
  fun a => a.1 = out ∧ ∃ j : Nat, (j : ℤ) < field lenR s r ∧ a.2 = (field newR s r).toNat + j

def Copied (s F : BlockState) (r : Nat) : Prop :=
  (∀ j : Nat, (j : ℤ) < field lenR s r →
    F.mem out ((field newR s r).toNat + j) = .real (s.readMem src ((field oldR s r).toNat + j))) ∧
  ∀ b o, ¬footprint s r (b, o) → F.mem b o = s.mem b o

/-- Starts are nonnegative on every row with a positive length (host check). -/
def StartsOk (s : BlockState) (r : Nat) : Prop :=
  0 < field lenR s r → 0 ≤ field oldR s r ∧ 0 ≤ field newR s r

private theorem loop (s s1 : BlockState) (ok : StartsOk s (s.pids 0))
    (init : Inv s (field lenR s (s.pids 0)) (field oldR s (s.pids 0)) (field newR s (s.pids 0)) 0 s1) :
    ∃ F, (match stepForRangeIntAux "i" 0 (field lenR s (s.pids 0)) 256 body s1 with
      | some s' => some s' | none => none) = some F ∧ Copied s F (s.pids 0) := by
  obtain ⟨c, t, run, done, inv⟩ := intLoop (P := Inv s (field lenR s (s.pids 0))
      (field oldR s (s.pids 0)) (field newR s (s.pids 0))) (by decide)
    (fun c t hc hP => step s t _ _ _ c hP hc (ok (lt_of_le_of_lt hP.nonneg hc)).1
      (ok (lt_of_le_of_lt hP.nonneg hc)).2) _ 0 _ rfl init
  rw [run]
  exact ⟨t, rfl, fun j hj => inv.hit j hj (by omega),
    fun b o hn => inv.frame b o fun ⟨hb, j, hj, _, ho⟩ => hn ⟨hb, j, hj, ho⟩⟩

private theorem exec_copy (s : BlockState) (ok : StartsOk s (s.pids 0)) :
    ∃ F, exec originalKernel.toAlgKernel s = some F ∧ Copied s F (s.pids 0) := by
  rw [exec, lowered]
  simp (config := {maxSteps := 20000000}) [stepStmts, stepStmt, evalOp, Tile.scalar, -Tile.scalar_eta]
  exact loop s _ ok
    { len := by simp [field, Tile.scalar, -Tile.scalar_eta]
      old := by simp [field, Tile.scalar, -Tile.scalar_eta]
      new := by simp [field, Tile.scalar, -Tile.scalar_eta]
      oo := by simp
      no := by simp
      nonneg := le_rfl
      hit := fun j _ hj => absurd hj (by omega)
      frame := fun b o _ => by simp }

/-- Destination segments of rows with positive length do not overlap (host check). -/
def Disjoint (s : BlockState) (count : Nat) : Prop :=
  ∀ p q : Fin count, p ≠ q → 0 < field lenR s p → 0 < field lenR s q →
    field newR s p + field lenR s p ≤ field newR s q ∨
    field newR s q + field lenR s q ≤ field newR s p

/-- Existence of an ordinary launch, readback of every copied element, and
preservation of every cell outside the destination segments. -/
def Result (k : ComputeKernel) (count : Nat) (s : BlockState) : Prop :=
  (∃ F, Nonempty (Kernel.GridLaunchedOrdinary k.toAlgKernel (tokenGrid count) s F)) ∧
  ∀ F, Kernel.GridLaunchedOrdinary k.toAlgKernel (tokenGrid count) s F →
    (∀ r : Fin count, ∀ j : Nat, (j : ℤ) < field lenR s r →
      F.mem out ((field newR s r).toNat + j) = .real (s.readMem src ((field oldR s r).toNat + j))) ∧
    ∀ b o, (∀ r : Fin count, ¬footprint s r (b, o)) → F.mem b o = s.mem b o

private theorem field_wg {g : Grid} (R : Region .int) (s : BlockState) (i : GridIndex g) (r : Nat) :
    field R (s.withGridIndex i) r = field R s r := rfl

private theorem grid (count : Nat) (s : BlockState) (k : ComputeKernel)
    (ok : ∀ r : Fin count, StartsOk s r) (disjoint : Disjoint s count)
    (one : ∀ i : GridIndex (tokenGrid count),
      ∃ F, exec k.toAlgKernel (s.withGridIndex i) = some F ∧ Copied s F (tokenOf i)) :
    Result k count s := by
  let frames : Kernel.GridFrames k.toAlgKernel (tokenGrid count) s := fun i =>
    { final := (one i).choose
      writes := footprint s (tokenOf i)
      h_exec := (one i).choose_spec.1
      h_writeWithin := fun b o hn => ((one i).choose_spec.2.2 b o hn).symm }
  have unique : ∀ (p q : Fin count) a, footprint s p a → footprint s q a → p = q := by
    rintro p q a ⟨-, j, hj, hp⟩ ⟨-, j', hj', hq⟩
    by_contra hne
    have := disjoint p q hne (by omega) (by omega)
    have := ok p (by omega)
    have := ok q (by omega)
    omega
  have disj : Kernel.GridWritesDisjoint frames :=
    fun _ _ h a hi hj => h (tokenOf_inj (unique _ _ a hi hj))
  refine ⟨⟨_, ⟨⟨frames, disj, rfl⟩⟩⟩, fun F launch => ?_⟩
  have atFrame (i : GridIndex (tokenGrid count)) :
      Copied s (launch.frames i).final (tokenOf i) := by
    obtain ⟨f, hf, h⟩ := one i
    rw [Option.some.inj ((launch.frames i).h_exec.symm.trans hf)]
    exact h
  constructor
  · intro n j hj
    let i := (gridEquiv count).symm n
    have ti : tokenOf i = n := (gridEquiv count).apply_symm_apply n
    let o := (field newR s n).toNat + j
    have hit := (atFrame i).1 j (by rw [ti]; exact hj)
    simp only [ti] at hit
    rw [← hit]
    by_cases hw : (launch.frames i).writes (out, o)
    · exact launch.observeOrdinaryCell i _ _ hw
    have init := Kernel.execFrame_mem_eq_initial_of_not_writes i (launch.frames i) _ _ hw
    by_cases hs : Kernel.GridWriteFootprint launch.frames (out, o)
    · obtain ⟨q, hq⟩ := hs
      rw [launch.observeOrdinaryCell q _ _ hq, (atFrame q).2 _ _ ?_, init]
      intro hq'
      have ht := unique (tokenOf q) n _ hq' ⟨rfl, j, hj, rfl⟩
      exact hw (tokenOf_inj (ht.trans ti.symm) ▸ hq)
    · exact (launch.observeUnwrittenCell _ _ hs).trans init.symm
  · intro b o hn
    by_cases hs : Kernel.GridWriteFootprint launch.frames (b, o)
    · obtain ⟨q, hq⟩ := hs
      exact (launch.observeOrdinaryCell q _ _ hq).trans ((atFrame q).2 b o (hn _))
    · exact launch.observeUnwrittenCell _ _ hs

/-- UNSIGNED (#2686). Every ordinary launch of the repaired source over `count`
programs copies each positive-length segment, element by element, from its old
start to its new start, and leaves every other cell unchanged. Named premises:
nonnegative starts on rows with positive length, and disjoint destination
segments; both are host checks in the wrapper. -/
theorem copy_correct (count : Nat) (s : BlockState)
    (ok : ∀ r : Fin count, StartsOk s r) (disjoint : Disjoint s count) :
    Result originalKernel count s := by
  refine grid count s _ ok disjoint fun i => ?_
  have h := exec_copy (s.withGridIndex i) (by simpa only [StartsOk, field_wg, withGridIndex_pids_zero] using ok (tokenOf i))
  simpa only [Copied, footprint, field_wg, withGridIndex_pids_zero, withGridIndex_readMem,
    BlockState.withGridIndex_mem] using h

#axiomsClean copy_correct

namespace Witness

/-- Row 0 copies 300 elements from 0 to 5: one full block and a partial block of
44. Row 1 copies 2 elements from 0 to 0. -/
private noncomputable def initial : BlockState :=
  { mem := fun b o =>
      if b = lenR.cast then MemCell.of .int (if o = 0 then 300 else 2)
      else if b = oldR.cast then MemCell.of .int 0
      else if b = newR.cast then MemCell.of .int (if o = 0 then 5 else 0)
      else if b = src then MemCell.real (if o = 299 then 17 else 23)
      else MemCell.real 99
    regs := fun _ _ _ => none
    pids := fun _ => 0 }

private theorem fields (r : Fin 2) :
    field lenR initial r = (if r.val = 0 then 300 else 2) ∧ field oldR initial r = 0 ∧
    field newR initial r = (if r.val = 0 then 5 else 0) := by
  fin_cases r <;> exact ⟨rfl, rfl, rfl⟩

/-- The last element of the partial second block lands at 304, the cell after
the segment keeps its sentinel, and so does the gap between the two segments. -/
theorem tail_cells :
    ∃ F, Nonempty (Kernel.GridLaunchedOrdinary originalKernel.toAlgKernel (tokenGrid 2) initial F) ∧
      F.mem out 304 = MemCell.real 17 ∧ F.mem out 1 = MemCell.real 23 ∧
      F.mem out 305 = MemCell.real 99 ∧ F.mem out 2 = MemCell.real 99 := by
  have ok : ∀ r : Fin 2, StartsOk initial r := fun r _ => by
    obtain ⟨-, h1, h2⟩ := fields r; rw [h1, h2]; split <;> omega
  have disjoint : Disjoint initial 2 := by
    intro p q hne _ _
    have hp := fields p; have hq := fields q
    rw [hp.1, hp.2.2, hq.1, hq.2.2]
    fin_cases p <;> fin_cases q <;> simp_all
  obtain ⟨⟨F, ⟨run⟩⟩, every⟩ := copy_correct 2 initial ok disjoint
  obtain ⟨hit, off⟩ := every F run
  have h0 := hit 0 299 (by rw [(fields 0).1]; decide)
  have h1 := hit 1 1 (by rw [(fields 1).1]; decide)
  rw [(fields 0).2.2, (fields 0).2.1] at h0
  rw [(fields 1).2.2, (fields 1).2.1] at h1
  refine ⟨F, ⟨run⟩, h0.trans rfl, h1.trans rfl, (off _ _ ?_).trans rfl, (off _ _ ?_).trans rfl⟩ <;>
  · rintro r ⟨-, j, hj, he⟩
    have hr := fields r
    rw [hr.1] at hj; rw [hr.2.2] at he
    fin_cases r <;> simp at hj he <;> omega

end Witness

end VeriTile.Bench.Repairs.VarLenCopy.Structural
