import bench.equiv.examples.StructuralAttn2
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.tritonbench_g.token_attn_llama2.Kernels
import bench.tritonbench_g.flash_attn.Kernels

/-! # Structural attention Triton proofs (#2693, coordinator batch 4)

Structural parts only; no floating-point value is claimed. Floating-point
payloads stay opaque. The final floating-point value waits for upstream.

Rows `token_attn_llama2` and `flash_attn`, on the quoted original kernels:
`typedKernel .fp32` (the row's `source`; the wrapper accepts FP32 only) and
`bodyKernel` (the row's `kernel p` with symbolic block sizes). The local
`token_attn_llama2` copy differs from the pin only in the storage-type
parameter; its Triton body is the pinned text.

* `token_attn_llama2` stores inside the loop `for start_mark in range(0,
  block_mask, 1)`. The general loop-store frame lemmas below (`frame_forLoop`,
  `frame_forRange`, `frame_forRangeDyn`, `frame_forRangeInt`) lift a body
  invariant and a body write frame to the whole loop, for any number of
  iterations. The store's lane mask `offs_n_new < cur_batch_end_index` is
  carried into the footprint: lane `j` of block `n` is written only when
  `n * BLOCK_N + j` is below the loaded length `B_Seqlen[b]`.
* `flash_attn` has a masked pointer store into `L` and a block-pointer store
  into `O` with `boundary_check=(0,)`. The boundary check is carried into the
  `O` footprint as a conjunct: row `m * BLOCK_M + r` is written only when it is
  below `SEQLEN`.

The proofs reuse the batch 2 method (`StructuralAttn2`): an address prefix
evaluated symbolically, kept middles checked by `keepsStmts` (by `rfl`), and
the final stores.
-/

namespace VeriTile.Bench.Equiv.Examples.StructuralAttn4

open VeriTile.Triton VeriTile.Bench.Equiv.Examples.StructuralAttn2

/-! ### Memory frames -/

/-- `t` agrees with `s` on every memory cell outside `F`. -/
def MemFrame (F : WriteFootprint) (s t : BlockState) : Prop :=
  ∀ r o, ¬ F (r, o) → t.mem r o = s.mem r o

theorem MemFrame.refl (F : WriteFootprint) (s : BlockState) : MemFrame F s s :=
  fun _ _ _ => rfl

theorem MemFrame.trans {F : WriteFootprint} {a b c : BlockState}
    (h₁ : MemFrame F a b) (h₂ : MemFrame F b c) : MemFrame F a c :=
  fun r o h => (h₂ r o h).trans (h₁ r o h)

theorem MemFrame.of_mem {F : WriteFootprint} {s t : BlockState} (h : t.mem = s.mem) :
    MemFrame F s t :=
  fun r o _ => by rw [h]

/-! ### Loop-store frame lemmas

If every body run, started from a state satisfying `P` with the loop index
set to any value, ends in a state satisfying `P` and changes memory only
inside `F`, then every run of the whole loop does too. The body may store;
the lemmas hold for any number of iterations. -/

section LoopFrame

variable (P : BlockState → Prop) (F : WriteFootprint) {body : List Stmt}

theorem frame_forLoopAux {idx : RegName} {n : Nat}
    (hbody : ∀ (cur : Nat) (s t : BlockState), P s →
      stepStmts body (s.setReg idx .nat [] (Tile.scalar cur)) = some t → P t ∧ MemFrame F s t) :
    ∀ (start : Nat) (s t : BlockState), P s →
      stepForLoopAux idx start n body s = some t → P t ∧ MemFrame F s t := by
  intro start s t hs h
  by_cases hlt : start < n
  · rw [stepForLoopAux.step_lt hlt] at h
    cases hb : stepStmts body (s.setReg idx .nat [] (Tile.scalar start)) with
    | none => simp [hb] at h
    | some u =>
      simp only [hb, Option.bind_some] at h
      obtain ⟨hu, fu⟩ := hbody start s u hs hb
      obtain ⟨ht, ft⟩ := frame_forLoopAux hbody (start + 1) u t hu h
      exact ⟨ht, fu.trans ft⟩
  · rw [stepForLoopAux.step_ge (by omega)] at h
    cases h
    exact ⟨hs, MemFrame.refl F s⟩
termination_by start => n - start

theorem frame_forRangeAux {idx : RegName} {stop step : Nat}
    (hbody : ∀ (cur : Nat) (s t : BlockState), P s →
      stepStmts body (s.setReg idx .nat [] (Tile.scalar cur)) = some t → P t ∧ MemFrame F s t) :
    ∀ (cur : Nat) (s t : BlockState), P s →
      stepForRangeAux idx cur stop step body s = some t → P t ∧ MemFrame F s t := by
  intro cur s t hs h
  by_cases hz : step = 0
  · subst hz
    simp at h
  · by_cases hlt : cur < stop
    · rw [stepForRangeAux.step_lt hz hlt] at h
      cases hb : stepStmts body (s.setReg idx .nat [] (Tile.scalar cur)) with
      | none => simp [hb] at h
      | some u =>
        simp only [hb, Option.bind_some] at h
        obtain ⟨hu, fu⟩ := hbody cur s u hs hb
        obtain ⟨ht, ft⟩ := frame_forRangeAux hbody (cur + step) u t hu h
        exact ⟨ht, fu.trans ft⟩
    · rw [stepForRangeAux.step_ge hz (by omega)] at h
      cases h
      exact ⟨hs, MemFrame.refl F s⟩
termination_by cur => stop - cur

theorem frame_forRangeIntAux {idx : RegName} {stop : Int} {step : Nat}
    (hbody : ∀ (cur : Int) (s t : BlockState), P s →
      stepStmts body (s.setReg idx .int [] (Tile.scalar cur)) = some t → P t ∧ MemFrame F s t) :
    ∀ (cur : Int) (s t : BlockState), P s →
      stepForRangeIntAux idx cur stop step body s = some t → P t ∧ MemFrame F s t := by
  intro cur s t hs h
  by_cases hz : step = 0
  · subst hz
    simp at h
  · by_cases hlt : cur < stop
    · rw [stepForRangeIntAux.step_lt hz hlt] at h
      cases hb : stepStmts body (s.setReg idx .int [] (Tile.scalar cur)) with
      | none => simp [hb] at h
      | some u =>
        simp only [hb, Option.bind_some] at h
        obtain ⟨hu, fu⟩ := hbody cur s u hs hb
        obtain ⟨ht, ft⟩ := frame_forRangeIntAux hbody (cur + step) u t hu h
        exact ⟨ht, fu.trans ft⟩
    · rw [stepForRangeIntAux.step_ge hz (by omega)] at h
      cases h
      exact ⟨hs, MemFrame.refl F s⟩
termination_by cur => (stop - cur).toNat

/-- Loop-store frame for `for idx in range(n)` with a static trip count. -/
theorem frame_forLoop {idx : RegName} {n : Nat}
    (hbody : ∀ (cur : Nat) (s t : BlockState), P s →
      stepStmts body (s.setReg idx .nat [] (Tile.scalar cur)) = some t → P t ∧ MemFrame F s t)
    {s t : BlockState} (hs : P s) (h : stepStmt (.forLoop idx n body) s = some t) :
    P t ∧ MemFrame F s t := by
  rw [stepForLoopAux.forLoop_unfold] at h
  exact frame_forLoopAux P F hbody 0 s t hs h

/-- Loop-store frame for a static `range(start, stop, step)`. -/
theorem frame_forRange {idx : RegName} {a z c : Nat}
    (hbody : ∀ (cur : Nat) (s t : BlockState), P s →
      stepStmts body (s.setReg idx .nat [] (Tile.scalar cur)) = some t → P t ∧ MemFrame F s t)
    {s t : BlockState} (hs : P s) (h : stepStmt (.forRange idx a z c body) s = some t) :
    P t ∧ MemFrame F s t := by
  rw [stepForRangeAux.forRange_unfold] at h
  exact frame_forRangeAux P F hbody a s t hs h

/-- Loop-store frame for a natural `range(start, stop, step)` with runtime bounds. -/
theorem frame_forRangeDyn {idx : RegName} {a z c : Op .nat []}
    (hbody : ∀ (cur : Nat) (s t : BlockState), P s →
      stepStmts body (s.setReg idx .nat [] (Tile.scalar cur)) = some t → P t ∧ MemFrame F s t)
    {s t : BlockState} (hs : P s) (h : stepStmt (.forRangeDyn idx a z c body) s = some t) :
    P t ∧ MemFrame F s t := by
  rw [stepForRangeAux.forRangeDyn_unfold] at h
  cases ha : evalOp a s <;> cases hz : evalOp z s <;> cases hc : evalOp c s <;>
    simp [ha, hz, hc] at h
  exact frame_forRangeAux P F hbody _ s t hs h

/-- Loop-store frame for a signed `range(start, stop, step)` with runtime bounds. -/
theorem frame_forRangeInt {idx : RegName} {a z : Op .int []} {c : Op .nat []}
    (hbody : ∀ (cur : Int) (s t : BlockState), P s →
      stepStmts body (s.setReg idx .int [] (Tile.scalar cur)) = some t → P t ∧ MemFrame F s t)
    {s t : BlockState} (hs : P s) (h : stepStmt (.forRangeInt idx a z c body) s = some t) :
    P t ∧ MemFrame F s t := by
  rw [stepForRangeIntAux.forRangeInt_unfold] at h
  cases ha : evalOp a s <;> cases hz : evalOp z s <;> cases hc : evalOp c s <;>
    simp [ha, hz, hc] at h
  exact frame_forRangeIntAux P F hbody _ s t hs h

end LoopFrame

/-- A region store changes no register. -/
theorem store_region_regs {d : TileDType} {sh : TileShape} (r : Region d) (off : Op .nat sh)
    (v : Op d sh) (mk : MaskOpt d sh) {s t : BlockState}
    (h : stepStmt (.store d sh (.region r off) v mk) s = some t) : t.regs = s.regs := by
  cases hv : evalOp v s with
  | none => unfold stepStmt at h; simp [hv] at h
  | some vals =>
    cases ha : storeActive mk s with
    | none =>
      unfold stepStmt at h
      cases mk <;> simp_all [storeActive]
    | some act =>
      cases hp : evalOp off s with
      | none =>
        unfold stepStmt at h
        cases mk <;> simp_all [storeActive]
      | some offs =>
        have ht : t = (TileShape.allIndices sh).foldl (fun acc i =>
            if act i then acc.writeMemTyped d (Region.cast r) (offs.data i) (vals.data i)
            else acc) s := by
          unfold stepStmt at h
          cases mk <;> simp_all [storeActive] <;>
            (obtain ⟨_, h1, h2⟩ := ha; subst h2; simp_all)
        subst ht
        funext d' sh' n
        simp

/-- A pointer store changes no register. -/
theorem store_ptr_regs {d : TileDType} {sh : TileShape} (p : Op .ptr sh) (v : Op d sh)
    (mk : MaskOpt d sh) {s t : BlockState}
    (h : stepStmt (.store d sh (.ptr p) v mk) s = some t) : t.regs = s.regs := by
  cases hv : evalOp v s with
  | none => unfold stepStmt at h; simp [hv] at h
  | some vals =>
    cases ha : storeActive mk s with
    | none =>
      unfold stepStmt at h
      cases mk <;> simp_all [storeActive]
    | some act =>
      cases hp : evalOp p s with
      | none =>
        unfold stepStmt at h
        cases mk <;> simp_all [storeActive]
      | some ptrs =>
        have ht : t = (TileShape.allIndices sh).foldl (fun acc i =>
            if act i then acc.writeMemTyped d (ptrs.data i).1 (ptrs.data i).2 (vals.data i)
            else acc) s := by
          unfold stepStmt at h
          cases mk <;> simp_all [storeActive] <;>
            (obtain ⟨_, h1, h2⟩ := ha; subst h2; simp_all)
        subst ht
        funext d' sh' n
        exact BlockState.foldl_writeMemTypedAt_masked_regs d (fun i => (ptrs.data i).1)
          (fun i => (ptrs.data i).2) _ act _ s d' sh' n

/-! ### Three-dimensional grids -/

/-- Three-dimensional launch grid `(G0, G1, G2)`. -/
def grid3D (G0 G1 G2 : Nat) : Grid := ⟨[G0, G1, G2]⟩

theorem grid3D_pid_lt {G0 G1 G2 : Nat} (idx : GridIndex (grid3D G0 G1 G2)) :
    idx.toPids 0 < G0 ∧ idx.toPids 1 < G1 ∧ idx.toPids 2 < G2 := by
  refine ⟨?_, ?_, ?_⟩
  · simpa [GridIndex.toPids, grid3D, Grid.rank, Grid.dim] using
      (idx ⟨0, by simp [grid3D, Grid.rank]⟩).isLt
  · simpa [GridIndex.toPids, grid3D, Grid.rank, Grid.dim] using
      (idx ⟨1, by simp [grid3D, Grid.rank]⟩).isLt
  · simpa [GridIndex.toPids, grid3D, Grid.rank, Grid.dim] using
      (idx ⟨2, by simp [grid3D, Grid.rank]⟩).isLt

theorem grid3D_ext {G0 G1 G2 : Nat} {i j : GridIndex (grid3D G0 G1 G2)}
    (h0 : i.toPids 0 = j.toPids 0) (h1 : i.toPids 1 = j.toPids 1)
    (h2 : i.toPids 2 = j.toPids 2) : i = j := by
  funext ax
  apply Fin.ext
  rcases ax with ⟨a, ha⟩
  have ha' : a < 3 := by simpa [grid3D, Grid.rank] using ha
  interval_cases a
  · simpa [GridIndex.toPids, grid3D, Grid.rank] using h0
  · simpa [GridIndex.toPids, grid3D, Grid.rank] using h1
  · simpa [GridIndex.toPids, grid3D, Grid.rank] using h2

/-- The integer a program loads from cell `(r, o)`. -/
noncomputable def ldI (s : BlockState) (r : RegionName) (o : Nat) : Int := s.readMemValue .int r o

/-! ## Row `token_attn_llama2` -/

section Llama2

open VeriTile.Bench.Repairs.TokenAttnLlama2.FPValue

/-- The original FP32 kernel (`source`), lowered. -/
noncomputable abbrev llama2K (Q K : RegionName) (sc : ℝ) (BL BS BQ AO : RegionName)
    (mx slb sls sqb sqh sqd skb skh skd soh sos kv BD BN : Nat) : Kernel :=
  (typedKernel .fp32 Q K sc BL BS BQ AO mx slb sls sqb sqh sqd skb skh skd soh sos kv BD BN).toAlgKernel

/-- The eleven address statements before `block_stard_index`. -/
def llama2Pre (BS BQ : RegionName) (mx sqb sqh sqd kv BD BN : Nat) : List Stmt :=
  [.assign .nat [] "cur_batch" (Op.programId 0), .assign .nat [] "cur_head" (Op.programId 1),
   .assign .nat [] "start_n" (Op.programId 2),
   .assign .nat [] "cur_kv_head" (Op.floorDiv .nat .nil (Op.ref .nat [] "cur_head")
     ((Op.ne .nat .nil (Op.constNat kv) (Op.constNat 0)).natRequire (Op.constNat kv))),
   .assign .nat [BD] "offs_d" (Op.arange BD),
   .assign .int [] "cur_batch_seq_len"
     (Op.load .int (.region (Region.cast BQ) (Op.ref .nat [] "cur_batch")) .none),
   .assign .int [] "cur_batch_in_all_start_index"
     (Op.load .int (.region (Region.cast BS) (Op.ref .nat [] "cur_batch")) .none),
   .assign .int [] "cur_batch_start_index"
     (Op.sub .int .nil (Op.constNat mx).castNatToInt (Op.ref .int [] "cur_batch_seq_len")),
   .assign .nat [] "cur_batch_end_index" (Op.constNat mx),
   .assign .nat [BD] "off_q" (Op.add .nat .scalarL
     (Op.add .nat .nil (Op.mul .nat .nil (Op.ref .nat [] "cur_batch") (Op.constNat sqb))
       (Op.mul .nat .nil (Op.ref .nat [] "cur_head") (Op.constNat sqh)))
     (Op.mul .nat .scalarR (Op.ref .nat [BD] "offs_d") (Op.constNat sqd))),
   .assign .nat [BN] "offs_n" (Op.add .nat .scalarL
     (Op.mul .nat .nil (Op.ref .nat [] "start_n") (Op.constNat BN)) (Op.arange BN))]

/-- The body of a signed `for` loop statement (empty for any other statement). -/
def forIntBody : Stmt → List Stmt
  | .forRangeInt _ _ _ _ b => b
  | _ => []

/-- The loop body's two final statements: output offsets and the masked store. -/
def llama2Tail (AO : RegionName) (soh sos BN : Nat) : List Stmt :=
  [.assign .int [BN] "off_o" (Op.add .int .scalarL
      (Op.mul .nat .nil (Op.ref .nat [] "cur_head") (Op.constNat soh)).castNatToInt
      (Op.mul .int .scalarR
        (Op.add .int .scalarL (Op.ref .int [] "cur_batch_in_all_start_index")
          (Op.ref .nat [BN] "offs_n").castNatToInt)
        (Op.constNat sos).castNatToInt)),
   .store .real [BN] (.region AO (Op.ref .int [BN] "off_o").castIntToNat)
     (Op.ref .real [BN] "att_value")
     (.mask (Op.lt .int .scalarR (Op.ref .int [BN] "offs_n_new")
       (Op.ref .nat [] "cur_batch_end_index").castNatToInt))]

/-- The kernel body: address prefix, two kept statements, and the loop. -/
theorem llama2_split (Q K : RegionName) (sc : ℝ) (BL BS BQ AO : RegionName)
    (mx slb sls sqb sqh sqd skb skh skd soh sos kv BD BN : Nat) :
    (llama2K Q K sc BL BS BQ AO mx slb sls sqb sqh sqd skb skh skd soh sos kv BD BN).body =
    llama2Pre BS BQ mx sqb sqh sqd kv BD BN ++
    (((llama2K Q K sc BL BS BQ AO mx slb sls sqb sqh sqd skb skh skd soh sos kv BD BN).body.drop 11).take 2) ++
    [.forRangeInt "start_mark" (Op.constInt 0) (Op.ref .int [] "block_mask") (Op.constNat 1)
      (forIntBody ((llama2K Q K sc BL BS BQ AO mx slb sls sqb sqh sqd skb skh skd soh sos kv BD BN).body.getD 13 default))] := rfl

/-- The loop body: the `q` load, `offs_n_new`, a kept middle and the tail. -/
theorem llama2_loop_split (Q K : RegionName) (sc : ℝ) (BL BS BQ AO : RegionName)
    (mx slb sls sqb sqh sqd skb skh skd soh sos kv BD BN : Nat) :
    forIntBody ((llama2K Q K sc BL BS BQ AO mx slb sls sqb sqh sqd skb skh skd soh sos kv BD BN).body.getD 13 default) =
    (forIntBody ((llama2K Q K sc BL BS BQ AO mx slb sls sqb sqh sqd skb skh skd soh sos kv BD BN).body.getD 13 default)).take 1 ++
    [.assign .int [BN] "offs_n_new" (Op.add .int .scalarL (Op.ref .int [] "cur_batch_start_index")
      (Op.ref .nat [BN] "offs_n").castNatToInt)] ++
    ((forIntBody ((llama2K Q K sc BL BS BQ AO mx slb sls sqb sqh sqd skb skh skd soh sos kv BD BN).body.getD 13 default)).drop 2).take 5 ++
    llama2Tail AO soh sos BN := rfl

/-- Registers the loop keeps: the store's address and mask inputs. -/
def llama2X : List RegName :=
  ["cur_head", "cur_batch_in_all_start_index", "cur_batch_start_index", "cur_batch_end_index",
   "offs_n", "offs_n_new"]

theorem llama2_keeps (Q K : RegionName) (sc : ℝ) (BL BS BQ AO : RegionName)
    (mx slb sls sqb sqh sqd skb skh skd soh sos kv BD BN : Nat) :
    keepsStmts llama2X (((llama2K Q K sc BL BS BQ AO mx slb sls sqb sqh sqd skb skh skd soh sos kv BD BN).body.drop 11).take 2) = Bool.true ∧
    keepsStmts llama2X ((forIntBody ((llama2K Q K sc BL BS BQ AO mx slb sls sqb sqh sqd skb skh skd soh sos kv BD BN).body.getD 13 default)).take 1) = Bool.true ∧
    keepsStmts llama2X (((forIntBody ((llama2K Q K sc BL BS BQ AO mx slb sls sqb sqh sqd skb skh skd soh sos kv BD BN).body.getD 13 default)).drop 2).take 5) = Bool.true :=
  ⟨rfl, rfl, rfl⟩


/-- Output footprint of program `(b, h, n)`: lanes `j < BN` of key block `n`
below the loaded length `L`, at token `S + n * BN + j` of head `h`. -/
def tl2Foot (Out : RegionName) (soh sos BN : Nat) (S L : Int) (n h : Nat) : WriteFootprint :=
  fun a => a.1 = Out ∧ ∃ j : Nat, j < BN ∧ ((n * BN + j : Nat) : Int) < L ∧
    a.2 = Int.toNat (((h * soh : Nat) : Int) + (S + ((n * BN + j : Nat) : Int)) * (sos : Int))

/-- Loop invariant: the store's address and mask inputs. -/
def llama2Inv (BN mx h n : Nat) (S L : Int) (s : BlockState) : Prop :=
  s.regs .nat [] "cur_head" = some (Tile.scalar h) ∧
  s.regs .int [] "cur_batch_in_all_start_index" = some (Tile.scalar S) ∧
  s.regs .int [] "cur_batch_start_index" = some (Tile.scalar ((mx : Int) - L)) ∧
  s.regs .nat [] "cur_batch_end_index" = some (Tile.scalar mx) ∧
  s.regs .nat [BN] "offs_n" = some (Tile.vec fun j => n * BN + (j : Nat))

theorem llama2Inv_of_keeps {BN mx h n : Nat} {S L : Int} {s t : BlockState}
    (hs : llama2Inv BN mx h n S L s) (hk : Keeps llama2X s t) : llama2Inv BN mx h n S L t := by
  have k := hk.2.2.2.2
  exact ⟨(k "cur_head" (by simp [llama2X]) _ _).trans hs.1,
    (k "cur_batch_in_all_start_index" (by simp [llama2X]) _ _).trans hs.2.1,
    (k "cur_batch_start_index" (by simp [llama2X]) _ _).trans hs.2.2.1,
    (k "cur_batch_end_index" (by simp [llama2X]) _ _).trans hs.2.2.2.1,
    (k "offs_n" (by simp [llama2X]) _ _).trans hs.2.2.2.2⟩

/-- One run of the loop body keeps the invariant and writes only `tl2Foot`. -/
theorem llama2_body {AO : RegionName} {soh sos BN mx h n : Nat} {S L : Int}
    {pre mid : List Stmt} (hk1 : keepsStmts llama2X pre = Bool.true)
    (hk2 : keepsStmts llama2X mid = Bool.true) (cur : Int) (s t : BlockState)
    (hs : llama2Inv BN mx h n S L s)
    (hrun : stepStmts (pre ++ [.assign .int [BN] "offs_n_new" (Op.add .int .scalarL
        (Op.ref .int [] "cur_batch_start_index") (Op.ref .nat [BN] "offs_n").castNatToInt)] ++
      mid ++ llama2Tail AO soh sos BN) (s.setReg "start_mark" .int [] (Tile.scalar cur)) = some t) :
    llama2Inv BN mx h n S L t ∧ MemFrame (tl2Foot AO soh sos BN S L n h) s t := by
  have k0 : Keeps llama2X s (s.setReg "start_mark" .int [] (Tile.scalar cur)) :=
    Keeps.setReg (by simp [llama2X]) _ _ _ _
  obtain ⟨u3, hu3, ht⟩ := stepStmts.append_some_iff.mp hrun
  obtain ⟨u2, hu2, h23⟩ := stepStmts.append_some_iff.mp hu3
  obtain ⟨u1, h01, h12⟩ := stepStmts.append_some_iff.mp hu2
  have k1 := k0.trans (keeps_stmts llama2X pre _ _ hk1 h01)
  obtain ⟨v, hv, rfl⟩ := assign_inv (single_run h12)
  have k2 := keeps_stmts llama2X mid _ _ hk2 h23
  have hs1 := llama2Inv_of_keeps hs k1
  obtain ⟨w4, hw4, h4⟩ := cons_inv ht
  obtain ⟨w, hw, rfl⟩ := assign_inv hw4
  have hst := single_run h4
  obtain ⟨i1, i2, i3, i4, i5⟩ := hs1
  simp [evalOp, i3, i5] at hv
  subst hv
  have kk := k2.2.2.2.2
  have j1 : u3.regs .nat [] "cur_head" = some (Tile.scalar h) := by
    rw [kk "cur_head" (by simp [llama2X])]; simpa using i1
  have j2 : u3.regs .int [] "cur_batch_in_all_start_index" = some (Tile.scalar S) := by
    rw [kk "cur_batch_in_all_start_index" (by simp [llama2X])]; simpa using i2
  have j3 : u3.regs .int [] "cur_batch_start_index" = some (Tile.scalar ((mx : Int) - L)) := by
    rw [kk "cur_batch_start_index" (by simp [llama2X])]; simpa using i3
  have j4 : u3.regs .nat [] "cur_batch_end_index" = some (Tile.scalar mx) := by
    rw [kk "cur_batch_end_index" (by simp [llama2X])]; simpa using i4
  have j5 : u3.regs .nat [BN] "offs_n" = some (Tile.vec fun j => n * BN + (j : Nat)) := by
    rw [kk "offs_n" (by simp [llama2X])]; simpa using i5
  have j6 := kk "offs_n_new" (by simp [llama2X]) .int [BN]
  simp only [BlockState.setReg_same] at j6
  simp [evalOp, j1, j2, j5] at hw
  subst hw
  have hregs := store_region_regs _ _ _ _ hst
  obtain ⟨offs, act, hoff, hact, hwr⟩ := store_region_writeWithin _ _ _ _ hst
  simp [evalOp, BlockState.setReg] at hoff
  simp [storeActive, evalOp, BlockState.setReg, j4, j6] at hact
  subst hoff hact
  refine ⟨⟨?_, ?_, ?_, ?_, ?_⟩, ?_⟩
  · rw [hregs]; simpa [BlockState.setReg] using j1
  · rw [hregs]; simpa [BlockState.setReg] using j2
  · rw [hregs]; simpa [BlockState.setReg] using j3
  · rw [hregs]; simpa [BlockState.setReg] using j4
  · rw [hregs]; simpa [BlockState.setReg] using j5
  · intro r o hno
    rw [← hwr r o ?_]
    · simp only [BlockState.setReg_mem]
      rw [k2.1]
      simp only [BlockState.setReg_mem]
      rw [k1.1]
    · rintro ⟨i, hi, he⟩
      apply hno
      simp [NumericDType.add, NumericDType.mul, ComparableDType.lt] at hi he
      obtain ⟨rfl, rfl⟩ := he
      refine ⟨rfl, i.1.val, i.1.isLt, by push_cast; linarith, by push_cast; rfl⟩

/-- The address prefix sets the loop invariant from the program ids and the
loaded start and length of batch `pid 0`. -/
theorem llama2_prefix {G0 G1 G2 : Nat} (BS BQ : RegionName) (mx sqb sqh sqd kv BD BN : Nat)
    (idx : GridIndex (grid3D G0 G1 G2)) (s s1 : BlockState)
    (h : stepStmts (llama2Pre BS BQ mx sqb sqh sqd kv BD BN) (s.withGridIndex idx) = some s1) :
    s1.mem = s.mem ∧ llama2Inv BN mx (idx.toPids 1) (idx.toPids 2)
      (ldI s (Region.cast BS) (idx.toPids 0)) (ldI s (Region.cast BQ) (idx.toPids 0)) s1 := by
  by_cases hkv : kv = 0
  · simp [llama2Pre, stepStmts, stepStmt, evalOp, hkv] at h
  simp [llama2Pre, stepStmts, stepStmt, evalOp, hkv] at h
  subst h
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> simp [BlockState.setReg, ldI] <;> try rfl

/-- Row `token_attn_llama2`: per-program write frame of the original FP32
kernel. Program `(b, h, n)` writes only lanes `j` of key block `n` with
`n * BLOCK_N + j` below the loaded length `B_Seqlen[b]`, at token
`B_Start_Loc[b] + n * BLOCK_N + j` of head `h`. The store sits inside the
`start_mark` loop; `frame_forRangeInt` lifts the body frame to the loop. -/
theorem token_attn_llama2_frame (Q K : RegionName) (sc : ℝ) (BL BS BQ AO : RegionName)
    (mx slb sls sqb sqh sqd skb skh skd soh sos kv BD BN G0 G1 G2 : Nat)
    (idx : GridIndex (grid3D G0 G1 G2)) (s t : BlockState)
    (h : exec (llama2K Q K sc BL BS BQ AO mx slb sls sqb sqh sqd skb skh skd soh sos kv BD BN)
      (s.withGridIndex idx) = some t) :
    ∀ r o, ¬ tl2Foot AO soh sos BN (ldI s BS (idx.toPids 0)) (ldI s BQ (idx.toPids 0))
      (idx.toPids 2) (idx.toPids 1) (r, o) → t.mem r o = s.mem r o := by
  unfold exec at h
  rw [llama2_split] at h
  obtain ⟨hk0, hk1, hk2⟩ := llama2_keeps Q K sc BL BS BQ AO mx slb sls sqb sqh sqd skb skh skd soh
    sos kv BD BN
  obtain ⟨s1, s2, h1, hk, h2⟩ := split_run hk0 h
  obtain ⟨hm, hinv⟩ := llama2_prefix BS BQ mx sqb sqh sqd kv BD BN idx s s1 h1
  rw [llama2_loop_split] at h2
  obtain ⟨-, hf⟩ := frame_forRangeInt _ _ (fun cur u v hu hr => llama2_body hk1 hk2 cur u v hu hr)
    (llama2Inv_of_keeps hinv hk) h2
  intro r o hno
  rw [hf r o hno, hk.1, hm]

end Llama2

/-! ### Token-attention footprints: disjointness and bounds -/

theorem tl2_addr_nat {S : Int} (hS : 0 ≤ S) (h soh q sos : Nat) :
    Int.toNat (((h * soh : Nat) : Int) + (S + (q : Int)) * (sos : Int)) =
      h * soh + (S.toNat + q) * sos := by
  obtain ⟨m, rfl⟩ := Int.eq_ofNat_of_zero_le hS
  have : ((h * soh : Nat) : Int) + ((m : Int) + (q : Int)) * (sos : Int) =
      ((h * soh + (m + q) * sos : Nat) : Int) := by push_cast; ring
  rw [this, Int.toNat_natCast, Int.toNat_natCast]

/-- Footprints of programs `(b, h, n)` and `(b', h', n')` share a cell only if
the programs agree, provided starts are nonnegative, every token range ends by
`T`, and distinct batches own disjoint token ranges. -/
theorem tl2Foot_disjoint {Out : RegionName} {soh sos BN T : Nat} (hsd : 0 < sos)
    (hdh : T * sos ≤ soh) {b b' h h' n n' : Nat} {S L S' L' : Int}
    (hS : 0 ≤ S) (hS' : 0 ≤ S') (hT : S + L ≤ T) (hT' : S' + L' ≤ T)
    (hsep : b ≠ b' → ∀ p : Int, S ≤ p → p < S + L → S' ≤ p → p < S' + L' → False)
    (hSb : b = b' → S = S') {a : MemCellAddr}
    (h1 : tl2Foot Out soh sos BN S L n h a) (h2 : tl2Foot Out soh sos BN S' L' n' h' a) :
    b = b' ∧ h = h' ∧ n = n' := by
  obtain ⟨-, j, hj, hl, ha⟩ := h1
  obtain ⟨-, j', hj', hl', ha'⟩ := h2
  rw [tl2_addr_nat hS] at ha
  rw [tl2_addr_nat hS'] at ha'
  have hp : S.toNat + (n * BN + j) < T := by
    have : ((S.toNat + (n * BN + j) : Nat) : Int) < T := by push_cast; omega
    exact_mod_cast this
  have hp' : S'.toNat + (n' * BN + j') < T := by
    have : ((S'.toNat + (n' * BN + j') : Nat) : Int) < T := by push_cast; omega
    exact_mod_cast this
  have e : 0 * (1 * soh) + h * soh + (S.toNat + (n * BN + j)) * sos =
      0 * (1 * soh) + h' * soh + (S'.toNat + (n' * BN + j')) * sos := by
    simp only [Nat.zero_mul, Nat.zero_add]; exact ha.symm.trans ha'
  obtain ⟨-, rfl, hq⟩ := strided_inj (G1 := h + h' + 1) (b := 0) (b' := 0) (h := h) (h' := h') hsd hdh
    (Nat.le_refl _) (by omega) hp (by omega) hp' (by simpa using e)
  by_cases hb : b = b'
  · subst hb
    have := hSb rfl
    subst this
    exact ⟨rfl, rfl, (mr_inj hj hj' (by omega)).1⟩
  · have eS := Int.toNat_of_nonneg hS
    have eS' := Int.toNat_of_nonneg hS'
    have hq2 : ((S.toNat : Nat) : Int) + ((n * BN + j : Nat) : Int) =
        ((S'.toNat : Nat) : Int) + ((n' * BN + j' : Nat) : Int) := by exact_mod_cast hq
    have q0 : (0 : Int) ≤ ((n * BN + j : Nat) : Int) := Int.natCast_nonneg _
    have q0' : (0 : Int) ≤ ((n' * BN + j' : Nat) : Int) := Int.natCast_nonneg _
    generalize ((n * BN + j : Nat) : Int) = q at hl hq2 q0
    generalize ((n' * BN + j' : Nat) : Int) = q' at hl' hq2 q0'
    exact (hsep hb (S + q) (by omega) (by omega) (by omega) (by omega)).elim

theorem tl2Foot_inBounds {Out : RegionName} {soh sos BN T G1 : Nat} (hsd : 0 < sos)
    (hdh : T * sos ≤ soh) {h n : Nat} {S L : Int} (hH : h < G1) (hS : 0 ≤ S) (hT : S + L ≤ T)
    {a : MemCellAddr} (ha : tl2Foot Out soh sos BN S L n h a) : a.1 = Out ∧ a.2 < G1 * soh := by
  obtain ⟨h1, j, hj, hl, ha⟩ := ha
  rw [tl2_addr_nat hS] at ha
  have hp : S.toNat + (n * BN + j) < T := by
    have : ((S.toNat + (n * BN + j) : Nat) : Int) < T := by push_cast; omega
    exact_mod_cast this
  refine ⟨h1, ?_⟩
  rw [ha]
  have := strided_lt (b := 0) (G0 := 1) hsd hdh (Nat.le_refl (G1 * soh)) Nat.zero_lt_one hH hp
  simpa using this

/-- Row `token_attn_llama2`: write frame, in-bounds writes, write-disjointness
and the whole-grid lift on the `(G0, G1, G2)` grid. Premises: `0 < sos`,
`T * sos ≤ soh` (the wrapper's `Att_Out[heads, T]` has strides `(T, 1)`);
every loaded start `B_Start_Loc[b]` is nonnegative and `B_Start_Loc[b] +
B_Seqlen[b] ≤ T`; distinct batches own disjoint token ranges. The wrapper
checks all of these before launch. Structural only; no floating-point value is
claimed. -/
theorem token_attn_llama2_structural (Q K : RegionName) (sc : ℝ) (BL BS BQ AO : RegionName)
    (mx slb sls sqb sqh sqd skb skh skd soh sos kv BD BN G0 G1 G2 T : Nat) (s : BlockState)
    (hsd : 0 < sos) (hdh : T * sos ≤ soh)
    (hS : ∀ b < G0, 0 ≤ ldI s BS b) (hT : ∀ b < G0, ldI s BS b + ldI s BQ b ≤ T)
    (hsep : ∀ b b', b < G0 → b' < G0 → b ≠ b' → ∀ p : Int,
      ldI s BS b ≤ p → p < ldI s BS b + ldI s BQ b →
      ldI s BS b' ≤ p → p < ldI s BS b' + ldI s BQ b' → False) :
    let k := llama2K Q K sc BL BS BQ AO mx slb sls sqb sqh sqd skb skh skd soh sos kv BD BN
    let Foot := fun idx : GridIndex (grid3D G0 G1 G2) =>
      tl2Foot AO soh sos BN (ldI s BS (idx.toPids 0)) (ldI s BQ (idx.toPids 0))
        (idx.toPids 2) (idx.toPids 1)
    (∀ i j : GridIndex (grid3D G0 G1 G2), i ≠ j → ∀ a, Foot i a → Foot j a → False) ∧
    (∀ idx a, Foot idx a → a.1 = AO ∧ a.2 < G1 * soh) ∧
    (∀ F, Kernel.GridLaunchedOrdinary k (grid3D G0 G1 G2) s F →
      ∀ r o, (∀ idx, ¬ Foot idx (r, o)) → F.mem r o = s.mem r o) ∧
    ((∀ idx : GridIndex (grid3D G0 G1 G2), ∃ t, exec k (s.withGridIndex idx) = some t) →
      ∃ F, ∃ hL : Kernel.GridLaunchedOrdinary k (grid3D G0 G1 G2) s F,
        ∀ idx, (hL.frames idx).writes = Foot idx) := by
  intro k Foot
  have hP := fun idx => token_attn_llama2_frame Q K sc BL BS BQ AO mx slb sls sqb sqh sqd skb skh
    skd soh sos kv BD BN G0 G1 G2 idx s
  have hD : ∀ i j : GridIndex (grid3D G0 G1 G2), i ≠ j → ∀ a, Foot i a → Foot j a → False := by
    intro i j hij a h1 h2
    obtain ⟨i0, -, -⟩ := grid3D_pid_lt i
    obtain ⟨j0, -, -⟩ := grid3D_pid_lt j
    obtain ⟨e0, e1, e2⟩ := tl2Foot_disjoint hsd hdh (hS _ i0) (hS _ j0) (hT _ i0) (hT _ j0)
      (fun hb p => hsep _ _ i0 j0 hb p) (fun hb => by rw [hb]) h1 h2
    exact hij (grid3D_ext e0 e1 e2)
  refine ⟨hD, fun idx a ha => ?_, fun _ hL => launch_frame Foot hP hL, launch_of_runs Foot hP hD⟩
  obtain ⟨i0, i1, -⟩ := grid3D_pid_lt idx
  exact tl2Foot_inBounds hsd hdh i1 (hS _ i0) (hT _ i0) ha

/-! ## Row `flash_attn` -/

section FlashAttn

open VeriTile.Bench.Repairs.FlashAttn.ActualSource

/-- The original kernel (`bodyKernel`; `kernel p` fixes `BLOCK_M = 128`,
`BLOCK_N = 64` and the region names), lowered. -/
noncomputable abbrev faK (Q K V L O : RegionName)
    (sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN : Nat)
    (IC : Bool) : Kernel :=
  (bodyKernel Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN
    BM DIM BN IC).toAlgKernel

/-- The eight index statements of `flash_attn`. -/
def faPre (sqb sqh skb skh svb svh sob soh HEAD : Nat) : List Stmt :=
  [.assign .nat [] "start_m" (Op.programId 0), .assign .nat [] "off_bs_head" (Op.programId 1),
   .assign .nat [] "off_bs" (Op.floorDiv .nat .nil (Op.ref .nat [] "off_bs_head")
     ((Op.ne .nat .nil (Op.constNat HEAD) (Op.constNat 0)).natRequire (Op.constNat HEAD))),
   .assign .nat [] "off_head" (Op.mod .nat .nil (Op.ref .nat [] "off_bs_head")
     ((Op.ne .nat .nil (Op.constNat HEAD) (Op.constNat 0)).natRequire (Op.constNat HEAD))),
   .assign .nat [] "q_base_offset" (Op.add .nat .nil
     (Op.mul .nat .nil (Op.ref .nat [] "off_bs") (Op.constNat sqb))
     (Op.mul .nat .nil (Op.ref .nat [] "off_head") (Op.constNat sqh))),
   .assign .nat [] "k_base_offset" (Op.add .nat .nil
     (Op.mul .nat .nil (Op.ref .nat [] "off_bs") (Op.constNat skb))
     (Op.mul .nat .nil (Op.ref .nat [] "off_head") (Op.constNat skh))),
   .assign .nat [] "v_base_offset" (Op.add .nat .nil
     (Op.mul .nat .nil (Op.ref .nat [] "off_bs") (Op.constNat svb))
     (Op.mul .nat .nil (Op.ref .nat [] "off_head") (Op.constNat svh))),
   .assign .nat [] "o_base_offset" (Op.add .nat .nil
     (Op.mul .nat .nil (Op.ref .nat [] "off_bs") (Op.constNat sob))
     (Op.mul .nat .nil (Op.ref .nat [] "off_head") (Op.constNat soh)))]

/-- `off_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)`. -/
def faOffM (BM : Nat) : Stmt :=
  .assign .nat [BM] "off_m" (Op.add .nat .scalarL
    (Op.mul .nat .nil (Op.ref .nat [] "start_m") (Op.constNat BM)) (Op.arange BM))

/-- The four final statements: the masked `L` store and the checked `O`
block-pointer store. -/
def faTail (L O : RegionName) (sos sod SEQLEN BM DIM : Nat) (vL : Op .real [BM])
    (vO : Op .real [BM, DIM]) : List Stmt :=
  [.assign .ptr [BM] "l_ptr" (Op.ptrAdd .scalarL (Op.ptrBase L)
     (Op.add .nat .scalarL (Op.mul .nat .nil (Op.ref .nat [] "off_bs_head") (Op.constNat SEQLEN))
       (Op.ref .nat [BM] "off_m"))),
   .store .real [BM] (.ptr (Op.ref .ptr [BM] "l_ptr")) vL
     (.mask (Op.lt .nat .scalarR (Op.ref .nat [BM] "off_m") (Op.constNat SEQLEN))),
   .assign .blockPtr [BM, DIM] "O_block_ptr"
     (Op.makeBlockPtrDynOffsets O (Op.ref .nat [] "o_base_offset") [SEQLEN, DIM] [BM, DIM] [sos, sod]
       [Op.mul .nat .nil (Op.ref .nat [] "start_m") (Op.constNat BM), Op.constNat 0]),
   .store .real [BM, DIM] (.blockPtr (Op.ref .blockPtr [BM, DIM] "O_block_ptr") [0]) vO .none]

theorem fa_split (Q K V L O : RegionName)
    (sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN : Nat)
    (IC : Bool) :
    ∃ (vL : Op .real [BM]) (vO : Op .real [BM, DIM]),
      (faK Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN
        BM DIM BN IC).body =
      faPre sqb sqh skb skh svb svh sob soh HEAD ++
      (((faK Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN
        BM DIM BN IC).body.drop 8).take 3) ++
      [faOffM BM] ++
      ((((faK Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN
        BM DIM BN IC).body.drop 12).take 11) ++ faTail L O sos sod SEQLEN BM DIM vL vO) :=
  ⟨_, _, rfl⟩

/-- Registers the kept statements must not write. -/
def faX : List RegName := ["start_m", "off_bs_head", "o_base_offset", "off_m"]

theorem fa_keeps (Q K V L O : RegionName)
    (sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN : Nat)
    (IC : Bool) :
    keepsStmts faX (((faK Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod
      BS HEAD SEQLEN BM DIM BN IC).body.drop 8).take 3) = Bool.true ∧
    keepsStmts faX (((faK Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod
      BS HEAD SEQLEN BM DIM BN IC).body.drop 12).take 11) = Bool.true :=
  ⟨rfl, rfl⟩

/-- Output footprint of program `(m, bh)`: rows `r < BM` of query block `m`
below `SEQLEN` in `L` (offset `bh * SEQLEN + m * BM + r`), and the same rows,
lanes `c < DIM`, in `O` at batch `bh / HEAD`, head `bh % HEAD`. The row bound
`m * BM + r < SEQLEN` is the `L` store's mask and the `O` store's
`boundary_check=(0,)`. -/
def faFoot (L O : RegionName) (sob soh sos sod HEAD SEQLEN BM DIM m bh : Nat) : WriteFootprint :=
  fun a => (a.1 = L ∧ ∃ r, r < BM ∧ m * BM + r < SEQLEN ∧ a.2 = bh * SEQLEN + (m * BM + r)) ∨
    (a.1 = O ∧ ∃ r c, r < BM ∧ c < DIM ∧ m * BM + r < SEQLEN ∧
      a.2 = bh / HEAD * sob + bh % HEAD * soh + (m * BM + r) * sos + c * sod)

theorem fa_prefix {G0 G1 G2 : Nat} (sqb sqh skb skh svb svh sob soh HEAD : Nat)
    (idx : GridIndex (grid3D G0 G1 G2)) (s s1 : BlockState)
    (h : stepStmts (faPre sqb sqh skb skh svb svh sob soh HEAD) (s.withGridIndex idx) = some s1) :
    s1.mem = s.mem ∧
    s1.regs .nat [] "start_m" = some (Tile.scalar (idx.toPids 0)) ∧
    s1.regs .nat [] "off_bs_head" = some (Tile.scalar (idx.toPids 1)) ∧
    s1.regs .nat [] "o_base_offset" =
      some (Tile.scalar (idx.toPids 1 / HEAD * sob + idx.toPids 1 % HEAD * soh)) := by
  by_cases hH : HEAD = 0
  · simp [faPre, stepStmts, stepStmt, evalOp, hH] at h
  simp [faPre, stepStmts, stepStmt, evalOp, hH] at h
  subst h
  refine ⟨?_, ?_, ?_, ?_⟩ <;> simp [BlockState.setReg] <;> try rfl

/-- `boundary_check=(0,)` on a row-offset 2D block pointer checks only the row. -/
theorem inBounds_2d_row_offset_axis0 (region : RegionName)
    (base rows cols BT BS strideT strideS rowOff i j : Nat) :
    BlockPtr.inBounds
      { region := region, baseOffset := base, parentShape := [rows, cols],
        blockShape := [BT, BS], strides := [strideT, strideS], offsets := [rowOff, 0] }
      [i, j] [0] = decide (rowOff + i < rows) := by
  simp [BlockPtr.inBounds]
  rfl

/-- The four tail statements write only `faFoot`. -/
theorem fa_tail_frame {L O : RegionName} {sob soh sos sod HEAD SEQLEN BM DIM m bh : Nat}
    (vL : Op .real [BM]) (vO : Op .real [BM, DIM]) (s s4 t : BlockState)
    (hm : s4.regs .nat [] "start_m" = some (Tile.scalar m))
    (hb : s4.regs .nat [] "off_bs_head" = some (Tile.scalar bh))
    (ho : s4.regs .nat [] "o_base_offset" =
      some (Tile.scalar (bh / HEAD * sob + bh % HEAD * soh)))
    (hr : s4.regs .nat [BM] "off_m" = some (Tile.vec fun r => m * BM + (r : Nat)))
    (hmem : s4.mem = s.mem)
    (h : stepStmts (faTail L O sos sod SEQLEN BM DIM vL vO) s4 = some t) :
    MemFrame (faFoot L O sob soh sos sod HEAD SEQLEN BM DIM m bh) s t := by
  obtain ⟨u1, hu1, h1⟩ := cons_inv h
  obtain ⟨v1, hv1, rfl⟩ := assign_inv hu1
  obtain ⟨u2, hu2, h2⟩ := cons_inv h1
  obtain ⟨u3, hu3, h3⟩ := cons_inv h2
  obtain ⟨v3, hv3, rfl⟩ := assign_inv hu3
  have hst := single_run h3
  have hreg2 := store_ptr_regs _ _ _ hu2
  obtain ⟨ptrs, act, hp, hact, hw2⟩ := store_ptr_writeWithin _ _ _ hu2
  simp [evalOp, hb, hr] at hv1
  subst hv1
  simp [BlockState.setReg] at hp
  subst hp
  simp [storeActive, BlockState.setReg, hr] at hact
  subst hact
  have hm2 : u2.regs .nat [] "start_m" = some (Tile.scalar m) := by
    rw [hreg2]; simpa [BlockState.setReg] using hm
  have ho2 : u2.regs .nat [] "o_base_offset" =
      some (Tile.scalar (bh / HEAD * sob + bh % HEAD * soh)) := by
    rw [hreg2]; simpa [BlockState.setReg] using ho
  simp [evalOp, hm2, ho2] at hv3
  subst hv3
  have hw3 := stepStmt_store_writeWithin (P := fun a => a.1 = O ∧ ∃ r c, r < BM ∧ c < DIM ∧
      m * BM + r < SEQLEN ∧ a.2 = bh / HEAD * sob + bh % HEAD * soh + (m * BM + r) * sos + c * sod)
    hst (by
      intro ptrs hptrs i hin
      simp [BlockState.setReg] at hptrs
      subst hptrs
      simp [TileShape.indexToList, NumericDType.mul, inBounds_2d_row_offset_axis0] at hin ⊢
      exact ⟨i.1.val, i.1.isLt, i.2.1.val, i.2.1.isLt, hin, rfl⟩)
  intro r o hno
  rw [← hw3 r o (fun h => hno (Or.inr h)), BlockState.setReg_mem, ← hw2 r o ?_,
    BlockState.setReg_mem, hmem]
  rintro ⟨i, hi, he⟩
  apply hno
  left
  simp [Tile.ptrAdd, Tile.bop, NumericDType.add, NumericDType.mul, ComparableDType.lt] at hi he
  obtain ⟨rfl, rfl⟩ := he
  exact ⟨rfl, i.1.val, i.1.isLt, hi, rfl⟩

/-- Row `flash_attn`: per-program write frame of the original kernel. Program
`(m, bh, 0)` writes only `faFoot … m bh`: the `L` rows its mask keeps and the
`O` rows its `boundary_check=(0,)` keeps. -/
theorem flash_attn_frame (Q K V L O : RegionName)
    (sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN : Nat)
    (IC : Bool) {G0 G1 G2 : Nat} (idx : GridIndex (grid3D G0 G1 G2)) (s t : BlockState)
    (h : exec (faK Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD
      SEQLEN BM DIM BN IC) (s.withGridIndex idx) = some t) :
    ∀ r o, ¬ faFoot L O sob soh sos sod HEAD SEQLEN BM DIM (idx.toPids 0) (idx.toPids 1) (r, o) →
      t.mem r o = s.mem r o := by
  obtain ⟨vL, vO, hsplit⟩ := fa_split Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob
    soh sos sod BS HEAD SEQLEN BM DIM BN IC
  obtain ⟨k1, k2⟩ := fa_keeps Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos
    sod BS HEAD SEQLEN BM DIM BN IC
  unfold exec at h
  rw [hsplit] at h
  obtain ⟨u, hu, ht⟩ := stepStmts.append_some_iff.mp h
  obtain ⟨s1, s2, h1, kk1, h2⟩ := split_run k1 hu
  obtain ⟨s3, h3, h4⟩ := stepStmts.append_some_iff.mp ht
  have kk2 := keeps_stmts faX _ u s3 k2 h3
  obtain ⟨hm1, hs1, hb1, ho1⟩ := fa_prefix sqb sqh skb skh svb svh sob soh HEAD idx s s1 h1
  obtain ⟨v, hv, rfl⟩ := assign_inv h2
  have q := kk1.2.2.2.2
  have hs2 : s2.regs .nat [] "start_m" = some (Tile.scalar (idx.toPids 0)) :=
    (q "start_m" (by simp [faX]) _ _).trans hs1
  have hb2 : s2.regs .nat [] "off_bs_head" = some (Tile.scalar (idx.toPids 1)) :=
    (q "off_bs_head" (by simp [faX]) _ _).trans hb1
  have ho2 := (q "o_base_offset" (by simp [faX]) .nat []).trans ho1
  simp [hs2] at hv
  subst hv
  have k := kk2.2.2.2.2
  have hs3 := (k "start_m" (by simp [faX]) .nat []).trans
    ((BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)).trans hs2)
  have hb3 := (k "off_bs_head" (by simp [faX]) .nat []).trans
    ((BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)).trans hb2)
  have ho3 := (k "o_base_offset" (by simp [faX]) .nat []).trans
    ((BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)).trans ho2)
  have hr3 := (k "off_m" (by simp [faX]) .nat [BM]).trans (BlockState.setReg_same _ _ _ _ _)
  have hr4 : s3.regs .nat [BM] "off_m" =
      some (Tile.vec fun r => idx.toPids 0 * BM + (r : Nat)) := by
    rw [hr3]
    simp
    rfl
  have hm3 : s3.mem = s.mem := by
    rw [kk2.1, ← hm1, ← kk1.1]
    rfl
  exact fa_tail_frame vL vO s s3 t hs3 hb3 ho3 hr4 hm3 h4

/-- Offsets `A * sob + B * soh + row * sos + c * sod` with `B < HEAD`,
`row < SEQLEN`, `c < DIM` determine `(A, B, row, c)` under the nested stride
premises. -/
theorem fa_O_inj {sob soh sos sod HEAD SEQLEN DIM A B row c A' B' row' c' : Nat}
    (hsd : 0 < sod) (hds : DIM * sod ≤ sos) (hsh : SEQLEN * sos ≤ soh) (hhb : HEAD * soh ≤ sob)
    (hB : B < HEAD) (hrow : row < SEQLEN) (hc : c < DIM)
    (hB' : B' < HEAD) (hrow' : row' < SEQLEN) (hc' : c' < DIM)
    (e : A * sob + B * soh + row * sos + c * sod = A' * sob + B' * soh + row' * sos + c' * sod) :
    A = A' ∧ B = B' ∧ row = row' := by
  have lt_c : ∀ x, x < DIM → x * sod < sos := fun x hx =>
    lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hx hsd) hds
  have lt_r : ∀ y x, y < SEQLEN → x < DIM → y * sos + x * sod < soh := fun y x hy hx =>
    calc y * sos + x * sod < y * sos + sos := by have := lt_c x hx; omega
      _ = (y + 1) * sos := by rw [Nat.succ_mul]
      _ ≤ SEQLEN * sos := Nat.mul_le_mul_right _ hy
      _ ≤ soh := hsh
  have lt_b : ∀ z y x, z < HEAD → y < SEQLEN → x < DIM → z * soh + (y * sos + x * sod) < sob :=
    fun z y x hz hy hx =>
      calc z * soh + (y * sos + x * sod) < z * soh + soh := by have := lt_r y x hy hx; omega
        _ = (z + 1) * soh := by rw [Nat.succ_mul]
        _ ≤ HEAD * soh := Nat.mul_le_mul_right _ hz
        _ ≤ sob := hhb
  have e1 : A * sob + (B * soh + (row * sos + c * sod)) =
      A' * sob + (B' * soh + (row' * sos + c' * sod)) := by simpa [Nat.add_assoc] using e
  obtain ⟨rfl, e2⟩ := mr_inj (lt_b _ _ _ hB hrow hc) (lt_b _ _ _ hB' hrow' hc') e1
  obtain ⟨rfl, e3⟩ := mr_inj (lt_r _ _ hrow hc) (lt_r _ _ hrow' hc') e2
  obtain ⟨rfl, -⟩ := mr_inj (lt_c _ hc) (lt_c _ hc') e3
  exact ⟨rfl, rfl, rfl⟩

/-- Footprints of programs `(m, bh)` and `(m', bh')` share a cell only if the
programs agree. -/
theorem faFoot_disjoint {L O : RegionName} {sob soh sos sod HEAD SEQLEN BM DIM : Nat}
    (hLO : L ≠ O) (hH : 0 < HEAD) (hsd : 0 < sod) (hds : DIM * sod ≤ sos)
    (hsh : SEQLEN * sos ≤ soh) (hhb : HEAD * soh ≤ sob) {m bh m' bh' : Nat} {a : MemCellAddr}
    (h1 : faFoot L O sob soh sos sod HEAD SEQLEN BM DIM m bh a)
    (h2 : faFoot L O sob soh sos sod HEAD SEQLEN BM DIM m' bh' a) : m = m' ∧ bh = bh' := by
  rcases h1 with ⟨hl, r, hr, hrs, ha⟩ | ⟨ho, r, c, hr, hc, hrs, ha⟩ <;>
    rcases h2 with ⟨hl', r', hr', hrs', ha'⟩ | ⟨ho', r', c', hr', hc', hrs', ha'⟩
  · obtain ⟨rfl, e⟩ := mr_inj hrs hrs' (ha.symm.trans ha')
    exact ⟨(mr_inj hr hr' e).1, rfl⟩
  · exact (hLO (hl.symm.trans ho')).elim
  · exact (hLO (hl'.symm.trans ho)).elim
  · obtain ⟨eA, eB, erow⟩ := fa_O_inj hsd hds hsh hhb (Nat.mod_lt _ hH) hrs hc
      (Nat.mod_lt _ hH) hrs' hc' (ha.symm.trans ha')
    refine ⟨(mr_inj hr hr' erow).1, ?_⟩
    rw [← Nat.div_add_mod bh HEAD, ← Nat.div_add_mod bh' HEAD, eA, eB]

theorem faFoot_inBounds {L O : RegionName} {sob soh sos sod HEAD SEQLEN BM DIM BS G1 : Nat}
    (hH : 0 < HEAD) (hsd : 0 < sod) (hds : DIM * sod ≤ sos) (hsh : SEQLEN * sos ≤ soh)
    (hhb : HEAD * soh ≤ sob) (hG1 : G1 ≤ BS * HEAD) {m bh : Nat} (hbh : bh < G1)
    {a : MemCellAddr} (ha : faFoot L O sob soh sos sod HEAD SEQLEN BM DIM m bh a) :
    (a.1 = L ∧ a.2 < G1 * SEQLEN) ∨ (a.1 = O ∧ a.2 < BS * sob) := by
  rcases ha with ⟨hl, r, hr, hrs, ha⟩ | ⟨ho, r, c, hr, hc, hrs, ha⟩
  · refine Or.inl ⟨hl, ?_⟩
    rw [ha]
    calc bh * SEQLEN + (m * BM + r) < bh * SEQLEN + SEQLEN := by omega
      _ = (bh + 1) * SEQLEN := by rw [Nat.succ_mul]
      _ ≤ G1 * SEQLEN := Nat.mul_le_mul_right _ hbh
  · refine Or.inr ⟨ho, ?_⟩
    rw [ha]
    have hA : bh / HEAD < BS := (Nat.div_lt_iff_lt_mul hH).mpr (by omega)
    have h1 : c * sod < sos := lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hc hsd) hds
    have h2 : (m * BM + r) * sos + c * sod < soh :=
      calc (m * BM + r) * sos + c * sod < (m * BM + r) * sos + sos := by omega
        _ = (m * BM + r + 1) * sos := by rw [Nat.succ_mul]
        _ ≤ SEQLEN * sos := Nat.mul_le_mul_right _ hrs
        _ ≤ soh := hsh
    have h3 : bh % HEAD * soh + ((m * BM + r) * sos + c * sod) < sob :=
      calc bh % HEAD * soh + ((m * BM + r) * sos + c * sod) < bh % HEAD * soh + soh := by omega
        _ = (bh % HEAD + 1) * soh := by rw [Nat.succ_mul]
        _ ≤ HEAD * soh := Nat.mul_le_mul_right _ (Nat.mod_lt _ hH)
        _ ≤ sob := hhb
    calc bh / HEAD * sob + bh % HEAD * soh + (m * BM + r) * sos + c * sod
        = bh / HEAD * sob + (bh % HEAD * soh + ((m * BM + r) * sos + c * sod)) := by
          simp only [Nat.add_assoc]
      _ < bh / HEAD * sob + sob := by omega
      _ = (bh / HEAD + 1) * sob := by rw [Nat.succ_mul]
      _ ≤ BS * sob := Nat.mul_le_mul_right _ hA

/-- Row `flash_attn`: write frame, in-bounds writes, write-disjointness and the
whole-grid lift on the wrapper's `(cdiv(SEQLEN, BLOCK_M), BS * HEAD, 1)` grid.
Premises: `L ≠ O`; `0 < HEAD`; `G1 ≤ BS * HEAD`; the nested `O` strides
`0 < sod`, `DIM * sod ≤ sos`, `SEQLEN * sos ≤ soh`, `HEAD * soh ≤ sob` (they hold
with equality for a contiguous `O`). The wrapper's `_tensor` check accepts any
injective positive-stride layout, and `o = torch.empty_like(q)` follows `q`'s
layout; these premises cover the row-major `(batch, head, seq, dim)` nesting
only, so other permuted layouts get no disjointness or bound from this theorem.
`L` needs no stride premise: the kernel addresses it as `(BS * HEAD, SEQLEN)`
row-major, as the wrapper allocates it. Holds for every `BLOCK_M`, `BLOCK_N`
and `IS_CAUSAL`. Structural only; no floating-point value is claimed. -/
theorem flash_attn_structural (Q K V L O : RegionName)
    (sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN : Nat)
    (IC : Bool) (G0 G1 : Nat) (s : BlockState) (hLO : L ≠ O) (hH : 0 < HEAD)
    (hG1 : G1 ≤ BS * HEAD) (hsd : 0 < sod) (hds : DIM * sod ≤ sos) (hsh : SEQLEN * sos ≤ soh)
    (hhb : HEAD * soh ≤ sob) :
    let k := faK Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD
      SEQLEN BM DIM BN IC
    let Foot := fun idx : GridIndex (grid3D G0 G1 1) =>
      faFoot L O sob soh sos sod HEAD SEQLEN BM DIM (idx.toPids 0) (idx.toPids 1)
    (∀ i j : GridIndex (grid3D G0 G1 1), i ≠ j → ∀ a, Foot i a → Foot j a → False) ∧
    (∀ idx a, Foot idx a → (a.1 = L ∧ a.2 < G1 * SEQLEN) ∨ (a.1 = O ∧ a.2 < BS * sob)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary k (grid3D G0 G1 1) s F →
      ∀ r o, (∀ idx, ¬ Foot idx (r, o)) → F.mem r o = s.mem r o) ∧
    ((∀ idx : GridIndex (grid3D G0 G1 1), ∃ t, exec k (s.withGridIndex idx) = some t) →
      ∃ F, ∃ hL : Kernel.GridLaunchedOrdinary k (grid3D G0 G1 1) s F,
        ∀ idx, (hL.frames idx).writes = Foot idx) := by
  intro k Foot
  have hP := fun idx => flash_attn_frame Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd
    sob soh sos sod BS HEAD SEQLEN BM DIM BN IC (G0 := G0) (G1 := G1) (G2 := 1) idx s
  have hD : ∀ i j : GridIndex (grid3D G0 G1 1), i ≠ j → ∀ a, Foot i a → Foot j a → False := by
    intro i j hij a h1 h2
    obtain ⟨e0, e1⟩ := faFoot_disjoint hLO hH hsd hds hsh hhb h1 h2
    obtain ⟨-, -, i2⟩ := grid3D_pid_lt i
    obtain ⟨-, -, j2⟩ := grid3D_pid_lt j
    exact hij (grid3D_ext e0 e1 (by omega))
  refine ⟨hD, fun idx a ha => ?_, fun _ hL => launch_frame Foot hP hL, launch_of_runs Foot hP hD⟩
  obtain ⟨-, i1, -⟩ := grid3D_pid_lt idx
  exact faFoot_inBounds hH hsd hds hsh hhb hG1 i1 ha

end FlashAttn

/-! ## Premise and footprint witnesses

Concrete parameters satisfy every premise above, and the footprints are not
empty. For `token_attn_llama2` the witness state `llama2W` holds the loaded
tables `B_Start_Loc = [0, 2]` and `B_Seqlen = [2, 2]` (`T = 4`, `Att_Out`
strides `(4, 1)`); batch 1 owns token 2 and batch 0 does not. For `flash_attn`
(`BS = 1`, `HEAD = 2`, `SEQLEN = 2`, `DIM = 2`, `BLOCK_M = 2`, contiguous `O`
strides `(8, 4, 2, 1)`), program `(0, 1)` owns `L[2]` and `O[4]` and program
`(0, 0)` owns neither. These witnesses do not show that a program runs; the
frame theorems hold for every successful run. -/

/-- A state whose `B_Start_Loc` cell `b` holds `2 * b` and whose `B_Seqlen`
cells hold `2`. -/
def llama2W : BlockState where
  mem := fun r o =>
    if r = "B_Start_Loc" then MemCell.of .int (2 * (o : Int))
    else if r = "B_Seqlen" then MemCell.of .int 2 else MemCell.real 0
  regs := fun _ _ _ => none
  pids := fun _ => 0

theorem llama2W_start (b : Nat) : ldI llama2W "B_Start_Loc" b = 2 * (b : Int) := rfl

theorem llama2W_len (b : Nat) : ldI llama2W "B_Seqlen" b = 2 := rfl

theorem witness_llama2 :
    (0 < 1 ∧ 4 * 1 ≤ 4) ∧
    (∀ b < 2, 0 ≤ ldI llama2W "B_Start_Loc" b) ∧
    (∀ b < 2, ldI llama2W "B_Start_Loc" b + ldI llama2W "B_Seqlen" b ≤ 4) ∧
    (∀ b b', b < 2 → b' < 2 → b ≠ b' → ∀ p : Int,
      ldI llama2W "B_Start_Loc" b ≤ p → p < ldI llama2W "B_Start_Loc" b + ldI llama2W "B_Seqlen" b →
      ldI llama2W "B_Start_Loc" b' ≤ p →
        p < ldI llama2W "B_Start_Loc" b' + ldI llama2W "B_Seqlen" b' → False) ∧
    tl2Foot "Att_Out" 4 1 2 (ldI llama2W "B_Start_Loc" 1) (ldI llama2W "B_Seqlen" 1) 0 0
      ("Att_Out", 2) ∧
    ¬ tl2Foot "Att_Out" 4 1 2 (ldI llama2W "B_Start_Loc" 0) (ldI llama2W "B_Seqlen" 0) 0 0
      ("Att_Out", 2) := by
  simp only [llama2W_start, llama2W_len]
  refine ⟨by decide, fun b _ => by positivity, fun b hb => by omega, ?_,
    ⟨rfl, 0, by decide, by decide, by decide⟩, ?_⟩
  · intro b b' hb hb' hne p h1 h2 h3 h4
    omega
  · rintro ⟨-, j, hj, -, he⟩
    have : j < 2 := hj
    interval_cases j <;> simp at he

theorem witness_flash_attn :
    ("L" ≠ "O" ∧ 0 < 2 ∧ 2 ≤ 1 * 2 ∧ 0 < 1 ∧ 2 * 1 ≤ 2 ∧ 2 * 2 ≤ 4 ∧ 2 * 4 ≤ 8) ∧
    faFoot "L" "O" 8 4 2 1 2 2 2 2 0 1 ("L", 2) ∧ faFoot "L" "O" 8 4 2 1 2 2 2 2 0 1 ("O", 4) ∧
    ¬ faFoot "L" "O" 8 4 2 1 2 2 2 2 0 0 ("L", 2) ∧
    ¬ faFoot "L" "O" 8 4 2 1 2 2 2 2 0 0 ("O", 4) := by
  refine ⟨by decide, Or.inl ⟨rfl, 0, by decide, by decide, rfl⟩,
    Or.inr ⟨rfl, 0, 0, by decide, by decide, by decide, rfl⟩, ?_, ?_⟩
  · rintro (⟨-, r, hr, hrs, he⟩ | ⟨he, -⟩)
    · change 2 = 0 * 2 + (0 * 2 + r) at he
      omega
    · exact absurd he (by decide)
  · rintro (⟨he, -⟩ | ⟨-, r, c, hr, hc, hrs, he⟩)
    · exact absurd he (by decide)
    · change 4 = 0 / 2 * 8 + 0 % 2 * 4 + (0 * 2 + r) * 2 + c * 1 at he
      omega

/-! ## Audits -/

#axiomsClean frame_forRangeInt

#axiomsClean frame_forRangeDyn

#axiomsClean frame_forRange

#axiomsClean frame_forLoop

#axiomsClean token_attn_llama2_frame

#axiomsClean token_attn_llama2_structural

#axiomsClean flash_attn_frame

#axiomsClean flash_attn_structural

#axiomsClean witness_llama2

#axiomsClean witness_flash_attn

/--
info: Trust assumptions used by token_attn_llama2_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions token_attn_llama2_frame

/--
info: Trust assumptions used by token_attn_llama2_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions token_attn_llama2_structural

/--
info: Trust assumptions used by flash_attn_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions flash_attn_frame

/--
info: Trust assumptions used by flash_attn_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions flash_attn_structural

/--
info: Trust assumptions used by witness_llama2:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_llama2

/--
info: Trust assumptions used by witness_flash_attn:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_flash_attn

end VeriTile.Bench.Equiv.Examples.StructuralAttn4
