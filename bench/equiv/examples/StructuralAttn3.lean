import bench.equiv.examples.StructuralAttn2
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.tritonbench_g.context_attn_nopad.Kernels
import bench.tritonbench_g.context_attn_mistral.Kernels
import bench.tritonbench_g.context_attn_bloom.Kernels
import bench.tritonbench_g.context_attn_fwd.Kernels
import bench.tritonbench_g.context_attn_llama.Kernels

/-! # Structural context-attention Triton proofs (#2693, coordinator batch 3)

Structural parts only; no floating-point value is claimed. Floating-point
payloads stay opaque. The final floating-point value waits for upstream.

Rows `context_attn_nopad`, `context_attn_mistral`, `context_attn_bloom`,
`context_attn_fwd` and `context_attn_llama`, on the quoted original kernels.
Each program writes rows of one query block of one head of one batch. The
row's token position comes from the loaded `B_Start_Loc[b]`, and only rows
below the loaded length are written: `B_Seqlen[b]`, or
`B_Seqlen[b] - b_prompt_cache_len[b]` in the `bloom`, `fwd` and `llama`
rows. Because the store addresses depend on loaded integers, the
disjointness premises are stated on those loaded values: starts are
nonnegative, and distinct batches own disjoint token ranges that end by `T`.

The proofs reuse the batch 2 method (`StructuralAttn2`): an address prefix
evaluated symbolically, a kept middle (`keepsStmts`, by `rfl`) that contains
the attention loop, and the masked output store.
-/

namespace VeriTile.Bench.Equiv.Examples.StructuralAttn3

open VeriTile.Triton VeriTile.Bench.Equiv.Examples.StructuralAttn2

/-! ### Three-dimensional grids -/

/-- Three-dimensional launch grid `(G0, G1, G2)`. -/
def grid3D (G0 G1 G2 : Nat) : Grid := ⟨[G0, G1, G2]⟩

theorem grid3D_pid_lt {G0 G1 G2 : Nat} (idx : GridIndex (grid3D G0 G1 G2)) :
    idx.toPids 0 < G0 ∧ idx.toPids 1 < G1 ∧ idx.toPids 2 < G2 := by
  refine ⟨?_, ?_, ?_⟩
  · simpa [GridIndex.toPids, grid3D, Grid.rank, Grid.dim] using (idx ⟨0, by simp [grid3D, Grid.rank]⟩).isLt
  · simpa [GridIndex.toPids, grid3D, Grid.rank, Grid.dim] using (idx ⟨1, by simp [grid3D, Grid.rank]⟩).isLt
  · simpa [GridIndex.toPids, grid3D, Grid.rank, Grid.dim] using (idx ⟨2, by simp [grid3D, Grid.rank]⟩).isLt

theorem grid3D_ext {G0 G1 G2 : Nat} {i j : GridIndex (grid3D G0 G1 G2)}
    (h0 : i.toPids 0 = j.toPids 0) (h1 : i.toPids 1 = j.toPids 1) (h2 : i.toPids 2 = j.toPids 2) :
    i = j := by
  funext ax
  apply Fin.ext
  rcases ax with ⟨a, ha⟩
  have ha' : a < 3 := by simpa [grid3D, Grid.rank] using ha
  interval_cases a
  · simpa [GridIndex.toPids, grid3D, Grid.rank] using h0
  · simpa [GridIndex.toPids, grid3D, Grid.rank] using h1
  · simpa [GridIndex.toPids, grid3D, Grid.rank] using h2

/-! ### Context-attention footprints -/

/-- The integer a program loads from cell `(r, o)`. -/
noncomputable def ldI (s : BlockState) (r : RegionName) (o : Nat) : Int := s.readMemValue .int r o

/-- Shared nine-statement prefix of the `nopad` original. -/
theorem ctx_prefix3 {G0 G1 G2 BM BD BN : Nat} (Bsl Bst : RegionName) (idx : GridIndex (grid3D G0 G1 G2)) (s s1 : BlockState)
    (h : stepStmts
      [.assign .int [] "cur_batch" (Op.programId 0).castNatToInt,
       .assign .int [] "cur_head" (Op.programId 1).castNatToInt,
       .assign .int [] "start_m" (Op.programId 2).castNatToInt,
       .assign .int [] "cur_batch_seq_len" (Op.load .int (.region (Region.cast Bsl) (Op.ref .int [] "cur_batch").castIntToNat) .none),
       .assign .int [] "cur_batch_in_all_start_index" (Op.load .int (.region (Region.cast Bst) (Op.ref .int [] "cur_batch").castIntToNat) .none),
       .assign .int [] "block_start_loc" (Op.mul .int .nil (Op.constInt (Int.ofNat BM)) (Op.ref .int [] "start_m")),
       .assign .int [BN] "offs_n" (Op.arange BN).castNatToInt,
       .assign .int [BD] "offs_d" (Op.arange BD).castNatToInt,
       .assign .int [BM] "offs_m" (Op.add .int .scalarL (Op.mul .int .nil (Op.ref .int [] "start_m") (Op.constInt (Int.ofNat BM))) (Op.arange BM).castNatToInt)]
      (s.withGridIndex idx) = some s1) :
    s1.mem = s.mem ∧
    s1.regs .int [] "cur_batch" = some (Tile.scalar (idx.toPids 0 : Int)) ∧
    s1.regs .int [] "cur_head" = some (Tile.scalar (idx.toPids 1 : Int)) ∧
    s1.regs .int [] "cur_batch_seq_len" = some (Tile.scalar (ldI s (Region.cast Bsl) (idx.toPids 0))) ∧
    s1.regs .int [] "cur_batch_in_all_start_index" = some (Tile.scalar (ldI s (Region.cast Bst) (idx.toPids 0))) ∧
    s1.regs .int [BD] "offs_d" = some (Tile.vec fun i => ((i : Nat) : Int)) ∧
    s1.regs .int [BM] "offs_m" = some (Tile.vec fun i => (idx.toPids 2 : Int) * (BM : Int) + ((i : Nat) : Int)) := by
  simp [stepStmts, stepStmt, evalOp] at h
  subst h
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> simp [BlockState.setReg, ldI] <;> try rfl

/-- Output footprint of a context-attention program: rows `r < BM` of query
block `m0` that lie before the loaded sequence length `L`, lanes `c < BD`,
at token `S + m0 * BM + r` of head `hh`. -/
def ctxFoot (Out : RegionName) (sobs soh sod BM BD : Nat) (S L m0 hh : Int) : WriteFootprint :=
  fun a => a.1 = Out ∧ ∃ r c : Nat, r < BM ∧ c < BD ∧ m0 * BM + r < L ∧
    a.2 = Int.toNat ((S + (m0 * BM + r)) * sobs + hh * soh + c * sod)

theorem ctx_tail_frame {Out : RegionName} {d : TileDType} {sobs soh sod BM BD : Nat}
    (v : Op d [BM, BD]) (S L m0 hh : Int) (s s2 t : BlockState)
    (hS : s2.regs .int [] "cur_batch_in_all_start_index" = some (Tile.scalar S))
    (hL : s2.regs .int [] "cur_batch_seq_len" = some (Tile.scalar L))
    (hH : s2.regs .int [] "cur_head" = some (Tile.scalar hh))
    (hd : s2.regs .int [BD] "offs_d" = some (Tile.vec fun i => ((i : Nat) : Int)))
    (hm : s2.regs .int [BM] "offs_m" = some (Tile.vec fun i => m0 * (BM : Int) + ((i : Nat) : Int)))
    (hmem : s2.mem = s.mem)
    (h : stepStmts
      [.assign .int [BM, BD] "off_o"
        (Op.add .int Broadcast.nil.consL.consR
          (Op.add .int .scalarR
            (Op.mul .int .scalarR
              (Op.add .int .scalarL (Op.ref .int [] "cur_batch_in_all_start_index")
                (Op.expandDim ⟨1, by simp⟩ (Op.ref .int [BM] "offs_m")))
              (Op.constInt (Int.ofNat sobs)))
            (Op.mul .int .nil (Op.ref .int [] "cur_head") (Op.constInt (Int.ofNat soh))))
          (Op.mul .int .scalarR (Op.expandDim ⟨0, by simp⟩ (Op.ref .int [BD] "offs_d"))
            (Op.constInt (Int.ofNat sod)))),
       .assign .ptr [BM, BD] "out_ptrs"
        (Op.ptrAdd .scalarL (Op.ptrBase Out) (Op.ref .int [BM, BD] "off_o").castIntToNat),
       .store d [BM, BD] (.ptr (Op.ref .ptr [BM, BD] "out_ptrs")) v
        (.mask (Op.remap [BM, BD] Broadcast.nil.consL.consSame.leftIndex
          (Op.lt .int .scalarR (Op.expandDim ⟨1, by simp⟩ (Op.ref .int [BM] "offs_m"))
            (Op.ref .int [] "cur_batch_seq_len"))))] s2 = some t) :
    ∀ r o, ¬ ctxFoot Out sobs soh sod BM BD S L m0 hh (r, o) → t.mem r o = s.mem r o := by
  obtain ⟨u1, hu1, h1⟩ := cons_inv h
  obtain ⟨v1, hv1, e1⟩ := assign_inv hu1
  obtain ⟨u2, hu2, h2⟩ := cons_inv h1
  obtain ⟨v2, hv2, e2⟩ := assign_inv hu2
  obtain ⟨ptrs, act, hp, hact, hw⟩ := store_ptr_writeWithin _ _ _ (single_run h2)
  have hm2 : u2.regs .int [BM] "offs_m" = some (Tile.vec fun i => m0 * (BM : Int) + ((i : Nat) : Int)) := by
    rw [e2, e1]; simp [BlockState.setReg, hm]
  have hL2 : u2.regs .int [] "cur_batch_seq_len" = some (Tile.scalar L) := by
    rw [e2, e1]; simp [BlockState.setReg, hL]
  have hp2 : u2.regs .ptr [BM, BD] "out_ptrs" = some v2 := by
    rw [e2]; simp [BlockState.setReg]
  have hmem2 : u2.mem = s.mem := by rw [e2, e1]; exact hmem
  simp [evalOp, hS, hH] at hv1
  erw [evalOp_expandDim_ref_of_regs _ _ _ _ _ _ hm, evalOp_expandDim_ref_of_regs _ _ _ _ _ _ hd] at hv1
  dsimp only [Option.bind] at hv1
  injection hv1 with hv1
  rw [e1] at hv2
  unfold evalOp at hv2
  simp [evalOp] at hv2
  rw [← hv1] at hv2
  simp [hp2] at hp
  unfold storeActive at hact
  simp only [Option.map] at hact
  unfold evalOp at hact
  unfold evalOp at hact
  erw [evalOp_expandDim_ref_of_regs _ _ _ _ _ _ hm2] at hact
  rw [evalOp_ref, hL2] at hact
  have hact' : act = fun i => (Tile.remap Broadcast.nil.consL.consSame.leftIndex
      (Tile.cop ComparableDType.int.lt Broadcast.scalarR
        (Tile.expandDim ⟨1, by simp⟩ (Tile.vec fun i => m0 * (BM : Int) + ((i : Nat) : Int)))
        (Tile.scalar L)) : Tile .bool [BM, BD]).data i := by
    exact (Option.some.inj hact).symm
  subst hact' hp
  intro r o hno
  rw [← hw r o ?_, hmem2]
  rintro ⟨i, hi, he⟩
  apply hno
  rw [← hv2] at he
  simp [Tile.ptrAdd, Tile.bop, Tile.cop, Tile.remap, Tile.expandDim, NumericDType.add,
    NumericDType.mul, ComparableDType.lt] at he hi
  obtain ⟨rfl, rfl⟩ := he
  exact ⟨rfl, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, hi, rfl⟩

theorem ctx_addr_nat {S : Int} (hS : 0 ≤ S) (m0 BM r sobs hh soh c sod : Nat) :
    Int.toNat ((S + ((m0 : Int) * BM + r)) * sobs + (hh : Int) * soh + (c : Int) * sod) =
      (S.toNat + (m0 * BM + r)) * sobs + hh * soh + c * sod := by
  obtain ⟨n, rfl⟩ := Int.eq_ofNat_of_zero_le hS
  have : ((n : Int) + ((m0 : Int) * BM + r)) * sobs + (hh : Int) * soh + (c : Int) * sod =
      (((n + (m0 * BM + r)) * sobs + hh * soh + c * sod : Nat) : Int) := by push_cast; ring
  rw [this, Int.toNat_natCast, Int.toNat_natCast]

/-- Footprints of two context-attention programs `(b, hh, m0)` and
`(b', hh', m0')` share a cell only if the programs agree, provided start
offsets are nonnegative and distinct batches own disjoint token ranges. -/
theorem ctxFoot_disjoint {Out : RegionName} {sobs soh sod BM BD G1 : Nat}
    (hsd : 0 < sod) (hdh : BD * sod ≤ soh) (hho : G1 * soh ≤ sobs)
    {b b' hh hh' m0 m0' : Nat} {S L S' L' : Int} (hH : hh < G1) (hH' : hh' < G1)
    (hS : 0 ≤ S) (hS' : 0 ≤ S')
    (hsep : b ≠ b' → ∀ p : Int, S ≤ p → p < S + L → S' ≤ p → p < S' + L' → False)
    (hSb : b = b' → S = S')
    {a : MemCellAddr}
    (h1 : ctxFoot Out sobs soh sod BM BD S L m0 hh a)
    (h2 : ctxFoot Out sobs soh sod BM BD S' L' m0' hh' a) :
    b = b' ∧ hh = hh' ∧ m0 = m0' := by
  obtain ⟨-, r, c, hr, hc, hl, ha⟩ := h1
  obtain ⟨-, r', c', hr', hc', hl', ha'⟩ := h2
  rw [ctx_addr_nat hS] at ha
  rw [ctx_addr_nat hS'] at ha'
  obtain ⟨hP, rfl, -⟩ := strided_inj hsd hdh hho hH hc hH' hc' (ha.symm.trans ha')
  have hp : S + ((m0 : Int) * BM + r) = S' + ((m0' : Int) * BM + r') := by omega
  by_cases hb : b = b'
  · subst hb
    have := hSb rfl
    subst this
    have e : m0 * BM + r = m0' * BM + r' := by
      have : (m0 : Int) * BM + r = (m0' : Int) * BM + r' := by omega
      exact_mod_cast this
    exact ⟨rfl, rfl, (mr_inj hr hr' e).1⟩
  · have hmb : (0 : Int) ≤ (m0 : Int) * BM := by positivity
    have hmb' : (0 : Int) ≤ (m0' : Int) * BM := by positivity
    exact (hsep hb (S + ((m0 : Int) * BM + r)) (by omega) (by omega) (by omega) (by omega)).elim

/-- Context footprints stay below `T * sobs` when the batch's token range
ends by `T`. -/
theorem ctxFoot_inBounds {Out : RegionName} {sobs soh sod BM BD G1 T : Nat}
    (hsd : 0 < sod) (hdh : BD * sod ≤ soh) (hho : G1 * soh ≤ sobs)
    {hh m0 : Nat} {S L : Int} (hH : hh < G1) (hS : 0 ≤ S) (hT : S + L ≤ T) {a : MemCellAddr}
    (ha : ctxFoot Out sobs soh sod BM BD S L m0 hh a) : a.1 = Out ∧ a.2 < T * sobs := by
  obtain ⟨h1, r, c, hr, hc, hl, ha⟩ := ha
  rw [ctx_addr_nat hS] at ha
  refine ⟨h1, ?_⟩
  have hP : S.toNat + (m0 * BM + r) < T := by
    have : (0 : Int) ≤ (m0 : Int) * BM := by positivity
    have h3 : ((S.toNat + (m0 * BM + r) : Nat) : Int) < T := by push_cast; omega
    exact_mod_cast h3
  rw [ha]
  have hc' : c * sod < soh := lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hc hsd) hdh
  have hh' : hh * soh + c * sod < sobs :=
    calc hh * soh + c * sod < hh * soh + soh := by omega
      _ = (hh + 1) * soh := by rw [Nat.succ_mul]
      _ ≤ G1 * soh := Nat.mul_le_mul_right _ hH
      _ ≤ sobs := hho
  calc (S.toNat + (m0 * BM + r)) * sobs + hh * soh + c * sod
      < (S.toNat + (m0 * BM + r)) * sobs + sobs := by omega
    _ = (S.toNat + (m0 * BM + r) + 1) * sobs := by rw [Nat.succ_mul]
    _ ≤ T * sobs := Nat.mul_le_mul_right _ hP

/-! ## Row `context_attn_nopad` -/

section Nopad

open VeriTile.Bench.Repairs VeriTile.Bench.TritonBenchG.ContextAttnNopad

/-- Address registers of the context-attention output store. -/
def ctxX : List RegName :=
  ["cur_batch", "cur_head", "cur_batch_seq_len", "cur_batch_in_all_start_index", "offs_d", "offs_m"]

/-- The nine address statements of the `nopad` original. -/
def nopadPre (Bsl Bst : RegionName) (BM BD BN : Nat) : List Stmt :=
  [.assign .int [] "cur_batch" (Op.programId 0).castNatToInt,
   .assign .int [] "cur_head" (Op.programId 1).castNatToInt,
   .assign .int [] "start_m" (Op.programId 2).castNatToInt,
   .assign .int [] "cur_batch_seq_len"
     (Op.load .int (.region (Region.cast Bsl) (Op.ref .int [] "cur_batch").castIntToNat) .none),
   .assign .int [] "cur_batch_in_all_start_index"
     (Op.load .int (.region (Region.cast Bst) (Op.ref .int [] "cur_batch").castIntToNat) .none),
   .assign .int [] "block_start_loc"
     (Op.mul .int .nil (Op.constInt (Int.ofNat BM)) (Op.ref .int [] "start_m")),
   .assign .int [BN] "offs_n" (Op.arange BN).castNatToInt,
   .assign .int [BD] "offs_d" (Op.arange BD).castNatToInt,
   .assign .int [BM] "offs_m"
     (Op.add .int .scalarL (Op.mul .int .nil (Op.ref .int [] "start_m") (Op.constInt (Int.ofNat BM)))
       (Op.arange BM).castNatToInt)]

/-- The two output-address statements before the store. -/
def ctxPost (Out : RegionName) (sobs soh sod BM BD : Nat) : List Stmt :=
  [.assign .int [BM, BD] "off_o"
    (Op.add .int Broadcast.nil.consL.consR
      (Op.add .int .scalarR
        (Op.mul .int .scalarR
          (Op.add .int .scalarL (Op.ref .int [] "cur_batch_in_all_start_index")
            (Op.expandDim ⟨1, by simp⟩ (Op.ref .int [BM] "offs_m")))
          (Op.constInt (Int.ofNat sobs)))
        (Op.mul .int .nil (Op.ref .int [] "cur_head") (Op.constInt (Int.ofNat soh))))
      (Op.mul .int .scalarR (Op.expandDim ⟨0, by simp⟩ (Op.ref .int [BD] "offs_d"))
        (Op.constInt (Int.ofNat sod)))),
   .assign .ptr [BM, BD] "out_ptrs"
    (Op.ptrAdd .scalarL (Op.ptrBase Out) (Op.ref .int [BM, BD] "off_o").castIntToNat)]

/-- The masked output store, for some stored dtype and value. -/
def ctxStore (BM BD : Nat) (d : TileDType) (v : Op d [BM, BD]) : Stmt :=
  .store d [BM, BD] (.ptr (Op.ref .ptr [BM, BD] "out_ptrs")) v
    (.mask (Op.remap [BM, BD] Broadcast.nil.consL.consSame.leftIndex
      (Op.lt .int .scalarR (Op.expandDim ⟨1, by simp⟩ (Op.ref .int [BM] "offs_m"))
        (Op.ref .int [] "cur_batch_seq_len"))))

theorem nopad_split (dt : Storage) (Q K V : RegionName) (sc : ℝ) (Bst Bsl Out : RegionName)
    (sqb sqh sqd skb skh skd svb svh svd sob soh sod BM BD BN : Nat) :
    ∃ (d : TileDType) (v : Op d [BM, BD]),
      (ContextAttnNopad.originalKernel dt Q K V sc Bst Bsl Out sqb sqh sqd skb skh skd svb svh svd
        sob soh sod BM BD BN).toAlgKernel.body =
      nopadPre Bsl Bst BM BD BN ++
      (((ContextAttnNopad.originalKernel dt Q K V sc Bst Bsl Out sqb sqh sqd skb skh skd svb svh svd
        sob soh sod BM BD BN).toAlgKernel.body.drop 9).dropLast.dropLast.dropLast) ++
      (ctxPost Out sob soh sod BM BD ++ [ctxStore BM BD d v]) := by
  cases dt <;> exact ⟨_, _, rfl⟩

theorem nopad_keeps (dt : Storage) (Q K V : RegionName) (sc : ℝ) (Bst Bsl Out : RegionName)
    (sqb sqh sqd skb skh skd svb svh svd sob soh sod BM BD BN : Nat) :
    keepsStmts ctxX (((ContextAttnNopad.originalKernel dt Q K V sc Bst Bsl Out sqb sqh sqd skb skh
      skd svb svh svd sob soh sod BM BD BN).toAlgKernel.body.drop 9).dropLast.dropLast.dropLast)
      = Bool.true := by
  cases dt <;> rfl

/-- Row `context_attn_nopad`: per-program write frame of the original kernel.
Program `(b, h, m)` writes only rows of query block `m` below the loaded
length `B_Seqlen[b]`, at tokens counted from the loaded start `B_Start_Loc[b]`. -/
theorem context_attn_nopad_frame (dt : Storage) (Q K V : RegionName) (sc : ℝ)
    (Bst Bsl Out : RegionName)
    (sqb sqh sqd skb skh skd svb svh svd sob soh sod BM BD BN G0 G1 G2 : Nat)
    (idx : GridIndex (grid3D G0 G1 G2)) (s t : BlockState)
    (h : exec (ContextAttnNopad.originalKernel dt Q K V sc Bst Bsl Out sqb sqh sqd skb skh skd
      svb svh svd sob soh sod BM BD BN).toAlgKernel (s.withGridIndex idx) = some t) :
    ∀ r o, ¬ ctxFoot Out sob soh sod BM BD (ldI s Bst (idx.toPids 0)) (ldI s Bsl (idx.toPids 0))
      (idx.toPids 2) (idx.toPids 1) (r, o) → t.mem r o = s.mem r o := by
  obtain ⟨d, v, hb⟩ := nopad_split dt Q K V sc Bst Bsl Out sqb sqh sqd skb skh skd svb svh svd
    sob soh sod BM BD BN
  unfold exec at h
  rw [hb] at h
  obtain ⟨s1, s2, h1, hk, h2⟩ := split_run_post (nopad_keeps dt Q K V sc Bst Bsl Out sqb sqh sqd
    skb skh skd svb svh svd sob soh sod BM BD BN) h
  obtain ⟨hm, hb0, hh0, hl0, hs0, hd0, hm0⟩ := ctx_prefix3 (BN := BN) Bsl Bst idx s s1 h1
  have k := hk.2.2.2.2
  exact ctx_tail_frame v _ _ _ _ s s2 t
    ((k "cur_batch_in_all_start_index" (by simp [ctxX]) _ _).trans hs0)
    ((k "cur_batch_seq_len" (by simp [ctxX]) _ _).trans hl0)
    ((k "cur_head" (by simp [ctxX]) _ _).trans hh0)
    ((k "offs_d" (by simp [ctxX]) _ _).trans hd0)
    ((k "offs_m" (by simp [ctxX]) _ _).trans hm0)
    (hk.1.trans hm) h2

/-- Structural conclusion for a context-attention row on the `(G0, G1, G2)` grid:
footprints of distinct programs are disjoint, lie in `Out` below `T * sob`,
bound the writes of every ordinary launch, and are exactly the frames of a
launch when every program runs. No floating-point value is mentioned. -/
def CtxStructural (k : Kernel) (St Ln : Nat → Int) (Out : RegionName)
    (sob soh sod BM BD G0 G1 G2 T : Nat) (s : BlockState) : Prop :=
  let Foot := fun idx : GridIndex (grid3D G0 G1 G2) =>
    ctxFoot Out sob soh sod BM BD (St (idx.toPids 0)) (Ln (idx.toPids 0))
      (idx.toPids 2) (idx.toPids 1)
  (∀ i j : GridIndex (grid3D G0 G1 G2), i ≠ j → ∀ a, Foot i a → Foot j a → False) ∧
  (∀ idx a, Foot idx a → a.1 = Out ∧ a.2 < T * sob) ∧
  (∀ F, Kernel.GridLaunchedOrdinary k (grid3D G0 G1 G2) s F →
    ∀ r o, (∀ idx, ¬ Foot idx (r, o)) → F.mem r o = s.mem r o) ∧
  ((∀ idx : GridIndex (grid3D G0 G1 G2), ∃ t, exec k (s.withGridIndex idx) = some t) →
    ∃ F, ∃ hL : Kernel.GridLaunchedOrdinary k (grid3D G0 G1 G2) s F,
      ∀ idx, (hL.frames idx).writes = Foot idx)

/-- From a per-program frame on the context footprint, derive write-disjointness,
in-bounds writes and the whole-grid lift, under the token-range premises. -/
theorem ctx_structural_of_frame (k : Kernel) (St Ln : Nat → Int) (Out : RegionName)
    (sob soh sod BM BD G0 G1 G2 T : Nat) (s : BlockState)
    (hsd : 0 < sod) (hdh : BD * sod ≤ soh) (hho : G1 * soh ≤ sob)
    (hS : ∀ b < G0, 0 ≤ St b) (hT : ∀ b < G0, St b + Ln b ≤ T)
    (hsep : ∀ b b', b < G0 → b' < G0 → b ≠ b' → ∀ p : Int,
      St b ≤ p → p < St b + Ln b →
      St b' ≤ p → p < St b' + Ln b' → False)
    (hP : ∀ (idx : GridIndex (grid3D G0 G1 G2)) (t : BlockState),
      exec k (s.withGridIndex idx) = some t →
      ∀ r o, ¬ ctxFoot Out sob soh sod BM BD (St (idx.toPids 0)) (Ln (idx.toPids 0))
        (idx.toPids 2) (idx.toPids 1) (r, o) → t.mem r o = s.mem r o) :
    CtxStructural k St Ln Out sob soh sod BM BD G0 G1 G2 T s := by
  unfold CtxStructural
  intro Foot
  have hD : ∀ i j : GridIndex (grid3D G0 G1 G2), i ≠ j → ∀ a, Foot i a → Foot j a → False := by
    intro i j hij a h1 h2
    obtain ⟨i0, i1, -⟩ := grid3D_pid_lt i
    obtain ⟨j0, j1, -⟩ := grid3D_pid_lt j
    obtain ⟨e0, e1, e2⟩ := ctxFoot_disjoint hsd hdh hho i1 j1 (hS _ i0) (hS _ j0)
      (fun hb p => hsep _ _ i0 j0 hb p) (fun hb => by rw [hb]) h1 h2
    exact hij (grid3D_ext e0 e1 e2)
  refine ⟨hD, fun idx a ha => ?_, fun _ hL => launch_frame Foot hP hL,
    launch_of_runs Foot hP hD⟩
  obtain ⟨i0, i1, -⟩ := grid3D_pid_lt idx
  exact ctxFoot_inBounds hsd hdh hho i1 (hS _ i0) (hT _ i0) ha

/-- Row `context_attn_nopad`: write frame, in-bounds writes, write-disjointness
and the whole-grid lift. Premises: `0 < sod`, `BD * sod ≤ soh`, `G1 * soh ≤ sob`;
every loaded start is nonnegative and every batch's token range
`[B_Start_Loc[b], B_Start_Loc[b] + B_Seqlen[b])` ends by `T`; distinct batches
have disjoint token ranges. Structural only; no floating-point value is claimed. -/
theorem context_attn_nopad_structural (dt : Storage) (Q K V : RegionName) (sc : ℝ)
    (Bst Bsl Out : RegionName)
    (sqb sqh sqd skb skh skd svb svh svd sob soh sod BM BD BN G0 G1 G2 T : Nat) (s : BlockState)
    (hsd : 0 < sod) (hdh : BD * sod ≤ soh) (hho : G1 * soh ≤ sob)
    (hS : ∀ b < G0, 0 ≤ ldI s Bst b) (hT : ∀ b < G0, ldI s Bst b + ldI s Bsl b ≤ T)
    (hsep : ∀ b b', b < G0 → b' < G0 → b ≠ b' → ∀ p : Int,
      ldI s Bst b ≤ p → p < ldI s Bst b + ldI s Bsl b →
      ldI s Bst b' ≤ p → p < ldI s Bst b' + ldI s Bsl b' → False) :
    CtxStructural (ContextAttnNopad.originalKernel dt Q K V sc Bst Bsl Out sqb sqh sqd skb skh skd
      svb svh svd sob soh sod BM BD BN).toAlgKernel (ldI s Bst) (ldI s Bsl) Out sob soh sod BM BD G0 G1 G2 T s :=
  ctx_structural_of_frame (ContextAttnNopad.originalKernel dt Q K V sc Bst Bsl Out sqb sqh sqd
    skb skh skd svb svh svd sob soh sod BM BD BN).toAlgKernel (ldI s Bst) (ldI s Bsl) Out sob soh sod BM BD G0 G1 G2
    T s hsd hdh hho hS hT hsep
    (fun idx => context_attn_nopad_frame dt Q K V sc Bst Bsl Out sqb sqh sqd skb skh skd svb svh svd
      sob soh sod BM BD BN G0 G1 G2 idx s)

end Nopad

/-! ## Row `context_attn_mistral` -/

section Mistral

open VeriTile.Bench.Repairs VeriTile.Bench.TritonBenchG.ContextAttnMistral

/-- The `mistral` original's prefix: the `nopad` prefix plus `cur_kv_head`. -/
theorem mistral_prefix {G0 G1 G2 BM BD BN kv : Nat} (Bsl Bst : RegionName)
    (idx : GridIndex (grid3D G0 G1 G2)) (s s1 : BlockState)
    (h : stepStmts
      [.assign .int [] "cur_batch" (Op.programId 0).castNatToInt,
       .assign .int [] "cur_head" (Op.programId 1).castNatToInt,
       .assign .int [] "start_m" (Op.programId 2).castNatToInt,
       .assign .int [] "cur_kv_head"
         (Op.truncDiv .nil (Op.ref .int [] "cur_head")
           ((Op.ne .int .nil (Op.constInt (Int.ofNat kv)) (Op.constInt 0)).intRequire
             (Op.constInt (Int.ofNat kv)))),
       .assign .int [] "cur_batch_seq_len" (Op.load .int (.region (Region.cast Bsl) (Op.ref .int [] "cur_batch").castIntToNat) .none),
       .assign .int [] "cur_batch_in_all_start_index" (Op.load .int (.region (Region.cast Bst) (Op.ref .int [] "cur_batch").castIntToNat) .none),
       .assign .int [] "block_start_loc" (Op.mul .int .nil (Op.constInt (Int.ofNat BM)) (Op.ref .int [] "start_m")),
       .assign .int [BN] "offs_n" (Op.arange BN).castNatToInt,
       .assign .int [BD] "offs_d" (Op.arange BD).castNatToInt,
       .assign .int [BM] "offs_m" (Op.add .int .scalarL (Op.mul .int .nil (Op.ref .int [] "start_m") (Op.constInt (Int.ofNat BM))) (Op.arange BM).castNatToInt)]
      (s.withGridIndex idx) = some s1) :
    s1.mem = s.mem ∧
    s1.regs .int [] "cur_batch" = some (Tile.scalar (idx.toPids 0 : Int)) ∧
    s1.regs .int [] "cur_head" = some (Tile.scalar (idx.toPids 1 : Int)) ∧
    s1.regs .int [] "cur_batch_seq_len" = some (Tile.scalar (ldI s (Region.cast Bsl) (idx.toPids 0))) ∧
    s1.regs .int [] "cur_batch_in_all_start_index" = some (Tile.scalar (ldI s (Region.cast Bst) (idx.toPids 0))) ∧
    s1.regs .int [BD] "offs_d" = some (Tile.vec fun i => ((i : Nat) : Int)) ∧
    s1.regs .int [BM] "offs_m" = some (Tile.vec fun i => (idx.toPids 2 : Int) * (BM : Int) + ((i : Nat) : Int)) := by
  by_cases hkv : kv = 0
  · simp [stepStmts, stepStmt, evalOp, hkv] at h
  simp [stepStmts, stepStmt, evalOp, hkv] at h
  subst h
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> simp [BlockState.setReg, ldI] <;> try rfl

/-- The ten address statements of the `mistral` original. -/
def mistralPre (Bsl Bst : RegionName) (BM BD BN kv : Nat) : List Stmt :=
  [.assign .int [] "cur_batch" (Op.programId 0).castNatToInt,
   .assign .int [] "cur_head" (Op.programId 1).castNatToInt,
   .assign .int [] "start_m" (Op.programId 2).castNatToInt,
   .assign .int [] "cur_kv_head"
     (Op.truncDiv .nil (Op.ref .int [] "cur_head")
       ((Op.ne .int .nil (Op.constInt (Int.ofNat kv)) (Op.constInt 0)).intRequire
         (Op.constInt (Int.ofNat kv)))),
   .assign .int [] "cur_batch_seq_len" (Op.load .int (.region (Region.cast Bsl) (Op.ref .int [] "cur_batch").castIntToNat) .none),
   .assign .int [] "cur_batch_in_all_start_index" (Op.load .int (.region (Region.cast Bst) (Op.ref .int [] "cur_batch").castIntToNat) .none),
   .assign .int [] "block_start_loc" (Op.mul .int .nil (Op.constInt (Int.ofNat BM)) (Op.ref .int [] "start_m")),
   .assign .int [BN] "offs_n" (Op.arange BN).castNatToInt,
   .assign .int [BD] "offs_d" (Op.arange BD).castNatToInt,
   .assign .int [BM] "offs_m" (Op.add .int .scalarL (Op.mul .int .nil (Op.ref .int [] "start_m") (Op.constInt (Int.ofNat BM))) (Op.arange BM).castNatToInt)]

theorem mistral_split (dt : Storage) (Q K V : RegionName) (sc : ℝ) (Bst Bsl Out : RegionName)
    (sqb sqh sqd skb skh skd svb svh svd sob soh sod kv : Nat) (sw : Int) (BM BD BN : Nat) :
    ∃ (d : TileDType) (v : Op d [BM, BD]),
      (ContextAttnMistralKernel.originalKernel dt Q K V sc Bst Bsl Out sqb sqh sqd skb skh skd svb
        svh svd sob soh sod kv sw BM BD BN).toAlgKernel.body =
      mistralPre Bsl Bst BM BD BN kv ++
      (((ContextAttnMistralKernel.originalKernel dt Q K V sc Bst Bsl Out sqb sqh sqd skb skh skd svb
        svh svd sob soh sod kv sw BM BD BN).toAlgKernel.body.drop 10).dropLast.dropLast.dropLast) ++
      (ctxPost Out sob soh sod BM BD ++ [ctxStore BM BD d v]) := by
  cases dt <;> exact ⟨_, _, rfl⟩

theorem mistral_keeps (dt : Storage) (Q K V : RegionName) (sc : ℝ) (Bst Bsl Out : RegionName)
    (sqb sqh sqd skb skh skd svb svh svd sob soh sod kv : Nat) (sw : Int) (BM BD BN : Nat) :
    keepsStmts ctxX (((ContextAttnMistralKernel.originalKernel dt Q K V sc Bst Bsl Out sqb sqh sqd
      skb skh skd svb svh svd sob soh sod kv sw BM BD BN).toAlgKernel.body.drop 10).dropLast.dropLast.dropLast)
      = Bool.true := by
  cases dt <;> rfl

/-- Row `context_attn_mistral`: per-program write frame of the original kernel
(same footprint as `context_attn_nopad`; the sliding window only masks reads). -/
theorem context_attn_mistral_frame (dt : Storage) (Q K V : RegionName) (sc : ℝ)
    (Bst Bsl Out : RegionName)
    (sqb sqh sqd skb skh skd svb svh svd sob soh sod kv : Nat) (sw : Int) (BM BD BN G0 G1 G2 : Nat)
    (idx : GridIndex (grid3D G0 G1 G2)) (s t : BlockState)
    (h : exec (ContextAttnMistralKernel.originalKernel dt Q K V sc Bst Bsl Out sqb sqh sqd skb skh
      skd svb svh svd sob soh sod kv sw BM BD BN).toAlgKernel (s.withGridIndex idx) = some t) :
    ∀ r o, ¬ ctxFoot Out sob soh sod BM BD (ldI s Bst (idx.toPids 0)) (ldI s Bsl (idx.toPids 0))
      (idx.toPids 2) (idx.toPids 1) (r, o) → t.mem r o = s.mem r o := by
  obtain ⟨d, v, hb⟩ := mistral_split dt Q K V sc Bst Bsl Out sqb sqh sqd skb skh skd svb svh svd
    sob soh sod kv sw BM BD BN
  unfold exec at h
  rw [hb] at h
  obtain ⟨s1, s2, h1, hk, h2⟩ := split_run_post (mistral_keeps dt Q K V sc Bst Bsl Out sqb sqh sqd
    skb skh skd svb svh svd sob soh sod kv sw BM BD BN) h
  obtain ⟨hm, hb0, hh0, hl0, hs0, hd0, hm0⟩ := mistral_prefix (BN := BN) Bsl Bst idx s s1 h1
  have k := hk.2.2.2.2
  exact ctx_tail_frame v _ _ _ _ s s2 t
    ((k "cur_batch_in_all_start_index" (by simp [ctxX]) _ _).trans hs0)
    ((k "cur_batch_seq_len" (by simp [ctxX]) _ _).trans hl0)
    ((k "cur_head" (by simp [ctxX]) _ _).trans hh0)
    ((k "offs_d" (by simp [ctxX]) _ _).trans hd0)
    ((k "offs_m" (by simp [ctxX]) _ _).trans hm0)
    (hk.1.trans hm) h2

/-- Row `context_attn_mistral`: write frame, in-bounds writes, write-disjointness
and the whole-grid lift, under the premises of `context_attn_nopad_structural`.
Structural only; no floating-point value is claimed. -/
theorem context_attn_mistral_structural (dt : Storage) (Q K V : RegionName) (sc : ℝ)
    (Bst Bsl Out : RegionName)
    (sqb sqh sqd skb skh skd svb svh svd sob soh sod kv : Nat) (sw : Int) (BM BD BN G0 G1 G2 T : Nat)
    (s : BlockState)
    (hsd : 0 < sod) (hdh : BD * sod ≤ soh) (hho : G1 * soh ≤ sob)
    (hS : ∀ b < G0, 0 ≤ ldI s Bst b) (hT : ∀ b < G0, ldI s Bst b + ldI s Bsl b ≤ T)
    (hsep : ∀ b b', b < G0 → b' < G0 → b ≠ b' → ∀ p : Int,
      ldI s Bst b ≤ p → p < ldI s Bst b + ldI s Bsl b →
      ldI s Bst b' ≤ p → p < ldI s Bst b' + ldI s Bsl b' → False) :
    CtxStructural (ContextAttnMistralKernel.originalKernel dt Q K V sc Bst Bsl Out sqb sqh sqd skb
      skh skd svb svh svd sob soh sod kv sw BM BD BN).toAlgKernel (ldI s Bst) (ldI s Bsl) Out sob soh sod BM BD
      G0 G1 G2 T s :=
  ctx_structural_of_frame (ContextAttnMistralKernel.originalKernel dt Q K V sc Bst Bsl Out sqb sqh
    sqd skb skh skd svb svh svd sob soh sod kv sw BM BD BN).toAlgKernel (ldI s Bst) (ldI s Bsl) Out sob soh sod BM BD
    G0 G1 G2 T s hsd hdh hho hS hT hsep
    (fun idx => context_attn_mistral_frame dt Q K V sc Bst Bsl Out sqb sqh sqd skb skh skd svb svh
      svd sob soh sod kv sw BM BD BN G0 G1 G2 idx s)

end Mistral

/-! ## Row `context_attn_bloom` -/

section Bloom

open VeriTile.Bench.Repairs VeriTile.Bench.TritonBenchG.ContextAttnBloom

/-- The twelve address statements of the `bloom` original. -/
def bloomPre (Bst Bsl Pcl Bri : RegionName) (BM BD BN kv : Nat) : List Stmt :=
  [.assign .int [] "cur_batch" (Op.programId 0).castNatToInt,
   .assign .int [] "cur_head" (Op.programId 1).castNatToInt,
   .assign .int [] "start_m" (Op.programId 2).castNatToInt,
   .assign .int [] "cur_kv_head"
     (Op.truncDiv .nil (Op.ref .int [] "cur_head")
       ((Op.ne .int .nil (Op.constInt (Int.ofNat kv)) (Op.constInt 0)).intRequire
         (Op.constInt (Int.ofNat kv)))),
   .assign .int [] "cur_batch_in_all_start_index"
     (Op.load .int (.region (Region.cast Bst) (Op.ref .int [] "cur_batch").castIntToNat) .none),
   .assign .int [] "prompt_cache_len"
     (Op.load .int (.region (Region.cast Pcl) (Op.ref .int [] "cur_batch").castIntToNat) .none),
   .assign .int [] "cur_batch_seq_len"
     (Op.sub .int .nil
       (Op.load .int (.region (Region.cast Bsl) (Op.ref .int [] "cur_batch").castIntToNat) .none)
       (Op.ref .int [] "prompt_cache_len")),
   .assign .int [] "cur_batch_req_idx"
     (Op.load .int (.region (Region.cast Bri) (Op.ref .int [] "cur_batch").castIntToNat) .none),
   .assign .int [] "block_start_loc" (Op.mul .int .nil (Op.constInt (Int.ofNat BM)) (Op.ref .int [] "start_m")),
   .assign .int [BN] "offs_n" (Op.arange BN).castNatToInt,
   .assign .int [BD] "offs_d" (Op.arange BD).castNatToInt,
   .assign .int [BM] "offs_m" (Op.add .int .scalarL (Op.mul .int .nil (Op.ref .int [] "start_m") (Op.constInt (Int.ofNat BM))) (Op.arange BM).castNatToInt)]

theorem bloom_prefix {G0 G1 G2 BM BD BN kv : Nat} (Bst Bsl Pcl Bri : RegionName)
    (idx : GridIndex (grid3D G0 G1 G2)) (s s1 : BlockState)
    (h : stepStmts (bloomPre Bst Bsl Pcl Bri BM BD BN kv) (s.withGridIndex idx) = some s1) :
    s1.mem = s.mem ∧
    s1.regs .int [] "cur_head" = some (Tile.scalar (idx.toPids 1 : Int)) ∧
    s1.regs .int [] "cur_batch_seq_len" =
      some (Tile.scalar (ldI s (Region.cast Bsl) (idx.toPids 0) - ldI s (Region.cast Pcl) (idx.toPids 0))) ∧
    s1.regs .int [] "cur_batch_in_all_start_index" = some (Tile.scalar (ldI s (Region.cast Bst) (idx.toPids 0))) ∧
    s1.regs .int [BD] "offs_d" = some (Tile.vec fun i => ((i : Nat) : Int)) ∧
    s1.regs .int [BM] "offs_m" = some (Tile.vec fun i => (idx.toPids 2 : Int) * (BM : Int) + ((i : Nat) : Int)) := by
  by_cases hkv : kv = 0
  · simp [bloomPre, stepStmts, stepStmt, evalOp, hkv] at h
  simp [bloomPre, stepStmts, stepStmt, evalOp, hkv] at h
  subst h
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> simp [BlockState.setReg, ldI] <;> try rfl

/-- The `bloom` output store additionally masks lanes `c ≥ head_dim`, so its
writes lie in the context footprint with lane bound `min BD hdim`, that is
lanes `c < BD ∧ c < hdim`. -/
theorem bloom_tail_frame {Out : RegionName} {d : TileDType} {sobs soh sod BM BD hdim : Nat}
    (v : Op d [BM, BD]) (S L m0 hh : Int) (s s2 t : BlockState)
    (hS : s2.regs .int [] "cur_batch_in_all_start_index" = some (Tile.scalar S))
    (hL : s2.regs .int [] "cur_batch_seq_len" = some (Tile.scalar L))
    (hH : s2.regs .int [] "cur_head" = some (Tile.scalar hh))
    (hd : s2.regs .int [BD] "offs_d" = some (Tile.vec fun i => ((i : Nat) : Int)))
    (hm : s2.regs .int [BM] "offs_m" = some (Tile.vec fun i => m0 * (BM : Int) + ((i : Nat) : Int)))
    (hmem : s2.mem = s.mem)
    (h : stepStmts (ctxPost Out sobs soh sod BM BD ++
      [.store d [BM, BD] (.ptr (Op.ref .ptr [BM, BD] "out_ptrs")) v
        (.mask (Op.boolAnd Broadcast.nil.consL.consR
          (Op.lt .int .scalarR (Op.expandDim ⟨1, by simp⟩ (Op.ref .int [BM] "offs_m"))
            (Op.ref .int [] "cur_batch_seq_len"))
          (Op.lt .int .scalarR (Op.expandDim ⟨0, by simp⟩ (Op.ref .int [BD] "offs_d"))
            (Op.constNat hdim).castNatToInt)))]) s2 = some t) :
    ∀ r o, ¬ ctxFoot Out sobs soh sod BM (min BD hdim) S L m0 hh (r, o) → t.mem r o = s.mem r o := by
  simp only [ctxPost, List.cons_append, List.nil_append] at h
  obtain ⟨u1, hu1, h1⟩ := cons_inv h
  obtain ⟨v1, hv1, e1⟩ := assign_inv hu1
  obtain ⟨u2, hu2, h2⟩ := cons_inv h1
  obtain ⟨v2, hv2, e2⟩ := assign_inv hu2
  obtain ⟨ptrs, act, hp, hact, hw⟩ := store_ptr_writeWithin _ _ _ (single_run h2)
  have hm2 : u2.regs .int [BM] "offs_m" = some (Tile.vec fun i => m0 * (BM : Int) + ((i : Nat) : Int)) := by
    rw [e2, e1]; simp [BlockState.setReg, hm]
  have hd2 : u2.regs .int [BD] "offs_d" = some (Tile.vec fun i => ((i : Nat) : Int)) := by
    rw [e2, e1]; simp [BlockState.setReg, hd]
  have hL2 : u2.regs .int [] "cur_batch_seq_len" = some (Tile.scalar L) := by
    rw [e2, e1]; simp [BlockState.setReg, hL]
  have hp2 : u2.regs .ptr [BM, BD] "out_ptrs" = some v2 := by
    rw [e2]; simp [BlockState.setReg]
  have hmem2 : u2.mem = s.mem := by rw [e2, e1]; exact hmem
  simp [evalOp, hS, hH] at hv1
  erw [evalOp_expandDim_ref_of_regs _ _ _ _ _ _ hm, evalOp_expandDim_ref_of_regs _ _ _ _ _ _ hd] at hv1
  dsimp only [Option.bind] at hv1
  injection hv1 with hv1
  rw [e1] at hv2
  unfold evalOp at hv2
  simp [evalOp] at hv2
  rw [← hv1] at hv2
  simp [hp2] at hp
  unfold storeActive at hact
  simp only [Option.map] at hact
  unfold evalOp at hact
  unfold evalOp at hact
  erw [evalOp_expandDim_ref_of_regs _ _ _ _ _ _ hm2, evalOp_expandDim_ref_of_regs _ _ _ _ _ _ hd2] at hact
  have hc : evalOp (Op.constNat hdim).castNatToInt u2 = some (Tile.scalar (hdim : Int)) := by
    simp [evalOp]
  rw [evalOp_ref, hL2, hc] at hact
  have hact' : act = fun i => (Tile.bop (fun x y => x && y) Broadcast.nil.consL.consR
      (Tile.cop ComparableDType.int.lt Broadcast.scalarR
        (Tile.expandDim ⟨1, by simp⟩ (Tile.vec fun i => m0 * (BM : Int) + ((i : Nat) : Int)))
        (Tile.scalar L))
      (Tile.cop ComparableDType.int.lt Broadcast.scalarR
        (Tile.expandDim ⟨0, by simp⟩ (Tile.vec fun i => ((i : Nat) : Int)))
        (Tile.scalar (hdim : Int))) : Tile .bool [BM, BD]).data i := by
    exact (Option.some.inj hact).symm
  subst hact' hp
  intro r o hno
  rw [← hw r o ?_, hmem2]
  rintro ⟨i, hi, he⟩
  apply hno
  rw [← hv2] at he
  simp [Tile.ptrAdd, Tile.bop, Tile.cop, Tile.expandDim, NumericDType.add,
    NumericDType.mul, ComparableDType.lt] at he hi
  obtain ⟨rfl, rfl⟩ := he
  exact ⟨rfl, i.1.val, i.2.1.val, i.1.isLt, Nat.lt_min.2 ⟨i.2.1.isLt, by exact_mod_cast hi.2⟩, hi.1, rfl⟩

theorem bloom_split (dt : Storage) (Q K V : RegionName) (sc : ℝ) (Bst Bsl Out Rt Bri : RegionName)
    (sqb sqh sqd skb skh skd svb svh svd sob soh sod rtb rts kv : Nat) (Pcl : RegionName)
    (hdim BM BD BN : Nat) :
    ∃ (d : TileDType) (v : Op d [BM, BD]),
      (ContextAttnBloomSource.originalKernel dt Q K V sc Bst Bsl Out Rt Bri sqb sqh sqd skb skh skd svb svh svd sob soh sod rtb rts kv Pcl hdim BM BD BN).toAlgKernel.body =
      bloomPre Bst Bsl Pcl Bri BM BD BN kv ++
      (((ContextAttnBloomSource.originalKernel dt Q K V sc Bst Bsl Out Rt Bri sqb sqh sqd skb skh skd svb svh svd sob soh sod rtb rts kv Pcl hdim BM BD BN).toAlgKernel.body.drop 12).dropLast.dropLast.dropLast) ++
      (ctxPost Out sob soh sod BM BD ++
        [.store d [BM, BD] (.ptr (Op.ref .ptr [BM, BD] "out_ptrs")) v
          (.mask (Op.boolAnd Broadcast.nil.consL.consR
            (Op.lt .int .scalarR (Op.expandDim ⟨1, by simp⟩ (Op.ref .int [BM] "offs_m"))
              (Op.ref .int [] "cur_batch_seq_len"))
            (Op.lt .int .scalarR (Op.expandDim ⟨0, by simp⟩ (Op.ref .int [BD] "offs_d"))
              (Op.constNat hdim).castNatToInt)))]) := by
  cases dt <;> exact ⟨_, _, rfl⟩

theorem bloom_keeps (dt : Storage) (Q K V : RegionName) (sc : ℝ) (Bst Bsl Out Rt Bri : RegionName)
    (sqb sqh sqd skb skh skd svb svh svd sob soh sod rtb rts kv : Nat) (Pcl : RegionName)
    (hdim BM BD BN : Nat) :
    keepsStmts ctxX (((ContextAttnBloomSource.originalKernel dt Q K V sc Bst Bsl Out Rt Bri sqb sqh sqd skb skh skd svb svh svd sob soh sod rtb rts kv Pcl hdim BM BD BN).toAlgKernel.body.drop 12).dropLast.dropLast.dropLast) = Bool.true := by
  cases dt <;> rfl

/-- Row `context_attn_bloom`: per-program write frame of the original kernel.
The row length is `B_Seqlen[b] - b_prompt_cache_len[b]`, and the footprint
keeps the store's lane mask: lanes `c < min BD hdim`. -/
theorem context_attn_bloom_frame (dt : Storage) (Q K V : RegionName) (sc : ℝ) (Bst Bsl Out Rt Bri : RegionName)
    (sqb sqh sqd skb skh skd svb svh svd sob soh sod rtb rts kv : Nat) (Pcl : RegionName)
    (hdim BM BD BN : Nat) (G0 G1 G2 : Nat)
    (idx : GridIndex (grid3D G0 G1 G2)) (s t : BlockState)
    (h : exec (ContextAttnBloomSource.originalKernel dt Q K V sc Bst Bsl Out Rt Bri sqb sqh sqd skb skh skd svb svh svd sob soh sod rtb rts kv Pcl hdim BM BD BN).toAlgKernel (s.withGridIndex idx) = some t) :
    ∀ r o, ¬ ctxFoot Out sob soh sod BM (min BD hdim) (ldI s Bst (idx.toPids 0))
      (ldI s Bsl (idx.toPids 0) - ldI s Pcl (idx.toPids 0))
      (idx.toPids 2) (idx.toPids 1) (r, o) → t.mem r o = s.mem r o := by
  obtain ⟨d, v, hb⟩ := bloom_split dt Q K V sc Bst Bsl Out Rt Bri sqb sqh sqd skb skh skd svb svh svd sob soh sod rtb rts kv Pcl hdim BM BD BN
  unfold exec at h
  rw [hb] at h
  obtain ⟨s1, s2, h1, hk, h2⟩ := split_run_post (bloom_keeps dt Q K V sc Bst Bsl Out Rt Bri sqb sqh sqd skb skh skd svb svh svd sob soh sod rtb rts kv Pcl hdim BM BD BN) h
  obtain ⟨hm, hh0, hl0, hs0, hd0, hm0⟩ := bloom_prefix (G0 := G0) (G1 := G1) (G2 := G2) Bst Bsl Pcl Bri idx s s1 h1
  have k := hk.2.2.2.2
  exact bloom_tail_frame v _ _ _ _ s s2 t
    ((k "cur_batch_in_all_start_index" (by simp [ctxX]) _ _).trans hs0)
    ((k "cur_batch_seq_len" (by simp [ctxX]) _ _).trans hl0)
    ((k "cur_head" (by simp [ctxX]) _ _).trans hh0)
    ((k "offs_d" (by simp [ctxX]) _ _).trans hd0)
    ((k "offs_m" (by simp [ctxX]) _ _).trans hm0)
    (hk.1.trans hm) h2

/-- Row `context_attn_bloom`: write frame, in-bounds writes, write-disjointness
and the whole-grid lift, with row lengths `B_Seqlen[b] - b_prompt_cache_len[b]`
in the premises of `context_attn_nopad_structural`. The footprint keeps the
store's lane mask (lanes `c < min BD hdim`), so the stride premise is
`hdim * sod ≤ soh`. It holds at the wrapper's canonical strides
(`soh = head_dim`, `sod = 1`) for every accepted head size, including sizes
that are not powers of two, where `BD = next_power_of_2(head_dim) > soh`.
Structural only; no floating-point value is claimed. -/
theorem context_attn_bloom_structural (dt : Storage) (Q K V : RegionName) (sc : ℝ) (Bst Bsl Out Rt Bri : RegionName)
    (sqb sqh sqd skb skh skd svb svh svd sob soh sod rtb rts kv : Nat) (Pcl : RegionName)
    (hdim BM BD BN : Nat) (G0 G1 G2 T : Nat) (s : BlockState)
    (hsd : 0 < sod) (hdh : hdim * sod ≤ soh) (hho : G1 * soh ≤ sob)
    (hS : ∀ b < G0, 0 ≤ ldI s Bst b)
    (hT : ∀ b < G0, ldI s Bst b + (ldI s Bsl b - ldI s Pcl b) ≤ T)
    (hsep : ∀ b b', b < G0 → b' < G0 → b ≠ b' → ∀ p : Int,
      ldI s Bst b ≤ p → p < ldI s Bst b + (ldI s Bsl b - ldI s Pcl b) →
      ldI s Bst b' ≤ p → p < ldI s Bst b' + (ldI s Bsl b' - ldI s Pcl b') → False) :
    CtxStructural (ContextAttnBloomSource.originalKernel dt Q K V sc Bst Bsl Out Rt Bri sqb sqh sqd skb skh skd svb svh svd sob soh sod rtb rts kv Pcl hdim BM BD BN).toAlgKernel (ldI s Bst) (fun b => ldI s Bsl b - ldI s Pcl b) Out
      sob soh sod BM (min BD hdim) G0 G1 G2 T s :=
  ctx_structural_of_frame (ContextAttnBloomSource.originalKernel dt Q K V sc Bst Bsl Out Rt Bri sqb sqh sqd skb skh skd svb svh svd sob soh sod rtb rts kv Pcl hdim BM BD BN).toAlgKernel (ldI s Bst) (fun b => ldI s Bsl b - ldI s Pcl b) Out
    sob soh sod BM (min BD hdim) G0 G1 G2 T s hsd
    (le_trans (Nat.mul_le_mul_right _ (Nat.min_le_right _ _)) hdh) hho hS hT hsep
    (fun idx => context_attn_bloom_frame dt Q K V sc Bst Bsl Out Rt Bri sqb sqh sqd skb skh skd svb svh svd sob soh sod rtb rts kv Pcl hdim BM BD BN G0 G1 G2 idx s)

end Bloom

/-- Structural conclusion for a context-attention row on the 2D grid
`(query block, batch * H + head)`: as `CtxStructural`, with batch `pid1 / H`
and head `pid1 % H`. -/
def CtxStructural2 (k : Kernel) (St Ln : Nat → Int) (Out : RegionName)
    (sob soh sod BM BD H G0 G1 T : Nat) (s : BlockState) : Prop :=
  let Foot := fun idx : GridIndex (grid2D G0 G1) =>
    ctxFoot Out sob soh sod BM BD (St (idx.toPids 1 / H)) (Ln (idx.toPids 1 / H))
      (idx.toPids 0) (idx.toPids 1 % H)
  (∀ i j : GridIndex (grid2D G0 G1), i ≠ j → ∀ a, Foot i a → Foot j a → False) ∧
  (∀ idx a, Foot idx a → a.1 = Out ∧ a.2 < T * sob) ∧
  (∀ F, Kernel.GridLaunchedOrdinary k (grid2D G0 G1) s F →
    ∀ r o, (∀ idx, ¬ Foot idx (r, o)) → F.mem r o = s.mem r o) ∧
  ((∀ idx : GridIndex (grid2D G0 G1), ∃ t, exec k (s.withGridIndex idx) = some t) →
    ∃ F, ∃ hL : Kernel.GridLaunchedOrdinary k (grid2D G0 G1) s F,
      ∀ idx, (hL.frames idx).writes = Foot idx)

theorem ctx_structural2_of_frame (k : Kernel) (St Ln : Nat → Int) (Out : RegionName)
    (sob soh sod BM BD H B G0 G1 T : Nat) (s : BlockState)
    (hsd : 0 < sod) (hdh : BD * sod ≤ soh) (hho : H * soh ≤ sob) (hH : 0 < H) (hG : G1 ≤ B * H)
    (hS : ∀ b < B, 0 ≤ St b) (hT : ∀ b < B, St b + Ln b ≤ T)
    (hsep : ∀ b b', b < B → b' < B → b ≠ b' → ∀ p : Int,
      St b ≤ p → p < St b + Ln b → St b' ≤ p → p < St b' + Ln b' → False)
    (hP : ∀ (idx : GridIndex (grid2D G0 G1)) (t : BlockState),
      exec k (s.withGridIndex idx) = some t →
      ∀ r o, ¬ ctxFoot Out sob soh sod BM BD (St (idx.toPids 1 / H)) (Ln (idx.toPids 1 / H))
        (idx.toPids 0) (idx.toPids 1 % H) (r, o) → t.mem r o = s.mem r o) :
    CtxStructural2 k St Ln Out sob soh sod BM BD H G0 G1 T s := by
  unfold CtxStructural2
  intro Foot
  have hb : ∀ idx : GridIndex (grid2D G0 G1), idx.toPids 1 / H < B := fun idx =>
    (Nat.div_lt_iff_lt_mul hH).2 (lt_of_lt_of_le (grid2D_pid1_lt idx) hG)
  have hD : ∀ i j : GridIndex (grid2D G0 G1), i ≠ j → ∀ a, Foot i a → Foot j a → False := by
    intro i j hij a h1 h2
    obtain ⟨e0, e1, e2⟩ := ctxFoot_disjoint hsd hdh hho (Nat.mod_lt _ hH) (Nat.mod_lt _ hH)
      (hS _ (hb i)) (hS _ (hb j)) (fun hne p => hsep _ _ (hb i) (hb j) hne p)
      (fun e => by rw [e]) h1 h2
    refine hij (grid2D_ext e2 ?_)
    rw [← Nat.div_add_mod (i.toPids 1) H, ← Nat.div_add_mod (j.toPids 1) H, e0, e1]
  refine ⟨hD, fun idx a ha => ?_, fun _ hL => launch_frame Foot hP hL,
    launch_of_runs Foot hP hD⟩
  exact ctxFoot_inBounds hsd hdh hho (Nat.mod_lt _ hH) (hS _ (hb idx)) (hT _ (hb idx)) ha

/-! ## Rows `context_attn_fwd` and `context_attn_llama` (grid `(query block, batch * H + head)`) -/

section Fwd

open VeriTile.Bench.Repairs VeriTile.Bench.TritonBenchG.ContextAttnFwd


theorem int_add_def (x y : Int) : NumericDType.int.add x y = x + y := rfl
theorem int_sub_def (x y : Int) : NumericDType.int.sub x y = x - y := rfl
theorem int_mul_def (x y : Int) : NumericDType.int.mul x y = x * y := rfl
theorem int_floorDiv_def (x y : Int) : IntegralDType.int.floorDiv x y = x / y := rfl
theorem int_lt_def (x y : Int) : ComparableDType.int.lt x y = decide (x < y) := rfl

/-- `cur_bh // H` and `cur_bh % H` on the program id. -/
def bhPre (H kv : Nat) : List Stmt :=
  [.assign .int [] "start_m" (Op.programId 0).castNatToInt,
   .assign .int [] "cur_bh" (Op.programId 1).castNatToInt,
   .assign .int [] "cur_batch"
     (Op.truncDiv .nil (Op.ref .int [] "cur_bh")
       ((Op.ne .int .nil (Op.constInt (Int.ofNat H)) (Op.constInt 0)).intRequire (Op.constInt (Int.ofNat H)))),
   .assign .int [] "cur_head"
     (Op.truncMod .nil (Op.ref .int [] "cur_bh")
       ((Op.ne .int .nil (Op.constInt (Int.ofNat H)) (Op.constInt 0)).intRequire (Op.constInt (Int.ofNat H)))),
   .assign .int [] "cur_kv_head"
     (Op.truncDiv .nil (Op.ref .int [] "cur_head")
       ((Op.ne .int .nil (Op.constInt (Int.ofNat kv)) (Op.constInt 0)).intRequire (Op.constInt (Int.ofNat kv))))]

/-- The twelve address statements of the `fwd` original. -/
def fwdPre (Bst Bsl Pcl : RegionName) (H kv BM BD BN : Nat) : List Stmt :=
  bhPre H kv ++
  [.assign .int [] "prompt_cache_len"
     (Op.load .int (.region (Region.cast Pcl) (Op.ref .int [] "cur_batch").castIntToNat) .none),
   .assign .int [] "cur_batch_in_all_start_index"
     (Op.load .int (.region (Region.cast Bst) (Op.ref .int [] "cur_batch").castIntToNat) .none),
   .assign .int [] "cur_batch_seq_len"
     (Op.sub .int .nil
       (Op.load .int (.region (Region.cast Bsl) (Op.ref .int [] "cur_batch").castIntToNat) .none)
       (Op.ref .int [] "prompt_cache_len")),
   .assign .int [] "block_start_loc" (Op.mul .int .nil (Op.constInt (Int.ofNat BM)) (Op.ref .int [] "start_m")),
   .assign .int [BN] "offs_n" (Op.arange BN).castNatToInt,
   .assign .int [BD] "offs_d" (Op.arange BD).castNatToInt,
   .assign .int [BM] "offs_m"
     (Op.add .int .scalarL (Op.ref .int [] "block_start_loc") (Op.arange BM).castNatToInt)]

theorem fwd_prefix {G0 G1 H kv BM BD BN : Nat} (Bst Bsl Pcl : RegionName)
    (idx : GridIndex (grid2D G0 G1)) (s s1 : BlockState)
    (h : stepStmts (fwdPre Bst Bsl Pcl H kv BM BD BN) (s.withGridIndex idx) = some s1) :
    s1.mem = s.mem ∧
    s1.regs .int [] "cur_head" = some (Tile.scalar ((idx.toPids 1 % H : Nat) : Int)) ∧
    s1.regs .int [] "cur_batch_seq_len" =
      some (Tile.scalar (ldI s (Region.cast Bsl) (idx.toPids 1 / H) - ldI s (Region.cast Pcl) (idx.toPids 1 / H))) ∧
    s1.regs .int [] "cur_batch_in_all_start_index" = some (Tile.scalar (ldI s (Region.cast Bst) (idx.toPids 1 / H))) ∧
    s1.regs .int [BD] "offs_d" = some (Tile.vec fun i => ((i : Nat) : Int)) ∧
    s1.regs .int [BM] "offs_m" = some (Tile.vec fun i => (idx.toPids 0 : Int) * (BM : Int) + ((i : Nat) : Int)) := by
  by_cases hH : H = 0
  · simp [fwdPre, bhPre, stepStmts, stepStmt, evalOp, hH] at h
  by_cases hkv : kv = 0
  · simp [fwdPre, bhPre, stepStmts, stepStmt, evalOp, hH, hkv] at h
  simp [fwdPre, bhPre, stepStmts, stepStmt, evalOp, hH, hkv] at h
  subst h
  have hp0 : (s.withGridIndex idx).pids 0 = idx.toPids 0 := rfl
  have hp1 : (s.withGridIndex idx).pids 1 = idx.toPids 1 := rfl
  have hrd : ∀ r o, (s.withGridIndex idx).readMemValue .int r o = s.readMemValue .int r o :=
    fun _ _ => rfl
  have hq : (if NumericDType.int.add ((idx.toPids 1 : Nat) : Int) 0 < 0 then
      NumericDType.int.sub 0 (NumericDType.int.sub 0 (NumericDType.int.add ((idx.toPids 1 : Nat) : Int) 0) /
        NumericDType.int.add 0 (H : Int))
      else NumericDType.int.add ((idx.toPids 1 : Nat) : Int) 0 / NumericDType.int.add 0 (H : Int)) =
      ((idx.toPids 1 / H : Nat) : Int) := by
    simp [NumericDType.add]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> simp [BlockState.setReg, ldI, hp0, hp1, hrd, hq] <;> try rfl
  all_goals (ext i; simp only [Tile.bop, Tile.cop, Tile.select, Tile.scalar, Tile.vec, int_add_def,
    int_sub_def, int_mul_def, int_floorDiv_def, int_lt_def])
  · simp [Int.emod_def]
  · rw [mul_comm]; rfl

theorem fwd_split (dt : Storage) (Q K V : RegionName) (sc : ℝ) (Out Bst Bsl Pcl : RegionName)
    (sqb sqh sqd skb skh sks skd svb svh svs svd sob soh sod kv H BD BM BN : Nat) :
    ∃ (d : TileDType) (v : Op d [BM, BD]),
      (ContextAttnFwd.originalKernel dt Q K V sc Out Bst Bsl Pcl sqb sqh sqd skb skh sks skd svb svh svs svd sob soh sod kv H BD BM BN).toAlgKernel.body =
      fwdPre Bst Bsl Pcl H kv BM BD BN ++
      (((ContextAttnFwd.originalKernel dt Q K V sc Out Bst Bsl Pcl sqb sqh sqd skb skh sks skd svb svh svs svd sob soh sod kv H BD BM BN).toAlgKernel.body.drop 12).dropLast.dropLast.dropLast) ++
      (ctxPost Out sob soh sod BM BD ++ [ctxStore BM BD d v]) := by
  cases dt <;> exact ⟨_, _, rfl⟩

theorem fwd_keeps (dt : Storage) (Q K V : RegionName) (sc : ℝ) (Out Bst Bsl Pcl : RegionName)
    (sqb sqh sqd skb skh sks skd svb svh svs svd sob soh sod kv H BD BM BN : Nat) :
    keepsStmts ctxX (((ContextAttnFwd.originalKernel dt Q K V sc Out Bst Bsl Pcl sqb sqh sqd skb skh sks skd svb svh svs svd sob soh sod kv H BD BM BN).toAlgKernel.body.drop 12).dropLast.dropLast.dropLast) = Bool.true := by
  cases dt <;> rfl

/-- Row `context_attn_fwd`: per-program write frame of the original kernel
(batch `pid1 / H`, head `pid1 % H`, row length `B_Seqlen[b] - b_prompt_cache_len[b]`). -/
theorem context_attn_fwd_frame (dt : Storage) (Q K V : RegionName) (sc : ℝ) (Out Bst Bsl Pcl : RegionName)
    (sqb sqh sqd skb skh sks skd svb svh svs svd sob soh sod kv H BD BM BN : Nat) (G0 G1 : Nat)
    (idx : GridIndex (grid2D G0 G1)) (s t : BlockState)
    (h : exec (ContextAttnFwd.originalKernel dt Q K V sc Out Bst Bsl Pcl sqb sqh sqd skb skh sks skd svb svh svs svd sob soh sod kv H BD BM BN).toAlgKernel (s.withGridIndex idx) = some t) :
    ∀ r o, ¬ ctxFoot Out sob soh sod BM BD (ldI s Bst (idx.toPids 1 / H))
      (ldI s Bsl (idx.toPids 1 / H) - ldI s Pcl (idx.toPids 1 / H))
      (idx.toPids 0) (idx.toPids 1 % H) (r, o) → t.mem r o = s.mem r o := by
  obtain ⟨d, v, hb⟩ := fwd_split dt Q K V sc Out Bst Bsl Pcl sqb sqh sqd skb skh sks skd svb svh svs svd sob soh sod kv H BD BM BN
  unfold exec at h
  rw [hb] at h
  obtain ⟨s1, s2, h1, hk, h2⟩ := split_run_post (fwd_keeps dt Q K V sc Out Bst Bsl Pcl sqb sqh sqd skb skh sks skd svb svh svs svd sob soh sod kv H BD BM BN) h
  obtain ⟨hm, hh0, hl0, hs0, hd0, hm0⟩ := fwd_prefix Bst Bsl Pcl idx s s1 h1
  have k := hk.2.2.2.2
  exact ctx_tail_frame v _ _ _ _ s s2 t
    ((k "cur_batch_in_all_start_index" (by simp [ctxX]) _ _).trans hs0)
    ((k "cur_batch_seq_len" (by simp [ctxX]) _ _).trans hl0)
    ((k "cur_head" (by simp [ctxX]) _ _).trans hh0)
    ((k "offs_d" (by simp [ctxX]) _ _).trans hd0)
    ((k "offs_m" (by simp [ctxX]) _ _).trans hm0)
    (hk.1.trans hm) h2

/-- Row `context_attn_fwd`: write frame, in-bounds writes, write-disjointness and
the whole-grid lift. Premises: `0 < sod`, `BD * sod ≤ soh`, `H * soh ≤ sob`,
`0 < H`, `G1 ≤ B * H`; for the `B` batches, nonnegative starts, token ranges
`[B_Start_Loc[b], B_Start_Loc[b] + B_Seqlen[b] - b_prompt_cache_len[b])` ending by
`T` and pairwise disjoint. Structural only; no floating-point value is claimed. -/
theorem context_attn_fwd_structural (dt : Storage) (Q K V : RegionName) (sc : ℝ) (Out Bst Bsl Pcl : RegionName)
    (sqb sqh sqd skb skh sks skd svb svh svs svd sob soh sod kv H BD BM BN : Nat) (B G0 G1 T : Nat) (s : BlockState)
    (hsd : 0 < sod) (hdh : BD * sod ≤ soh) (hho : H * soh ≤ sob) (hH : 0 < H) (hG : G1 ≤ B * H)
    (hS : ∀ b < B, 0 ≤ ldI s Bst b)
    (hT : ∀ b < B, ldI s Bst b + (ldI s Bsl b - ldI s Pcl b) ≤ T)
    (hsep : ∀ b b', b < B → b' < B → b ≠ b' → ∀ p : Int,
      ldI s Bst b ≤ p → p < ldI s Bst b + (ldI s Bsl b - ldI s Pcl b) →
      ldI s Bst b' ≤ p → p < ldI s Bst b' + (ldI s Bsl b' - ldI s Pcl b') → False) :
    CtxStructural2 (ContextAttnFwd.originalKernel dt Q K V sc Out Bst Bsl Pcl sqb sqh sqd skb skh sks skd svb svh svs svd sob soh sod kv H BD BM BN).toAlgKernel (ldI s Bst) (fun b => ldI s Bsl b - ldI s Pcl b) Out
      sob soh sod BM BD H G0 G1 T s :=
  ctx_structural2_of_frame (ContextAttnFwd.originalKernel dt Q K V sc Out Bst Bsl Pcl sqb sqh sqd skb skh sks skd svb svh svs svd sob soh sod kv H BD BM BN).toAlgKernel (ldI s Bst) (fun b => ldI s Bsl b - ldI s Pcl b) Out
    sob soh sod BM BD H B G0 G1 T s hsd hdh hho hH hG hS hT hsep
    (fun idx => context_attn_fwd_frame dt Q K V sc Out Bst Bsl Pcl sqb sqh sqd skb skh sks skd svb svh svs svd sob soh sod kv H BD BM BN G0 G1 idx s)

/-- The thirteen address statements of the `llama` original. -/
def llamaPre (Bst Bsl Pcl Bri : RegionName) (H kv BM BD BN : Nat) : List Stmt :=
  bhPre H kv ++
  [.assign .int [] "cur_batch_in_all_start_index"
     (Op.load .int (.region (Region.cast Bst) (Op.ref .int [] "cur_batch").castIntToNat) .none),
   .assign .int [] "prompt_cache_len"
     (Op.load .int (.region (Region.cast Pcl) (Op.ref .int [] "cur_batch").castIntToNat) .none),
   .assign .int [] "cur_batch_seq_len"
     (Op.sub .int .nil
       (Op.load .int (.region (Region.cast Bsl) (Op.ref .int [] "cur_batch").castIntToNat) .none)
       (Op.ref .int [] "prompt_cache_len")),
   .assign .int [] "cur_batch_req_idx"
     (Op.load .int (.region (Region.cast Bri) (Op.ref .int [] "cur_batch").castIntToNat) .none),
   .assign .int [] "block_start_loc" (Op.mul .int .nil (Op.constInt (Int.ofNat BM)) (Op.ref .int [] "start_m")),
   .assign .int [BN] "offs_n" (Op.arange BN).castNatToInt,
   .assign .int [BD] "offs_d" (Op.arange BD).castNatToInt,
   .assign .int [BM] "offs_m"
     (Op.add .int .scalarL (Op.ref .int [] "block_start_loc") (Op.arange BM).castNatToInt)]

theorem llama_prefix {G0 G1 H kv BM BD BN : Nat} (Bst Bsl Pcl Bri : RegionName)
    (idx : GridIndex (grid2D G0 G1)) (s s1 : BlockState)
    (h : stepStmts (llamaPre Bst Bsl Pcl Bri H kv BM BD BN) (s.withGridIndex idx) = some s1) :
    s1.mem = s.mem ∧
    s1.regs .int [] "cur_head" = some (Tile.scalar ((idx.toPids 1 % H : Nat) : Int)) ∧
    s1.regs .int [] "cur_batch_seq_len" =
      some (Tile.scalar (ldI s (Region.cast Bsl) (idx.toPids 1 / H) - ldI s (Region.cast Pcl) (idx.toPids 1 / H))) ∧
    s1.regs .int [] "cur_batch_in_all_start_index" = some (Tile.scalar (ldI s (Region.cast Bst) (idx.toPids 1 / H))) ∧
    s1.regs .int [BD] "offs_d" = some (Tile.vec fun i => ((i : Nat) : Int)) ∧
    s1.regs .int [BM] "offs_m" = some (Tile.vec fun i => (idx.toPids 0 : Int) * (BM : Int) + ((i : Nat) : Int)) := by
  by_cases hH : H = 0
  · simp [llamaPre, bhPre, stepStmts, stepStmt, evalOp, hH] at h
  by_cases hkv : kv = 0
  · simp [llamaPre, bhPre, stepStmts, stepStmt, evalOp, hH, hkv] at h
  simp [llamaPre, bhPre, stepStmts, stepStmt, evalOp, hH, hkv] at h
  subst h
  have hp0 : (s.withGridIndex idx).pids 0 = idx.toPids 0 := rfl
  have hp1 : (s.withGridIndex idx).pids 1 = idx.toPids 1 := rfl
  have hrd : ∀ r o, (s.withGridIndex idx).readMemValue .int r o = s.readMemValue .int r o :=
    fun _ _ => rfl
  have hq : (if NumericDType.int.add ((idx.toPids 1 : Nat) : Int) 0 < 0 then
      NumericDType.int.sub 0 (NumericDType.int.sub 0 (NumericDType.int.add ((idx.toPids 1 : Nat) : Int) 0) /
        NumericDType.int.add 0 (H : Int))
      else NumericDType.int.add ((idx.toPids 1 : Nat) : Int) 0 / NumericDType.int.add 0 (H : Int)) =
      ((idx.toPids 1 / H : Nat) : Int) := by
    simp [NumericDType.add]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> simp [BlockState.setReg, ldI, hp0, hp1, hrd, hq] <;> try rfl
  all_goals (ext i; simp only [Tile.bop, Tile.cop, Tile.select, Tile.scalar, Tile.vec, int_add_def,
    int_sub_def, int_mul_def, int_floorDiv_def, int_lt_def])
  · simp [Int.emod_def]
  · rw [mul_comm]; rfl

theorem llama_split (dt : VeriTile.Bench.TritonBenchG.ContextAttnLlama.Storage) (Q K V : RegionName) (sc : ℝ)
    (Out Bst Bsl Rt Bri Pcl : RegionName)
    (sqb sqh sqd skb skh skd svb svh svd sob soh sod rtb rts kv H BD BM BN : Nat) :
    ∃ (d : TileDType) (v : Op d [BM, BD]),
      (ContextAttnLlama.originalKernel dt Q K V sc Out Bst Bsl Rt Bri Pcl sqb sqh sqd skb skh skd svb svh svd sob soh sod rtb rts kv H BD BM BN).toAlgKernel.body =
      llamaPre Bst Bsl Pcl Bri H kv BM BD BN ++
      (((ContextAttnLlama.originalKernel dt Q K V sc Out Bst Bsl Rt Bri Pcl sqb sqh sqd skb skh skd svb svh svd sob soh sod rtb rts kv H BD BM BN).toAlgKernel.body.drop 13).dropLast.dropLast.dropLast) ++
      (ctxPost Out sob soh sod BM BD ++ [ctxStore BM BD d v]) := by
  cases dt <;> exact ⟨_, _, rfl⟩

theorem llama_keeps (dt : VeriTile.Bench.TritonBenchG.ContextAttnLlama.Storage) (Q K V : RegionName) (sc : ℝ)
    (Out Bst Bsl Rt Bri Pcl : RegionName)
    (sqb sqh sqd skb skh skd svb svh svd sob soh sod rtb rts kv H BD BM BN : Nat) :
    keepsStmts ctxX (((ContextAttnLlama.originalKernel dt Q K V sc Out Bst Bsl Rt Bri Pcl sqb sqh sqd skb skh skd svb svh svd sob soh sod rtb rts kv H BD BM BN).toAlgKernel.body.drop 13).dropLast.dropLast.dropLast) = Bool.true := by
  cases dt <;> rfl

/-- Row `context_attn_llama`: per-program write frame of the original kernel
(same footprint as `context_attn_fwd`). -/
theorem context_attn_llama_frame (dt : VeriTile.Bench.TritonBenchG.ContextAttnLlama.Storage) (Q K V : RegionName) (sc : ℝ)
    (Out Bst Bsl Rt Bri Pcl : RegionName)
    (sqb sqh sqd skb skh skd svb svh svd sob soh sod rtb rts kv H BD BM BN : Nat) (G0 G1 : Nat)
    (idx : GridIndex (grid2D G0 G1)) (s t : BlockState)
    (h : exec (ContextAttnLlama.originalKernel dt Q K V sc Out Bst Bsl Rt Bri Pcl sqb sqh sqd skb skh skd svb svh svd sob soh sod rtb rts kv H BD BM BN).toAlgKernel (s.withGridIndex idx) = some t) :
    ∀ r o, ¬ ctxFoot Out sob soh sod BM BD (ldI s Bst (idx.toPids 1 / H))
      (ldI s Bsl (idx.toPids 1 / H) - ldI s Pcl (idx.toPids 1 / H))
      (idx.toPids 0) (idx.toPids 1 % H) (r, o) → t.mem r o = s.mem r o := by
  obtain ⟨d, v, hb⟩ := llama_split dt Q K V sc Out Bst Bsl Rt Bri Pcl sqb sqh sqd skb skh skd svb svh svd sob soh sod rtb rts kv H BD BM BN
  unfold exec at h
  rw [hb] at h
  obtain ⟨s1, s2, h1, hk, h2⟩ := split_run_post (llama_keeps dt Q K V sc Out Bst Bsl Rt Bri Pcl sqb sqh sqd skb skh skd svb svh svd sob soh sod rtb rts kv H BD BM BN) h
  obtain ⟨hm, hh0, hl0, hs0, hd0, hm0⟩ := llama_prefix Bst Bsl Pcl Bri idx s s1 h1
  have k := hk.2.2.2.2
  exact ctx_tail_frame v _ _ _ _ s s2 t
    ((k "cur_batch_in_all_start_index" (by simp [ctxX]) _ _).trans hs0)
    ((k "cur_batch_seq_len" (by simp [ctxX]) _ _).trans hl0)
    ((k "cur_head" (by simp [ctxX]) _ _).trans hh0)
    ((k "offs_d" (by simp [ctxX]) _ _).trans hd0)
    ((k "offs_m" (by simp [ctxX]) _ _).trans hm0)
    (hk.1.trans hm) h2

/-- Row `context_attn_llama`: write frame, in-bounds writes, write-disjointness
and the whole-grid lift, under the premises of `context_attn_fwd_structural`.
Structural only; no floating-point value is claimed. -/
theorem context_attn_llama_structural (dt : VeriTile.Bench.TritonBenchG.ContextAttnLlama.Storage) (Q K V : RegionName) (sc : ℝ)
    (Out Bst Bsl Rt Bri Pcl : RegionName)
    (sqb sqh sqd skb skh skd svb svh svd sob soh sod rtb rts kv H BD BM BN : Nat) (B G0 G1 T : Nat) (s : BlockState)
    (hsd : 0 < sod) (hdh : BD * sod ≤ soh) (hho : H * soh ≤ sob) (hH : 0 < H) (hG : G1 ≤ B * H)
    (hS : ∀ b < B, 0 ≤ ldI s Bst b)
    (hT : ∀ b < B, ldI s Bst b + (ldI s Bsl b - ldI s Pcl b) ≤ T)
    (hsep : ∀ b b', b < B → b' < B → b ≠ b' → ∀ p : Int,
      ldI s Bst b ≤ p → p < ldI s Bst b + (ldI s Bsl b - ldI s Pcl b) →
      ldI s Bst b' ≤ p → p < ldI s Bst b' + (ldI s Bsl b' - ldI s Pcl b') → False) :
    CtxStructural2 (ContextAttnLlama.originalKernel dt Q K V sc Out Bst Bsl Rt Bri Pcl sqb sqh sqd skb skh skd svb svh svd sob soh sod rtb rts kv H BD BM BN).toAlgKernel (ldI s Bst) (fun b => ldI s Bsl b - ldI s Pcl b) Out
      sob soh sod BM BD H G0 G1 T s :=
  ctx_structural2_of_frame (ContextAttnLlama.originalKernel dt Q K V sc Out Bst Bsl Rt Bri Pcl sqb sqh sqd skb skh skd svb svh svd sob soh sod rtb rts kv H BD BM BN).toAlgKernel (ldI s Bst) (fun b => ldI s Bsl b - ldI s Pcl b) Out
    sob soh sod BM BD H B G0 G1 T s hsd hdh hho hH hG hS hT hsep
    (fun idx => context_attn_llama_frame dt Q K V sc Out Bst Bsl Rt Bri Pcl sqb sqh sqd skb skh skd svb svh svd sob soh sod rtb rts kv H BD BM BN G0 G1 idx s)

end Fwd

/-! ## Witness -/

/-- The premises can be satisfied and the footprints are not empty: two batches
with starts `0, 2` and lengths `2`, `BM = BD = 2`, `sod = 1`, `soh = 2`,
`sob = 2`, one head, `T = 4`; for the 2D rows also `H = 1`, `B = 2`, `G1 = 2`.
Batch 1 writes cell 4 and batch 0 does not. -/
theorem witness_ctx :
    (0 < 1 ∧ 2 * 1 ≤ 2 ∧ 1 * 2 ≤ 2) ∧ (0 < 1 ∧ 2 ≤ 2 * 1) ∧
    (∀ b : Nat, b < 2 → 0 ≤ 2 * (b : Int)) ∧ (∀ b : Nat, b < 2 → 2 * (b : Int) + 2 ≤ 4) ∧
    (∀ b b' : Nat, b < 2 → b' < 2 → b ≠ b' → ∀ p : Int,
      2 * (b : Int) ≤ p → p < 2 * b + 2 → 2 * (b' : Int) ≤ p → p < 2 * b' + 2 → False) ∧
    ctxFoot "Out" 2 2 1 2 2 2 2 0 0 ("Out", 4) ∧ ¬ ctxFoot "Out" 2 2 1 2 2 0 2 0 0 ("Out", 4) := by
  refine ⟨by decide, by decide, fun b _ => by omega, fun b hb => by omega,
    fun b b' hb hb' hne p h1 h2 h3 h4 => hne (by omega), ⟨rfl, 0, 0, by decide, by decide, by decide, rfl⟩, ?_⟩
  rintro ⟨-, r, c, hr, hc, -, he⟩
  have : (4 : Nat) = (r * 2 + c : Nat) := by
    have h := he
    simp only at h
    omega
  omega

/-! ## Audits -/

#axiomsClean context_attn_nopad_frame

#axiomsClean context_attn_nopad_structural

#axiomsClean context_attn_mistral_frame

#axiomsClean context_attn_mistral_structural

#axiomsClean context_attn_bloom_frame

#axiomsClean context_attn_bloom_structural

#axiomsClean context_attn_fwd_frame

#axiomsClean context_attn_fwd_structural

#axiomsClean context_attn_llama_frame

#axiomsClean context_attn_llama_structural

#axiomsClean witness_ctx

/--
info: Trust assumptions used by context_attn_nopad_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions context_attn_nopad_frame

/--
info: Trust assumptions used by context_attn_nopad_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions context_attn_nopad_structural

/--
info: Trust assumptions used by context_attn_mistral_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions context_attn_mistral_frame

/--
info: Trust assumptions used by context_attn_mistral_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions context_attn_mistral_structural

/--
info: Trust assumptions used by context_attn_bloom_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions context_attn_bloom_frame

/--
info: Trust assumptions used by context_attn_bloom_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions context_attn_bloom_structural

/--
info: Trust assumptions used by context_attn_fwd_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions context_attn_fwd_frame

/--
info: Trust assumptions used by context_attn_fwd_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions context_attn_fwd_structural

/--
info: Trust assumptions used by context_attn_llama_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions context_attn_llama_frame

/--
info: Trust assumptions used by context_attn_llama_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions context_attn_llama_structural

/--
info: Trust assumptions used by witness_ctx:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_ctx

end VeriTile.Bench.Equiv.Examples.StructuralAttn3
