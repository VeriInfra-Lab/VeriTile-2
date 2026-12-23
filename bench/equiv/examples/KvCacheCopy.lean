import bench.nanogpt.embedding.triton.Forward
import bench.tritonbench_g.kv_cache_copy.Kernels

/-! UNSIGNED (#2686). Original seqlen-1 paged K/V copy
(`_copy_to_kvcache_seqlen1_kernel`) over every ordinary launch of the
`(sequence, head)` grid. The proof inducts over the `static_range` loop the
front end produces and uses the context length and block table read from
memory, with Python floor division and modulo as lowered. FP32 payloads are
copied as opaque reals. Named premises: positive block size, context lengths at
least 1, and injective cache addressing (`CacheInj`). No claim about allocation
sizes, int32 overflow, host checks or execution on a device. -/

namespace VeriTile.Bench.Repairs.KvCacheCopy.Structural
open VeriTile.Triton NanoGPT.Embedding Source
set_option maxHeartbeats 4000000
set_option maxRecDepth 8000
attribute [local simp] ComputeExpr.toAlgorithm? ComputeOp.toAlgorithm? ComputeDType.eraseDType

private theorem loop_wrap {B : List Stmt} {s1 : BlockState} {n : Nat} {Q : BlockState → Prop}
    (P : Nat → BlockState → Prop) (h0 : P 0 s1)
    (hstep : ∀ c t, c < n → P c t →
      ∃ t', stepStmts B (t.setReg "split_x" .nat [] (Tile.scalar c)) = some t' ∧ P (c + 1) t')
    (hQ : ∀ t, P n t → Q t) :
    ∃ F, (match stepForLoopAux "split_x" 0 n B s1 with
      | some s' => some s' | none => none) = some F ∧ Q F := by
  obtain ⟨t, run, hP⟩ := forLoopAux_inv hstep 0 (Nat.zero_le _) s1 h0
  rw [run]
  exact ⟨t, rfl, hQ t hP⟩

abbrev key : RegionName := "key"
abbrev value : RegionName := "value"
abbrev kc : RegionName := "keyCache"
abbrev vc : RegionName := "valueCache"

/-- Context length of sequence `q`. -/
def len (s : BlockState) (q : Nat) : ℤ := s.readMemValue .int ⟨"lengths"⟩ q
/-- Cache block of the last token of sequence `q`, read from the block table. -/
def blk (p : Parameters) (s : BlockState) (q : Nat) : ℤ :=
  s.readMemValue .int ⟨"table"⟩ (q * p.strideBts + Int.toNat ((len s q - 1) / p.blockSize * p.strideBtb))
/-- Slot of that token inside its block. -/
def slot (p : Parameters) (s : BlockState) (q : Nat) : ℤ :=
  len s q - 1 - p.blockSize * ((len s q - 1) / p.blockSize)

/-- Key-cache cell of split `sp`, lane `x` for sequence `q` and head `h`. -/
def kAddr (p : Parameters) (s : BlockState) (q h sp x : Nat) : Nat :=
  Int.toNat (blk p s q * p.strideKcb + h * p.strideKch + sp * p.strideKcsplit +
    slot p s q * p.strideKcs + x)
/-- Value-cache cell of feature `sp * width + x` for sequence `q` and head `h`. -/
def vAddr (p : Parameters) (s : BlockState) (q h sp x : Nat) : Nat :=
  Int.toNat (blk p s q * p.strideVcb + h * p.strideVch + slot p s q * p.strideVcs +
    (sp * p.width + x) * p.strideVcd)
def kSrc (p : Parameters) (q h e : Nat) : Nat := q * p.strideKt + h * p.strideKh + e * p.strideKd
def vSrc (p : Parameters) (q h e : Nat) : Nat := q * p.strideVt + h * p.strideVh + e * p.strideVd

structure Inv (p : Parameters) (s : BlockState) (q h c : Nat) (t : BlockState) : Prop where
  r0 : t.regs .nat [] "cur_seq_idx" = some ⟨fun _ => q⟩
  r1 : t.regs .nat [] "cur_kv_head_idx" = some ⟨fun _ => h⟩
  r2 : t.regs .int [] "block_id" = some ⟨fun _ => blk p s q⟩
  r3 : t.regs .int [] "offsets_in_last_block" = some ⟨fun _ => slot p s q⟩
  r4 : t.regs .nat [p.width] "range_x" = some (Tile.vec fun i => ↑i)
  hk : ∀ sp < c, ∀ x < p.width,
    t.mem kc (kAddr p s q h sp x) = .real (s.readMem key (kSrc p q h (sp * p.width + x)))
  hv : ∀ sp < c, ∀ x < p.width,
    t.mem vc (vAddr p s q h sp x) = .real (s.readMem value (vSrc p q h (sp * p.width + x)))
  frame : ∀ b o, ¬((b = kc ∧ ∃ sp < c, ∃ x < p.width, o = kAddr p s q h sp x) ∨
      (b = vc ∧ ∃ sp < c, ∃ x < p.width, o = vAddr p s q h sp x)) →
    t.mem b o = s.mem b o

private theorem ufoldl_preserve {α : Type} (l : List α) (r : RegionName) (f : α → Nat) (v : α → ℝ)
    (r' : RegionName) (o : Nat) (h : ∀ i ∈ l, ¬(r' = r ∧ o = f i)) (s : BlockState) :
    (l.foldl (fun acc i => acc.writeMem r (f i) (v i)) s).mem r' o = s.mem r' o := by
  induction l generalizing s with
  | nil => rfl
  | cons a l ih =>
      rw [List.foldl_cons, ih (fun i hi => h i (List.mem_cons_of_mem a hi)), BlockState.writeMem_mem,
        if_neg (h a List.mem_cons_self)]

private theorem ufoldl_hit {α : Type} (l : List α) (r : RegionName) (f : α → Nat) (v : α → ℝ)
    (i₀ : α) (hmem : i₀ ∈ l) (hnd : l.Nodup) (hinj : ∀ i ∈ l, f i = f i₀ → i = i₀) (s : BlockState) :
    (l.foldl (fun acc i => acc.writeMem r (f i) (v i)) s).mem r (f i₀) = MemCell.real (v i₀) := by
  induction l generalizing s with
  | nil => simp at hmem
  | cons a l ih =>
      rw [List.foldl_cons]
      rcases List.nodup_cons.mp hnd with ⟨ha, hnd'⟩
      by_cases hai : a = i₀
      · subst hai
        rw [ufoldl_preserve _ _ _ _ _ _ ?_, BlockState.writeMem_mem, if_pos ⟨rfl, rfl⟩]
        intro i hi ⟨_, hfi⟩
        exact ha (hinj i (List.mem_cons_of_mem _ hi) hfi.symm ▸ hi)
      · exact ih ((List.mem_cons.mp hmem).resolve_left (Ne.symm hai)) hnd'
          (fun i hi => hinj i (List.mem_cons_of_mem a hi)) _

/-- Cache cells are distinct for distinct (split, lane) pairs of one program. -/
def LocalInj (p : Parameters) (s : BlockState) (q h : Nat) : Prop :=
  (∀ sp sp' x x', sp < p.dims / p.width → sp' < p.dims / p.width → x < p.width → x' < p.width →
    kAddr p s q h sp x = kAddr p s q h sp' x' → sp = sp' ∧ x = x') ∧
  (∀ sp sp' x x', sp < p.dims / p.width → sp' < p.dims / p.width → x < p.width → x' < p.width →
    vAddr p s q h sp x = vAddr p s q h sp' x' → sp = sp' ∧ x = x')

private theorem inv_step (p : Parameters) (s t S0 : BlockState) (q h c : Nat)
    (hI : Inv p s q h c t) (hc : c < p.dims / p.width) (inj : LocalInj p s q h)
    (r0 : S0.regs .nat [] "cur_seq_idx" = some ⟨fun _ => q⟩)
    (r1 : S0.regs .nat [] "cur_kv_head_idx" = some ⟨fun _ => h⟩)
    (r2 : S0.regs .int [] "block_id" = some ⟨fun _ => blk p s q⟩)
    (r3 : S0.regs .int [] "offsets_in_last_block" = some ⟨fun _ => slot p s q⟩)
    (r4 : S0.regs .nat [p.width] "range_x" = some (Tile.vec fun i => ↑i))
    (mem : S0.mem = t.mem) (V : Tile .int [p.width]) :
    Inv p s q h (c + 1) ((TileShape.allIndices [p.width]).foldl
      (fun acc i => acc.writeMem vc (vAddr p s q h c i.1)
        (s.readMem value (vSrc p q h (c * p.width + i.1))))
      (((TileShape.allIndices [p.width]).foldl
        (fun acc i => acc.writeMem kc (kAddr p s q h c i.1)
          (s.readMem key (kSrc p q h (c * p.width + i.1)))) S0).setReg "offsets_vcache" .int [p.width] V)) := by
  have kne : kc ≠ vc := by decide
  refine ⟨by simpa using r0, by simpa using r1, by simpa using r2, by simpa using r3, by simpa using r4,
    ?_, ?_, ?_⟩
  · intro sp hsp x hx
    rw [ufoldl_preserve _ _ _ _ _ _ (fun _ _ he => kne he.1), BlockState.setReg_mem]
    by_cases old : sp < c
    · rw [ufoldl_preserve _ _ _ _ _ _ ?_, mem]
      · exact hI.hk sp old x hx
      · rintro i _ ⟨-, he⟩
        have := (inj.1 sp c x i.1 (by omega) hc hx i.1.isLt he).1
        omega
    · obtain rfl : sp = c := by omega
      let i₀ : TileIndex [p.width] := (⟨x, hx⟩, ())
      exact ufoldl_hit _ kc (fun i : TileIndex [p.width] => kAddr p s q h sp i.1) _ i₀ (TileShape.mem_allIndices _ _)
        (TileShape.allIndices_nodup _) (fun i _ he => Prod.ext (Fin.ext
          (inj.1 sp sp i.1 x hc hc i.1.isLt hx he).2) rfl) _
  · intro sp hsp x hx
    by_cases old : sp < c
    · rw [ufoldl_preserve _ _ _ _ _ _ ?_, BlockState.setReg_mem, ufoldl_preserve _ _ _ _ _ _ (fun _ _ he => kne he.1.symm), mem]
      · exact hI.hv sp old x hx
      · rintro i _ ⟨-, he⟩
        have := (inj.2 sp c x i.1 (by omega) hc hx i.1.isLt he).1
        omega
    · obtain rfl : sp = c := by omega
      let i₀ : TileIndex [p.width] := (⟨x, hx⟩, ())
      exact ufoldl_hit _ vc (fun i : TileIndex [p.width] => vAddr p s q h sp i.1) _ i₀ (TileShape.mem_allIndices _ _)
        (TileShape.allIndices_nodup _) (fun i _ he => Prod.ext (Fin.ext
          (inj.2 sp sp i.1 x hc hc i.1.isLt hx he).2) rfl) _
  · intro b o hn
    rw [ufoldl_preserve _ _ _ _ _ _ ?_, BlockState.setReg_mem, ufoldl_preserve _ _ _ _ _ _ ?_, mem]
    · exact hI.frame b o fun hh => hn (hh.elim (fun ⟨hb, sp, hsp, x, hx, ho⟩ => .inl ⟨hb, sp, by omega, x, hx, ho⟩)
        (fun ⟨hb, sp, hsp, x, hx, ho⟩ => .inr ⟨hb, sp, by omega, x, hx, ho⟩))
    · rintro i _ ⟨hb, he⟩
      exact hn (.inl ⟨hb, c, by omega, i.1, i.1.isLt, he⟩)
    · rintro i _ ⟨hb, he⟩
      exact hn (.inr ⟨hb, c, by omega, i.1, i.1.isLt, he⟩)

/-- Cells program `(q, h)` may write: its key-cache and value-cache slots. -/
def footprint (p : Parameters) (s : BlockState) (q h : Nat) : WriteFootprint :=
  fun a => (a.1 = kc ∧ ∃ sp < p.dims / p.width, ∃ x < p.width, a.2 = kAddr p s q h sp x) ∨
    (a.1 = vc ∧ ∃ sp < p.dims / p.width, ∃ x < p.width, a.2 = vAddr p s q h sp x)

def Copied (p : Parameters) (s F : BlockState) (q h : Nat) : Prop :=
  (∀ sp < p.dims / p.width, ∀ x < p.width,
    F.mem kc (kAddr p s q h sp x) = .real (s.readMem key (kSrc p q h (sp * p.width + x)))) ∧
  (∀ sp < p.dims / p.width, ∀ x < p.width,
    F.mem vc (vAddr p s q h sp x) = .real (s.readMem value (vSrc p q h (sp * p.width + x)))) ∧
  ∀ b o, ¬footprint p s q h (b, o) → F.mem b o = s.mem b o

private theorem exec_one (p : Parameters) (s : BlockState) (hb : p.blockSize ≠ 0)
    (hL : 1 ≤ len s (s.pids 0)) (inj : LocalInj p s (s.pids 0) (s.pids 1)) :
    ∃ F, exec (originalKernel p).toAlgKernel s = some F ∧ Copied p s F (s.pids 0) (s.pids 1) := by
  have hL' : ¬ (s.readMemValue TileDType.int ⟨"lengths"⟩ (s.pids 0) < 1) := not_lt.mpr hL
  simp only [originalKernel, Source.kernel, quotedOriginal, sourceKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    Except.bind, bind]
  simp (config := {maxSteps := 20000000}) [exec, stepStmts, stepStmt, evalOp,
    Tile.bop, Tile.cop, NumericDType.add, NumericDType.mul, ComparableDType.lt,
    Tile.scalar, -Tile.scalar_eta, -stepForRangeAux.step_lt, -stepForLoopAux.step_lt, hb,
    NumericDType.sub, hL']
  refine loop_wrap (Inv p s (s.pids 0) (s.pids 1)) ?_ ?_ ?_
  · exact ⟨by simp, by simp, by simp [blk, len, hL'], by simp [slot, len, hL'], by simp,
      fun _ h => absurd h (by omega), fun _ h => absurd h (by omega), fun _ _ _ => rfl⟩
  · intro c t hc h
    have rk : ∀ o, t.readMem key o = s.readMem key o := fun o => by
      simp only [BlockState.readMem, h.frame key o (by simp)]
    have rv : ∀ o, t.readMem value o = s.readMem value o := fun o => by
      simp only [BlockState.readMem, h.frame value o (by simp)]
    simp (config := {maxSteps := 20000000}) [stepStmts, stepStmt, evalOp,
      Tile.bop, Tile.cop, NumericDType.add, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex,
      Tile.scalar, -Tile.scalar_eta, h.r0, h.r1, h.r2, h.r3, h.r4, rk, rv]
    apply inv_step p s t _ _ _ c h hc inj
    · simp [h.r0]
    · simp [h.r1]
    · simp [h.r2]
    · simp [h.r3]
    · simp [h.r4]
    · rfl
  · intro t h
    exact ⟨h.hk, h.hv, h.frame⟩

/-! ### The `(sequence, head)` launch grid -/

abbrev grid2 (count heads : Nat) : Grid := { dims := [count, heads] }

def seqOf {count heads : Nat} (i : GridIndex (grid2 count heads)) : Fin count := i ⟨0, by simp⟩
def headOf {count heads : Nat} (i : GridIndex (grid2 count heads)) : Fin heads := i ⟨1, by simp⟩

private theorem pids0 {count heads : Nat} (s : BlockState) (i : GridIndex (grid2 count heads)) :
    (s.withGridIndex i).pids 0 = (seqOf i).val := by
  simp [BlockState.withGridIndex, seqOf, GridIndex.toPids]

private theorem pids1 {count heads : Nat} (s : BlockState) (i : GridIndex (grid2 count heads)) :
    (s.withGridIndex i).pids 1 = (headOf i).val := by
  simp [BlockState.withGridIndex, headOf, GridIndex.toPids]

private theorem idx_ext {count heads : Nat} {i j : GridIndex (grid2 count heads)}
    (hq : seqOf i = seqOf j) (hh : headOf i = headOf j) : i = j := by
  funext a
  obtain ⟨a, ha⟩ := a
  change a < 2 at ha
  interval_cases a
  · exact hq
  · exact hh

def mkIdx {count heads : Nat} (q : Fin count) (h : Fin heads) : GridIndex (grid2 count heads)
  | ⟨0, _⟩ => q
  | ⟨1, _⟩ => h
  | ⟨n + 2, hn⟩ => absurd hn (by simp)

/-- Cache cells are distinct for distinct `(sequence, head, split, lane)` tuples.
For the wrapper's contiguous caches this follows from distinct `(block, slot)`
destinations per sequence; here it is a named premise. -/
def CacheInj (p : Parameters) (s : BlockState) (count heads : Nat) : Prop :=
  (∀ q q' h h' sp sp' x x', q < count → q' < count → h < heads → h' < heads →
    sp < p.dims / p.width → sp' < p.dims / p.width → x < p.width → x' < p.width →
    kAddr p s q h sp x = kAddr p s q' h' sp' x' → q = q' ∧ h = h' ∧ sp = sp' ∧ x = x') ∧
  (∀ q q' h h' sp sp' x x', q < count → q' < count → h < heads → h' < heads →
    sp < p.dims / p.width → sp' < p.dims / p.width → x < p.width → x' < p.width →
    vAddr p s q h sp x = vAddr p s q' h' sp' x' → q = q' ∧ h = h' ∧ sp = sp' ∧ x = x')

/-- Existence of an ordinary launch, the final key and value cells of every
program, and preservation of every other cell. -/
def Result (p : Parameters) (k : ComputeKernel) (count heads : Nat) (s : BlockState) : Prop :=
  (∃ F, Nonempty (Kernel.GridLaunchedOrdinary k.toAlgKernel (grid2 count heads) s F)) ∧
  ∀ F, Kernel.GridLaunchedOrdinary k.toAlgKernel (grid2 count heads) s F →
    (∀ q < count, ∀ h < heads, ∀ sp < p.dims / p.width, ∀ x < p.width,
      F.mem kc (kAddr p s q h sp x) = .real (s.readMem key (kSrc p q h (sp * p.width + x))) ∧
      F.mem vc (vAddr p s q h sp x) = .real (s.readMem value (vSrc p q h (sp * p.width + x)))) ∧
    ∀ b o, (∀ q < count, ∀ h < heads, ¬footprint p s q h (b, o)) → F.mem b o = s.mem b o

/-- UNSIGNED (#2686). Every ordinary launch of the original seqlen-1 paged
K/V copy over `(count, heads)` programs writes each head's key and value row
into the cache block and slot selected by the block table and context length,
and leaves every other cell unchanged. Named premises: positive block size,
context lengths at least 1, and injective cache addressing (`CacheInj`). -/
theorem kv_copy_correct (p : Parameters) (count heads : Nat) (s : BlockState)
    (hb : p.blockSize ≠ 0) (hL : ∀ q < count, 1 ≤ len s q) (inj : CacheInj p s count heads) :
    Result p (originalKernel p) count heads s := by
  have one (i : GridIndex (grid2 count heads)) :
      ∃ F, exec (originalKernel p).toAlgKernel (s.withGridIndex i) = some F ∧
        Copied p s F (seqOf i) (headOf i) := by
    have q := (seqOf i).isLt
    have hh := (headOf i).isLt
    obtain ⟨F, run, hk, hv, off⟩ := exec_one p (s.withGridIndex i) hb
      (by rw [pids0]; exact hL _ q)
      (by
        rw [pids0, pids1]
        exact ⟨fun sp sp' x x' a b c d e => (inj.1 _ _ _ _ sp sp' x x' q q hh hh a b c d e).2.2,
          fun sp sp' x x' a b c d e => (inj.2 _ _ _ _ sp sp' x x' q q hh hh a b c d e).2.2⟩)
    rw [pids0, pids1] at hk hv off
    exact ⟨F, run, hk, hv, off⟩
  have unique : ∀ (i j : GridIndex (grid2 count heads)) a, footprint p s (seqOf i) (headOf i) a →
      footprint p s (seqOf j) (headOf j) a → i = j := by
    rintro i j ⟨b, o⟩ (⟨hb1, sp, hsp, x, hx, ho⟩ | ⟨hb1, sp, hsp, x, hx, ho⟩)
      (⟨hb2, sp', hsp', x', hx', ho'⟩ | ⟨hb2, sp', hsp', x', hx', ho'⟩)
    · have := inj.1 _ _ _ _ _ _ _ _ (seqOf i).isLt (seqOf j).isLt (headOf i).isLt (headOf j).isLt
        hsp hsp' hx hx' (ho.symm.trans ho')
      exact idx_ext (Fin.ext this.1) (Fin.ext this.2.1)
    · exact absurd (hb1.symm.trans hb2) (by decide)
    · exact absurd (hb1.symm.trans hb2) (by decide)
    · have := inj.2 _ _ _ _ _ _ _ _ (seqOf i).isLt (seqOf j).isLt (headOf i).isLt (headOf j).isLt
        hsp hsp' hx hx' (ho.symm.trans ho')
      exact idx_ext (Fin.ext this.1) (Fin.ext this.2.1)
  let frames : Kernel.GridFrames (originalKernel p).toAlgKernel (grid2 count heads) s := fun i =>
    { final := (one i).choose
      writes := footprint p s (seqOf i) (headOf i)
      h_exec := (one i).choose_spec.1
      h_writeWithin := fun b o hn => ((one i).choose_spec.2.2.2 b o hn).symm }
  have disj : Kernel.GridWritesDisjoint frames :=
    fun _ _ h a hi hj => h (unique _ _ a hi hj)
  refine ⟨⟨_, ⟨⟨frames, disj, rfl⟩⟩⟩, fun F launch => ?_⟩
  have atFrame (i : GridIndex (grid2 count heads)) :
      Copied p s (launch.frames i).final (seqOf i) (headOf i) := by
    obtain ⟨f, hf, h⟩ := one i
    rw [Option.some.inj ((launch.frames i).h_exec.symm.trans hf)]
    exact h
  have read (i : GridIndex (grid2 count heads)) (b : RegionName) (o : Nat)
      (mine : footprint p s (seqOf i) (headOf i) (b, o)) :
      F.mem b o = (launch.frames i).final.mem b o := by
    by_cases hw : (launch.frames i).writes (b, o)
    · exact launch.observeOrdinaryCell i _ _ hw
    have init := Kernel.execFrame_mem_eq_initial_of_not_writes i (launch.frames i) _ _ hw
    by_cases hs : Kernel.GridWriteFootprint launch.frames (b, o)
    · obtain ⟨j, hj⟩ := hs
      rw [launch.observeOrdinaryCell j _ _ hj, (atFrame j).2.2 _ _ ?_, init]
      intro hj'
      exact hw (unique _ _ _ hj' mine ▸ hj)
    · exact (launch.observeUnwrittenCell _ _ hs).trans init.symm
  constructor
  · intro q hq h hh sp hsp x hx
    let i := mkIdx (count := count) (heads := heads) ⟨q, hq⟩ ⟨h, hh⟩
    have e0 : (seqOf i).val = q := rfl
    have e1 : (headOf i).val = h := rfl
    constructor
    · rw [read i _ _ (by rw [e0, e1]; exact .inl ⟨rfl, sp, hsp, x, hx, rfl⟩)]
      have := (atFrame i).1 sp hsp x hx
      rwa [e0, e1] at this
    · rw [read i _ _ (by rw [e0, e1]; exact .inr ⟨rfl, sp, hsp, x, hx, rfl⟩)]
      have := (atFrame i).2.1 sp hsp x hx
      rwa [e0, e1] at this
  · intro b o hn
    by_cases hs : Kernel.GridWriteFootprint launch.frames (b, o)
    · obtain ⟨j, hj⟩ := hs
      exact (launch.observeOrdinaryCell j _ _ hj).trans ((atFrame j).2.2 b o
        (hn _ (seqOf j).isLt _ (headOf j).isLt))
    · exact launch.observeUnwrittenCell _ _ hs

#axiomsClean kv_copy_correct

namespace Witness

/-- Two sequences, one head, two features, one split, block size 4. Sequence 0
has length 3 and block 1 (slot 2); sequence 1 has length 1 and block 0 (slot 0). -/
private abbrev cfg : Parameters := ⟨2, 2, 1, 2, 2, 1, 8, 8, 8, 2, 8, 8, 2, 1, 1, 1, 4, 2, 2⟩

private noncomputable def initial : BlockState :=
  { mem := fun b o =>
      if b = ⟨"lengths"⟩ then MemCell.of .int (if o = 0 then 3 else 1)
      else if b = ⟨"table"⟩ then MemCell.of .int (if o = 0 then 1 else 0)
      else if b = key then MemCell.real (if o = 3 then 7 else 1)
      else if b = value then MemCell.real (if o = 1 then 9 else 2)
      else MemCell.real 5
    regs := fun _ _ _ => none
    pids := fun _ => 0 }

private theorem lens (q : Nat) (hq : q < 2) : len initial q = if q = 0 then 3 else 1 := by
  interval_cases q <;> rfl

private theorem base (q : Nat) (hq : q < 2) :
    blk cfg initial q = (if q = 0 then 1 else 0) ∧ slot cfg initial q = (if q = 0 then 2 else 0) := by
  interval_cases q <;> exact ⟨rfl, by simp [slot, lens]⟩

private theorem addrs (q h sp x : Nat) (hq : q < 2) (hh : h < 1) (hsp : sp < 1) :
    kAddr cfg initial q h sp x = (if q = 0 then 12 else 0) + x ∧
    vAddr cfg initial q h sp x = (if q = 0 then 12 else 0) + x := by
  obtain ⟨b, sl⟩ := base q hq
  obtain rfl : h = 0 := by omega
  obtain rfl : sp = 0 := by omega
  simp only [kAddr, vAddr, b, sl]
  split <;> simp <;> omega

private theorem inj : CacheInj cfg initial 2 1 := by
  constructor <;>
  · intro q q' h h' sp sp' x x' hq hq' hh hh' hsp hsp' hx hx' he
    have hsp : sp < 1 := hsp
    have hsp' : sp' < 1 := hsp'
    have hx : x < 2 := hx
    have hx' : x' < 2 := hx'
    first
      | rw [(addrs q h sp x hq hh hsp).1, (addrs q' h' sp' x' hq' hh' hsp').1] at he
      | rw [(addrs q h sp x hq hh hsp).2, (addrs q' h' sp' x' hq' hh' hsp').2] at he
    split at he <;> split at he <;> omega

/-- Lane 1 of sequence 1 lands in key-cache cell 1; feature 1 of sequence 0
lands in value-cache cell 13; key-cache cell 2 is no destination and keeps its
sentinel. -/
theorem cells :
    ∃ F, Nonempty (Kernel.GridLaunchedOrdinary (originalKernel cfg).toAlgKernel (grid2 2 1) initial F) ∧
      F.mem kc 1 = MemCell.real 7 ∧ F.mem vc 13 = MemCell.real 9 ∧ F.mem kc 2 = MemCell.real 5 := by
  obtain ⟨⟨F, ⟨run⟩⟩, every⟩ := kv_copy_correct cfg 2 1 initial (by decide)
    (fun q hq => by rw [lens q hq]; split <;> decide) inj
  obtain ⟨hit, off⟩ := every F run
  have h1 := (hit 1 (by decide) 0 (by decide) 0 (by decide) 1 (by decide)).1
  have h0 := (hit 0 (by decide) 0 (by decide) 0 (by decide) 1 (by decide)).2
  rw [(addrs 1 0 0 1 (by decide) (by decide) (by decide)).1] at h1
  rw [(addrs 0 0 0 1 (by decide) (by decide) (by decide)).2] at h0
  refine ⟨F, ⟨run⟩, h1.trans rfl, h0.trans rfl, (off _ _ ?_).trans rfl⟩
  intro q hq h hh hf
  rcases hf with ⟨-, sp, hsp, x, hx, he⟩ | ⟨hb, -⟩
  · rw [(addrs q h sp x hq hh hsp).1] at he
    have hx : x < 2 := hx
    split at he <;> omega
  · exact absurd hb (by decide)

end Witness

end VeriTile.Bench.Repairs.KvCacheCopy.Structural
