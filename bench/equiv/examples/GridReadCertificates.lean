import VeriTile.Equiv.Judgment
import bench.nanogpt.embedding.triton.Forward
import bench.nanogpt.embedding.triton.Negative
import bench.dist.tutorials.T04.Proofs.LocalHelpers
import VeriTile.Triton.Memory.Locality
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Unsigned companions to the ordinary-grid rows in #2. The common read
set is conservative. Replay fixes register inputs and changes only memory. -/

namespace VeriTile.Bench.GridReads
open Triton

abbrev Memory := RegionName → Nat → MemCell
abbrev Cells := (RegionName × Nat) → Prop

/-- The same frames witness write disjointness and read separation. A replay
with unchanged inputs must succeed, preserve everything outside its writes,
and reproduce even those stores whose original value happened not to change. -/
def Certified (k : Kernel) (g : Grid) (s : BlockState) (reads : Cells) : Prop :=
  ∃ frames : Kernel.GridFrames k g s, Kernel.GridWritesDisjoint frames ∧
    ∀ i, (∀ a, (frames i).writes a → ¬ reads a) ∧
      ∀ m : Memory, (∀ r o, reads (r, o) → m r o = s.mem r o) →
        ∃ t, exec k ({s with mem := m}.withGridIndex i) = some t ∧
          (∀ r o, ¬ (frames i).writes (r, o) → t.mem r o = m r o) ∧
          (∀ r o, (frames i).writes (r, o) → t.mem r o = (frames i).final.mem r o)

/-- The certified snapshot has the same memory as every serial whole-block
order. The induction maintains agreement with the merge on cells that
no remaining program can write. -/
theorem Certified.serial {k g s reads} (h : Certified k g s reads) :
    ∃ merged, Nonempty (Kernel.GridLaunchedOrdinary k g s merged) ∧
      ∀ order : Equiv.BlockOrder (.grid g), ∃ final,
        Equiv.runPartition .triv k order s = some final ∧ final.mem = merged.mem := by
  obtain ⟨frames, hd, replay⟩ := h
  let merged := Kernel.mergeFrames g s frames
  refine ⟨merged, ⟨⟨frames, hd, rfl⟩⟩, ?_⟩
  have run : ∀ (todo : List (GridIndex g)) (st : BlockState),
      (∀ r o, reads (r, o) → st.mem r o = s.mem r o) →
      (∀ r o, (∀ j ∈ todo, ¬ (frames j).writes (r, o)) → st.mem r o = merged.mem r o) →
      ∃ f, todo.foldlM (m := Option) (fun prev j =>
        execR .triv k ({s with mem := prev.mem}.withGridIndex j)) st = some f ∧
        f.mem = merged.mem := by
    intro todo
    induction todo with
    | nil =>
      intro st _ fixed
      exact ⟨st, rfl, funext fun r => funext fun o => fixed r o (by simp)⟩
    | cons i rest ih =>
      intro st same fixed
      obtain ⟨t, he, keep, hit⟩ := (replay i).2 st.mem same
      simp only [List.foldlM_cons, execR_triv k ({s with mem := st.mem}.withGridIndex i),
        he, Option.bind_eq_bind, Option.bind_some]
      apply ih t
      · intro r o hr
        exact (keep r o (fun hw => (replay i).1 _ hw hr)).trans (same r o hr)
      · intro r o away
        by_cases hw : (frames i).writes (r, o)
        · exact (hit r o hw).trans (Kernel.mergeFrames_mem_written hd i r o hw).symm
        · exact (keep r o hw).trans (fixed r o (by simpa using And.intro hw away))
  intro order
  cases order with
  | grid todo _ all =>
    exact run todo s (fun _ _ _ => rfl) fun r o away =>
      (Kernel.mergeFrames_mem_unwritten (frames := frames) r o
        (fun ⟨j, w⟩ => away j (all j) w)).symm

#axiomsClean Certified.serial
#print_trust_assumptions Certified.serial

open Bench.NanoGPT.Embedding

/-- Row 143. The output name excludes all three regions, including the
index table used to compute the token-dependent address. -/
theorem forward_reads {N T C BLOCK : Nat} (hT : 0 < T) (hC : C ≤ BLOCK)
    (idx wte wpe out : RegionName) (hOut : out ∉ [idx, wte, wpe]) (s : BlockState) :
    Certified (fwd idx wte wpe out T C BLOCK) (tokenGrid N) s
      (fun a => a.1 ∈ [idx, wte, wpe]) := by
  refine ⟨fwdFrames idx wte wpe out T C BLOCK s hT,
    fwdFrames_disjoint idx wte wpe out T C BLOCK s hT, ?_⟩
  intro i
  constructor
  · intro a h
    exact fun hr => hOut (h.1 ▸ hr)
  intro m hm
  let u := ({s with mem := m} : BlockState).withGridIndex i
  let v := s.withGridIndex i
  obtain ⟨t, he, hit, frame⟩ := fwd_exec idx wte wpe out T C BLOCK u hT
  obtain ⟨t₀, he₀, hit₀, _⟩ := fwd_exec idx wte wpe out T C BLOCK v hT
  have eq := (fwdFrames (N := N) idx wte wpe out T C BLOCK s hT i).h_exec
  rw [he₀, Option.some.injEq] at eq
  refine ⟨t, he, ?_, ?_⟩
  · intro r o h
    apply frame
    have off := not_rowFootprint h
    simp only [u, withGridIndex_pids_zero]
    exact off.imp id fun hj j lt _ => hj ⟨j, lt⟩
  · rintro r o ⟨hr, j, hj⟩
    change r = out at hr
    change o = (tokenOf i).val * C + j.val at hj
    subst r o
    simp only [u, v, withGridIndex_pids_zero] at hit hit₀
    rw [← eq, hit hC j, hit₀ hC j]
    have hi (n) := BlockState.readMemValue_congr (s₁ := u) (s₂ := v) .int
      (r := idx) (o := n) (hm idx n (by simp))
    have hw (n) := BlockState.readMem_congr (s₁ := u) (s₂ := v)
      (r := wte) (o := n) (hm wte n (by simp))
    have hp (n) := BlockState.readMem_congr (s₁ := u) (s₂ := v)
      (r := wpe) (o := n) (hm wpe n (by simp))
    simp only [u, v] at hi hw hp
    simp only [fwdValue, lane, j.isLt, if_true, hi, hw, hp]

#axiomsClean forward_reads
#print_trust_assumptions forward_reads

/-- Every serial block order computes the embedding values of row 143. -/
theorem forward_serial_correct {N T V C BLOCK : Nat} (hT : 0 < T) (hC : C ≤ BLOCK)
    (idx wte wpe out : RegionName) (hOut : out ∉ [idx, wte, wpe]) (s : BlockState)
    (raw : Fin N → ℤ) (hRange : Spec.IdsInRange V raw)
    (hIdx : ∀ n : Fin N, s.readMemValue .int idx n = raw n)
    (wteV : Fin V → Fin C → ℝ) (hWte : ∀ (v : Fin V) (c : Fin C), s.readMem wte (v * C + c) = wteV v c)
    (wpeV : Fin T → Fin C → ℝ) (hWpe : ∀ (t : Fin T) (c : Fin C), s.readMem wpe (t * C + c) = wpeV t c) :
    ∀ order : Equiv.BlockOrder (.grid (tokenGrid N)), ∃ final,
      Equiv.runPartition .triv (fwd idx wte wpe out T C BLOCK) order s = some final ∧
      ∀ (n : Fin N) (c : Fin C),
        final.readMem out (n * C + c) = Spec.forward hT (Spec.ids raw hRange) wteV wpeV n c := by
  obtain ⟨merged, ⟨launch⟩, replay⟩ :=
    (forward_reads (N := N) hT hC idx wte wpe out hOut s).serial
  intro order
  obtain ⟨final, run, mem⟩ := replay order
  refine ⟨final, run, fun n c => ?_⟩
  exact (BlockState.readMem_congr (s₁ := final) (s₂ := merged) (by rw [mem])).trans
    ((forward_correct hT hC idx wte wpe out hOut s raw hRange hIdx wteV hWte wpeV hWpe).2
      merged launch n c)

#axiomsClean forward_serial_correct
#print_trust_assumptions forward_serial_correct

open Bench.T04 Bench.T04.Proofs.LocalHelpers

/-- Row 205. Fixing the bounded scatter table keeps the active gather
destinations fixed, even if every other memory cell changes. -/
theorem k7_grid_reads (scatter gather : RegionName) (hne : scatter ≠ gather)
    {B tokens topk lo hi size : Nat} (ht : 0 < topk) (hb : 0 < B) (h32 : tokens ≤ 2 ^ 31)
    (pos : Equiv.Perm (Fin (tokens * topk))) (s : BlockState)
    (hn : s.regs .int [] "ntokens" = some (Tile.scalar (tokens : Int)))
    (hk : s.regs .int [] "topk" = some (Tile.scalar (topk : Int)))
    (hl : s.regs .int [] "row_start" = some (Tile.scalar (lo : Int)))
    (hh : s.regs .int [] "row_end" = some (Tile.scalar (hi : Int)))
    (hs : ∀ o : Fin (tokens * topk), s.readMemValue .int scatter o.val = ((pos.symm o).val : Int)) :
    Certified (_kernel scatter gather B).toAlgKernel ⟨[size]⟩ s
      (fun a => a.1 = scatter ∧ a.2 < tokens * topk) := by
  let k := (_kernel scatter gather B).toAlgKernel
  let g : Grid := ⟨[size]⟩
  let writes (i : GridIndex g) : WriteFootprint := fun a =>
    ∃ (j : Fin B) (h : i.toPids 0 * B + j.val < tokens * topk),
      let p := (pos.symm ⟨i.toPids 0 * B + j.val, h⟩).val
      lo ≤ p ∧ p < hi ∧ a = (gather, p - lo)
  have base := fun i : GridIndex g =>
    k7_program_exec scatter gather (BLOCK_SIZE := B) ht h32 pos
      (s.withGridIndex i) hn hk hl hh hs
  let frames : Kernel.GridFrames k g s := fun i => {
    final := (base i).choose
    writes := writes i
    h_exec := (base i).choose_spec.1
    h_writeWithin := fun r o away =>
      ((base i).choose_spec.2.2 r o fun j h l u eq => away ⟨j, h, l, u, eq⟩).symm
  }
  refine ⟨frames, ?_, ?_⟩
  · intro i j ne a ha hb'
    obtain ⟨p, hp, hlo, _, ep⟩ := ha
    obtain ⟨q, hq, hro, _, eq⟩ := hb'
    have offset := congrArg Prod.snd (ep.symm.trans eq)
    simp only at offset
    have same : (pos.symm ⟨i.toPids 0 * B + p.val, hp⟩).val =
        (pos.symm ⟨j.toPids 0 * B + q.val, hq⟩).val := by omega
    have pid := congrArg (fun x : Fin (tokens * topk) => x.val / B)
      (pos.symm.injective (Fin.ext same))
    dsimp at pid
    rw [Nat.mul_comm _ B, Nat.mul_comm _ B, Nat.mul_add_div hb, Nat.mul_add_div hb,
      Nat.div_eq_of_lt p.isLt, Nat.div_eq_of_lt q.isLt, Nat.add_zero, Nat.add_zero] at pid
    apply ne
    funext ax
    have zero : ax = (⟨0, Nat.lt_succ_self 0⟩ : Fin g.rank) := by
      apply Fin.ext
      have h := ax.isLt
      change ax.val < 1 at h
      change ax.val = 0
      omega
    subst ax
    exact Fin.ext pid
  · intro i
    constructor
    · rintro a ⟨j, h, _, _, rfl⟩ hr
      exact hne hr.1.symm
    intro m hm
    let u := ({s with mem := m} : BlockState).withGridIndex i
    have hs' : ∀ o : Fin (tokens * topk), u.readMemValue .int scatter o.val =
        ((pos.symm o).val : Int) := fun o =>
      (BlockState.readMemValue_congr (s₁ := u) (s₂ := s) .int (r := scatter) (o := o.val)
        (hm scatter o.val ⟨rfl, o.isLt⟩)).trans (hs o)
    obtain ⟨t, he, hit, frame⟩ :=
      k7_program_exec scatter gather (BLOCK_SIZE := B) ht h32 pos u hn hk hl hh hs'
    refine ⟨t, he, fun r o away => frame r o fun j h l v eq => away ⟨j, h, l, v, eq⟩, ?_⟩
    intro r o hw
    obtain ⟨j, h, l, v, e⟩ := hw
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj e
    exact (hit j h l v).trans ((base i).choose_spec.2.1 j h l v).symm

/-- Row 206. The host launches the ceiling number of blocks and selects all rows. -/
theorem k7_host_reads (scatter gather : RegionName) (hne : scatter ≠ gather)
    {B tokens topk : Nat} (ht : 0 < topk) (hb : 0 < B) (h32 : tokens ≤ 2 ^ 31)
    (pos : Equiv.Perm (Fin (tokens * topk))) (s : BlockState)
    (hn : s.regs .int [] "ntokens" = some (Tile.scalar (tokens : Int)))
    (hk : s.regs .int [] "topk" = some (Tile.scalar (topk : Int)))
    (hl : s.regs .int [] "row_start" = some (Tile.scalar (0 : Int)))
    (hh : s.regs .int [] "row_end" = some (Tile.scalar ((tokens * topk : Nat) : Int)))
    (hs : ∀ o : Fin (tokens * topk), s.readMemValue .int scatter o.val = ((pos.symm o).val : Int)) :
    Certified (_kernel scatter gather B).toAlgKernel ⟨[(tokens * topk + B - 1) / B]⟩ s
      (fun a => a.1 = scatter ∧ a.2 < tokens * topk) :=
  k7_grid_reads (lo := 0) (hi := tokens * topk) scatter gather hne ht hb h32 pos s hn hk hl hh hs

#axiomsClean k7_grid_reads
#axiomsClean k7_host_reads
#print_trust_assumptions k7_grid_reads
#print_trust_assumptions k7_host_reads

/-- Every serial block order gives row 205's gather values and exterior frame. -/
theorem k7_grid_serial_correct (scatter gather : RegionName) (hne : scatter ≠ gather)
    {B tokens topk lo hi size : Nat} (ht : 0 < topk) (hb : 0 < B) (h32 : tokens ≤ 2 ^ 31)
    (bound : hi ≤ tokens * topk) (cover : tokens * topk ≤ size * B)
    (pos : Equiv.Perm (Fin (tokens * topk))) (s : BlockState)
    (hn : s.regs .int [] "ntokens" = some (Tile.scalar (tokens : Int)))
    (hk : s.regs .int [] "topk" = some (Tile.scalar (topk : Int)))
    (hl : s.regs .int [] "row_start" = some (Tile.scalar (lo : Int)))
    (hh : s.regs .int [] "row_end" = some (Tile.scalar (hi : Int)))
    (hs : ∀ o : Fin (tokens * topk), s.readMemValue .int scatter o.val = ((pos.symm o).val : Int)) :
    ∀ order : Equiv.BlockOrder (.grid ⟨[size]⟩), ∃ final,
      Equiv.runPartition .triv (_kernel scatter gather B).toAlgKernel order s = some final ∧
      (∀ j : Nat, ∀ hj : j < hi - lo, final.mem gather j =
        MemCell.of .int ((gatherIndexSpec pos lo j (by omega) : Nat) : Int)) ∧
      (∀ r o, (r ≠ gather ∨ hi - lo ≤ o) → final.mem r o = s.mem r o) := by
  obtain ⟨merged, ⟨launch⟩, replay⟩ :=
    (k7_grid_reads (size := size) scatter gather hne ht hb h32 pos s hn hk hl hh hs).serial
  intro order
  obtain ⟨final, run, mem⟩ := replay order
  refine ⟨final, run, ?_⟩
  rw [mem]
  exact (k7_grid_correct scatter gather hne ht hb bound h32 cover pos s hn hk hl hh hs).2 merged launch

#axiomsClean k7_grid_serial_correct
#print_trust_assumptions k7_grid_serial_correct

/-- Every serial block order gives row 206's gather values and exterior frame. -/
theorem k7_host_serial_correct (scatter gather : RegionName) (hne : scatter ≠ gather)
    {B tokens topk : Nat} (ht : 0 < topk) (hb : 0 < B) (h32 : tokens ≤ 2 ^ 31)
    (pos : Equiv.Perm (Fin (tokens * topk))) (s : BlockState)
    (hn : s.regs .int [] "ntokens" = some (Tile.scalar (tokens : Int)))
    (hk : s.regs .int [] "topk" = some (Tile.scalar (topk : Int)))
    (hl : s.regs .int [] "row_start" = some (Tile.scalar (0 : Int)))
    (hh : s.regs .int [] "row_end" = some (Tile.scalar ((tokens * topk : Nat) : Int)))
    (hs : ∀ o : Fin (tokens * topk), s.readMemValue .int scatter o.val = ((pos.symm o).val : Int)) :
    ∀ order : Equiv.BlockOrder (.grid ⟨[(tokens * topk + B - 1) / B]⟩), ∃ final,
      Equiv.runPartition .triv (_kernel scatter gather B).toAlgKernel order s = some final ∧
      (∀ j : Nat, ∀ hj : j < tokens * topk, final.mem gather j =
        MemCell.of .int ((gatherIndexSpec pos 0 j (by omega) : Nat) : Int)) ∧
      (∀ r o, (r ≠ gather ∨ tokens * topk ≤ o) → final.mem r o = s.mem r o) := by
  obtain ⟨merged, ⟨launch⟩, replay⟩ :=
    (k7_host_reads scatter gather hne ht hb h32 pos s hn hk hl hh hs).serial
  intro order
  obtain ⟨final, run, mem⟩ := replay order
  refine ⟨final, run, ?_⟩
  rw [mem]
  exact (k7_host_launch_correct scatter gather hne ht hb h32 pos s hn hk hl hh hs).2 merged launch

#axiomsClean k7_host_serial_correct
#print_trust_assumptions k7_host_serial_correct

end VeriTile.Bench.GridReads
