-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:243-246,324-327,623-727
-- Licence: MIT
-- Changes: exact read/write segment footprints for every stage of the 2-CTA/rank D4 ring consumer launch (using `moe_utils.py:396-435` at the same pin)
import bench.dist.moe.moe_reduce_rs.Proofs.RingConsumerGuards
import bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerFoot

/-! Step 2 of the D4 ring consumer (#187, Option A2): exact read/write footprints for every
stage of `RingConsumerSound.launch`.

Line numbers refer to the upstream Triton-distributed pin `7908e4e` (3 lower than
the vendored files with their 3-line header).

- Every ring consumer stage except `(.ring r 0, .ring .r0ComputePub)` and
  `(.ring r 0, .ring .r1ComputePub)` has empty read and write footprints (including both
  compute stages on `pid = 1`, which execute 0 loop iterations).
- `(.ring r 0, .ring .r0ComputePub)` reads rank `r`'s `input[2*peerOf r .. 2*peerOf r + 1]`
  and writes peer's `symm[peerOf r]`.
- `(.ring r 0, .ring .r1ComputePub)` reads rank `r`'s `input[2*r .. 2*r + 1]` and
  `symm[r]` (bias written by peer in round 0), and writes rank `r`'s `output[0]`.
- Producer footprints reuse `A2AConsumerFoot.prod_foot` directly.
- `seg_foot` and `seg_keep`: every stage's segment stays inside `(footR, footW)` and
  preserves every cell where `footW = false`. -/

namespace VeriTile.Bench.MoeReduceRS.RingConsumerFoot
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeReduceRS
open VeriTile.Bench.MoeReduceRS.A2AConsumerLaunch
open VeriTile.Bench.MoeReduceRS.A2AConsumerProducer
open VeriTile.Bench.MoeReduceRS.RingConsumerCuts
open VeriTile.Bench.MoeReduceRS.RingConsumerLaunch
open VeriTile.Bench.MoeReduceRS.RingConsumerSound
open VeriTile.Bench.MoeReduceRS.RingConsumerGuards
open VeriTile.Bench.MoeReduceRS.A2AConsumerFoot
  (FootL FootLe memPure maskPure activeL cellsL loadReadsL opReadsL
   memReads_pure maskReads_pure cellsL_sound opReadsL_sound
   chk seg_chk enterDist_entered enterDist_plain prod_foot ProdFoot
   prodR prodW resetW)
open private prepareLocal enterDist from VeriTile.Staging.Dist.TritonDistProgram
noncomputable section

/-! ### Physical address families and exact stage footprints -/

def gemmAddr (r i : Nat) : Addr := ⟨.global r, "gemm_out", i⟩
def inAddr (r i : Nat) : Addr := ⟨.global r, "input", i⟩
def symmAddr (r seg : Nat) : Addr := ⟨.global r, "symm", seg⟩
def outAddr (r i : Nat) : Addr := ⟨.global r, "output", i⟩

def ringR0R (r pid : Nat) (q : Addr) : Bool :=
  pid == 0 && (q == inAddr r (2 * peerOf r) || q == inAddr r (2 * peerOf r + 1))

def ringR0W (r pid : Nat) (q : Addr) : Bool :=
  pid == 0 && q == symmAddr (peerOf r) (peerOf r)

def ringR1R (r pid : Nat) (q : Addr) : Bool :=
  pid == 0 && (q == inAddr r (2 * r) || q == inAddr r (2 * r + 1) || q == symmAddr r r)

def ringR1W (r pid : Nat) (q : Addr) : Bool :=
  pid == 0 && q == outAddr r 0

/-- Physical addresses a stage's segment may read. -/
def footR : Who → PC → Addr → Bool
  | .ring r pid, .ring .r0ComputePub => ringR0R r pid
  | .ring r pid, .ring .r1ComputePub => ringR1R r pid
  | .prod _ _, .prod .start => prodR
  | _, _ => fun _ => Bool.false

/-- Physical addresses a stage's segment may write. -/
def footW : Who → PC → Addr → Bool
  | .ring r pid, .ring .r0ComputePub => ringR0W r pid
  | .ring r pid, .ring .r1ComputePub => ringR1W r pid
  | .prod r j, .prod .start => prodW r j
  | .prod r _, .prod .ready => resetW r
  | _, _ => fun _ => Bool.false

/-! ### 3-level structural list-footprint evaluator matching `rStmts` -/

def rLeafFootL (st : Stmt) (s : BlockState) : Option FootL :=
  match st with
  | .assign _ _ _ e => (opReadsL e s).map fun R => (R, [])
  | .store _ _ mem v mask =>
    if memPure mem && A2AConsumerDRF.pureOp v && maskPure mask then
      (cellsL mem s (activeL mask s)).map fun W => ([], W)
    else none
  | _ => none

def rLeafStmtsFootL : List Stmt → BlockState → Option FootL
  | [], _ => some ([], [])
  | st :: rest, s => do
    let f ← rLeafFootL st s
    let s' ← rLeafStmt st s
    let g ← rLeafStmtsFootL rest s'
    return (f.1 ++ g.1, f.2 ++ g.2)

def rMidFootL (st : Stmt) (s : BlockState) : Option FootL :=
  match st with
  | .forRange idx a b c body =>
    if c ≠ 0 ∧ a < b ∧ b ≤ a + c then
      rLeafStmtsFootL body (s.setReg idx .nat [] (Tile.scalar a))
    else none
  | st => rLeafFootL st s

def rMidStmtsFootL : List Stmt → BlockState → Option FootL
  | [], _ => some ([], [])
  | st :: rest, s => do
    let f ← rMidFootL st s
    let s' ← rMidStmt st s
    let g ← rMidStmtsFootL rest s'
    return (f.1 ++ g.1, f.2 ++ g.2)

def rTopFootL (st : Stmt) (s : BlockState) : Option FootL :=
  match st with
  | .forRangeInt idx start stop step body =>
    if A2AConsumerDRF.pureOp start && A2AConsumerDRF.pureOp stop && A2AConsumerDRF.pureOp step then
      (evalOp start s).bind fun a =>
        (evalOp stop s).bind fun b =>
          (evalOp step s).bind fun c =>
            if c.data PUnit.unit = 0 then some ([], [])
            else if b.data PUnit.unit ≤ a.data PUnit.unit then some ([], [])
            else if b.data PUnit.unit ≤ a.data PUnit.unit + (c.data PUnit.unit : Int) then
              rMidStmtsFootL body (s.setReg idx .int [] (Tile.scalar (a.data PUnit.unit)))
            else none
    else none
  | st => rMidFootL st s

def rStmtsFootL : List Stmt → BlockState → Option FootL
  | [], _ => some ([], [])
  | st :: rest, s => do
    let f ← rTopFootL st s
    let s' ← rTopStmt st s
    let g ← rStmtsFootL rest s'
    return (f.1 ++ g.1, f.2 ++ g.2)

/-! ### Soundness of `rStmtsFootL` for `stmtsFoot` -/

private theorem footLe_seq {f g : Foot} {F G : FootL} (hf : FootLe f F) (hg : FootLe g G) :
    FootLe (Foot.seq f g) (F.1 ++ G.1, F.2 ++ G.2) := by
  refine ⟨fun x hx => ?_, fun x hx => ?_⟩
  · simp only [Foot.seq_fst, Set.mem_union] at hx
    exact List.mem_append.mpr (hx.imp (hf.1 x) (hg.1 x))
  · simp only [Foot.seq_snd, Set.mem_union] at hx
    exact List.mem_append.mpr (hx.imp (hf.2 x) (hg.2 x))

private theorem rLeafFootL_sound {st : Stmt} {s : BlockState} {F : FootL}
    (h : rLeafFootL st s = some F) : FootLe (stmtFoot st s) F := by
  cases st with
  | assign _ _ _ e =>
    simp only [rLeafFootL, Option.map_eq_some_iff] at h
    obtain ⟨R, hR, rfl⟩ := h
    rw [stmtFoot]
    exact ⟨opReadsL_sound e s hR, fun _ hc => hc.elim⟩
  | store _ _ mem v mask =>
    simp only [rLeafFootL] at h
    split at h
    · rename_i hp
      simp only [Bool.and_eq_true] at hp
      obtain ⟨W, hW, rfl⟩ := Option.map_eq_some_iff.mp h
      rw [stmtFoot]
      refine ⟨fun c hc => ?_, cellsL_sound mem s mask hW⟩
      simp [memReads_pure mem hp.1.1, A2AConsumerDRF.opReads_of_pureOp v hp.1.2, maskReads_pure mask hp.2] at hc
    · cases h
  | _ => simp [rLeafFootL] at h

private theorem rLeafStmtsFootL_sound {code : List Stmt} {s : BlockState} {F : FootL}
    (h : rLeafStmtsFootL code s = some F) : FootLe (stmtsFoot code s) F := by
  induction code generalizing s F with
  | nil =>
    cases h
    rw [stmtsFoot]
    exact ⟨fun _ hc => hc.elim, fun _ hc => hc.elim⟩
  | cons st rest ih =>
    simp only [rLeafStmtsFootL, bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at h
    obtain ⟨f, hf, s', hs', g, hg, rfl⟩ := h
    rw [stmtsFoot, rLeafStmt_sound hs']
    exact footLe_seq (rLeafFootL_sound hf) (ih hg)

private theorem rMidFootL_sound {st : Stmt} {s : BlockState} {F : FootL}
    (h : rMidFootL st s = some F) : FootLe (stmtFoot st s) F := by
  cases st with
  | forRange idx a b c body =>
    simp only [rMidFootL] at h
    split at h
    · rename_i hc
      rw [stmtFoot, rangeFoot_lt hc.1 hc.2.1]
      have hge : ¬ a + c < b := by omega
      have hbody := rLeafStmtsFootL_sound h
      have hnil : ∀ s', rangeFoot idx (a + c) b c body s' = (∅, ∅) := fun _ => rangeFoot_ge hc.1 hge
      refine ⟨fun x hx => ?_, fun x hx => ?_⟩
      · simp only [Foot.seq_fst, Set.mem_union] at hx
        rcases hx with hx | hx
        · exact hbody.1 x hx
        · split at hx
          · rw [hnil] at hx; exact hx.elim
          · exact hx.elim
      · simp only [Foot.seq_snd, Set.mem_union] at hx
        rcases hx with hx | hx
        · exact hbody.2 x hx
        · split at hx
          · rw [hnil] at hx; exact hx.elim
          · exact hx.elim
    · cases h
  | _ => exact rLeafFootL_sound (by simpa [rMidFootL] using h)

private theorem rMidStmtsFootL_sound {code : List Stmt} {s : BlockState} {F : FootL}
    (h : rMidStmtsFootL code s = some F) : FootLe (stmtsFoot code s) F := by
  induction code generalizing s F with
  | nil =>
    cases h
    rw [stmtsFoot]
    exact ⟨fun _ hc => hc.elim, fun _ hc => hc.elim⟩
  | cons st rest ih =>
    simp only [rMidStmtsFootL, bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at h
    obtain ⟨f, hf, s', hs', g, hg, rfl⟩ := h
    rw [stmtsFoot, rMidStmt_sound hs']
    exact footLe_seq (rMidFootL_sound hf) (ih hg)

private theorem rangeIntFoot_zero {idx : RegName} {cur stop : Int} {body : List Stmt} {s : BlockState} :
    rangeIntFoot idx cur stop 0 body s = (∅, ∅) := by
  rw [rangeIntFoot, if_pos rfl]

private theorem rangeIntFoot_ge {idx : RegName} {cur stop : Int} {step : Nat} {body : List Stmt} {s : BlockState}
    (hz : step ≠ 0) (h : ¬ cur < stop) : rangeIntFoot idx cur stop step body s = (∅, ∅) := by
  rw [rangeIntFoot, if_neg hz, if_neg h]

private theorem rangeIntFoot_lt {idx : RegName} {cur stop : Int} {step : Nat} {body : List Stmt} {s : BlockState}
    (hz : step ≠ 0) (h : cur < stop) : rangeIntFoot idx cur stop step body s =
      Foot.seq (stmtsFoot body (s.setReg idx .int [] (Tile.scalar cur)))
        (match stepStmts body (s.setReg idx .int [] (Tile.scalar cur)) with
          | some s' => rangeIntFoot idx (cur + step) stop step body s'
          | none => (∅, ∅)) := by
  rw [rangeIntFoot, if_neg hz, if_pos h]
  rfl

private theorem rTopFootL_sound {st : Stmt} {s : BlockState} {F : FootL}
    (h : rTopFootL st s = some F) : FootLe (stmtFoot st s) F := by
  cases st with
  | forRangeInt idx start stop step body =>
    simp only [rTopFootL] at h
    split at h
    · rename_i hp
      simp only [Bool.and_eq_true] at hp
      simp only [Option.bind_eq_some_iff] at h
      obtain ⟨a, ha, b, hb, c, hc, hif⟩ := h
      rw [stmtFoot, A2AConsumerDRF.opReads_of_pureOp start hp.1.1 s,
        A2AConsumerDRF.opReads_of_pureOp stop hp.1.2 s,
        A2AConsumerDRF.opReads_of_pureOp step hp.2 s, ha, hb, hc]
      simp only [Set.empty_union, Foot.seq]
      split at hif
      · rename_i hc0
        cases hif
        rw [hc0, rangeIntFoot_zero]
        exact ⟨fun _ hx => by simp at hx, fun _ hx => by simp at hx⟩
      · rename_i hc0
        split at hif
        · rename_i hle
          cases hif
          rw [rangeIntFoot_ge hc0 (Int.not_lt.mpr hle)]
          exact ⟨fun _ hx => by simp at hx, fun _ hx => by simp at hx⟩
        · rename_i hle
          split at hif
          · rename_i h1
            have hbody := rMidStmtsFootL_sound hif
            rw [rangeIntFoot_lt hc0 (Int.lt_of_not_ge hle)]
            have hge : ¬ (a.data PUnit.unit + (c.data PUnit.unit : Int) < b.data PUnit.unit) :=
              Int.not_lt.mpr h1
            refine ⟨fun x hx => ?_, fun x hx => ?_⟩
            · simp only [Foot.seq_fst, Set.mem_union] at hx
              rcases hx with hx | hx
              · exact hbody.1 x hx
              · split at hx
                · rw [rangeIntFoot_ge hc0 hge] at hx; exact hx.elim
                · exact hx.elim
            · simp only [Foot.seq_snd, Set.mem_union] at hx
              rcases hx with hx | hx
              · exact hbody.2 x hx
              · split at hx
                · rw [rangeIntFoot_ge hc0 hge] at hx; exact hx.elim
                · exact hx.elim
          · cases hif
    · cases h
  | _ => exact rMidFootL_sound (by simpa [rTopFootL] using h)

theorem rStmtsFootL_sound {code : List Stmt} {s : BlockState} {F : FootL}
    (h : rStmtsFootL code s = some F) : FootLe (stmtsFoot code s) F := by
  induction code generalizing s F with
  | nil =>
    cases h
    rw [stmtsFoot]
    exact ⟨fun _ hc => hc.elim, fun _ hc => hc.elim⟩
  | cons st rest ih =>
    simp only [rStmtsFootL, bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at h
    obtain ⟨f, hf, s', hs', g, hg, rfl⟩ := h
    rw [stmtsFoot, rTopStmt_sound hs']
    exact footLe_seq (rTopFootL_sound hf) (ih hg)

private theorem stmtsFoot_append_pure (c1 c2 : List Stmt) (hp : c2.all pureStmt = Bool.true) (b : BlockState) :
    stmtsFoot (c1 ++ c2) b = stmtsFoot c1 b := by
  induction c1 generalizing b with
  | nil =>
    simp only [List.nil_append, stmtsFoot]
    exact stmtsFoot_of_pure c2 hp b
  | cons st rest ih =>
    simp only [List.cons_append, stmtsFoot]
    congr 1
    cases stepStmt st b with
    | none => rfl
    | some t => exact ih t

/-! ### Kernel-checked footprints of round 0 and round 1 compute bodies -/

theorem r0Foot_ok (r pid : Fin 2) (b : BlockState) :
    ((rStmtsFootL (bodyCode (r0ComputeBody r pid)) (setRingRegs r pid (peerOf r) b)).map
      (chk (ringAgent r pid) (ringR0R r pid) (ringR0W r pid))) = some Bool.true := by
  fin_cases r <;> fin_cases pid <;> ring_kernel_rfl

theorem r1Foot_ok (r pid : Fin 2) (b : BlockState) :
    ((rStmtsFootL (bodyCode (r1ComputeBody r)) (setRingRegs r pid r b)).map
      (chk (ringAgent r pid) (ringR1R r pid) (ringR1W r pid))) = some Bool.true := by
  fin_cases r <;> fin_cases pid <;> ring_kernel_rfl

/-! ### Every stage's segment stays inside `(footR, footW)` -/

private theorem seg_foot_pure_local {args : LaunchArgs} {c : Cta} (ha : args.agent.cta? = some c) {pc : Cursor}
    {σ : DistState} {cut : CutResult} (hp : pc.prepare args (σ.view args.agent) = some cut)
    (hpure : cut.evaluated.code.all pureStmt = Bool.true) :
    ((agentProgramLocal args).segment pc).reads σ = ∅ ∧
      ((agentProgramLocal args).segment pc).writes σ = ∅ := by
  have hc : prepareLocal args pc σ = some cut := by simpa [prepareLocal, ha] using hp
  have hf := stmtsFoot_of_pure _ hpure
  simp only [agentProgramLocal, hc]
  constructor <;> (cases enterDist args pc σ <;> simp [Segment.ofStmts, hf])

private theorem seg_chk_footLe {args : LaunchArgs} {c : Cta} (ha : args.agent.cta? = some c) {pc : Cursor}
    {σ : DistState} {cut : CutResult} {start : DistState} {F : FootL} {pR pW : Addr → Bool}
    (hp : pc.prepare args (σ.view args.agent) = some cut) (hd : enterDist args pc σ = some start)
    (hle : FootLe (stmtsFoot cut.evaluated.code (start.view args.agent)) F)
    (hk : chk args.agent pR pW F = Bool.true) :
    (∀ a ∈ ((agentProgramLocal args).segment pc).reads σ, pR a = Bool.true) ∧
      ∀ a ∈ ((agentProgramLocal args).segment pc).writes σ, pW a = Bool.true := by
  have hc : prepareLocal args pc σ = some cut := by simpa [prepareLocal, ha] using hp
  have h1 := (Bool.and_eq_true_iff.mp hk).1
  have h2 := (Bool.and_eq_true_iff.mp hk).2
  simp only [agentProgramLocal, hc, hd, Segment.ofStmts]
  constructor
  · intro a hm
    obtain ⟨bc, hbc, he⟩ := hm
    have hmem := List.all_eq_true.mp h1 bc (hle.1 bc hbc)
    simpa [he] using hmem
  · intro a hm
    obtain ⟨bc, hbc, he⟩ := hm
    have hmem := List.all_eq_true.mp h2 bc (hle.2 bc hbc)
    simpa [he] using hmem

private theorem r0_enter_id (r pid : Fin 2) (b : BlockState) : (r0Cursor r pid).enter b = some b := by
  fin_cases r <;> fin_cases pid <;> ring_kernel_rfl

private theorem r1_enter_id (r pid : Fin 2) (b : BlockState) : (r1Cursor r).enter b = some b := by
  fin_cases r <;> fin_cases pid <;> ring_kernel_rfl

private theorem pure_list_of_isPureOther {l : List Stmt} (h : l.all isPureOther = Bool.true) :
    l.all pureStmt = Bool.true :=
  List.all_eq_true.mpr fun st hst => pureStmt_of_isPureOther (List.all_eq_true.mp h st hst)

private theorem pure_list_of_isPureOrSeg {seg : Nat} {l : List Stmt}
    (h : l.all (isPureOrSeg seg) = Bool.true) : l.all pureStmt = Bool.true :=
  List.all_eq_true.mpr fun st hst => pureStmt_of_isPureOrSeg (List.all_eq_true.mp h st hst)

/-- **Stage footprints.** Every stage's segment, run under `Inv`, reads only `footR` and
writes only `footW`. -/
theorem seg_foot (keep : Bool) (x : Who) (p : PC) (σ : DistState) (hI : Inv keep x p (σ.view x.agent)) :
    (∀ a ∈ ((stagesOf keep x).program.segment p).reads σ, footR x p a = Bool.true) ∧
      ∀ a ∈ ((stagesOf keep x).program.segment p).writes σ, footW x p a = Bool.true := by
  have hgd := inv_guard hI
  have hag : (stagesOf keep x).agent = x.agent := by cases x <;> rfl
  rw [← hag] at hgd
  have hR : ((stagesOf keep x).program.segment p).reads σ =
      ((stagesOf keep x).base.segment ((stagesOf keep x).cursorOf p)).reads σ := if_pos hgd
  have hW : ((stagesOf keep x).program.segment p).writes σ =
      ((stagesOf keep x).base.segment ((stagesOf keep x).cursorOf p)).writes σ := if_pos hgd
  rw [hR, hW]
  cases x <;> cases p <;> try exact hI.elim
  case ring.ring r pid s =>
    change Inv keep (.ring r pid) (.ring s) (σ.view (ringAgent r pid)) at hI
    change (∀ a ∈ ((agentProgramLocal (ringArgs r pid)).segment (ringCursor r pid s)).reads σ,
        footR (.ring r pid) (.ring s) a = Bool.true) ∧
      ∀ a ∈ ((agentProgramLocal (ringArgs r pid)).segment (ringCursor r pid s)).writes σ,
        footW (.ring r pid) (.ring s) a = Bool.true
    have hpre : ((ringCursor r pid s).prepare (ringArgs r pid) (σ.view (ringAgent r pid))).isSome = Bool.true :=
      (ring_facts r pid s _ (ringInv_guard hI)).1
    obtain ⟨cut, hp⟩ := Option.isSome_iff_exists.mp hpre
    cases s with
    | ready =>
      have hc := code_ready r pid (σ.view (ringAgent r pid))
      rw [← hI, hp] at hc
      obtain ⟨h1, h2⟩ := seg_foot_pure_local (args := ringArgs r pid) (c := ⟨r, [pid]⟩) rfl hp
        (pure_list_of_isPureOther hc)
      rw [h1, h2]; exact ⟨fun _ h => h.elim, fun _ h => h.elim⟩
    | r0ComputePub =>
      have hfull := r0Cursor_prepare_full r pid (σ.view (ringAgent r pid))
      rw [← hI] at hfull
      rw [show r0Cursor r pid = ringCursor r pid .r0ComputePub from rfl, hp] at hfull
      cases ht : (r0Tail r).prepare (ringArgs r pid) (r0PostState r pid (σ.view (ringAgent r pid))) with
      | none => rw [ht] at hfull; cases hfull
      | some cut2 =>
        rw [ht] at hfull
        have hfull' := Prod.mk.inj (Option.some.inj hfull)
        have hcode : cut.evaluated.code = bodyCode (r0ComputeBody r pid) ++ ([restoreNpidStmt] ++ cut2.evaluated.code) :=
          (Prod.mk.inj hfull'.2).1.trans (List.append_assoc _ _ _)
        have htailp : ([restoreNpidStmt] ++ cut2.evaluated.code).all pureStmt = Bool.true := by
          have hc2 := code_r0Tail r pid (σ.view (ringAgent r pid))
          rw [ht] at hc2
          simp only [List.singleton_append, List.all_cons, Bool.and_eq_true]
          exact ⟨rfl, pure_list_of_isPureOther hc2⟩
        obtain ⟨F, hF, hk⟩ := Option.map_eq_some_iff.mp (r0Foot_ok r pid (σ.view (ringAgent r pid)))
        obtain ⟨start, hds, hsv⟩ := enterDist_entered (args := ringArgs r pid) (c := ⟨r, [pid]⟩) rfl
          (r0_enter_id r pid (σ.view (ringAgent r pid)))
        refine seg_chk_footLe (args := ringArgs r pid) (c := ⟨r, [pid]⟩) rfl hp hds ?_ hk
        rw [hcode, hsv, stmtsFoot_append_pure _ _ htailp]
        rw [show σ.view (ringAgent r pid) = setRingRegs r pid (peerOf r) (σ.view (ringAgent r pid)) from hI]
        exact rStmtsFootL_sound hF
    | r0Fence =>
      have hc := code_r0Fence r pid (σ.view (ringAgent r pid))
      rw [← hI, hp] at hc
      obtain ⟨h1, h2⟩ := seg_foot_pure_local (args := ringArgs r pid) (c := ⟨r, [pid]⟩) rfl hp
        (pure_list_of_isPureOther hc)
      rw [h1, h2]; exact ⟨fun _ h => h.elim, fun _ h => h.elim⟩
    | r0Branch last =>
      cases last
      · have hc := (code_r0Branch_f r pid (σ.view (ringAgent r pid))).1
        rw [← hI, hp] at hc
        obtain ⟨h1, h2⟩ := seg_foot_pure_local (args := ringArgs r pid) (c := ⟨r, [pid]⟩) rfl hp
          (pure_list_of_isPureOrSeg hc)
        rw [h1, h2]; exact ⟨fun _ h => h.elim, fun _ h => h.elim⟩
      · have hc := code_r0Branch_t r pid (σ.view (ringAgent r pid))
        rw [← hI, hp] at hc
        obtain ⟨h1, h2⟩ := seg_foot_pure_local (args := ringArgs r pid) (c := ⟨r, [pid]⟩) rfl hp
          (pure_list_of_isPureOther hc)
        rw [h1, h2]; exact ⟨fun _ h => h.elim, fun _ h => h.elim⟩
    | r1Wait =>
      have hc := (code_r1Wait r pid (σ.view (ringAgent r pid))).1
      rw [← hI, hp] at hc
      obtain ⟨h1, h2⟩ := seg_foot_pure_local (args := ringArgs r pid) (c := ⟨r, [pid]⟩) rfl hp
        (pure_list_of_isPureOrSeg hc)
      rw [h1, h2]; exact ⟨fun _ h => h.elim, fun _ h => h.elim⟩
    | r1PhaseArr =>
      have hc := code_r1PhaseArr r pid (σ.view (ringAgent r pid))
      rw [hp] at hc
      obtain ⟨h1, h2⟩ := seg_foot_pure_local (args := ringArgs r pid) (c := ⟨r, [pid]⟩) rfl hp
        (pure_list_of_isPureOther hc)
      rw [h1, h2]; exact ⟨fun _ h => h.elim, fun _ h => h.elim⟩
    | r1PhaseWait =>
      have hc := code_r1PhaseWait r pid (σ.view (ringAgent r pid))
      rw [hp] at hc
      obtain ⟨h1, h2⟩ := seg_foot_pure_local (args := ringArgs r pid) (c := ⟨r, [pid]⟩) rfl hp
        (pure_list_of_isPureOther hc)
      rw [h1, h2]; exact ⟨fun _ h => h.elim, fun _ h => h.elim⟩
    | r1ComputePub =>
      have hfull := r1Cursor_prepare_full r pid (σ.view (ringAgent r pid))
      rw [← hI] at hfull
      rw [show r1Cursor r = ringCursor r pid .r1ComputePub from rfl, hp] at hfull
      cases ht : ringElectedBody.start.prepare (ringArgs r pid) (r1PostState r pid (σ.view (ringAgent r pid))) with
      | none => rw [ht] at hfull; cases hfull
      | some cut2 =>
        rw [ht] at hfull
        have hfull' := Prod.mk.inj (Option.some.inj hfull)
        have hcode : cut.evaluated.code = bodyCode (r1ComputeBody r) ++ ([restoreNpidStmt] ++ cut2.evaluated.code) :=
          (Prod.mk.inj hfull'.2).1.trans (List.append_assoc _ _ _)
        have htailp : ([restoreNpidStmt] ++ cut2.evaluated.code).all pureStmt = Bool.true := by
          have hc2 := code_r1Elected r pid (σ.view (ringAgent r pid))
          rw [ht] at hc2
          simp only [List.singleton_append, List.all_cons, Bool.and_eq_true]
          exact ⟨rfl, pure_list_of_isPureOther hc2⟩
        obtain ⟨F, hF, hk⟩ := Option.map_eq_some_iff.mp (r1Foot_ok r pid (σ.view (ringAgent r pid)))
        obtain ⟨start, hds, hsv⟩ := enterDist_entered (args := ringArgs r pid) (c := ⟨r, [pid]⟩) rfl
          (r1_enter_id r pid (σ.view (ringAgent r pid)))
        refine seg_chk_footLe (args := ringArgs r pid) (c := ⟨r, [pid]⟩) rfl hp hds ?_ hk
        rw [hcode, hsv, stmtsFoot_append_pure _ _ htailp]
        rw [show σ.view (ringAgent r pid) = setRingRegs r pid r (σ.view (ringAgent r pid)) from hI]
        exact rStmtsFootL_sound hF
    | r1Fence =>
      have hc := code_r1Fence r pid (σ.view (ringAgent r pid))
      rw [← hI, hp] at hc
      obtain ⟨h1, h2⟩ := seg_foot_pure_local (args := ringArgs r pid) (c := ⟨r, [pid]⟩) rfl hp
        (pure_list_of_isPureOther hc)
      rw [h1, h2]; exact ⟨fun _ h => h.elim, fun _ h => h.elim⟩
    | r1Branch last =>
      have hc := code_r1Branch r pid last (σ.view (ringAgent r pid))
      rw [← hI, hp] at hc
      obtain ⟨h1, h2⟩ := seg_foot_pure_local (args := ringArgs r pid) (c := ⟨r, [pid]⟩) rfl hp
        (pure_list_of_isPureOther hc)
      rw [h1, h2]; exact ⟨fun _ h => h.elim, fun _ h => h.elim⟩
    | done =>
      have hc := code_done r pid (σ.view (ringAgent r pid))
      rw [hp] at hc
      obtain ⟨h1, h2⟩ := seg_foot_pure_local (args := ringArgs r pid) (c := ⟨r, [pid]⟩) rfl hp
        (pure_list_of_isPureOther hc)
      rw [h1, h2]; exact ⟨fun _ h => h.elim, fun _ h => h.elim⟩
    | stuck => exact hI.elim
  case prod.prod r j s =>
    have hs : s ≠ .stuck := by rintro rfl; exact hI
    change prodGuard keep r j s (σ.view (prodAgent r j)) at hI
    obtain ⟨m₀, hv⟩ : ∃ m₀, σ.view (prodAgent r j) = prodView keep r j m₀ (σ.view (prodAgent r j)).mem s := by
      cases s with
      | start => exact ⟨(σ.view (prodAgent r j)).mem, hI⟩
      | rmw _ => exact hI
      | ready => exact hI
      | stuck => exact hI.elim
    have hk := prod_foot keep r j s hs m₀ (σ.view (prodAgent r j)).mem
    unfold ProdFoot at hk
    rw [← hv] at hk
    obtain ⟨cut, hc, hk⟩ := Option.bind_eq_some_iff.mp hk
    obtain ⟨s', he, hk⟩ := Option.bind_eq_some_iff.mp hk
    obtain ⟨F, hF, hk⟩ := Option.map_eq_some_iff.mp hk
    obtain ⟨start, hd, hsv⟩ := enterDist_entered (args := prodArgs r j) (c := ⟨r, [j + 1]⟩) rfl he
    have heqR : A2AConsumerFoot.footR (.prod r j) (.prod s) = footR (.prod r j) (.prod s) := by
      cases s <;> rfl
    have heqW : A2AConsumerFoot.footW (.prod r j) (.prod s) = footW (.prod r j) (.prod s) := by
      cases s <;> rfl
    rw [heqR, heqW] at hk
    exact seg_chk (args := prodArgs r j) (c := ⟨r, [j + 1]⟩) rfl hc hd (by rw [hsv]; exact hF) hk

/-- A segment leaves every cell outside `footW` unchanged. -/
theorem seg_keep {keep : Bool} {x : Who} {p : PC} {σ σ' : DistState}
    (hI : Inv keep x p (σ.view x.agent))
    (hrun : ((stagesOf keep x).program.segment p).run σ = some σ')
    {q : Addr} (hq : footW x p q = Bool.false) : σ'.cell q = σ.cell q :=
  ((stagesOf_good keep x).footprints p).frame _ _ hrun q fun hm => by
    rw [(seg_foot keep x p σ hI).2 q hm] at hq; cases hq

/-- No segment writes `rs_counter`, `ready`, `symm_signal`, or `gemm_out`. -/
theorem footW_rsCounter (x : Who) (p : PC) (r seg : Nat) : footW x p (rsCounterAddr r seg) = Bool.false := by
  cases x <;> cases p <;> (try rename_i s; cases s) <;>
    simp [footW, ringR0W, ringR1W, prodW, resetW, rsCounterAddr, symmAddr, outAddr, A2AConsumerCounter.counterAddr]

theorem footW_ready (x : Who) (p : PC) (r : Nat) : footW x p (readyAddr r) = Bool.false := by
  cases x <;> cases p <;> (try rename_i s; cases s) <;>
    simp [footW, ringR0W, ringR1W, prodW, resetW, readyAddr, symmAddr, outAddr, A2AConsumerCounter.counterAddr]

theorem footW_symmSignal (x : Who) (p : PC) (r seg : Nat) : footW x p (symmSignalAddr r seg) = Bool.false := by
  cases x <;> cases p <;> (try rename_i s; cases s) <;>
    simp [footW, ringR0W, ringR1W, prodW, resetW, symmSignalAddr, symmAddr, outAddr, A2AConsumerCounter.counterAddr]

theorem footW_gemm (x : Who) (p : PC) (r i : Nat) : footW x p (gemmAddr r i) = Bool.false := by
  cases x <;> cases p <;> (try rename_i s; cases s) <;>
    simp [footW, ringR0W, ringR1W, prodW, resetW, gemmAddr, symmAddr, outAddr, A2AConsumerCounter.counterAddr]

/-- Only producer `(.prod r j)` at `.ready` writes `counterAddr r`. -/
theorem footW_counter_ne {x : Who} {p : PC} {r : Nat} (hr : r < 2)
    (h : ∀ j : Fin 2, x = .prod ⟨r, hr⟩ j → p ≠ .prod .ready) :
    footW x p (counterAddr r) = Bool.false := by
  cases x with
  | ring r' pid' =>
    cases p with
    | ring s => cases s <;> simp [footW, ringR0W, ringR1W, counterAddr, symmAddr, outAddr]
    | prod _ => rfl
  | prod r' j' =>
    cases p with
    | ring _ => rfl
    | prod s =>
      cases s with
      | start => simp [footW, prodW, counterAddr]
      | rmw _ => rfl
      | ready =>
        simp only [footW, resetW, counterAddr, A2AConsumerCounter.counterAddr]
        by_cases he : r = r'.val
        · have hf : r' = ⟨r, hr⟩ := Fin.ext he.symm
          subst hf
          exact (h j' rfl rfl).elim
        · simp [he]
      | stuck => rfl

#axiomsClean rStmtsFootL_sound
#axiomsClean r0Foot_ok
#axiomsClean r1Foot_ok
#axiomsClean seg_foot
#axiomsClean seg_keep
#print_trust_assumptions seg_foot
#print_trust_assumptions seg_keep

end
end VeriTile.Bench.MoeReduceRS.RingConsumerFoot
