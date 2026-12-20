import bench.dist.moe.allgather_group_gemm.Proofs.Launch
import VeriTile.Staging.Dist.TritonDistProgram

/-! The front end's launch of the quoted fixed `allgather_group_gemm` consumer across its
`__syncthreads()` barrier site (K-M.11, #190, post-#1432).

`Proofs/Launch.lean` proves the signed `consumer_launch` on `pureGridLaunch` with each CTA's
code (`consumerStmts`) having the CTA barrier site (`__syncthreads()`, fixed listing 581)
erased. Here we take the front end's actual `agentProgramLocal` / `Cursor.prepare` /
`Cursor.resume` execution of the complete quoted body `Fixed.kernel` (with the barrier site
present and lowered by the front end into a CTA-phase release arrival and CTA-phase acquire
wait on `.phase (gridCta rank p) 0`), with zero `CutGuard` and zero `open private`:

1. `fixedBody_barrier_cut`: for each CTA and state, preparation may refuse a divisor. Otherwise,
   `Cursor.prepare` on `(Fixed.kernel ...).start` runs `topStmts`; on the early-return path
   (`topCond = false`) it finishes immediately with code `topStmts`; on the active path
   (`topCond = true`) it runs `topStmts ++ preStmts`, cuts at `__syncthreads()` to emit the
   CTA barrier arrival `.bump ⟨.phase c 0, .add, 1, .atomic .cta .release⟩`, resumes to a
   noop segment that emits the CTA barrier wait `.wait (.phase c 0) .ge 1 (.atomic .cta .acquire)`,
   and resumes to `postStmts` followed by `.finish`.
2. `barrierLaunch`: the multi-CTA `agentProgramLocal`-backed launch of `Fixed.kernel` over the
   three reachable cut stages `BarrierPC` (delegating every launched CTA's segments and emitted
   groups directly and unguardedly to `agentProgramLocal (consumerArgs rank p symm)`), with
   per-CTA barrier roster `roster (.phase c _) = some [.cta c]`.
3. `consumer_barrier_launch`: under ONLY the existing premises of `consumer_launch` (`HostLaunch`,
   `LaunchBuffers`, the grid's `numPids`, `RoutingTables`, `Gathered`, and A20
   `d6_fixed_allgather_gathered`), proves the exact same full 6-part distributed judgment
   (`SoundLaunch`, `DRF`, `¬ Fault`, `ImplementsAll`, `CanCompleteFromEveryPrefix`, `Completes`)
   directly on `barrierLaunch`.
4. `consumer_barrier_corresponds_to_consumer_launch`: connects `barrierLaunch` to the signed
   `consumerLaunch` — every complete run of `barrierLaunch` and every complete run of
   `consumerLaunch` from `σ₀` agree at every physical address `y : Addr`.
5. `rawFrontendLaunch` & `rawFrontendLaunch_transfers`: exact 1-to-1 lockstep bisimulation
   between `barrierLaunch` and the raw `Launch Cursor` using `agentProgramLocal` starting at
   `(Fixed.kernel ...).start`, transferring `DRF`, `¬ Fault`, `CanCompleteFromEveryPrefix`,
   `Completes`, and final-memory equality with `consumerLaunch` to `rawFrontendLaunch`.
6. `barrier_launch_values`: non-vacuous concrete instance on `valState`, mirroring
   `Launch.lean`'s `launch_values`. -/

namespace VeriTile.Bench.MoeAGGroupGemm.Consumer
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T04.Proofs.QuantFinalMemory

set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false

/-! ## Frontend body, barrier site, and launch arguments -/

/-- The complete quoted fixed consumer body (`Fixed.kernel`) at natural-number parameters. -/
def fixedBody (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn : Nat) : Body :=
  Fixed.kernel a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
    M N K sam sak sbe sbk sbn scm scn

/-- The CTA barrier arrival event lowered by the front end for `__syncthreads()` on CTA `c`. -/
def ctaBarrierArriveEvent (c : Cta) : SiteEvent :=
  .mk (.bump ⟨.phase c 0, .add, 1, .atomic .cta .release⟩) none

/-- The CTA barrier wait event lowered by the front end for `__syncthreads()` on CTA `c`. -/
def ctaBarrierWaitEvent (c : Cta) : SiteEvent :=
  .mk (.wait (.phase c 0) .ge 1 (.atomic .cta .acquire)) none

/-- The CTA barrier arrival emission on `gridAgent rank p`. -/
def ctaBarrierArriveEmission (rank p : Nat) : Emission :=
  (ctaBarrierArriveEvent (gridCta rank p)).emission (gridAgent rank p)

/-- The CTA barrier wait emission on `gridAgent rank p`. -/
def ctaBarrierWaitEmission (rank p : Nat) : Emission :=
  (ctaBarrierWaitEvent (gridCta rank p)).emission (gridAgent rank p)

/-- Canonical `LaunchArgs` for program `p` on rank `rank` executing `Fixed.kernel` as a whole CTA. -/
def consumerArgs (rank p : Nat) (symm : RegionName → Bool) : LaunchArgs where
  agent := gridAgent rank p
  numRanks := rank + 1
  symmetric := symm
  waitReading := .eq
  order := fun _ _ => Equiv.refl _
  wholeCta := Bool.true

/-- The three reachable cut stages of `Fixed.kernel` under the front end's segment cutter. -/
inductive BarrierPC where
  | start
  | barrierWait
  | post
  deriving DecidableEq

/-- Exact frontend `Cursor` corresponding to each `BarrierPC` stage of CTA `(rank, [p])`. -/
def barrierCursor (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p : Nat) : BarrierPC → Cursor
  | .start =>
      (fixedBody a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak sbe
        sbk sbn scm scn).start
  | .barrierWait =>
      { work := [.emit { head := ctaBarrierWaitEvent (gridCta rank p) },
                 .code [.code (postStmts b c BM BN BK N K sak sbe sbk sbn scm scn)],
                 .code []]
        ctaPhase := 1 }
  | .post =>
      { work := [.code [.code (postStmts b c BM BN BK N K sak sbe sbk sbn scm scn)],
                 .code []]
        ctaPhase := 1 }

/-! ## Guarded prefixes and register-only failure of `postStmts` -/

private theorem ev_cast_real_fp16 {sh : TileShape} (x : Op .real sh) (s : BlockState) :
    @evalOp .fp16 sh (.castFloat .real .fp16 x) s =
      (evalOp x s).bind fun v => some ⟨fun i => FloatDType.cast .real .fp16 (v.data i)⟩ :=
  evalOp_castFloat .real .fp16 x s

private theorem ev_wp_real {sh : TileShape} (p : IndexComputePrecision) (x : Op .real sh) (s : BlockState) :
    @evalOp .real sh (.withPrecision .real p x) s = evalOp x s :=
  ev_withPrecision p x s

private theorem ev_ptrBase (r : RegionName) (s : BlockState) :
    evalOp (.ptrBase r) s = some (Tile.scalar (Region.cast r, 0)) := by rw [evalOp]

private theorem ev_ptrAdd {a b out : TileShape} (bc : Broadcast a b out)
    (p : Op .ptr a) (off : Op .nat b) (s : BlockState) :
    evalOp (.ptrAdd bc p off) s =
      (evalOp p s).bind fun vp => (evalOp off s).bind fun vo => some (Tile.ptrAdd bc vp vo) := by
  rw [evalOp]; rfl

private theorem evalOp_truncDiv_some {a b out : TileShape} (bc : Broadcast a b out)
    (lhs : Op .int a) (rhs : Op .int b) (s : BlockState)
    (hx : ∃ x, evalOp lhs s = some x) (hy : ∃ y, evalOp rhs s = some y) :
    ∃ z, evalOp (Op.truncDiv bc lhs rhs) s = some z := by
  obtain ⟨x, hx⟩ := hx; obtain ⟨y, hy⟩ := hy
  exact ⟨Tile.bop Int.tdiv bc x y, eval_truncDiv_of_eq bc lhs rhs s x y hx hy⟩

private theorem evalOp_truncMod_some {a b out : TileShape} (bc : Broadcast a b out)
    (lhs : Op .int a) (rhs : Op .int b) (s : BlockState)
    (hx : ∃ x, evalOp lhs s = some x) (hy : ∃ y, evalOp rhs s = some y) :
    ∃ z, evalOp (Op.truncMod bc lhs rhs) s = some z := by
  obtain ⟨x, hx⟩ := hx; obtain ⟨y, hy⟩ := hy
  exact ⟨Tile.bop Int.tmod bc x y, eval_truncMod_of_eq bc lhs rhs s x y hx hy⟩

private theorem evalOp_intToSigned_some {sh : TileShape} (w : Nat) (x : Op .int sh) (s : BlockState)
    (hx : ∃ v, evalOp x s = some v) :
    ∃ z, evalOp (Op.intToSigned w x) s = some z := by
  obtain ⟨v, hx⟩ := hx
  rw [eval_intToSigned, hx]
  exact ⟨_, rfl⟩

private theorem assign_cons_some {d sh name} {e : Op d sh} {s t : BlockState} {ss : List Stmt} :
    stepStmts (.assign d sh name e :: ss) s = some t ↔
    ∃ v, evalOp e s = some v ∧ stepStmts ss (s.setReg name d sh v) = some t := by
  rw [stepStmts, stepStmt]
  cases evalOp e s <;> simp

/-- A refused prefix has no barrier cut. A successful prefix always writes both
tile coordinates and the branch condition in its final three assignments. -/
theorem topStmts_total (ntiles : RegionName) (BN G : Nat) (N : Int) (s : BlockState) :
    stepStmts (topStmts ntiles BN G N) s = none ∨
    ∃ s0 pm pn b,
      stepStmts (topStmts ntiles BN G N) s = some s0 ∧
      s0.regs .int [] "pid_m" = some pm ∧
      s0.regs .int [] "pid_n" = some pn ∧
      s0.regs .bool [] topCond = some (Tile.scalar (dtype := .bool) b) := by
  cases hr : stepStmts (topStmts ntiles BN G N) s with
  | none => exact Or.inl rfl
  | some t =>
    right
    rw [← List.take_append_drop 14 (topStmts ntiles BN G N)] at hr
    obtain ⟨u, -, h⟩ := stepStmts.append_some_iff.mp hr
    simp only [topStmts, List.drop_succ_cons, List.drop_zero, assign_cons_some,
      stepStmts.nil, Option.some.injEq] at h
    obtain ⟨pm, -, pn, -, vc, -, rfl⟩ := h
    refine ⟨_, pm, pn, vc.data PUnit.unit, rfl, ?_, ?_, ?_⟩
    · simp [topCond]
    · simp [topCond]
    · have hsc : vc = Tile.scalar (vc.data PUnit.unit) := by cases vc; rfl
      rw [← hsc]; simp

private theorem sameAssign {d sh name} {e : Op d sh} {s t : BlockState} {ss : List Stmt}
    (h : evalOp e s = evalOp e t)
    (rest : ∀ v, (stepStmts ss (s.setReg name d sh v)).isSome =
                 (stepStmts ss (t.setReg name d sh v)).isSome) :
    (stepStmts (.assign d sh name e :: ss) s).isSome =
    (stepStmts (.assign d sh name e :: ss) t).isSome := by
  rw [stepStmts, stepStmts, stepStmt, stepStmt, h]
  cases evalOp e t with
  | none => rfl
  | some v => exact rest v

-- Only the final comparison uses the loaded tile count. A change in memory
-- cannot change the success of a division or remainder in the swizzle.
set_option maxHeartbeats 2000000 in
private theorem topStmts_isSome (ntiles : RegionName) (BN G : Nat) (N : Int)
    (s t : BlockState) (hp : s.pids = t.pids) (hn : s.numPids = t.numPids) :
    (stepStmts (topStmts ntiles BN G N) s).isSome =
    (stepStmts (topStmts ntiles BN G N) t).isSome := by
  unfold topStmts
  refine sameAssign (by simp [hp]) ?_
  intro pid
  have load (u : BlockState) : ∃ v, stepStmt (.assign .int [] "ntiles_pad"
      (.load .int (.region (Region.cast ntiles) (.constNat 0)) .none)) u =
      some (u.setReg "ntiles_pad" .int [] v) := by simp [stepStmt, evalOp]
  obtain ⟨x, hx⟩ := load (s.setReg "pid" .nat [] pid)
  obtain ⟨y, hy⟩ := load (t.setReg "pid" .nat [] pid)
  rw [stepStmts.cons_some hx, stepStmts.cons_some hy]
  iterate 14
    apply sameAssign
    · simp [evalOp, BlockState.setReg, hn]
    intro
  simp [stepStmts, stepStmt, evalOp, BlockState.setReg]

/-- `preStmts` runs to completion from a state with nonzero divisors that binds `pid_m` and `pid_n`. -/
theorem preStmts_total (a sorted experts tiled : RegionName) (BM BN BK TOPK : Nat)
    (M N sam sak : Int) (s0 : BlockState) (hT : 0 < TOPK) (hN : N ≠ 0) {pm pn : Tile .int []}
    (hpm : s0.regs .int [] "pid_m" = some pm) (hpn : s0.regs .int [] "pid_n" = some pn) :
    ∃ s1, stepStmts (preStmts a sorted experts tiled BM BN BK TOPK M N sam sak) s0 = some s1 := by
  unfold preStmts
  have step_assign : ∀ {d sh nm e} {st : BlockState} {v : Tile d sh},
      evalOp e st = some v → stepStmt (.assign d sh nm e) st = some (st.setReg nm d sh v) := by
    intro d sh nm e st v hv; rw [stepStmt, hv]; rfl
  have h1e : ∃ v, evalOp (.load .int (.region (Region.cast tiled) (Op.ref .int [] "pid_m").castIntToNat) .none) s0 = some v := by
    simp [ev_castIntToNat, hpm]
  obtain ⟨v1, hv1⟩ := h1e
  have h1 := step_assign (nm := "tiled_m") hv1
  set s1 := s0.setReg "tiled_m" .int [] v1
  have h2e : ∃ v, evalOp (.add .int .scalarL
      (.mul .int .nil (.ref .int [] "tiled_m") (Op.constNat BM).castNatToInt)
      (Op.arange BM).castNatToInt) s1 = some v := by
    simp [ev_castNatToInt, s1]
  obtain ⟨v2, hv2⟩ := h2e
  have h2 := step_assign (nm := "offs_token_id") hv2
  set s2 := s1.setReg "offs_token_id" .int [BM] v2
  have h3e : ∃ v, evalOp (.load .int (.region (Region.cast sorted) (Op.ref .int [BM] "offs_token_id").castIntToNat) .none) s2 = some v := by
    simp [ev_castIntToNat, s2]
  obtain ⟨v3, hv3⟩ := h3e
  have h3 := step_assign (nm := "offs_token") hv3
  set s3 := s2.setReg "offs_token" .int [BM] v3
  have h4e : ∃ v, evalOp (.boolAnd Broadcast.nil.consSame
      (.lt .int .scalarR (.ref .int [BM] "offs_token") (.constInt M))
      (.ge .int .scalarR (.ref .int [BM] "offs_token") (.constInt 0))) s3 = some v := by
    simp [ev_boolAnd, ev_ge, ev_constInt, s3]
  obtain ⟨v4, hv4⟩ := h4e
  have h4 := step_assign (nm := "token_mask") hv4
  set s4 := s3.setReg "token_mask" .bool [BM] v4
  have h5 : stepStmt (.assign .nat [BK] "offs_k" (.arange BK)) s4 =
      some (s4.setReg "offs_k" .nat [BK] (Tile.vec fun i => i.val)) := by
    apply step_assign; simp
  set s5 := s4.setReg "offs_k" .nat [BK] (Tile.vec fun i => i.val)
  have htok5 : s5.regs .int [BM] "offs_token" = some v3 := by simp [s5, s4, s3]
  obtain ⟨vdiv, hvdiv⟩ := evalOp_truncDiv_some .scalarR
    (Op.expandDim ⟨1, by simp⟩ (.ref .int [BM] "offs_token"))
    (.intRequire (.ne .int .nil (Op.constNat TOPK).castNatToInt (.constInt 0)) (Op.constNat TOPK).castNatToInt) s5
    ⟨Tile.expandDim ⟨1, by simp⟩ v3,
      (ev_expand_col (.ref .int [BM] "offs_token") s5).trans (by rw [evalOp_ref, htok5]; rfl)⟩
    ⟨_, eval_checked_divisor hT (by simp [ev_castNatToInt, Tile.scalar, -Tile.scalar_eta])⟩
  have hok5 : s5.regs .nat [BK] "offs_k" = some (Tile.vec fun i => i.val) := by simp [s5]
  have h6e : ∃ v, evalOp (.ptrAdd .scalarL (.ptrBase a)
      (Op.add .int Broadcast.nil.consL.consR
        (.mul .int .scalarR
          (Op.truncDiv .scalarR (Op.expandDim ⟨1, by simp⟩ (.ref .int [BM] "offs_token"))
            (.intRequire (.ne .int .nil (Op.constNat TOPK).castNatToInt (.constInt 0)) (Op.constNat TOPK).castNatToInt)) (.constInt sam))
        (.mul .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .nat [BK] "offs_k")).castNatToInt
          (.constInt sak))).castIntToNat) s5 = some v := by
    have hvdiv' : @evalOp .int [BM, 1]
        (Op.truncDiv .scalarR (Op.expandDim ⟨1, by simp⟩ (.ref .int [BM] "offs_token"))
          (.intRequire (.ne .int .nil (Op.constNat TOPK).castNatToInt (.constInt 0)) (Op.constNat TOPK).castNatToInt)) s5 = some vdiv := hvdiv
    have hok_exp : ∃ v, @evalOp .int [1, BK]
        (Op.expandDim ⟨0, by simp⟩ (.ref .nat [BK] "offs_k")).castNatToInt s5 = some v := by
      rw [ev_cni_row, evalOp_expandDim, evalOp_ref, hok5]; exact ⟨_, rfl⟩
    obtain ⟨vok, hvok⟩ := hok_exp
    simp only [evalOp_ptrAdd, ev_ptrBase, ev_castIntToNat, evalOp_add, evalOp_mul, ev_constInt,
      hvdiv', hvok, Option.bind_eq_bind, Option.bind_some]
    exact ⟨_, rfl⟩
  obtain ⟨v6, hv6⟩ := h6e
  have h6 := step_assign (nm := "a_ptrs") hv6
  set s6 := s5.setReg "a_ptrs" .ptr [BM, BK] v6
  obtain ⟨v7, hv7⟩ := evalOp_truncMod_some .scalarR
    (.add .int .scalarL (.mul .int .nil (.ref .int [] "pid_n") (.constInt (BN : Int)))
      (Op.arange BN).castNatToInt) (.intRequire (.ne .int .nil (.constInt N) (.constInt 0)) (.constInt N)) s6
    (by simp [ev_constInt, ev_castNatToInt, s6, s5, s4, s3, s2, s1, hpn]) (by simp [evalOp, ComparableDType.ne, hN, Tile.cop, Tile.scalar, TileShape.allIndices, Broadcast.leftIndex, Broadcast.rightIndex, -Tile.scalar_eta])
  have h7 := step_assign (nm := "offs_bn") hv7
  set s7 := s6.setReg "offs_bn" .int [BN] v7
  have h8e : ∃ v, evalOp (.load .int (.region (Region.cast experts) (Op.ref .int [] "pid_m").castIntToNat) .none) s7 = some v := by
    simp [ev_castIntToNat, s7, s6, s5, s4, s3, s2, s1, hpm]
  obtain ⟨v8, hv8⟩ := h8e
  have h8 := step_assign (nm := "offs_be") hv8
  refine ⟨s7.setReg "offs_be" .int [] v8, ?_⟩
  rw [stepStmts.cons_some h1, stepStmts.cons_some h2, stepStmts.cons_some h3,
      stepStmts.cons_some h4, stepStmts.cons_some h5, stepStmts.cons_some h6,
      stepStmts.cons_some h7, stepStmts.cons_some h8, stepStmts.nil]

private def RegDomEq (s1 s2 : BlockState) : Prop :=
  ∀ d sh nm, (s1.regs d sh nm).isSome = (s2.regs d sh nm).isSome

private theorem regDomEq_setReg {s1 s2 : BlockState} (h : RegDomEq s1 s2)
    (nm : RegName) (d : TileDType) (sh : TileShape) (v1 v2 : Tile d sh) :
    RegDomEq (s1.setReg nm d sh v1) (s2.setReg nm d sh v2) := by
  intro d' sh' nm'
  by_cases hnm : nm' = nm
  · by_cases hd : d' = d
    · by_cases hs : sh' = sh
      · subst hnm hd hs; simp
      · simp [BlockState.setReg, hnm, hd, hs]
    · simp [BlockState.setReg, hnm, hd]
  · simp [BlockState.setReg, hnm, h d' sh' nm']

private theorem evalOp_kStop_const (BK : Nat) (K : Int) (hBK : 0 < BK) :
    ∃ v : Tile .int [], ∀ t : BlockState, evalOp (kStop BK K) t = some v := by
  unfold kStop
  have hnum : ∀ t, evalOp (.sub .int .nil
      (.add .int .nil (.constInt K) (Op.constNat BK).castNatToInt) (.constInt 1)) t =
      some (Tile.bop NumericDType.int.sub .nil
        (Tile.bop NumericDType.int.add .nil (Tile.scalar K) ⟨fun _ => Int.ofNat BK⟩) (Tile.scalar 1)) := by
    intro t; simp [ev_constInt, ev_castNatToInt]
  obtain ⟨w, hw⟩ := evalOp_intToSigned_some 32
    (.sub .int .nil (.add .int .nil (.constInt K) (Op.constNat BK).castNatToInt) (.constInt 1))
    default ⟨_, hnum default⟩
  have hw_all : ∀ t, evalOp (Op.intToSigned 32 (.sub .int .nil
      (.add .int .nil (.constInt K) (Op.constNat BK).castNatToInt) (.constInt 1))) t = some w := by
    intro t
    rw [eval_intToSigned, hnum t]
    rw [eval_intToSigned, hnum default] at hw
    exact hw
  refine ⟨Tile.bop Int.tdiv .nil w (Tile.scalar (Int.ofNat BK)), fun t => ?_⟩
  exact eval_truncDiv_of_eq .nil _ _ t w _ (hw_all t) (eval_checked_divisor hBK (ev_constInt _ t))

private theorem evalOp_kRest_some (BK : Nat) (K : Int) {s : BlockState}
    (hk : ∃ vk, s.regs .int [] "k" = some vk) :
    ∃ v, evalOp (kRest BK K) s = some v := by
  obtain ⟨vk, hk⟩ := hk
  unfold kRest
  obtain ⟨v1, hv1⟩ := evalOp_intToSigned_some 32 (.constInt K) s ⟨_, ev_constInt K s⟩
  obtain ⟨v2, hv2⟩ := evalOp_intToSigned_some 32 (.mul .int .nil (.ref .int [] "k") (Op.constNat BK).castNatToInt) s
    (by simp [ev_castNatToInt, hk])
  exact evalOp_intToSigned_some 32 _ s (by simp [hv1, hv2])

private theorem loopBody_regDom (BM BN BK : Nat) (K sak sbk : Int) {s1 s2 : BlockState}
    (hdom : RegDomEq s1 s2) :
    (∃ u1 u2, stepStmts (loopBody BM BN BK K sak sbk) s1 = some u1 ∧
      stepStmts (loopBody BM BN BK K sak sbk) s2 = some u2 ∧ RegDomEq u1 u2) ∨
    (stepStmts (loopBody BM BN BK K sak sbk) s1 = none ∧
      stepStmts (loopBody BM BN BK K sak sbk) s2 = none) := by
  have hcheck : ∀ {d sh nm} (t1 t2 : BlockState), RegDomEq t1 t2 →
      (∃ v1 v2, t1.regs d sh nm = some v1 ∧ t2.regs d sh nm = some v2) ∨
      (t1.regs d sh nm = none ∧ t2.regs d sh nm = none) := by
    intro d sh nm t1 t2 hd
    have h := hd d sh nm
    cases h1 : t1.regs d sh nm <;> cases h2 : t2.regs d sh nm <;> simp [h1, h2] at h
    · exact Or.inr ⟨rfl, rfl⟩
    · exact Or.inl ⟨_, _, rfl, rfl⟩
  have step_assign : ∀ {d sh nm e} {st : BlockState} {v : Tile d sh},
      evalOp e st = some v → stepStmt (.assign d sh nm e) st = some (st.setReg nm d sh v) := by
    intro d sh nm e st v hv; rw [stepStmt, hv]; rfl
  have step_none : ∀ {st : Stmt} {rest : List Stmt} {s : BlockState},
      stepStmt st s = none → stepStmts (st :: rest) s = none := by
    intro st rest s h; unfold stepStmts; rw [h]
  unfold loopBody
  rcases hcheck (d := .int) (sh := []) (nm := "vt_range_index0") s1 s2 hdom with
    ⟨vi1, vi2, hvi1, hvi2⟩ | ⟨hvi1, hvi2⟩
  · obtain ⟨vk1, hvk1⟩ := evalOp_intToSigned_some 32 (.ref .int [] "vt_range_index0") s1 ⟨vi1, by simpa using hvi1⟩
    obtain ⟨vk2, hvk2⟩ := evalOp_intToSigned_some 32 (.ref .int [] "vt_range_index0") s2 ⟨vi2, by simpa using hvi2⟩
    have hs1 := step_assign (nm := "k") hvk1
    have hs2 := step_assign (nm := "k") hvk2
    set a1 := s1.setReg "k" .int [] vk1
    set a2 := s2.setReg "k" .int [] vk2
    have hdom1 := regDomEq_setReg hdom "k" .int [] vk1 vk2
    rw [stepStmts.cons_some hs1, stepStmts.cons_some hs2]
    obtain ⟨vr1, hvr1⟩ := evalOp_kRest_some BK K (s := a1) ⟨vk1, by simp [a1]⟩
    obtain ⟨vr2, hvr2⟩ := evalOp_kRest_some BK K (s := a2) ⟨vk2, by simp [a2]⟩
    rcases hcheck (d := .ptr) (sh := [BM, BK]) (nm := "a_ptrs") a1 a2 hdom1 with
      ⟨vap1, vap2, hvap1, hvap2⟩ | ⟨hvap1, hvap2⟩
    · rcases hcheck (d := .bool) (sh := [BM]) (nm := "token_mask") a1 a2 hdom1 with
        ⟨vtm1, vtm2, hvtm1, hvtm2⟩ | ⟨hvtm1, hvtm2⟩
      · rcases hcheck (d := .nat) (sh := [BK]) (nm := "offs_k") a1 a2 hdom1 with
          ⟨vok1, vok2, hvok1, hvok2⟩ | ⟨hvok1, hvok2⟩
        · have hla1 : ∃ v, evalOp (opA BM BK K) a1 = some v := by
            simp only [opA, ev_load_fp16, evalOp_ref, hvap1, ev_boolAnd, ev_expand_col, ev_lt,
              ev_cni_row, ev_expand_row, evalOp_expandDim, hvtm1, hvok1, hvr1, Option.bind_eq_bind,
              Option.bind_some]; exact ⟨_, rfl⟩
          have hla2 : ∃ v, evalOp (opA BM BK K) a2 = some v := by
            simp only [opA, ev_load_fp16, evalOp_ref, hvap2, ev_boolAnd, ev_expand_col, ev_lt,
              ev_cni_row, ev_expand_row, evalOp_expandDim, hvtm2, hvok2, hvr2, Option.bind_eq_bind,
              Option.bind_some]; exact ⟨_, rfl⟩
          obtain ⟨va1, hva1⟩ := hla1; obtain ⟨va2, hva2⟩ := hla2
          have hsa1 : stepStmt (loadA BM BK K) a1 = some (a1.setReg "a" .fp16 [BM, BK] va1) :=
            step_assign hva1
          have hsa2 : stepStmt (loadA BM BK K) a2 = some (a2.setReg "a" .fp16 [BM, BK] va2) :=
            step_assign hva2
          set b1 := a1.setReg "a" .fp16 [BM, BK] va1
          set b2 := a2.setReg "a" .fp16 [BM, BK] va2
          have hdom2 := regDomEq_setReg hdom1 "a" .fp16 [BM, BK] va1 va2
          rw [stepStmts.cons_some hsa1, stepStmts.cons_some hsa2]
          obtain ⟨vr1', hvr1'⟩ := evalOp_kRest_some BK K (s := b1) ⟨vk1, by simp [b1, a1]⟩
          obtain ⟨vr2', hvr2'⟩ := evalOp_kRest_some BK K (s := b2) ⟨vk2, by simp [b2, a2]⟩
          have hvok1' : b1.regs .nat [BK] "offs_k" = some vok1 := by simp [b1, hvok1]
          have hvok2' : b2.regs .nat [BK] "offs_k" = some vok2 := by simp [b2, hvok2]
          rcases hcheck (d := .ptr) (sh := [BK, BN]) (nm := "b_ptrs") b1 b2 hdom2 with
            ⟨vbp1, vbp2, hvbp1, hvbp2⟩ | ⟨hvbp1, hvbp2⟩
          · have hlb1 : ∃ v, evalOp (opB BN BK K) b1 = some v := by
              simp only [opB, ev_load_fp16, evalOp_ref, hvbp1, ev_remap, ev_lt, ev_cni_col,
                ev_expand_col, evalOp_expandDim, hvok1', hvr1', Option.bind_eq_bind, Option.bind_some]; exact ⟨_, rfl⟩
            have hlb2 : ∃ v, evalOp (opB BN BK K) b2 = some v := by
              simp only [opB, ev_load_fp16, evalOp_ref, hvbp2, ev_remap, ev_lt, ev_cni_col,
                ev_expand_col, evalOp_expandDim, hvok2', hvr2', Option.bind_eq_bind, Option.bind_some]; exact ⟨_, rfl⟩
            obtain ⟨vb1, hvb1⟩ := hlb1; obtain ⟨vb2, hvb2⟩ := hlb2
            have hsb1 : stepStmt (loadB BN BK K) b1 = some (b1.setReg "b" .fp16 [BK, BN] vb1) :=
              step_assign hvb1
            have hsb2 : stepStmt (loadB BN BK K) b2 = some (b2.setReg "b" .fp16 [BK, BN] vb2) :=
              step_assign hvb2
            set c1 := b1.setReg "b" .fp16 [BK, BN] vb1
            set c2 := b2.setReg "b" .fp16 [BK, BN] vb2
            have hdom3 := regDomEq_setReg hdom2 "b" .fp16 [BK, BN] vb1 vb2
            rw [stepStmts.cons_some hsb1, stepStmts.cons_some hsb2]
            rcases hcheck (d := .real) (sh := [BM, BN]) (nm := "accumulator") c1 c2 hdom3 with
              ⟨vacc1, vacc2, hvacc1, hvacc2⟩ | ⟨hvacc1, hvacc2⟩
            · have hca1 : c1.regs .fp16 [BM, BK] "a" = some va1 := by simp [c1, b1]
              have hca2 : c2.regs .fp16 [BM, BK] "a" = some va2 := by simp [c2, b2]
              have hcb1 : c1.regs .fp16 [BK, BN] "b" = some vb1 := by simp [c1]
              have hcb2 : c2.regs .fp16 [BK, BN] "b" = some vb2 := by simp [c2]
              have hacc1 : ∃ v, evalOp (.add .real Broadcast.nil.consSame.consSame (.ref .real [BM, BN] "accumulator")
                  (.castFloat .fp32 .real (.dotTyped .fp16 .fp16 .fp32 (batch := [])
                    (.ref .fp16 [BM, BK] "a") (.ref .fp16 [BK, BN] "b")))) c1 = some v := by
                simp only [evalOp_add, ev_castFloat_real, ev_dot, evalOp_ref, hvacc1, hca1, hcb1,
                  Option.bind_eq_bind, Option.bind_some]; exact ⟨_, rfl⟩
              have hacc2 : ∃ v, evalOp (.add .real Broadcast.nil.consSame.consSame (.ref .real [BM, BN] "accumulator")
                  (.castFloat .fp32 .real (.dotTyped .fp16 .fp16 .fp32 (batch := [])
                    (.ref .fp16 [BM, BK] "a") (.ref .fp16 [BK, BN] "b")))) c2 = some v := by
                simp only [evalOp_add, ev_castFloat_real, ev_dot, evalOp_ref, hvacc2, hca2, hcb2,
                  Option.bind_eq_bind, Option.bind_some]; exact ⟨_, rfl⟩
              obtain ⟨vn1, hvn1⟩ := hacc1; obtain ⟨vn2, hvn2⟩ := hacc2
              have hsc1 : stepStmt (accumulate BM BN BK) c1 = some (c1.setReg "accumulator" .real [BM, BN] vn1) :=
                step_assign hvn1
              have hsc2 : stepStmt (accumulate BM BN BK) c2 = some (c2.setReg "accumulator" .real [BM, BN] vn2) :=
                step_assign hvn2
              set d1 := c1.setReg "accumulator" .real [BM, BN] vn1
              set d2 := c2.setReg "accumulator" .real [BM, BN] vn2
              have hdom4 := regDomEq_setReg hdom3 "accumulator" .real [BM, BN] vn1 vn2
              rw [stepStmts.cons_some hsc1, stepStmts.cons_some hsc2]
              have hap1' : d1.regs .ptr [BM, BK] "a_ptrs" = some vap1 := by simp [d1, c1, b1, hvap1]
              have hap2' : d2.regs .ptr [BM, BK] "a_ptrs" = some vap2 := by simp [d2, c2, b2, hvap2]
              have hbp1' : d1.regs .ptr [BK, BN] "b_ptrs" = some vbp1 := by simp [d1, c1, hvbp1]
              have hbp2' : d2.regs .ptr [BK, BN] "b_ptrs" = some vbp2 := by simp [d2, c2, hvbp2]
              have hsd1 : ∃ vp, evalOp (.ptrAdd .scalarR (.ref .ptr [BM, BK] "a_ptrs")
                  (Op.mul .int .nil (Op.constNat BK).castNatToInt (.constInt sak)).castIntToNat) d1 = some vp := by
                simp [ev_ptrAdd, ev_castIntToNat, ev_castNatToInt, ev_constInt, hap1']
              have hsd2 : ∃ vp, evalOp (.ptrAdd .scalarR (.ref .ptr [BM, BK] "a_ptrs")
                  (Op.mul .int .nil (Op.constNat BK).castNatToInt (.constInt sak)).castIntToNat) d2 = some vp := by
                simp [ev_ptrAdd, ev_castIntToNat, ev_castNatToInt, ev_constInt, hap2']
              obtain ⟨vp1, hvp1⟩ := hsd1; obtain ⟨vp2, hvp2⟩ := hsd2
              set e1 := d1.setReg "a_ptrs" .ptr [BM, BK] vp1
              set e2 := d2.setReg "a_ptrs" .ptr [BM, BK] vp2
              have hdom5 := regDomEq_setReg hdom4 "a_ptrs" .ptr [BM, BK] vp1 vp2
              rw [stepStmts.cons_some (step_assign hvp1), stepStmts.cons_some (step_assign hvp2)]
              have hse1 : ∃ w, evalOp (.ptrAdd .scalarR (.ref .ptr [BK, BN] "b_ptrs")
                  (Op.mul .int .nil (Op.constNat BK).castNatToInt (.constInt sbk)).castIntToNat) e1 = some w := by
                simp [ev_ptrAdd, ev_castIntToNat, ev_castNatToInt, ev_constInt, e1, hbp1']
              have hse2 : ∃ w, evalOp (.ptrAdd .scalarR (.ref .ptr [BK, BN] "b_ptrs")
                  (Op.mul .int .nil (Op.constNat BK).castNatToInt (.constInt sbk)).castIntToNat) e2 = some w := by
                simp [ev_ptrAdd, ev_castIntToNat, ev_castNatToInt, ev_constInt, e2, hbp2']
              obtain ⟨w1, hw1⟩ := hse1; obtain ⟨w2, hw2⟩ := hse2
              rw [stepStmts.cons_some (step_assign hw1), stepStmts.cons_some (step_assign hw2),
                  stepStmts.nil, stepStmts.nil]
              exact Or.inl ⟨_, _, rfl, rfl, regDomEq_setReg hdom5 "b_ptrs" .ptr [BK, BN] w1 w2⟩
            · exact Or.inr ⟨step_none (by unfold accumulate; rw [stepStmt]; simp [hvacc1]),
                            step_none (by unfold accumulate; rw [stepStmt]; simp [hvacc2])⟩
          · exact Or.inr ⟨step_none (by unfold loadB opB; rw [stepStmt, ev_load_fp16]; simp [hvbp1]),
                          step_none (by unfold loadB opB; rw [stepStmt, ev_load_fp16]; simp [hvbp2])⟩
        · exact Or.inr ⟨step_none (by simp only [loadA, stepStmt, opA, ev_load_fp16, evalOp_ref, hvap1, ev_boolAnd, ev_expand_col, hvtm1, ev_lt, ev_cni_row, ev_expand_row, evalOp_expandDim, hvok1, Option.bind_eq_bind, Option.bind_some, Option.bind_none]),
                        step_none (by simp only [loadA, stepStmt, opA, ev_load_fp16, evalOp_ref, hvap2, ev_boolAnd, ev_expand_col, hvtm2, ev_lt, ev_cni_row, ev_expand_row, evalOp_expandDim, hvok2, Option.bind_eq_bind, Option.bind_some, Option.bind_none])⟩
      · exact Or.inr ⟨step_none (by simp only [loadA, stepStmt, opA, ev_load_fp16, evalOp_ref, hvap1, ev_boolAnd, ev_expand_col, hvtm1, Option.bind_eq_bind, Option.bind_some, Option.bind_none]),
                      step_none (by simp only [loadA, stepStmt, opA, ev_load_fp16, evalOp_ref, hvap2, ev_boolAnd, ev_expand_col, hvtm2, Option.bind_eq_bind, Option.bind_some, Option.bind_none])⟩
    · exact Or.inr ⟨step_none (by unfold loadA opA; rw [stepStmt, ev_load_fp16]; simp [hvap1]),
                    step_none (by unfold loadA opA; rw [stepStmt, ev_load_fp16]; simp [hvap2])⟩
  · exact Or.inr ⟨step_none (by rw [stepStmt, eval_intToSigned]; simp [hvi1]),
                  step_none (by rw [stepStmt, eval_intToSigned]; simp [hvi2])⟩

private theorem loop_regDom (BM BN BK : Nat) (K sak sbk : Int) (stop : Int) :
    ∀ (n : Nat) (cur : Int) (s1 s2 : BlockState),
      (stop - cur).toNat = n → RegDomEq s1 s2 →
      (∃ u1 u2,
        stepForRangeIntAux "vt_range_index0" cur stop 1 (loopBody BM BN BK K sak sbk) s1 = some u1 ∧
        stepForRangeIntAux "vt_range_index0" cur stop 1 (loopBody BM BN BK K sak sbk) s2 = some u2 ∧
        RegDomEq u1 u2) ∨
      (stepForRangeIntAux "vt_range_index0" cur stop 1 (loopBody BM BN BK K sak sbk) s1 = none ∧
        stepForRangeIntAux "vt_range_index0" cur stop 1 (loopBody BM BN BK K sak sbk) s2 = none) := by
  intro n
  induction n with
  | zero =>
    intro cur s1 s2 hn hdom
    have hge : stop ≤ cur := by omega
    rw [stepForRangeIntAux.step_ge (by decide) hge, stepForRangeIntAux.step_ge (by decide) hge]
    exact Or.inl ⟨s1, s2, rfl, rfl, hdom⟩
  | succ m ih =>
    intro cur s1 s2 hn hdom
    have hlt : cur < stop := by omega
    rw [stepForRangeIntAux.step_lt (by decide) hlt, stepForRangeIntAux.step_lt (by decide) hlt]
    have hdom' := regDomEq_setReg hdom "vt_range_index0" .int [] (Tile.scalar cur) (Tile.scalar cur)
    rcases loopBody_regDom BM BN BK K sak sbk hdom' with ⟨u1, u2, hu1, hu2, hdomu⟩ | ⟨hu1, hu2⟩
    · rw [hu1, hu2, Option.bind_some, Option.bind_some]
      exact ih (cur + 1) u1 u2 (by omega) hdomu
    · rw [hu1, hu2]; exact Or.inr ⟨rfl, rfl⟩

/-- Whether `stepStmts (postStmts ...)` succeeds depends only on the register file `s.regs`
(never on memory cells, `pids`, `numPids`, or `undef`). -/
theorem postStmts_isSome_of_regs (b c : RegionName) (BM BN BK : Nat) (N K sak sbe sbk sbn scm scn : Int)
    {s1 s2 : BlockState} (hregs : s1.regs = s2.regs) :
    (stepStmts (postStmts b c BM BN BK N K sak sbe sbk sbn scm scn) s1).isSome =
      (stepStmts (postStmts b c BM BN BK N K sak sbe sbk sbn scm scn) s2).isSome := by
  have hdom0 : RegDomEq s1 s2 := fun d sh nm => by rw [hregs]
  have hcheck : ∀ {d sh nm} (t1 t2 : BlockState), RegDomEq t1 t2 →
      (∃ v1 v2, t1.regs d sh nm = some v1 ∧ t2.regs d sh nm = some v2) ∨
      (t1.regs d sh nm = none ∧ t2.regs d sh nm = none) := by
    intro d sh nm t1 t2 hd
    have h := hd d sh nm
    cases h1 : t1.regs d sh nm <;> cases h2 : t2.regs d sh nm <;> simp [h1, h2] at h
    · exact Or.inr ⟨rfl, rfl⟩
    · exact Or.inl ⟨_, _, rfl, rfl⟩
  have step_assign : ∀ {d sh nm e} {st : BlockState} {v : Tile d sh},
      evalOp e st = some v → stepStmt (.assign d sh nm e) st = some (st.setReg nm d sh v) := by
    intro d sh nm e st v hv; rw [stepStmt, hv]; rfl
  unfold postStmts
  rcases hcheck (d := .int) (sh := []) (nm := "offs_be") s1 s2 hdom0 with
    ⟨vbe1, vbe2, hvbe1, hvbe2⟩ | ⟨hvbe1, hvbe2⟩
  · rcases hcheck (d := .nat) (sh := [BK]) (nm := "offs_k") s1 s2 hdom0 with
      ⟨vok1, vok2, hvok1, hvok2⟩ | ⟨hvok1, hvok2⟩
    · rcases hcheck (d := .int) (sh := [BN]) (nm := "offs_bn") s1 s2 hdom0 with
        ⟨vbn1, vbn2, hvbn1, hvbn2⟩ | ⟨hvbn1, hvbn2⟩
      · have h1a : ∃ v, evalOp (.ptrAdd .scalarL (.ptrBase b)
            (Op.add .int Broadcast.nil.consL.consR
              (.add .int .scalarL (.mul .int .nil (.ref .int [] "offs_be") (.constInt sbe))
                (.mul .int .scalarR (Op.expandDim ⟨1, by simp⟩ (.ref .nat [BK] "offs_k")).castNatToInt (.constInt sbk)))
              (.mul .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .int [BN] "offs_bn")) (.constInt sbn))).castIntToNat) s1 = some v := by
          simp only [ev_ptrAdd, ev_ptrBase, ev_castIntToNat, evalOp_add, evalOp_mul, ev_cni_col,
            ev_expand_col, ev_expand_row, evalOp_expandDim, evalOp_ref, ev_constInt, hvbe1, hvok1,
            hvbn1, Option.bind_eq_bind, Option.bind_some]; exact ⟨_, rfl⟩
        have h1b : ∃ v, evalOp (.ptrAdd .scalarL (.ptrBase b)
            (Op.add .int Broadcast.nil.consL.consR
              (.add .int .scalarL (.mul .int .nil (.ref .int [] "offs_be") (.constInt sbe))
                (.mul .int .scalarR (Op.expandDim ⟨1, by simp⟩ (.ref .nat [BK] "offs_k")).castNatToInt (.constInt sbk)))
              (.mul .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .int [BN] "offs_bn")) (.constInt sbn))).castIntToNat) s2 = some v := by
          simp only [ev_ptrAdd, ev_ptrBase, ev_castIntToNat, evalOp_add, evalOp_mul, ev_cni_col,
            ev_expand_col, ev_expand_row, evalOp_expandDim, evalOp_ref, ev_constInt, hvbe2, hvok2,
            hvbn2, Option.bind_eq_bind, Option.bind_some]; exact ⟨_, rfl⟩
        obtain ⟨vb1, hvb1⟩ := h1a; obtain ⟨vb2, hvb2⟩ := h1b
        set t1 := s1.setReg "b_ptrs" .ptr [BK, BN] vb1
        set t2 := s2.setReg "b_ptrs" .ptr [BK, BN] vb2
        have hdom1 := regDomEq_setReg hdom0 "b_ptrs" .ptr [BK, BN] vb1 vb2
        rw [stepStmts.cons_some (step_assign hvb1), stepStmts.cons_some (step_assign hvb2)]
        have ha1 : stepStmt (.assign .real [BM, BN] "accumulator" (.full [BM, BN] (.const 0))) t1 =
            some (t1.setReg "accumulator" .real [BM, BN] ⟨fun _ => some 0⟩) := by
          apply step_assign; simp
        have ha2 : stepStmt (.assign .real [BM, BN] "accumulator" (.full [BM, BN] (.const 0))) t2 =
            some (t2.setReg "accumulator" .real [BM, BN] ⟨fun _ => some 0⟩) := by
          apply step_assign; simp
        set u1 := t1.setReg "accumulator" .real [BM, BN] ⟨fun _ => some 0⟩
        set u2 := t2.setReg "accumulator" .real [BM, BN] ⟨fun _ => some 0⟩
        have hdom2 := regDomEq_setReg hdom1 "accumulator" .real [BM, BN] ⟨fun _ => some 0⟩ ⟨fun _ => some 0⟩
        rw [stepStmts.cons_some ha1, stepStmts.cons_some ha2]
        by_cases hBK : 0 < BK
        case neg =>
          have bad (t : BlockState) : evalOp (kStop BK K) t = none := by
            simp [kStop, eval_truncDiv, show BK = 0 by omega, evalOp, TileShape.allIndices,
              Tile.cop, ComparableDType.ne, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex,
              -Tile.scalar_eta]
          rw [stepStmts, stepStmts, stepForRangeIntAux.forRangeInt_unfold,
            stepForRangeIntAux.forRangeInt_unfold]
          simp [ev_castNatToInt, bad]
        obtain ⟨vstop, hvstop⟩ := evalOp_kStop_const BK K hBK
        have hstep3a : stepStmt (.forRangeInt "vt_range_index0" (Op.constNat 0).castNatToInt
            (kStop BK K) (.constNat 1) (loopBody BM BN BK K sak sbk)) u1 =
            stepForRangeIntAux "vt_range_index0" 0 (vstop.data PUnit.unit) 1 (loopBody BM BN BK K sak sbk) u1 := by
          rw [stepForRangeIntAux.forRangeInt_unfold]; simp [ev_castNatToInt, hvstop u1]
        have hstep3b : stepStmt (.forRangeInt "vt_range_index0" (Op.constNat 0).castNatToInt
            (kStop BK K) (.constNat 1) (loopBody BM BN BK K sak sbk)) u2 =
            stepForRangeIntAux "vt_range_index0" 0 (vstop.data PUnit.unit) 1 (loopBody BM BN BK K sak sbk) u2 := by
          rw [stepForRangeIntAux.forRangeInt_unfold]; simp [ev_castNatToInt, hvstop u2]
        rcases loop_regDom BM BN BK K sak sbk (vstop.data PUnit.unit)
            (vstop.data PUnit.unit - 0).toNat 0 u1 u2 rfl hdom2 with
          ⟨w1, w2, hw1, hw2, hdom3⟩ | ⟨hw1, hw2⟩
        · rw [stepStmts.cons_some (hstep3a.trans hw1), stepStmts.cons_some (hstep3b.trans hw2)]
          rcases hcheck (d := .real) (sh := [BM, BN]) (nm := "accumulator") w1 w2 hdom3 with
            ⟨vac1, vac2, hvac1, hvac2⟩ | ⟨hvac1, hvac2⟩
          · have h4a : ∃ v : Tile .fp16 [BM, BN],
                @evalOp .fp16 [BM, BN] (.castFloat .real .fp16 (.withPrecision .real .fp32 (.ref .real [BM, BN] "accumulator"))) w1 = some v := by
              rw [ev_cast_real_fp16, ev_wp_real, evalOp_ref, hvac1]; exact ⟨_, rfl⟩
            have h4b : ∃ v : Tile .fp16 [BM, BN],
                @evalOp .fp16 [BM, BN] (.castFloat .real .fp16 (.withPrecision .real .fp32 (.ref .real [BM, BN] "accumulator"))) w2 = some v := by
              rw [ev_cast_real_fp16, ev_wp_real, evalOp_ref, hvac2]; exact ⟨_, rfl⟩
            obtain ⟨vc1, hvc1⟩ := h4a; obtain ⟨vc2, hvc2⟩ := h4b
            set x1 := w1.setReg "accumulator" .fp16 [BM, BN] vc1
            set x2 := w2.setReg "accumulator" .fp16 [BM, BN] vc2
            have hdom4 := regDomEq_setReg hdom3 "accumulator" .fp16 [BM, BN] vc1 vc2
            rw [stepStmts.cons_some (step_assign hvc1), stepStmts.cons_some (step_assign hvc2)]
            rcases hcheck (d := .int) (sh := []) (nm := "pid_n") x1 x2 hdom4 with
              ⟨vpn1, vpn2, hvpn1, hvpn2⟩ | ⟨hvpn1, hvpn2⟩
            · have h5a : ∃ v, evalOp (.add .int .scalarL (.mul .int .nil (.ref .int [] "pid_n") (Op.constNat BN).castNatToInt)
                  (Op.arange BN).castNatToInt) x1 = some v := by simp [ev_castNatToInt, hvpn1]
              have h5b : ∃ v, evalOp (.add .int .scalarL (.mul .int .nil (.ref .int [] "pid_n") (Op.constNat BN).castNatToInt)
                  (Op.arange BN).castNatToInt) x2 = some v := by simp [ev_castNatToInt, hvpn2]
              obtain ⟨vcn1, hvcn1⟩ := h5a; obtain ⟨vcn2, hvcn2⟩ := h5b
              set y1 := x1.setReg "offs_cn" .int [BN] vcn1
              set y2 := x2.setReg "offs_cn" .int [BN] vcn2
              have hdom5 := regDomEq_setReg hdom4 "offs_cn" .int [BN] vcn1 vcn2
              rw [stepStmts.cons_some (step_assign hvcn1), stepStmts.cons_some (step_assign hvcn2)]
              rcases hcheck (d := .int) (sh := [BM]) (nm := "offs_token") y1 y2 hdom5 with
                ⟨vot1, vot2, hvot1, hvot2⟩ | ⟨hvot1, hvot2⟩
              · have hcny1 : y1.regs .int [BN] "offs_cn" = some vcn1 := by simp [y1]
                have hcny2 : y2.regs .int [BN] "offs_cn" = some vcn2 := by simp [y2]
                have hot_e1 : @evalOp .int [BM, 1] (Op.expandDim ⟨1, by simp⟩ (.ref .int [BM] "offs_token")) y1 =
                    some (Tile.expandDim ⟨1, by simp⟩ vot1) := by rw [ev_expand_col, evalOp_ref, hvot1]; rfl
                have hot_e2 : @evalOp .int [BM, 1] (Op.expandDim ⟨1, by simp⟩ (.ref .int [BM] "offs_token")) y2 =
                    some (Tile.expandDim ⟨1, by simp⟩ vot2) := by rw [ev_expand_col, evalOp_ref, hvot2]; rfl
                have hcn_e1 : @evalOp .int [1, BN] (Op.expandDim ⟨0, by simp⟩ (.ref .int [BN] "offs_cn")) y1 =
                    some (Tile.expandDim ⟨0, by simp⟩ vcn1) := by rw [ev_expand_row, evalOp_ref, hcny1]; rfl
                have hcn_e2 : @evalOp .int [1, BN] (Op.expandDim ⟨0, by simp⟩ (.ref .int [BN] "offs_cn")) y2 =
                    some (Tile.expandDim ⟨0, by simp⟩ vcn2) := by rw [ev_expand_row, evalOp_ref, hcny2]; rfl
                have h6a : ∃ v, evalOp (.ptrAdd .scalarL (.ptrBase c)
                    (Op.add .int Broadcast.nil.consL.consR
                      (.mul .int .scalarR (Op.expandDim ⟨1, by simp⟩ (.ref .int [BM] "offs_token")) (.constInt scm))
                      (.mul .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .int [BN] "offs_cn")) (.constInt scn))).castIntToNat) y1 = some v := by
                  simp only [evalOp_ptrAdd, ev_ptrBase, ev_castIntToNat, evalOp_add, evalOp_mul,
                    ev_constInt, hot_e1, hcn_e1, Option.bind_eq_bind, Option.bind_some]; exact ⟨_, rfl⟩
                have h6b : ∃ v, evalOp (.ptrAdd .scalarL (.ptrBase c)
                    (Op.add .int Broadcast.nil.consL.consR
                      (.mul .int .scalarR (Op.expandDim ⟨1, by simp⟩ (.ref .int [BM] "offs_token")) (.constInt scm))
                      (.mul .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .int [BN] "offs_cn")) (.constInt scn))).castIntToNat) y2 = some v := by
                  simp only [evalOp_ptrAdd, ev_ptrBase, ev_castIntToNat, evalOp_add, evalOp_mul,
                    ev_constInt, hot_e2, hcn_e2, Option.bind_eq_bind, Option.bind_some]; exact ⟨_, rfl⟩
                obtain ⟨vcp1, hvcp1⟩ := h6a; obtain ⟨vcp2, hvcp2⟩ := h6b
                set z1 := y1.setReg "c_ptrs" .ptr [BM, BN] vcp1
                set z2 := y2.setReg "c_ptrs" .ptr [BM, BN] vcp2
                have hdom6 := regDomEq_setReg hdom5 "c_ptrs" .ptr [BM, BN] vcp1 vcp2
                rw [stepStmts.cons_some (step_assign hvcp1), stepStmts.cons_some (step_assign hvcp2)]
                rcases hcheck (d := .bool) (sh := [BM]) (nm := "token_mask") z1 z2 hdom6 with
                  ⟨vtm1, vtm2, hvtm1, hvtm2⟩ | ⟨hvtm1, hvtm2⟩
                · have hcnz1 : z1.regs .int [BN] "offs_cn" = some vcn1 := by simp [z1, y1]
                  have hcnz2 : z2.regs .int [BN] "offs_cn" = some vcn2 := by simp [z2, y2]
                  have htm_e1 : @evalOp .bool [BM, 1] (Op.expandDim ⟨1, by simp⟩ (.ref .bool [BM] "token_mask")) z1 =
                      some (Tile.expandDim ⟨1, by simp⟩ vtm1) := by rw [ev_expand_col, evalOp_ref, hvtm1]; rfl
                  have htm_e2 : @evalOp .bool [BM, 1] (Op.expandDim ⟨1, by simp⟩ (.ref .bool [BM] "token_mask")) z2 =
                      some (Tile.expandDim ⟨1, by simp⟩ vtm2) := by rw [ev_expand_col, evalOp_ref, hvtm2]; rfl
                  have hcnz_e1 : @evalOp .int [1, BN] (Op.expandDim ⟨0, by simp⟩ (.ref .int [BN] "offs_cn")) z1 =
                      some (Tile.expandDim ⟨0, by simp⟩ vcn1) := by rw [ev_expand_row, evalOp_ref, hcnz1]; rfl
                  have hcnz_e2 : @evalOp .int [1, BN] (Op.expandDim ⟨0, by simp⟩ (.ref .int [BN] "offs_cn")) z2 =
                      some (Tile.expandDim ⟨0, by simp⟩ vcn2) := by rw [ev_expand_row, evalOp_ref, hcnz2]; rfl
                  have h7a : ∃ v, evalOp (.boolAnd Broadcast.nil.consL.consR
                      (Op.expandDim ⟨1, by simp⟩ (.ref .bool [BM] "token_mask"))
                      (.lt .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .int [BN] "offs_cn")) (.constInt N))) z1 = some v := by
                    simp only [ev_boolAnd, ev_lt, ev_constInt, htm_e1, hcnz_e1,
                      Option.bind_eq_bind, Option.bind_some]; exact ⟨_, rfl⟩
                  have h7b : ∃ v, evalOp (.boolAnd Broadcast.nil.consL.consR
                      (Op.expandDim ⟨1, by simp⟩ (.ref .bool [BM] "token_mask"))
                      (.lt .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .int [BN] "offs_cn")) (.constInt N))) z2 = some v := by
                    simp only [ev_boolAnd, ev_lt, ev_constInt, htm_e2, hcnz_e2,
                      Option.bind_eq_bind, Option.bind_some]; exact ⟨_, rfl⟩
                  obtain ⟨vcm1, hvcm1⟩ := h7a; obtain ⟨vcm2, hvcm2⟩ := h7b
                  set q1 := z1.setReg "c_mask" .bool [BM, BN] vcm1
                  set q2 := z2.setReg "c_mask" .bool [BM, BN] vcm2
                  rw [stepStmts.cons_some (step_assign hvcm1), stepStmts.cons_some (step_assign hvcm2)]
                  have h8a : ∃ f1, stepStmt (.store .fp16 [BM, BN] (.ptr (.ref .ptr [BM, BN] "c_ptrs"))
                      (.ref .fp16 [BM, BN] "accumulator") (.mask (.ref .bool [BM, BN] "c_mask"))) q1 = some f1 := by
                    rw [stepStmt]; simp [q1, z1, y1, x1]
                  have h8b : ∃ f2, stepStmt (.store .fp16 [BM, BN] (.ptr (.ref .ptr [BM, BN] "c_ptrs"))
                      (.ref .fp16 [BM, BN] "accumulator") (.mask (.ref .bool [BM, BN] "c_mask"))) q2 = some f2 := by
                    rw [stepStmt]; simp [q2, z2, y2, x2]
                  obtain ⟨f1, hf1⟩ := h8a; obtain ⟨f2, hf2⟩ := h8b
                  rw [stepStmts.cons_some hf1, stepStmts.cons_some hf2, stepStmts.nil, stepStmts.nil]; rfl
                · have h7a : stepStmt (.assign .bool [BM, BN] "c_mask"
                      (.boolAnd Broadcast.nil.consL.consR
                        (Op.expandDim ⟨1, by simp⟩ (.ref .bool [BM] "token_mask"))
                        (.lt .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .int [BN] "offs_cn")) (.constInt N)))) z1 = none := by
                    simp only [stepStmt, ev_boolAnd, ev_expand_col, evalOp_ref, hvtm1,
                      Option.bind_eq_bind, Option.bind_none]
                  have h7b : stepStmt (.assign .bool [BM, BN] "c_mask"
                      (.boolAnd Broadcast.nil.consL.consR
                        (Op.expandDim ⟨1, by simp⟩ (.ref .bool [BM] "token_mask"))
                        (.lt .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .int [BN] "offs_cn")) (.constInt N)))) z2 = none := by
                    simp only [stepStmt, ev_boolAnd, ev_expand_col, evalOp_ref, hvtm2,
                      Option.bind_eq_bind, Option.bind_none]
                  unfold stepStmts; rw [h7a, h7b]
              · have h6a : stepStmt (.assign .ptr [BM, BN] "c_ptrs"
                    (.ptrAdd .scalarL (.ptrBase c)
                      (Op.add .int Broadcast.nil.consL.consR
                        (.mul .int .scalarR (Op.expandDim ⟨1, by simp⟩ (.ref .int [BM] "offs_token")) (.constInt scm))
                        (.mul .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .int [BN] "offs_cn")) (.constInt scn))).castIntToNat)) y1 = none := by
                  simp only [stepStmt, ev_ptrAdd, ev_ptrBase, ev_castIntToNat, evalOp_add, evalOp_mul,
                    ev_expand_col, evalOp_ref, hvot1, Option.bind_eq_bind, Option.bind_some, Option.bind_none]
                have h6b : stepStmt (.assign .ptr [BM, BN] "c_ptrs"
                    (.ptrAdd .scalarL (.ptrBase c)
                      (Op.add .int Broadcast.nil.consL.consR
                        (.mul .int .scalarR (Op.expandDim ⟨1, by simp⟩ (.ref .int [BM] "offs_token")) (.constInt scm))
                        (.mul .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .int [BN] "offs_cn")) (.constInt scn))).castIntToNat)) y2 = none := by
                  simp only [stepStmt, ev_ptrAdd, ev_ptrBase, ev_castIntToNat, evalOp_add, evalOp_mul,
                    ev_expand_col, evalOp_ref, hvot2, Option.bind_eq_bind, Option.bind_some, Option.bind_none]
                unfold stepStmts; rw [h6a, h6b]
            · have h5a : stepStmt (.assign .int [BN] "offs_cn"
                  (.add .int .scalarL (.mul .int .nil (.ref .int [] "pid_n") (Op.constNat BN).castNatToInt)
                    (Op.arange BN).castNatToInt)) x1 = none := by simp [stepStmt, hvpn1]
              have h5b : stepStmt (.assign .int [BN] "offs_cn"
                  (.add .int .scalarL (.mul .int .nil (.ref .int [] "pid_n") (Op.constNat BN).castNatToInt)
                    (Op.arange BN).castNatToInt)) x2 = none := by simp [stepStmt, hvpn2]
              unfold stepStmts; rw [h5a, h5b]
          · have h4a : stepStmt (.assign .fp16 [BM, BN] "accumulator"
                (.castFloat .real .fp16 (.withPrecision .real .fp32 (.ref .real [BM, BN] "accumulator")))) w1 = none := by
              rw [stepStmt, ev_cast_real_fp16, ev_wp_real, evalOp_ref, hvac1]; rfl
            have h4b : stepStmt (.assign .fp16 [BM, BN] "accumulator"
                (.castFloat .real .fp16 (.withPrecision .real .fp32 (.ref .real [BM, BN] "accumulator")))) w2 = none := by
              rw [stepStmt, ev_cast_real_fp16, ev_wp_real, evalOp_ref, hvac2]; rfl
            unfold stepStmts; rw [h4a, h4b]
        · unfold stepStmts; rw [hstep3a, hw1, hstep3b, hw2]
      · have h1a : stepStmt (.assign .ptr [BK, BN] "b_ptrs"
            (.ptrAdd .scalarL (.ptrBase b)
              (Op.add .int Broadcast.nil.consL.consR
                (.add .int .scalarL (.mul .int .nil (.ref .int [] "offs_be") (.constInt sbe))
                  (.mul .int .scalarR (Op.expandDim ⟨1, by simp⟩ (.ref .nat [BK] "offs_k")).castNatToInt (.constInt sbk)))
                (.mul .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .int [BN] "offs_bn")) (.constInt sbn))).castIntToNat)) s1 = none := by
          simp only [stepStmt, ev_ptrAdd, ev_ptrBase, ev_castIntToNat, evalOp_add, evalOp_mul,
            ev_cni_col, ev_expand_col, ev_expand_row, evalOp_expandDim, evalOp_ref, ev_constInt,
            hvbe1, hvok1, hvbn1, Option.bind_eq_bind, Option.bind_some, Option.bind_none]
        have h1b : stepStmt (.assign .ptr [BK, BN] "b_ptrs"
            (.ptrAdd .scalarL (.ptrBase b)
              (Op.add .int Broadcast.nil.consL.consR
                (.add .int .scalarL (.mul .int .nil (.ref .int [] "offs_be") (.constInt sbe))
                  (.mul .int .scalarR (Op.expandDim ⟨1, by simp⟩ (.ref .nat [BK] "offs_k")).castNatToInt (.constInt sbk)))
                (.mul .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .int [BN] "offs_bn")) (.constInt sbn))).castIntToNat)) s2 = none := by
          simp only [stepStmt, ev_ptrAdd, ev_ptrBase, ev_castIntToNat, evalOp_add, evalOp_mul,
            ev_cni_col, ev_expand_col, ev_expand_row, evalOp_expandDim, evalOp_ref, ev_constInt,
            hvbe2, hvok2, hvbn2, Option.bind_eq_bind, Option.bind_some, Option.bind_none]
        unfold stepStmts; rw [h1a, h1b]
    · have h1a : stepStmt (.assign .ptr [BK, BN] "b_ptrs"
          (.ptrAdd .scalarL (.ptrBase b)
            (Op.add .int Broadcast.nil.consL.consR
              (.add .int .scalarL (.mul .int .nil (.ref .int [] "offs_be") (.constInt sbe))
                (.mul .int .scalarR (Op.expandDim ⟨1, by simp⟩ (.ref .nat [BK] "offs_k")).castNatToInt (.constInt sbk)))
              (.mul .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .int [BN] "offs_bn")) (.constInt sbn))).castIntToNat)) s1 = none := by
        simp only [stepStmt, ev_ptrAdd, ev_ptrBase, ev_castIntToNat, evalOp_add, evalOp_mul,
          ev_cni_col, ev_expand_col, evalOp_expandDim, evalOp_ref, ev_constInt,
          hvbe1, hvok1, Option.bind_eq_bind, Option.bind_some, Option.bind_none]
      have h1b : stepStmt (.assign .ptr [BK, BN] "b_ptrs"
          (.ptrAdd .scalarL (.ptrBase b)
            (Op.add .int Broadcast.nil.consL.consR
              (.add .int .scalarL (.mul .int .nil (.ref .int [] "offs_be") (.constInt sbe))
                (.mul .int .scalarR (Op.expandDim ⟨1, by simp⟩ (.ref .nat [BK] "offs_k")).castNatToInt (.constInt sbk)))
              (.mul .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .int [BN] "offs_bn")) (.constInt sbn))).castIntToNat)) s2 = none := by
        simp only [stepStmt, ev_ptrAdd, ev_ptrBase, ev_castIntToNat, evalOp_add, evalOp_mul,
          ev_cni_col, ev_expand_col, evalOp_expandDim, evalOp_ref, ev_constInt,
          hvbe2, hvok2, Option.bind_eq_bind, Option.bind_some, Option.bind_none]
      unfold stepStmts; rw [h1a, h1b]
  · have h1a : stepStmt (.assign .ptr [BK, BN] "b_ptrs"
        (.ptrAdd .scalarL (.ptrBase b)
          (Op.add .int Broadcast.nil.consL.consR
            (.add .int .scalarL (.mul .int .nil (.ref .int [] "offs_be") (.constInt sbe))
              (.mul .int .scalarR (Op.expandDim ⟨1, by simp⟩ (.ref .nat [BK] "offs_k")).castNatToInt (.constInt sbk)))
            (.mul .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .int [BN] "offs_bn")) (.constInt sbn))).castIntToNat)) s1 = none := by
      simp [stepStmt, ev_ptrAdd, ev_ptrBase, ev_castIntToNat, ev_castNatToInt, ev_constInt, bind, Option.bind_eq_bind, hvbe1]
    have h1b : stepStmt (.assign .ptr [BK, BN] "b_ptrs"
        (.ptrAdd .scalarL (.ptrBase b)
          (Op.add .int Broadcast.nil.consL.consR
            (.add .int .scalarL (.mul .int .nil (.ref .int [] "offs_be") (.constInt sbe))
              (.mul .int .scalarR (Op.expandDim ⟨1, by simp⟩ (.ref .nat [BK] "offs_k")).castNatToInt (.constInt sbk)))
            (.mul .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .int [BN] "offs_bn")) (.constInt sbn))).castIntToNat)) s2 = none := by
      simp [stepStmt, ev_ptrAdd, ev_ptrBase, ev_castIntToNat, ev_castNatToInt, ev_constInt, bind, Option.bind_eq_bind, hvbe2]
    unfold stepStmts; rw [h1a, h1b]

/-! ## Exact `Cursor.prepare` reductions (zero `open private`) -/

local syntax "step_code " term : conv
local macro_rules
  | `(conv| step_code $h) =>
    `(conv| (first
      | (rw [stepPrefixCode_eq]; tactic => exact $h)
      | (whnf; arg @4; first
          | (rw [stepPrefixCode_eq]; tactic => exact $h)
          | (whnf; arg @4; first
              | (rw [stepPrefixCode_eq]; tactic => exact $h)
              | (whnf; arg @4; first
                  | (rw [stepPrefixCode_eq]; tactic => exact $h)
                  | (whnf; arg @4; first
                      | (rw [stepPrefixCode_eq]; tactic => exact $h)
                      | (whnf; arg @4; rw [stepPrefixCode_eq]; tactic => exact $h)))))))

/-- Exact `Cursor.prepare` on `.start` (`(Fixed.kernel ...).start`) on the early-return path
(`topCond = false`): runs `topStmts` and finishes with no barrier event. -/
theorem prepare_start_false (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p : Nat)
    (symm : RegionName → Bool) {s s0 : BlockState}
    (htop : stepStmts (topStmts ntiles BN G N) s = some s0)
    (hcond : s0.regs .bool [] topCond = some (Tile.scalar (dtype := .bool) Bool.false)) :
    (barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak
        sbe sbk sbn scm scn rank p .start).prepare (consumerArgs rank p symm) s =
      some ⟨⟨s0, topStmts ntiles BN G N⟩, none⟩ := by
  simp only [barrierCursor, fixedBody, Body.start, Cursor.prepare, Cursor.enter, consumerArgs,
    gridAgent, gridCta, Agent.cta?, Agent.rankOf, Nat.lt_succ_self, decide_true, Bool.and_self,
    Bool.not_false, Bool.true_or, guard_true, Option.pure_def, Option.bind_some]
  dsimp only [topCond] at hcond
  conv_lhs => step_code htop
  conv_lhs => dsimp only; whnf; arg @4; whnf; arg @4; whnf; rw [hcond]
  rfl

/-- Exact `Cursor.prepare` on `.start` (`(Fixed.kernel ...).start`) on the active path
(`topCond = true`): runs `topStmts ++ preStmts`, cuts at `__syncthreads()` to emit the CTA barrier
arrival `.bump ⟨.phase (gridCta rank p) 0, .add, 1, .atomic .cta .release⟩`, and continues to
`.barrierWait`. -/
theorem prepare_start_true (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p : Nat)
    (symm : RegionName → Bool) {s s0 s1 : BlockState}
    (htop : stepStmts (topStmts ntiles BN G N) s = some s0)
    (hcond : s0.regs .bool [] topCond = some (Tile.scalar (dtype := .bool) Bool.true))
    (hpre : stepStmts (preStmts a sorted experts tiled BM BN BK TOPK M N sam sak) s0 = some s1) :
    (barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak
        sbe sbk sbn scm scn rank p .start).prepare (consumerArgs rank p symm) s =
      some ⟨⟨s1, topStmts ntiles BN G N ++ preStmts a sorted experts tiled BM BN BK TOPK M N sam sak⟩,
        some ({ head := ctaBarrierArriveEvent (gridCta rank p) },
          barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak
            sbe sbk sbn scm scn rank p .barrierWait)⟩ := by
  simp only [barrierCursor, fixedBody, Body.start, Cursor.prepare, Cursor.enter, consumerArgs,
    gridAgent, gridCta, Agent.cta?, Agent.rankOf, Nat.lt_succ_self, decide_true, Bool.and_self,
    Bool.not_false, Bool.true_or, guard_true, Option.pure_def, Option.bind_some]
  dsimp only [topCond] at hcond
  conv_lhs => step_code htop
  conv_lhs => dsimp only; whnf; arg @4; whnf; arg @4; whnf; rw [hcond]
  conv_lhs => step_code hpre
  rfl

/-- Exact `Cursor.prepare` on `.barrierWait`: runs empty code `[]`, emits the CTA barrier wait
`.wait (.phase (gridCta rank p) 0) .ge 1 (.atomic .cta .acquire)`, and continues to `.post`. -/
theorem prepare_barrierWait (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p : Nat)
    (symm : RegionName → Bool) (s : BlockState) :
    (barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak
        sbe sbk sbn scm scn rank p .barrierWait).prepare (consumerArgs rank p symm) s =
      some ⟨⟨s, []⟩, some ({ head := ctaBarrierWaitEvent (gridCta rank p) },
        barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak
          sbe sbk sbn scm scn rank p .post)⟩ := by
  simp only [barrierCursor, Cursor.prepare, Cursor.enter, consumerArgs, gridAgent, gridCta,
    Agent.cta?, Agent.rankOf, Nat.lt_succ_self, decide_true, Bool.and_self, Bool.not_false,
    Bool.true_or, guard_true, Option.pure_def, Option.bind_some]
  rfl

/-- Exact `Cursor.prepare` on `.post`: runs `postStmts` and finishes (or returns `none` iff
`stepStmts postStmts s = none`). -/
theorem prepare_post (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p : Nat)
    (symm : RegionName → Bool) (s : BlockState) :
    (barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak
        sbe sbk sbn scm scn rank p .post).prepare (consumerArgs rank p symm) s =
      (stepStmts (postStmts b c BM BN BK N K sak sbe sbk sbn scm scn) s).map
        fun s2 => ⟨⟨s2, postStmts b c BM BN BK N K sak sbe sbk sbn scm scn⟩, none⟩ := by
  simp only [barrierCursor, Cursor.prepare, Cursor.enter, consumerArgs, gridAgent, gridCta,
    Agent.cta?, Agent.rankOf, Nat.lt_succ_self, decide_true, Bool.and_self, Bool.not_false,
    Bool.true_or, guard_true, Option.pure_def, Option.bind_some]
  cases hpost : stepStmts (postStmts b c BM BN BK N K sak sbe sbk sbn scm scn) s with
  | none =>
    conv_lhs => step_code hpost
    rfl
  | some s2 =>
    conv_lhs => step_code hpost
    rfl

private theorem prepare_top_none (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p : Nat)
    (symm : RegionName → Bool) {s : BlockState}
    (htop : stepStmts (topStmts ntiles BN G N) s = none) :
    (barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p .start).prepare
      (consumerArgs rank p symm) s = none := by
  simp only [barrierCursor, fixedBody, Body.start, Cursor.prepare, Cursor.enter, consumerArgs,
    gridAgent, gridCta, Agent.cta?, Agent.rankOf, Nat.lt_succ_self, decide_true, Bool.and_self,
    Bool.not_false, Bool.true_or, guard_true, Option.pure_def, Option.bind_some]
  conv_lhs => step_code htop

private theorem prepare_pre_none (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p : Nat)
    (symm : RegionName → Bool) {s s0 : BlockState}
    (htop : stepStmts (topStmts ntiles BN G N) s = some s0)
    (hcond : s0.regs .bool [] topCond = some (Tile.scalar (dtype := .bool) Bool.true))
    (hpre : stepStmts (preStmts a sorted experts tiled BM BN BK TOPK M N sam sak) s0 = none) :
    (barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak
        sbe sbk sbn scm scn rank p .start).prepare (consumerArgs rank p symm) s =
      none := by
  simp only [barrierCursor, fixedBody, Body.start, Cursor.prepare, Cursor.enter, consumerArgs,
    gridAgent, gridCta, Agent.cta?, Agent.rankOf, Nat.lt_succ_self, decide_true, Bool.and_self,
    Bool.not_false, Bool.true_or, guard_true, Option.pure_def, Option.bind_some]
  dsimp only [topCond] at hcond
  conv_lhs => step_code htop
  conv_lhs => dsimp only; whnf; arg @4; whnf; arg @4; whnf; rw [hcond]
  conv_lhs => step_code hpre

/-- **Headline structural theorem (frontend barrier cut):** `Fixed.kernel` cuts at `__syncthreads()`
into the exact three frontend stages for every CTA `(rank, [p])` and every `BlockState`:
1. `.start`: a failed guard refuses preparation. Otherwise early-return (`topCond = false`) runs `topStmts` and finishes; active (`topCond = true`)
   runs `topStmts ++ preStmts` and emits the CTA barrier arrival, resuming identically to `.barrierWait`;
2. `.barrierWait`: runs `[]` and emits the CTA barrier wait, resuming identically to `.post`;
3. `.post`: runs `postStmts` and finishes. -/
theorem fixedBody_barrier_cut (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p : Nat)
    (symm : RegionName → Bool) (s : BlockState) :
    ((barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p .start).prepare
      (consumerArgs rank p symm) s = none ∨ ∃ s0 bval, stepStmts (topStmts ntiles BN G N) s = some s0 ∧
      s0.regs .bool [] topCond = some (Tile.scalar (dtype := .bool) bval) ∧
      ((bval = Bool.false ∧
        (fixedBody a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak sbe
          sbk sbn scm scn).start.prepare (consumerArgs rank p symm) s =
          some ⟨⟨s0, topStmts ntiles BN G N⟩, none⟩) ∨
       (bval = Bool.true ∧ ∃ s1,
        stepStmts (preStmts a sorted experts tiled BM BN BK TOPK M N sam sak) s0 = some s1 ∧
        (fixedBody a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak sbe
          sbk sbn scm scn).start.prepare (consumerArgs rank p symm) s =
          some ⟨⟨s1, topStmts ntiles BN G N ++ preStmts a sorted experts tiled BM BN BK TOPK M N sam sak⟩,
            some ({ head := ctaBarrierArriveEvent (gridCta rank p) },
              barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak
                sbe sbk sbn scm scn rank p .barrierWait)⟩))) ∧
    ((barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak
        sbe sbk sbn scm scn rank p .barrierWait).prepare (consumerArgs rank p symm) s =
      some ⟨⟨s, []⟩, some ({ head := ctaBarrierWaitEvent (gridCta rank p) },
        barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak
          sbe sbk sbn scm scn rank p .post)⟩) ∧
    ((barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak
        sbe sbk sbn scm scn rank p .post).prepare (consumerArgs rank p symm) s =
      (stepStmts (postStmts b c BM BN BK N K sak sbe sbk sbn scm scn) s).map
        fun s2 => ⟨⟨s2, postStmts b c BM BN BK N K sak sbe sbk sbn scm scn⟩, none⟩) ∧
    (∀ vs, (barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak
        sbe sbk sbn scm scn rank p .barrierWait).resume { head := ctaBarrierArriveEvent (gridCta rank p) } vs =
      barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak
        sbe sbk sbn scm scn rank p .barrierWait) ∧
    (∀ vs, (barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak
        sbe sbk sbn scm scn rank p .post).resume { head := ctaBarrierWaitEvent (gridCta rank p) } vs =
      barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak
        sbe sbk sbn scm scn rank p .post) := by
  refine ⟨?_, prepare_barrierWait .., prepare_post .., fun _ => rfl, fun _ => rfl⟩
  rcases topStmts_total ntiles BN G N s with bad | ⟨s0, pm, pn, bval, htop, hpm, hpn, hcond⟩
  · exact .inl (prepare_top_none a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm bad)
  cases bval
  · exact .inr ⟨s0, Bool.false, htop, hcond, .inl ⟨rfl, prepare_start_false a b c bar sorted experts tiled segS segE ntiles BM BN BK G
      TOPK M N K sam sak sbe sbk sbn scm scn rank p symm htop hcond⟩⟩
  · cases hpre : stepStmts (preStmts a sorted experts tiled BM BN BK TOPK M N sam sak) s0 with
    | none => exact .inl (prepare_pre_none a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm htop hcond hpre)
    | some s1 => exact .inr ⟨s0, Bool.true, htop, hcond, .inr ⟨rfl, s1, hpre, prepare_start_true a b c bar sorted experts tiled segS segE ntiles BM
      BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm htop hcond hpre⟩⟩

#axiomsClean fixedBody_barrier_cut

/--
info: Trust assumptions used by fixedBody_barrier_cut:
  none
-/
#guard_msgs in
#print_trust_assumptions fixedBody_barrier_cut

/-! ## The frontend launches (`barrierLaunch` and `rawFrontendLaunch`) -/

/-- The emitted CTA barrier arrival on `.phase (gridCta rank p) 0`. -/
def arriveEmission (rank : Rank) (p : Nat) : Emission :=
  (ctaBarrierArriveEvent (gridCta rank p)).emission (gridAgent rank p)

/-- The emitted CTA barrier wait on `.phase (gridCta rank p) 0`. -/
def waitEmission (rank : Rank) (p : Nat) : Emission :=
  (ctaBarrierWaitEvent (gridCta rank p)).emission (gridAgent rank p)

/-- Idle program for unlaunched agents in `barrierLaunch`. -/
noncomputable def idleBarrierProgram (a : Agent) : AgentProgram BarrierPC where
  segment _ := { agent := a, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ }
  next _ _ := .finish

/-- Frontend-backed per-CTA program for `Fixed.kernel` on `BarrierPC`: delegates every segment
and every emitted event group directly and unguardedly to `agentProgramLocal (consumerArgs rank p symm)`
at `barrierCursor ... pc` (zero `CutGuard`, zero `open private`). -/
noncomputable def barrierCtaProgram (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p : Nat)
    (symm : RegionName → Bool) : AgentProgram BarrierPC :=
  let ap := agentProgramLocal (consumerArgs rank p symm)
  let cur := barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
    sam sak sbe sbk sbn scm scn rank p
  { segment := fun pc => ap.segment (cur pc)
    next := fun pc σ =>
      match ap.next (cur pc) σ with
      | .finish => .finish
      | .emitGroup h t _ =>
        match pc with
        | .start => .emitGroup h t (fun _ => .barrierWait)
        | .barrierWait => .emitGroup h t (fun _ => .post)
        | .post => .finish }

/-- The frontend launch of `Fixed.kernel` across the `__syncthreads()` barrier site: program
`p < gridSize` on `rank` runs `barrierCtaProgram` (backed directly by `agentProgramLocal` on
`Fixed.kernel`), with per-CTA phase roster `roster (.phase cta _) = some [.cta cta]`. -/
noncomputable def barrierLaunch (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn : Nat) (rank : Rank) (gridSize : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) : Launch BarrierPC where
  program ag := match ag with
    | .cta ⟨r, [p]⟩ =>
      if r = rank ∧ p < gridSize then
        barrierCtaProgram a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
          sam sak sbe sbk sbn scm scn rank p symm
      else idleBarrierProgram ag
    | _ => idleBarrierProgram ag
  start ag := match ag with
    | .cta ⟨r, [p]⟩ => if r = rank ∧ p < gridSize then some .start else none
    | _ => none
  symm := symm
  reach := reach
  gridRank _ := 1
  abstractInitial _ := 0
  roster ctr := match ctr with
    | .phase cta _ => some [.cta cta]
    | _ => none
  cells := w

/-- Idle program for unlaunched agents in `rawFrontendLaunch`. -/
noncomputable def idleCursorProgram (a : Agent) : AgentProgram Cursor where
  segment _ := { agent := a, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ }
  next _ _ := .finish

/-- The raw `Launch Cursor` running `agentProgramLocal (consumerArgs rank p symm)` directly from
`(fixedBody ...).start` for each CTA `p < gridSize` on `rank`, with zero wrapper around
`agentProgramLocal`. -/
noncomputable def rawFrontendLaunch (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn : Nat) (rank : Rank) (gridSize : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) : Launch Cursor where
  program ag := match ag with
    | .cta ⟨r, [p]⟩ =>
      if r = rank ∧ p < gridSize then agentProgramLocal (consumerArgs rank p symm)
      else idleCursorProgram ag
    | _ => idleCursorProgram ag
  start ag := match ag with
    | .cta ⟨r, [p]⟩ =>
      if r = rank ∧ p < gridSize then
        some (fixedBody a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
          sam sak sbe sbk sbn scm scn).start
      else none
    | _ => none
  symm := symm
  reach := reach
  gridRank _ := 1
  abstractInitial _ := 0
  roster ctr := match ctr with
    | .phase cta _ => some [.cta cta]
    | _ => none
  cells := w

/-! ## Definitional reductions of `agentProgramLocal` on `barrierCursor` (zero `open private`) -/

private theorem ap_segment_run_eq (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p : Nat)
    (symm : RegionName → Bool) (pc : BarrierPC) (σ : DistState) :
    ((agentProgramLocal (consumerArgs rank p symm)).segment
        (barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
          sam sak sbe sbk sbn scm scn rank p pc)).run σ =
      ((barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
          sam sak sbe sbk sbn scm scn rank p pc).prepare (consumerArgs rank p symm)
          (σ.view (gridAgent rank p))).bind
        fun cut => (Segment.ofStmts (gridAgent rank p) cut.evaluated.code).run σ := by
  cases pc <;> rfl

private theorem ap_segment_reads_eq (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p : Nat)
    (symm : RegionName → Bool) (pc : BarrierPC) (σ : DistState) :
    ((agentProgramLocal (consumerArgs rank p symm)).segment
        (barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
          sam sak sbe sbk sbn scm scn rank p pc)).reads σ =
      match (barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
          sam sak sbe sbk sbn scm scn rank p pc).prepare (consumerArgs rank p symm)
          (σ.view (gridAgent rank p)) with
      | some cut => (Segment.ofStmts (gridAgent rank p) cut.evaluated.code).reads σ
      | none => ∅ := by
  have h : ∀ o : Option CutResult,
      (match o, (some σ : Option DistState) with
      | some cut, some start => (Segment.ofStmts (gridAgent rank p) cut.evaluated.code).reads start
      | _, _ => ∅) =
      (match o with
      | some cut => (Segment.ofStmts (gridAgent rank p) cut.evaluated.code).reads σ
      | none => ∅) := fun o => by cases o <;> rfl
  cases pc <;> exact h _

private theorem ap_segment_writes_eq (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p : Nat)
    (symm : RegionName → Bool) (pc : BarrierPC) (σ : DistState) :
    ((agentProgramLocal (consumerArgs rank p symm)).segment
        (barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
          sam sak sbe sbk sbn scm scn rank p pc)).writes σ =
      match (barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
          sam sak sbe sbk sbn scm scn rank p pc).prepare (consumerArgs rank p symm)
          (σ.view (gridAgent rank p)) with
      | some cut => (Segment.ofStmts (gridAgent rank p) cut.evaluated.code).writes σ
      | none => ∅ := by
  have h : ∀ o : Option CutResult,
      (match o, (some σ : Option DistState) with
      | some cut, some start => (Segment.ofStmts (gridAgent rank p) cut.evaluated.code).writes start
      | _, _ => ∅) =
      (match o with
      | some cut => (Segment.ofStmts (gridAgent rank p) cut.evaluated.code).writes σ
      | none => ∅) := fun o => by cases o <;> rfl
  cases pc <;> exact h _

private theorem ap_next_eq (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p : Nat)
    (symm : RegionName → Bool) (pc : BarrierPC) (σ : DistState) :
    (agentProgramLocal (consumerArgs rank p symm)).next
        (barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
          sam sak sbe sbk sbn scm scn rank p pc) σ =
      match ((barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
          sam sak sbe sbk sbn scm scn rank p pc).prepare (consumerArgs rank p symm)
          (σ.view (gridAgent rank p))).bind (·.next) with
      | none => .finish
      | some (group, rest) =>
        .emitGroup (group.head.emission (gridAgent rank p))
          (group.tail.map (·.emission (gridAgent rank p))) (rest.resume group) := by
  cases pc <;> rfl

/-! ## Per-stage characterizations of `barrierCtaProgram` -/

private theorem barrierCta_start_false (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p : Nat)
    (symm : RegionName → Bool) {σ : DistState} {s0 : BlockState}
    (htop : stepStmts (topStmts ntiles BN G N) (σ.view (gridAgent rank p)) = some s0)
    (hcond : s0.regs .bool [] topCond = some (Tile.scalar Bool.false)) :
    let prog := barrierCtaProgram a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
      M N K sam sak sbe sbk sbn scm scn rank p symm
    (prog.segment .start).run σ = (Segment.ofStmts (gridAgent rank p) (topStmts ntiles BN G N)).run σ ∧
    (prog.segment .start).reads σ = (Segment.ofStmts (gridAgent rank p) (topStmts ntiles BN G N)).reads σ ∧
    (prog.segment .start).writes σ = (Segment.ofStmts (gridAgent rank p) (topStmts ntiles BN G N)).writes σ ∧
    prog.next .start σ = .finish := by
  intro prog
  have hp := prepare_start_false a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
    M N K sam sak sbe sbk sbn scm scn rank p symm htop hcond
  refine ⟨?_, ?_, ?_, ?_⟩
  · change ((agentProgramLocal (consumerArgs rank p symm)).segment
      (barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak
        sbe sbk sbn scm scn rank p .start)).run σ = _
    rw [ap_segment_run_eq, hp]; rfl
  · change ((agentProgramLocal (consumerArgs rank p symm)).segment
      (barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak
        sbe sbk sbn scm scn rank p .start)).reads σ = _
    rw [ap_segment_reads_eq, hp]
  · change ((agentProgramLocal (consumerArgs rank p symm)).segment
      (barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak
        sbe sbk sbn scm scn rank p .start)).writes σ = _
    rw [ap_segment_writes_eq, hp]
  · simp only [prog, barrierCtaProgram, ap_next_eq, hp]; rfl

private theorem barrierCta_start_true (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p : Nat)
    (symm : RegionName → Bool) {σ : DistState} {s0 s1 : BlockState}
    (htop : stepStmts (topStmts ntiles BN G N) (σ.view (gridAgent rank p)) = some s0)
    (hcond : s0.regs .bool [] topCond = some (Tile.scalar Bool.true))
    (hpre : stepStmts (preStmts a sorted experts tiled BM BN BK TOPK M N sam sak) s0 = some s1) :
    let prog := barrierCtaProgram a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
      M N K sam sak sbe sbk sbn scm scn rank p symm
    let code := topStmts ntiles BN G N ++ preStmts a sorted experts tiled BM BN BK TOPK M N sam sak
    (prog.segment .start).run σ = (Segment.ofStmts (gridAgent rank p) code).run σ ∧
    (prog.segment .start).reads σ = (Segment.ofStmts (gridAgent rank p) code).reads σ ∧
    (prog.segment .start).writes σ = (Segment.ofStmts (gridAgent rank p) code).writes σ ∧
    prog.next .start σ = .emitGroup (arriveEmission rank p) [] (fun _ => .barrierWait) := by
  intro prog code
  have hp := prepare_start_true a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
    M N K sam sak sbe sbk sbn scm scn rank p symm htop hcond hpre
  refine ⟨?_, ?_, ?_, ?_⟩
  · change ((agentProgramLocal (consumerArgs rank p symm)).segment
      (barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak
        sbe sbk sbn scm scn rank p .start)).run σ = _
    rw [ap_segment_run_eq, hp]; rfl
  · change ((agentProgramLocal (consumerArgs rank p symm)).segment
      (barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak
        sbe sbk sbn scm scn rank p .start)).reads σ = _
    rw [ap_segment_reads_eq, hp]
  · change ((agentProgramLocal (consumerArgs rank p symm)).segment
      (barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak
        sbe sbk sbn scm scn rank p .start)).writes σ = _
    rw [ap_segment_writes_eq, hp]
  · simp only [prog, barrierCtaProgram, ap_next_eq, hp]; rfl

private theorem barrierCta_barrierWait (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p : Nat)
    (symm : RegionName → Bool) (σ : DistState) :
    let prog := barrierCtaProgram a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
      M N K sam sak sbe sbk sbn scm scn rank p symm
    (prog.segment .barrierWait).run σ = (Segment.ofStmts (gridAgent rank p) []).run σ ∧
    (prog.segment .barrierWait).reads σ = (Segment.ofStmts (gridAgent rank p) []).reads σ ∧
    (prog.segment .barrierWait).writes σ = (Segment.ofStmts (gridAgent rank p) []).writes σ ∧
    prog.next .barrierWait σ = .emitGroup (waitEmission rank p) [] (fun _ => .post) := by
  intro prog
  have hp := prepare_barrierWait a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
    M N K sam sak sbe sbk sbn scm scn rank p symm (σ.view (gridAgent rank p))
  refine ⟨?_, ?_, ?_, ?_⟩
  · change ((agentProgramLocal (consumerArgs rank p symm)).segment
      (barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak
        sbe sbk sbn scm scn rank p .barrierWait)).run σ = _
    rw [ap_segment_run_eq, hp]; rfl
  · change ((agentProgramLocal (consumerArgs rank p symm)).segment
      (barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak
        sbe sbk sbn scm scn rank p .barrierWait)).reads σ = _
    rw [ap_segment_reads_eq, hp]
  · change ((agentProgramLocal (consumerArgs rank p symm)).segment
      (barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak
        sbe sbk sbn scm scn rank p .barrierWait)).writes σ = _
    rw [ap_segment_writes_eq, hp]
  · simp only [prog, barrierCtaProgram, ap_next_eq, hp]; rfl

private theorem barrierCta_post_some (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p : Nat)
    (symm : RegionName → Bool) {σ : DistState} {s2 : BlockState}
    (hpost : stepStmts (postStmts b c BM BN BK N K sak sbe sbk sbn scm scn) (σ.view (gridAgent rank p)) = some s2) :
    let prog := barrierCtaProgram a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
      M N K sam sak sbe sbk sbn scm scn rank p symm
    let code := postStmts b c BM BN BK N K sak sbe sbk sbn scm scn
    (prog.segment .post).run σ = (Segment.ofStmts (gridAgent rank p) code).run σ ∧
    (prog.segment .post).reads σ = (Segment.ofStmts (gridAgent rank p) code).reads σ ∧
    (prog.segment .post).writes σ = (Segment.ofStmts (gridAgent rank p) code).writes σ ∧
    prog.next .post σ = .finish := by
  intro prog code
  have hp := prepare_post a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
    M N K sam sak sbe sbk sbn scm scn rank p symm (σ.view (gridAgent rank p))
  rw [hpost] at hp
  simp only [Option.map_some] at hp
  refine ⟨?_, ?_, ?_, ?_⟩
  · change ((agentProgramLocal (consumerArgs rank p symm)).segment
      (barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak
        sbe sbk sbn scm scn rank p .post)).run σ = _
    rw [ap_segment_run_eq, hp]; rfl
  · change ((agentProgramLocal (consumerArgs rank p symm)).segment
      (barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak
        sbe sbk sbn scm scn rank p .post)).reads σ = _
    rw [ap_segment_reads_eq, hp]
  · change ((agentProgramLocal (consumerArgs rank p symm)).segment
      (barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak
        sbe sbk sbn scm scn rank p .post)).writes σ = _
    rw [ap_segment_writes_eq, hp]
  · simp only [prog, barrierCtaProgram, ap_next_eq, hp]; rfl

private theorem barrierCta_post_none (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p : Nat)
    (symm : RegionName → Bool) {σ : DistState}
    (hpost : stepStmts (postStmts b c BM BN BK N K sak sbe sbk sbn scm scn) (σ.view (gridAgent rank p)) = none) :
    let prog := barrierCtaProgram a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
      M N K sam sak sbe sbk sbn scm scn rank p symm
    (prog.segment .post).run σ = none ∧
    (prog.segment .post).reads σ = ∅ ∧
    (prog.segment .post).writes σ = ∅ ∧
    prog.next .post σ = .finish := by
  intro prog
  have hp := prepare_post a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
    M N K sam sak sbe sbk sbn scm scn rank p symm (σ.view (gridAgent rank p))
  rw [hpost] at hp
  simp only [Option.map_none] at hp
  refine ⟨?_, ?_, ?_, ?_⟩
  · change ((agentProgramLocal (consumerArgs rank p symm)).segment
      (barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak
        sbe sbk sbn scm scn rank p .post)).run σ = _
    rw [ap_segment_run_eq, hp]; rfl
  · change ((agentProgramLocal (consumerArgs rank p symm)).segment
      (barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak
        sbe sbk sbn scm scn rank p .post)).reads σ = _
    rw [ap_segment_reads_eq, hp]
  · change ((agentProgramLocal (consumerArgs rank p symm)).segment
      (barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak
        sbe sbk sbn scm scn rank p .post)).writes σ = _
    rw [ap_segment_writes_eq, hp]
  · simp only [prog, barrierCtaProgram, ap_next_eq, hp]; rfl

private theorem barrierCta_start_none (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p : Nat)
    (symm : RegionName → Bool) {σ : DistState}
    (hp : (barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p .start).prepare
      (consumerArgs rank p symm) (σ.view (gridAgent rank p)) = none) :
    let prog := barrierCtaProgram a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
      M N K sam sak sbe sbk sbn scm scn rank p symm
    (prog.segment .start).run σ = none ∧
    (prog.segment .start).reads σ = ∅ ∧
    (prog.segment .start).writes σ = ∅ ∧
    prog.next .start σ = .finish := by
  intro prog
  refine ⟨?_, ?_, ?_, ?_⟩
  · change ((agentProgramLocal (consumerArgs rank p symm)).segment
      (barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak
        sbe sbk sbn scm scn rank p .start)).run σ = _
    rw [ap_segment_run_eq, hp]; rfl
  · change ((agentProgramLocal (consumerArgs rank p symm)).segment
      (barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak
        sbe sbk sbn scm scn rank p .start)).reads σ = _
    rw [ap_segment_reads_eq, hp]
  · change ((agentProgramLocal (consumerArgs rank p symm)).segment
      (barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak
        sbe sbk sbn scm scn rank p .start)).writes σ = _
    rw [ap_segment_writes_eq, hp]
  · simp only [prog, barrierCtaProgram, ap_next_eq, hp]; rfl

private theorem start_next_cases (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p : Nat)
    (symm : RegionName → Bool) (σ : DistState) :
    let prog := barrierCtaProgram a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm
    prog.next .start σ = .finish ∨
      prog.next .start σ = .emitGroup (arriveEmission rank p) [] (fun _ => .barrierWait) := by
  intro prog
  obtain ⟨cut, -⟩ := fixedBody_barrier_cut a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm (σ.view (gridAgent rank p))
  rcases cut with bad | ⟨s0, bval, htop, hcond, branch⟩
  · exact .inl (barrierCta_start_none a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm bad).2.2.2
  rcases branch with ⟨rfl, _⟩ | ⟨rfl, s1, hpre, _⟩
  · exact .inl (barrierCta_start_false a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm htop hcond).2.2.2
  · exact .inr (barrierCta_start_true a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm htop hcond hpre).2.2.2

/-! ## `SoundLaunch` with nonzero pre-barrier divisors for `barrierLaunch` -/

private theorem ofStmts_reads_append_left (ag : Agent) (l1 l2 : List Stmt) {σ : DistState} {s' : BlockState}
    (h : stepStmts l1 (σ.view ag) = some s') :
    (Segment.ofStmts ag l1).reads σ ⊆ (Segment.ofStmts ag (l1 ++ l2)).reads σ := by
  rintro y ⟨q, hq, rfl⟩
  refine ⟨q, ?_, rfl⟩
  rw [stmtsFoot_append l1 l2 h]
  exact Set.mem_union_left _ hq

private theorem sameLocal_regs {ag : Agent} {σ₁ σ₂ : DistState}
    (h : DistState.SameLocal ag σ₁ σ₂) :
    (σ₁.view ag).regs = (σ₂.view ag).regs := by
  have := congrArg BlockState.regs h
  exact this

private theorem start_branch_determined (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p : Nat)
    (symm : RegionName → Bool) (hT : 0 < TOPK) (hN : 0 < N) {σ₁ σ₂ : DistState} {s0 t0 : BlockState} {b1 b2 : Bool}
    (hag : DistState.AgreesOn
      (((barrierCtaProgram a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
          sam sak sbe sbk sbn scm scn rank p symm).segment .start).reads σ₁) σ₁ σ₂)
    (hloc : DistState.SameLocal (gridAgent rank p) σ₁ σ₂)
    (htop1 : stepStmts (topStmts ntiles BN G N) (σ₁.view (gridAgent rank p)) = some s0)
    (hcond1 : s0.regs .bool [] topCond = some (Tile.scalar b1))
    (htop2 : stepStmts (topStmts ntiles BN G N) (σ₂.view (gridAgent rank p)) = some t0)
    (hcond2 : t0.regs .bool [] topCond = some (Tile.scalar b2)) :
    b1 = b2 := by
  have hsub : (Segment.ofStmts (gridAgent rank p) (topStmts ntiles BN G N)).reads σ₁ ⊆
      ((barrierCtaProgram a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
          sam sak sbe sbk sbn scm scn rank p symm).segment .start).reads σ₁ := by
    cases b1
    · rw [(barrierCta_start_false a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
        M N K sam sak sbe sbk sbn scm scn rank p symm htop1 hcond1).2.1]
    · rcases topStmts_total ntiles BN G N (σ₁.view (gridAgent rank p)) with bad | ⟨s0', pm, pn, b', htop1', hpm, hpn, _⟩
      · rw [htop1] at bad; cases bad
      rw [htop1] at htop1'; cases Option.some.inj htop1'
      obtain ⟨s1, hpre1⟩ := preStmts_total a sorted experts tiled BM BN BK TOPK M N sam sak s0 hT (by omega) hpm hpn
      rw [(barrierCta_start_true a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
        M N K sam sak sbe sbk sbn scm scn rank p symm htop1 hcond1 hpre1).2.1]
      exact ofStmts_reads_append_left (gridAgent rank p) _ _ htop1
  have hag_top : DistState.AgreesOn
      ((Segment.ofStmts (gridAgent rank p) (topStmts ntiles BN G N)).reads σ₁) σ₁ σ₂ :=
    fun y hy => hag y (hsub hy)
  have hfs := (Segment.ofStmts_footprintSound (gridCta rank p) (topStmts ntiles BN G N)).reads_determine
    σ₁ σ₂ hag_top hloc
  have hrun1 : (Segment.ofStmts (gridAgent rank p) (topStmts ntiles BN G N)).run σ₁ =
      some (σ₁.setView (gridAgent rank p) s0) := by
    rw [Segment.ofStmts_run_view, htop1]; rfl
  obtain ⟨σ₂', hrun2, -, hloc'⟩ := hfs.2.2 _ hrun1
  change (Segment.ofStmts (gridAgent rank p) (topStmts ntiles BN G N)).run σ₂ = some σ₂' at hrun2
  rw [Segment.ofStmts_run_view, htop2] at hrun2
  simp only [Option.map_some, Option.some.injEq] at hrun2
  subst hrun2
  have hv1 := DistState.view_setView_after_stepStmts (c := gridCta rank p) rfl σ₁ _ htop1
  have hv2 := DistState.view_setView_after_stepStmts (c := gridCta rank p) rfl σ₂ _ htop2
  have hregs := sameLocal_regs (ag := gridAgent rank p) hloc'
  rw [hv1, hv2] at hregs
  have heq : s0.regs .bool [] topCond = t0.regs .bool [] topCond := by rw [hregs]
  rw [hcond1, hcond2] at heq
  have hsc := Option.some.inj heq
  exact congrArg (fun t : Tile .bool [] => t.data PUnit.unit) hsc

private theorem barrierCta_nextLocal (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p : Nat)
    (symm : RegionName → Bool) (hT : 0 < TOPK) (hN : 0 < N) :
    (barrierCtaProgram a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
      sam sak sbe sbk sbn scm scn rank p symm).NextLocal := by
  intro pc σ₁ σ₂ hag hloc
  cases pc with
  | start =>
    have eq := topStmts_isSome ntiles BN G N (σ₁.view (gridAgent rank p)) (σ₂.view (gridAgent rank p))
      (by have h := congrArg BlockState.pids hloc; exact h)
      (by have h := congrArg BlockState.numPids hloc; exact h)
    rcases topStmts_total ntiles BN G N (σ₁.view (gridAgent rank p)) with bad | ⟨s0, pm1, pn1, b1, htop1, hpm1, hpn1, hcond1⟩
    · rw [bad] at eq
      have bad' : stepStmts (topStmts ntiles BN G N) (σ₂.view (gridAgent rank p)) = none := by
        simpa using eq.symm
      have fa := barrierCta_start_none a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm
        (prepare_top_none a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm bad)
      have fb := barrierCta_start_none a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm
        (prepare_top_none a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm bad')
      rw [fa.2.2.2, fb.2.2.2]
    rcases topStmts_total ntiles BN G N (σ₂.view (gridAgent rank p)) with bad | ⟨t0, pm2, pn2, b2, htop2, hpm2, hpn2, hcond2⟩
    · simp [htop1, bad] at eq
    have hb : b1 = b2 := start_branch_determined a b c bar sorted experts tiled segS segE ntiles
      BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm hT hN hag hloc htop1 hcond1 htop2 hcond2
    subst hb
    cases b1
    · rw [(barrierCta_start_false a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
        M N K sam sak sbe sbk sbn scm scn rank p symm htop1 hcond1).2.2.2,
          (barrierCta_start_false a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
        M N K sam sak sbe sbk sbn scm scn rank p symm htop2 hcond2).2.2.2]
    · obtain ⟨s1, hpre1⟩ := preStmts_total a sorted experts tiled BM BN BK TOPK M N sam sak s0 hT (by omega) hpm1 hpn1
      obtain ⟨t1, hpre2⟩ := preStmts_total a sorted experts tiled BM BN BK TOPK M N sam sak t0 hT (by omega) hpm2 hpn2
      rw [(barrierCta_start_true a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
        M N K sam sak sbe sbk sbn scm scn rank p symm htop1 hcond1 hpre1).2.2.2,
          (barrierCta_start_true a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
        M N K sam sak sbe sbk sbn scm scn rank p symm htop2 hcond2 hpre2).2.2.2]
  | barrierWait =>
    rw [(barrierCta_barrierWait a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
      M N K sam sak sbe sbk sbn scm scn rank p symm σ₁).2.2.2,
        (barrierCta_barrierWait a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
      M N K sam sak sbe sbk sbn scm scn rank p symm σ₂).2.2.2]
  | post =>
    cases h1 : stepStmts (postStmts b c BM BN BK N K sak sbe sbk sbn scm scn) (σ₁.view (gridAgent rank p)) <;>
    cases h2 : stepStmts (postStmts b c BM BN BK N K sak sbe sbk sbn scm scn) (σ₂.view (gridAgent rank p))
    · rw [(barrierCta_post_none a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
        M N K sam sak sbe sbk sbn scm scn rank p symm h1).2.2.2,
          (barrierCta_post_none a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
        M N K sam sak sbe sbk sbn scm scn rank p symm h2).2.2.2]
    · rw [(barrierCta_post_none a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
        M N K sam sak sbe sbk sbn scm scn rank p symm h1).2.2.2,
          (barrierCta_post_some a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
        M N K sam sak sbe sbk sbn scm scn rank p symm h2).2.2.2]
    · rw [(barrierCta_post_some a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
        M N K sam sak sbe sbk sbn scm scn rank p symm h1).2.2.2,
          (barrierCta_post_none a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
        M N K sam sak sbe sbk sbn scm scn rank p symm h2).2.2.2]
    · rw [(barrierCta_post_some a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
        M N K sam sak sbe sbk sbn scm scn rank p symm h1).2.2.2,
          (barrierCta_post_some a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
        M N K sam sak sbe sbk sbn scm scn rank p symm h2).2.2.2]

private theorem barrierCta_footprintSound (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p : Nat)
    (symm : RegionName → Bool) (pc : BarrierPC) (hT : 0 < TOPK) (hN : 0 < N) :
    ((barrierCtaProgram a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
      sam sak sbe sbk sbn scm scn rank p symm).segment pc).FootprintSound := by
  let prog := barrierCtaProgram a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
    sam sak sbe sbk sbn scm scn rank p symm
  cases pc with
  | start =>
    refine ⟨?_, ?_, ?_⟩
    · intro σ σ' hrun y hy
      rcases topStmts_total ntiles BN G N (σ.view (gridAgent rank p)) with bad | ⟨s0, pm, pn, bval, htop, hpm, hpn, hcond⟩
      · have fail := (barrierCta_start_none a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm
          (prepare_top_none a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm bad)).1
        rw [fail] at hrun; cases hrun
      cases bval
      · obtain ⟨hR, -, hW, -⟩ := barrierCta_start_false a b c bar sorted experts tiled segS segE ntiles
          BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm htop hcond
        rw [hR] at hrun; rw [hW] at hy
        exact (Segment.ofStmts_footprintSound (gridCta rank p) _).frame σ σ' hrun y hy
      · obtain ⟨s1, hpre⟩ := preStmts_total a sorted experts tiled BM BN BK TOPK M N sam sak s0 hT (by omega) hpm hpn
        obtain ⟨hR, -, hW, -⟩ := barrierCta_start_true a b c bar sorted experts tiled segS segE ntiles
          BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm htop hcond hpre
        rw [hR] at hrun; rw [hW] at hy
        exact (Segment.ofStmts_footprintSound (gridCta rank p) _).frame σ σ' hrun y hy
    · intro σ σ' hrun
      rcases topStmts_total ntiles BN G N (σ.view (gridAgent rank p)) with bad | ⟨s0, pm, pn, bval, htop, hpm, hpn, hcond⟩
      · have fail := (barrierCta_start_none a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm
          (prepare_top_none a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm bad)).1
        rw [fail] at hrun; cases hrun
      cases bval
      · obtain ⟨hR, -, -, -⟩ := barrierCta_start_false a b c bar sorted experts tiled segS segE ntiles
          BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm htop hcond
        rw [hR] at hrun
        exact (Segment.ofStmts_footprintSound (gridCta rank p) _).confined σ σ' hrun
      · obtain ⟨s1, hpre⟩ := preStmts_total a sorted experts tiled BM BN BK TOPK M N sam sak s0 hT (by omega) hpm hpn
        obtain ⟨hR, -, -, -⟩ := barrierCta_start_true a b c bar sorted experts tiled segS segE ntiles
          BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm htop hcond hpre
        rw [hR] at hrun
        exact (Segment.ofStmts_footprintSound (gridCta rank p) _).confined σ σ' hrun
    · intro σ₁ σ₂ hag hloc
      have eq := topStmts_isSome ntiles BN G N (σ₁.view (gridAgent rank p)) (σ₂.view (gridAgent rank p))
        (by have h := congrArg BlockState.pids hloc; exact h)
        (by have h := congrArg BlockState.numPids hloc; exact h)
      rcases topStmts_total ntiles BN G N (σ₁.view (gridAgent rank p)) with bad | ⟨s0, pm1, pn1, b1, htop1, hpm1, hpn1, hcond1⟩
      · rw [bad] at eq
        have bad' : stepStmts (topStmts ntiles BN G N) (σ₂.view (gridAgent rank p)) = none := by
          simpa using eq.symm
        have fa := barrierCta_start_none a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm
          (prepare_top_none a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm bad)
        have fb := barrierCta_start_none a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm
          (prepare_top_none a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm bad')
        rw [fa.2.1, fb.2.1, fa.2.2.1, fb.2.2.1, fa.1]
        exact ⟨rfl, rfl, fun _ h => nomatch h⟩
      rcases topStmts_total ntiles BN G N (σ₂.view (gridAgent rank p)) with bad | ⟨t0, pm2, pn2, b2, htop2, hpm2, hpn2, hcond2⟩
      · simp [htop1, bad] at eq
      have hb : b1 = b2 := start_branch_determined a b c bar sorted experts tiled segS segE ntiles
        BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm hT hN hag hloc htop1 hcond1 htop2 hcond2
      subst hb
      cases b1
      · obtain ⟨hR1, hRd1, hW1, -⟩ := barrierCta_start_false a b c bar sorted experts tiled segS segE ntiles
          BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm htop1 hcond1
        obtain ⟨hR2, hRd2, hW2, -⟩ := barrierCta_start_false a b c bar sorted experts tiled segS segE ntiles
          BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm htop2 hcond2
        rw [hRd1] at hag
        have hfs := (Segment.ofStmts_footprintSound (gridCta rank p) _).reads_determine σ₁ σ₂ hag hloc
        rw [hRd1, hRd2, hW1, hW2, hR1, hR2]
        exact hfs
      · obtain ⟨s1, hpre1⟩ := preStmts_total a sorted experts tiled BM BN BK TOPK M N sam sak s0 hT (by omega) hpm1 hpn1
        obtain ⟨t1, hpre2⟩ := preStmts_total a sorted experts tiled BM BN BK TOPK M N sam sak t0 hT (by omega) hpm2 hpn2
        obtain ⟨hR1, hRd1, hW1, -⟩ := barrierCta_start_true a b c bar sorted experts tiled segS segE ntiles
          BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm htop1 hcond1 hpre1
        obtain ⟨hR2, hRd2, hW2, -⟩ := barrierCta_start_true a b c bar sorted experts tiled segS segE ntiles
          BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm htop2 hcond2 hpre2
        rw [hRd1] at hag
        have hfs := (Segment.ofStmts_footprintSound (gridCta rank p) _).reads_determine σ₁ σ₂ hag hloc
        rw [hRd1, hRd2, hW1, hW2, hR1, hR2]
        exact hfs
  | barrierWait =>
    have hbw := barrierCta_barrierWait a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
      M N K sam sak sbe sbk sbn scm scn rank p symm
    have hfs := Segment.ofStmts_footprintSound (gridCta rank p) []
    refine ⟨fun σ σ' hrun y hy => ?_, fun σ σ' hrun => ?_, fun σ₁ σ₂ hag hloc => ?_⟩
    · rw [(hbw σ).1] at hrun; rw [(hbw σ).2.2.1] at hy; exact hfs.frame σ σ' hrun y hy
    · rw [(hbw σ).1] at hrun; exact hfs.confined σ σ' hrun
    · rw [(hbw σ₁).2.1] at hag
      have h := hfs.reads_determine σ₁ σ₂ hag hloc
      rw [(hbw σ₁).2.1, (hbw σ₂).2.1, (hbw σ₁).2.2.1, (hbw σ₂).2.2.1, (hbw σ₁).1, (hbw σ₂).1]
      exact h
  | post =>
    have hfs := Segment.ofStmts_footprintSound (gridCta rank p)
      (postStmts b c BM BN BK N K sak sbe sbk sbn scm scn)
    refine ⟨?_, ?_, ?_⟩
    · intro σ σ' hrun y hy
      cases hp : stepStmts (postStmts b c BM BN BK N K sak sbe sbk sbn scm scn) (σ.view (gridAgent rank p)) with
      | none =>
        rw [(barrierCta_post_none a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
          M N K sam sak sbe sbk sbn scm scn rank p symm hp).1] at hrun
        cases hrun
      | some s2 =>
        obtain ⟨hR, -, hW, -⟩ := barrierCta_post_some a b c bar sorted experts tiled segS segE ntiles
          BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm hp
        rw [hR] at hrun; rw [hW] at hy
        exact hfs.frame σ σ' hrun y hy
    · intro σ σ' hrun
      cases hp : stepStmts (postStmts b c BM BN BK N K sak sbe sbk sbn scm scn) (σ.view (gridAgent rank p)) with
      | none =>
        rw [(barrierCta_post_none a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
          M N K sam sak sbe sbk sbn scm scn rank p symm hp).1] at hrun
        cases hrun
      | some s2 =>
        obtain ⟨hR, -, -, -⟩ := barrierCta_post_some a b c bar sorted experts tiled segS segE ntiles
          BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm hp
        rw [hR] at hrun
        exact hfs.confined σ σ' hrun
    · intro σ₁ σ₂ hag hloc
      have hisSome := postStmts_isSome_of_regs b c BM BN BK N K sak sbe sbk sbn scm scn
        (sameLocal_regs (ag := gridAgent rank p) hloc)
      cases hp1 : stepStmts (postStmts b c BM BN BK N K sak sbe sbk sbn scm scn) (σ₁.view (gridAgent rank p)) with
      | none =>
        rw [hp1] at hisSome
        have hp2 : stepStmts (postStmts b c BM BN BK N K sak sbe sbk sbn scm scn) (σ₂.view (gridAgent rank p)) = none := by
          cases hp2' : stepStmts (postStmts b c BM BN BK N K sak sbe sbk sbn scm scn) (σ₂.view (gridAgent rank p)) <;>
            simp_all
        obtain ⟨hR1, hRd1, hW1, -⟩ := barrierCta_post_none a b c bar sorted experts tiled segS segE ntiles
          BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm hp1
        obtain ⟨hR2, hRd2, hW2, -⟩ := barrierCta_post_none a b c bar sorted experts tiled segS segE ntiles
          BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm hp2
        rw [hRd1, hRd2, hW1, hW2, hR1]
        exact ⟨rfl, rfl, fun _ h => nomatch h⟩
      | some s1 =>
        rw [hp1] at hisSome
        cases hp2 : stepStmts (postStmts b c BM BN BK N K sak sbe sbk sbn scm scn) (σ₂.view (gridAgent rank p)) with
        | none => rw [hp2] at hisSome; simp at hisSome
        | some s2 =>
          obtain ⟨hR1, hRd1, hW1, -⟩ := barrierCta_post_some a b c bar sorted experts tiled segS segE ntiles
            BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm hp1
          obtain ⟨hR2, hRd2, hW2, -⟩ := barrierCta_post_some a b c bar sorted experts tiled segS segE ntiles
            BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm hp2
          rw [hRd1] at hag
          have h := hfs.reads_determine σ₁ σ₂ hag hloc
          rw [hRd1, hRd2, hW1, hW2, hR1, hR2]
          exact h

private theorem barrierLaunch_program_active (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn : Nat) (rank : Rank) (gridSize : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) {p : Nat} (hp : p < gridSize) :
    (barrierLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak
      sbe sbk sbn scm scn rank gridSize symm reach w).program (gridAgent rank p) =
      barrierCtaProgram a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
        sam sak sbe sbk sbn scm scn rank p symm := by
  simp [barrierLaunch, gridAgent, gridCta, hp]

private theorem barrierLaunch_groups (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn : Nat) (rank : Rank) (gridSize : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (ag : Agent) (pc : BarrierPC) (σ : DistState) (h : Emission) (t : List Emission)
    (k : List (Option MemCell) → BarrierPC)
    (hnext : ((barrierLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
      sam sak sbe sbk sbn scm scn rank gridSize symm reach w).program ag).next pc σ = .emitGroup h t k) :
    CASGroup h t ∧ ∀ x ∈ h :: t, x.actor.within ag := by
  cases ag with
  | rank _ | group _ _ | thread _ _ _ => simp [barrierLaunch, idleBarrierProgram] at hnext
  | cta cta =>
    rcases cta with ⟨r, pids⟩
    cases pids with
    | nil => simp [barrierLaunch, idleBarrierProgram] at hnext
    | cons p rest =>
      cases rest with
      | cons _ _ => simp [barrierLaunch, idleBarrierProgram] at hnext
      | nil =>
        by_cases hact : r = rank ∧ p < gridSize
        · obtain ⟨rfl, hp⟩ := hact
          simp only [barrierLaunch, hp, and_self, ↓reduceIte] at hnext
          cases pc with
          | start =>
            rcases start_next_cases a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn r p symm σ with hf | he
            · rw [hf] at hnext; cases hnext
            · rw [he] at hnext
              cases hnext
              exact ⟨Or.inl rfl, fun x hx => by
                simp only [List.mem_singleton] at hx; subst hx; rfl⟩
          | barrierWait =>
            rw [(barrierCta_barrierWait a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
              M N K sam sak sbe sbk sbn scm scn r p symm σ).2.2.2] at hnext
            cases hnext
            exact ⟨Or.inl rfl, fun x hx => by
              simp only [List.mem_singleton] at hx; subst hx; rfl⟩
          | post =>
            cases hp' : stepStmts (postStmts b c BM BN BK N K sak sbe sbk sbn scm scn) (σ.view (gridAgent r p)) with
            | none =>
              rw [(barrierCta_post_none a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
                M N K sam sak sbe sbk sbn scm scn r p symm hp').2.2.2] at hnext
              cases hnext
            | some _ =>
              rw [(barrierCta_post_some a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
                M N K sam sak sbe sbk sbn scm scn r p symm hp').2.2.2] at hnext
              cases hnext
        · simp [barrierLaunch, idleBarrierProgram, hact] at hnext

private def SoundTraceInv (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn : Nat) (rank : Rank) (gridSize : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (s : Config BarrierPC) : Prop :=
  let l := barrierLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
    sam sak sbe sbk sbn scm scn rank gridSize symm reach w
  s.pending = [] ∧
  (∀ x ∈ s.history, ∀ ag, x.program? = some ag → x.owner = ag ∧ ∃ c, ag = .cta c) ∧
  (∀ ag, (∀ p < gridSize, ag ≠ gridAgent rank p) → s.pc ag = none) ∧
  (∀ p < gridSize,
    match s.pc (gridAgent rank p) with
    | some (.ready .start) => Trace.arrivals s.trace (gridAgent rank p) (.phase (gridCta rank p) 0) = 0
    | some (.waiting h t k) =>
      (h = arriveEmission rank p ∧ t = [] ∧ (∀ vs, k vs = .barrierWait) ∧
        Trace.arrivals s.trace (gridAgent rank p) (.phase (gridCta rank p) 0) = 0) ∨
      (h = waitEmission rank p ∧ t = [] ∧ (∀ vs, k vs = .post) ∧
        Trace.arrivals s.trace (gridAgent rank p) (.phase (gridCta rank p) 0) = 1)
    | some (.ready .barrierWait) => Trace.arrivals s.trace (gridAgent rank p) (.phase (gridCta rank p) 0) = 1
    | some (.ready .post) => Trace.arrivals s.trace (gridAgent rank p) (.phase (gridCta rank p) 0) = 1
    | none => True) ∧
  RosterDiscipline l s.trace

private theorem trace_arrivals_append_one (tr : Trace) (e : Agent × Event) (who : Agent) (c : Counter) :
    Trace.arrivals (tr ++ [e]) who c =
      Trace.arrivals tr who c + (if e.1 = who ∧ e.2.bump?.map Bump.counter = some c then 1 else 0) := by
  simp only [Trace.arrivals, List.countP_append, List.countP_cons, List.countP_nil]
  split_ifs <;> simp_all

private theorem rosterDiscipline_append_one {P : Type} {l : Launch P} {tr : Trace} {x : Agent × Event}
    (hpre : RosterDiscipline l tr)
    (hx : ∀ c, c.IsBarrier →
      (∀ b, x.2.bump? = some b → b.counter = c →
        ∃ members m, l.roster c = some members ∧ members.Nodup ∧ l.initialCount c = 0 ∧
          x.1 ∈ members ∧ b = ⟨c, .add, 1, m⟩ ∧
          (Trace.arrivals tr x.1 c = 0 ∨
            ∃ m', (x.1, .wait c .ge (Trace.arrivals tr x.1 c * members.length) m') ∈ tr)) ∧
      ∀ cmp n m members, x.2 = .wait c cmp n m → l.roster c = some members →
        x.1 ∈ members ∧ cmp = .ge ∧ 0 < Trace.arrivals tr x.1 c ∧
          n = Trace.arrivals tr x.1 c * members.length) :
    RosterDiscipline l (tr ++ [x]) := by
  intro pre y post heq c hc
  cases hpost : post.reverse with
  | nil =>
    have hpnil : post = [] := List.reverse_eq_nil_iff.mp hpost
    subst hpnil
    have heq' : tr ++ [x] = pre ++ [y] := by simpa using heq
    have h1 : tr = pre := List.append_inj_left' heq' rfl
    have h2 : [x] = [y] := List.append_inj_right' heq' rfl
    have hxy : x = y := (List.cons.inj h2).1
    subst h1 hxy
    exact hx c hc
  | cons last rest =>
    have hpost_eq : post = rest.reverse ++ [last] := by
      rw [← List.reverse_reverse post, hpost]; simp
    subst hpost_eq
    have heq' : tr ++ [x] = (pre ++ y :: rest.reverse) ++ [last] := by simpa [List.append_assoc] using heq
    have h1 : tr = pre ++ y :: rest.reverse := List.append_inj_left' heq' rfl
    exact hpre pre y rest.reverse h1 c hc

private theorem gridAgent_eq_iff (r1 r2 : Rank) (p1 p2 : Nat) :
    gridAgent r1 p1 = gridAgent r2 p2 ↔ r1 = r2 ∧ p1 = p2 := by
  simp [gridAgent, gridCta]

private theorem soundTraceInv_step (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn : Nat) (rank : Rank) (gridSize : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    {s u : Config BarrierPC} {ch : Choice}
    (hinv : SoundTraceInv a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
      sam sak sbe sbk sbn scm scn rank gridSize symm reach w s)
    (hstep : step (barrierLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
      M N K sam sak sbe sbk sbn scm scn rank gridSize symm reach w) s ch u) :
    SoundTraceInv a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
      sam sak sbe sbk sbn scm scn rank gridSize symm reach w u := by
  obtain ⟨hpending, hown, hidle, hpc, hrost⟩ := hinv
  cases hstep with
  | deliver outstanding => rw [hpending] at outstanding; simp at outstanding
  | @segment ag pc seg mem atPC code owner access success =>
    have hactive : ∃ p < gridSize, ag = gridAgent rank p := by
      by_contra hnot
      push Not at hnot
      rw [hidle ag hnot] at atPC
      cases atPC
    obtain ⟨p, hp, rfl⟩ := hactive
    have htr : ({ s with
        mem := mem
        history := s.history ++ [.segment (gridAgent rank p) (seg.reads s.mem) (seg.writes s.mem)]
        pc := Function.update s.pc (gridAgent rank p)
          (((barrierLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
            sam sak sbe sbk sbn scm scn rank gridSize symm reach w).program (gridAgent rank p)).next pc s.mem).cursor } :
        Config BarrierPC).trace = s.trace := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    refine ⟨hpending, ?_, ?_, ?_, ?_⟩
    · intro x hx ag' hprog
      simp only [List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact hown x hx ag' hprog
      · simp only [Occurrence.program?, Option.some.injEq] at hprog
        subst hprog
        exact ⟨rfl, gridCta rank p, rfl⟩
    · intro ag' hag'
      have hne : ag' ≠ gridAgent rank p := hag' p hp
      simp [Function.update_of_ne hne, hidle ag' hag']
    · intro q hq
      rw [htr]
      by_cases hqp : q = p
      · subst hqp
        simp only [Function.update_self, barrierLaunch_program_active a b c bar sorted experts tiled
          segS segE ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank gridSize symm
          reach w hp]
        have hpc_p := hpc q hp
        rw [atPC] at hpc_p
        cases pc with
        | start =>
          rcases start_next_cases a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank q symm s.mem with hf | he
          · rw [hf]; trivial
          · rw [he]
            exact Or.inl ⟨rfl, rfl, fun _ => rfl, hpc_p⟩
        | barrierWait =>
          rw [(barrierCta_barrierWait a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
            M N K sam sak sbe sbk sbn scm scn rank q symm s.mem).2.2.2]
          exact Or.inr ⟨rfl, rfl, fun _ => rfl, hpc_p⟩
        | post =>
          cases hpost : stepStmts (postStmts b c BM BN BK N K sak sbe sbk sbn scm scn) (s.mem.view (gridAgent rank q)) with
          | none =>
            rw [(barrierCta_post_none a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
              M N K sam sak sbe sbk sbn scm scn rank q symm hpost).2.2.2]; trivial
          | some _ =>
            rw [(barrierCta_post_some a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
              M N K sam sak sbe sbk sbn scm scn rank q symm hpost).2.2.2]; trivial
      · have hne : gridAgent rank q ≠ gridAgent rank p := fun h => hqp ((gridAgent_eq_iff ..).mp h).2
        simp only [Function.update_of_ne hne]
        exact hpc q hq
    · rw [htr]; exact hrost
  | @fire ag h t k final values atPC owned events =>
    have hactive : ∃ p < gridSize, ag = gridAgent rank p := by
      by_contra hnot
      push Not at hnot
      rw [hidle ag hnot] at atPC
      cases atPC
    obtain ⟨p, hp, rfl⟩ := hactive
    have hpc_p := hpc p hp
    rw [atPC] at hpc_p
    rcases hpc_p with ⟨rfl, rfl, hk, harr⟩ | ⟨rfl, rfl, hk, harr⟩
    · -- arriveEmission firing
      cases events with
      | cons _ _ _ fire rest =>
        cases rest
        cases fire with
        | bump _ _ _ _ =>
          have htr : ∀ m, Machine.trace ⟨m, s.history ++ [.issued (gridAgent rank p) (arriveEmission rank p)], s.pending⟩ =
              s.trace ++ [(gridAgent rank p, .bump ⟨.phase (gridCta rank p) 0, .add, 1, .atomic .cta .release⟩)] := fun m => by
            simp [Machine.trace, List.filterMap_append, Occurrence.event?, arriveEmission,
              ctaBarrierArriveEvent, SiteEvent.emission]
          refine ⟨hpending, ?_, ?_, ?_, ?_⟩
          · intro x hx ag' hprog
            simp only [List.mem_append, List.mem_singleton] at hx
            rcases hx with hx | rfl
            · exact hown x hx ag' hprog
            · simp only [Occurrence.program?, Option.some.injEq] at hprog
              subst hprog
              exact ⟨rfl, gridCta rank p, rfl⟩
          · intro ag' hag'
            have hne : ag' ≠ gridAgent rank p := hag' p hp
            simp [Function.update_of_ne hne, hidle ag' hag']
          · intro q hq
            simp only [htr]
            by_cases hqp : q = p
            · subst hqp
              simp only [Function.update_self, hk]
              rw [trace_arrivals_append_one, harr]
              simp [Event.bump?]
            · have hne : gridAgent rank q ≠ gridAgent rank p := fun h => hqp ((gridAgent_eq_iff ..).mp h).2
              simp only [Function.update_of_ne hne]
              have harr_q : Trace.arrivals (s.trace ++ [(gridAgent rank p, .bump ⟨.phase (gridCta rank p) 0, .add, 1, .atomic .cta .release⟩)])
                  (gridAgent rank q) (.phase (gridCta rank q) 0) =
                  Trace.arrivals s.trace (gridAgent rank q) (.phase (gridCta rank q) 0) := by
                rw [trace_arrivals_append_one]; simp [hne.symm]
              have hpc_q := hpc q hq
              cases hpcq : s.pc (gridAgent rank q) with
              | none => trivial
              | some cur =>
                rw [hpcq] at hpc_q
                cases cur with
                | ready pcq => cases pcq <;> simpa [harr_q] using hpc_q
                | waiting h' t' k' =>
                  rcases hpc_q with ⟨h1, h2, h3, h4⟩ | ⟨h1, h2, h3, h4⟩
                  · exact Or.inl ⟨h1, h2, h3, by rw [harr_q]; exact h4⟩
                  · exact Or.inr ⟨h1, h2, h3, by rw [harr_q]; exact h4⟩
          · simp only [htr]
            apply rosterDiscipline_append_one hrost
            intro ctr _
            refine ⟨fun b hb hctr => ?_, fun _ _ _ _ hw => by cases hw⟩
            simp only [Event.bump?, Option.some.injEq] at hb
            subst hb hctr
            exact ⟨[gridAgent rank p], .atomic .cta .release, rfl, List.nodup_singleton _, rfl,
              by simp [gridAgent], rfl, Or.inl harr⟩
    · -- waitEmission firing
      cases events with
      | cons _ _ _ fire rest =>
        cases rest
        cases fire with
        | wait _ _ _ _ _ _ _ _ =>
          have htr : Machine.trace ⟨s.mem, s.history ++ [.issued (gridAgent rank p) (waitEmission rank p)], s.pending⟩ =
              s.trace ++ [(gridAgent rank p, .wait (.phase (gridCta rank p) 0) .ge 1 (.atomic .cta .acquire))] := by
            simp [Machine.trace, List.filterMap_append, Occurrence.event?, waitEmission,
              ctaBarrierWaitEvent, SiteEvent.emission]
          have harr_eq : ∀ ag' c',
              Trace.arrivals (s.trace ++ [(gridAgent rank p, .wait (.phase (gridCta rank p) 0) .ge 1 (.atomic .cta .acquire))]) ag' c' =
                Trace.arrivals s.trace ag' c' := by
            intro ag' c'; rw [trace_arrivals_append_one]; simp [Event.bump?]
          refine ⟨hpending, ?_, ?_, ?_, ?_⟩
          · intro x hx ag' hprog
            simp only [List.mem_append, List.mem_singleton] at hx
            rcases hx with hx | rfl
            · exact hown x hx ag' hprog
            · simp only [Occurrence.program?, Option.some.injEq] at hprog
              subst hprog
              exact ⟨rfl, gridCta rank p, rfl⟩
          · intro ag' hag'
            have hne : ag' ≠ gridAgent rank p := hag' p hp
            simp [Function.update_of_ne hne, hidle ag' hag']
          · intro q hq
            rw [htr]
            by_cases hqp : q = p
            · subst hqp
              simp only [Function.update_self, hk]
              rw [harr_eq]; exact harr
            · have hne : gridAgent rank q ≠ gridAgent rank p := fun h => hqp ((gridAgent_eq_iff ..).mp h).2
              simp only [Function.update_of_ne hne]
              have hpc_q := hpc q hq
              cases hpcq : s.pc (gridAgent rank q) with
              | none => trivial
              | some cur =>
                rw [hpcq] at hpc_q
                cases cur with
                | ready pcq => cases pcq <;> simpa [harr_eq] using hpc_q
                | waiting h' t' k' =>
                  rcases hpc_q with ⟨h1, h2, h3, h4⟩ | ⟨h1, h2, h3, h4⟩
                  · exact Or.inl ⟨h1, h2, h3, by rw [harr_eq]; exact h4⟩
                  · exact Or.inr ⟨h1, h2, h3, by rw [harr_eq]; exact h4⟩
          · rw [htr]
            apply rosterDiscipline_append_one hrost
            intro ctr _
            refine ⟨fun b hb _ => (by cases hb), fun cmp n m members hw hrm => ?_⟩
            cases hw
            simp only [barrierLaunch, Option.some.injEq] at hrm
            subst hrm
            exact ⟨by simp [gridAgent], rfl, by rw [harr]; decide, by simp [harr]⟩

private theorem soundTraceInv_run (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn : Nat) (rank : Rank) (gridSize : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) (σ₀ : DistState)
    {sched : Schedule} {f : Config BarrierPC}
    (hrun : Run (barrierLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
      sam sak sbe sbk sbn scm scn rank gridSize symm reach w)
      ((barrierLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
        sam sak sbe sbk sbn scm scn rank gridSize symm reach w).initial σ₀) sched f) :
    SoundTraceInv a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
      sam sak sbe sbk sbn scm scn rank gridSize symm reach w f := by
  have go : ∀ {s t : Config BarrierPC} {cs : Schedule},
      Run (barrierLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
        sam sak sbe sbk sbn scm scn rank gridSize symm reach w) s cs t →
      SoundTraceInv a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
        sam sak sbe sbk sbn scm scn rank gridSize symm reach w s →
      SoundTraceInv a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
        sam sak sbe sbk sbn scm scn rank gridSize symm reach w t := by
    intro s t cs hr
    induction hr with
    | nil => exact id
    | cons st _ ih => exact fun hi => ih (soundTraceInv_step a b c bar sorted experts tiled segS segE ntiles
        BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank gridSize symm reach w hi st)
  apply go hrun
  refine ⟨rfl, by simp [Launch.initial], ?_, ?_, ?_⟩
  · intro ag hag
    cases ag with
    | rank _ | group _ _ | thread _ _ _ => rfl
    | cta cta =>
      rcases cta with ⟨r, pids⟩
      cases pids with
      | nil => rfl
      | cons p rest =>
        cases rest with
        | cons _ _ => rfl
        | nil =>
          by_cases h : r = rank ∧ p < gridSize
          · obtain ⟨rfl, hp⟩ := h
            exact absurd rfl (hag p hp)
          · simp [Launch.initial, barrierLaunch, h]
  · intro p hp
    simp [Launch.initial, barrierLaunch, gridAgent, gridCta, hp, Machine.trace, Trace.arrivals]
  · intro pre x post heq
    simp [Launch.initial, Machine.trace] at heq

/-- `SoundLaunch` for `barrierLaunch` with the two positive pre-barrier divisors.
The signed launch already requires both. Failed swizzles are local to the grid geometry. -/
theorem barrierLaunch_sound (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn : Nat) (rank : Rank) (gridSize : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) (hT : 0 < TOPK) (hN : 0 < N) :
    SoundLaunch (barrierLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
      M N K sam sak sbe sbk sbn scm scn rank gridSize symm reach w) where
  localNext ag := by
    cases ag with
    | rank _ | group _ _ | thread _ _ _ => intro _ _ _ _ _; rfl
    | cta cta =>
      rcases cta with ⟨r, pids⟩
      cases pids with
      | nil => intro _ _ _ _ _; rfl
      | cons p rest =>
        cases rest with
        | cons _ _ => intro _ _ _ _ _; rfl
        | nil =>
          by_cases h : r = rank ∧ p < gridSize
          · obtain ⟨rfl, hp⟩ := h
            simpa [barrierLaunch, hp] using barrierCta_nextLocal a b c bar sorted experts tiled
              segS segE ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn r p symm hT hN
          · intro _ _ _ _ _; simp [barrierLaunch, idleBarrierProgram, h]
  footprints ag pc := by
    cases ag with
    | rank _ | group _ _ | thread _ _ _ => exact emptySegment_footprintSound _
    | cta cta =>
      rcases cta with ⟨r, pids⟩
      cases pids with
      | nil => exact emptySegment_footprintSound _
      | cons p rest =>
        cases rest with
        | cons _ _ => exact emptySegment_footprintSound _
        | nil =>
          by_cases h : r = rank ∧ p < gridSize
          · obtain ⟨rfl, hp⟩ := h
            simpa [barrierLaunch, hp] using barrierCta_footprintSound a b c bar sorted experts tiled
              segS segE ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn r p symm pc hT hN
          · simpa [barrierLaunch, idleBarrierProgram, h] using emptySegment_footprintSound _
  pidLength ag cta hstart hcta := by
    cases ag with
    | rank _ | group _ _ | thread _ _ _ => simp [barrierLaunch] at hstart
    | cta c' =>
      rcases c' with ⟨r, pids⟩
      cases pids with
      | nil => simp [barrierLaunch] at hstart
      | cons p rest =>
        cases rest with
        | cons _ _ => simp [barrierLaunch] at hstart
        | nil =>
          simp only [Agent.cta?, Option.some.injEq] at hcta
          subst hcta
          rfl
  groups ag pc σ h t k hnext :=
    barrierLaunch_groups a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
      sam sak sbe sbk sbn scm scn rank gridSize symm reach w ag pc σ h t k hnext
  nestedPath σ₀ sched f hrun x hx y hy ag hpx hpy := by
    have hown := (soundTraceInv_run a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
      M N K sam sak sbe sbk sbn scm scn rank gridSize symm reach w σ₀ hrun).2.1
    obtain ⟨hox, cta, rfl⟩ := hown x hx ag hpx
    obtain ⟨hoy, -⟩ := hown y hy _ hpy
    rw [hox, hoy]
    exact Or.inl rfl
  uniqueThreadPath σ₀ sched f hrun x hx _ _ cta g t hox _ ag _ hpx _ := by
    have hown := (soundTraceInv_run a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
      M N K sam sak sbe sbk sbn scm scn rank gridSize symm reach w σ₀ hrun).2.1
    obtain ⟨hox', cta', rfl⟩ := hown x hx ag hpx
    rw [hox'] at hox
    cases hox
  rosters σ₀ sched f hrun :=
    (soundTraceInv_run a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
      sam sak sbe sbk sbn scm scn rank gridSize symm reach w σ₀ hrun).2.2.2.2

#axiomsClean barrierLaunch_sound

/--
info: Trust assumptions used by barrierLaunch_sound:
  none
-/
#guard_msgs in
#print_trust_assumptions barrierLaunch_sound

/-! ## Full distributed judgment on `barrierLaunch` (`consumer_barrier_launch`) -/

private theorem ofStmts_writes_empty {ag : Agent} {code : List Stmt} {σ : DistState}
    (h : (stmtsFoot code (σ.view ag)).2 = ∅) :
    (Segment.ofStmts ag code).writes σ = ∅ := by
  ext y
  simp only [Segment.ofStmts, Set.mem_setOf_eq, Set.mem_empty_iff_false, iff_false, not_exists]
  intro q ⟨hq, _⟩
  rw [h] at hq
  exact hq

private theorem ofStmts_top_writes_empty (ag : Agent) (ntiles : RegionName) (BN G : Nat) (N : Int)
    (σ : DistState) :
    (Segment.ofStmts ag (topStmts ntiles BN G N)).writes σ = ∅ :=
  ofStmts_writes_empty (top_foot ntiles BN G N (σ.view ag)).2

private theorem ofStmts_pre_writes_empty (ag : Agent) (a sorted experts tiled : RegionName)
    (BM BN BK TOPK : Nat) (M N sam sak : Int) (σ : DistState) :
    (Segment.ofStmts ag (preStmts a sorted experts tiled BM BN BK TOPK M N sam sak)).writes σ = ∅ :=
  ofStmts_writes_empty (pre_foot a sorted experts tiled BM BN BK TOPK M N sam sak (σ.view ag)).2

private theorem foot_append_refused (xs ys : List Stmt) {s : BlockState}
    (bad : stepStmts xs s = none) : stmtsFoot (xs ++ ys) s = stmtsFoot xs s := by
  induction xs generalizing s with
  | nil => simp [stepStmts] at bad
  | cons x xs ih =>
    cases hx : stepStmt x s with
    | none => simp [stmtsFoot, hx]
    | some t =>
      rw [stepStmts.cons_some hx] at bad
      rw [List.cons_append, stmtsFoot_cons_some hx, stmtsFoot_cons_some hx, ih bad]

private theorem ofStmts_top_pre_writes_empty (ag : Agent) (a sorted experts tiled ntiles : RegionName)
    (BM BN BK G TOPK : Nat) (M N sam sak : Int) (σ : DistState) :
    (Segment.ofStmts ag (topStmts ntiles BN G N ++
      preStmts a sorted experts tiled BM BN BK TOPK M N sam sak)).writes σ = ∅ := by
  apply ofStmts_writes_empty
  rcases topStmts_total ntiles BN G N (σ.view ag) with bad | ⟨s0, -, -, -, htop, -⟩
  · rw [foot_append_refused _ _ bad]
    exact (top_foot ntiles BN G N (σ.view ag)).2
  rw [stmtsFoot_append _ _ htop]
  simp only [Foot.seq_snd, (top_foot ntiles BN G N (σ.view ag)).2,
    (pre_foot a sorted experts tiled BM BN BK TOPK M N sam sak s0).2, Set.union_empty]

private theorem ofStmts_nil_reads_empty (ag : Agent) (σ : DistState) :
    (Segment.ofStmts ag []).reads σ = ∅ := by
  ext y; simp [Segment.ofStmts, stmtsFoot]

private theorem ofStmts_nil_writes_empty (ag : Agent) (σ : DistState) :
    (Segment.ofStmts ag []).writes σ = ∅ := by
  ext y; simp [Segment.ofStmts, stmtsFoot]

private theorem sameLocal_refl (ag : Agent) (σ : DistState) : DistState.SameLocal ag σ σ := by
  simp [DistState.SameLocal]

private theorem sameLocal_symm {ag : Agent} {σ₁ σ₂ : DistState} (h : DistState.SameLocal ag σ₁ σ₂) :
    DistState.SameLocal ag σ₂ σ₁ := by
  unfold DistState.SameLocal at h ⊢
  have h1 := congrArg BlockState.regs h
  have h2 := congrArg BlockState.pids h
  have h3 := congrArg BlockState.numPids h
  have h4 := congrArg BlockState.undef h
  cases hv1 : σ₁.view ag; cases hv2 : σ₂.view ag
  simp_all

private theorem sameLocal_trans {ag : Agent} {σ₁ σ₂ σ₃ : DistState}
    (h12 : DistState.SameLocal ag σ₁ σ₂) (h23 : DistState.SameLocal ag σ₂ σ₃) :
    DistState.SameLocal ag σ₁ σ₃ := by
  unfold DistState.SameLocal at h12 h23 ⊢
  cases hv1 : σ₁.view ag; cases hv2 : σ₂.view ag; cases hv3 : σ₃.view ag
  rw [hv1, hv2] at h12; rw [hv2, hv3] at h23
  cases h12; cases h23
  rfl

private theorem gridAgent_not_within_ne {rank : Rank} {p q : Nat} (hne : p ≠ q) :
    ¬ (gridAgent rank q).within (gridAgent rank p) ∧ ¬ (gridAgent rank p).within (gridAgent rank q) := by
  constructor
  · intro h; simp [gridAgent, gridCta, Agent.within, Agent.cta?] at h; exact hne h.symm
  · intro h; simp [gridAgent, gridCta, Agent.within, Agent.cta?] at h; exact hne h

private theorem inFlight_false_of_no_initiate {tr : Trace}
    (h : ∀ x ∈ tr, ∀ t, x.2 ≠ .initiate t) (y : Addr) : ¬ InFlight tr y := by
  rintro ⟨t, hpos, _⟩
  have hzero : tr.countP (fun x => decide (x.2 = .initiate t)) = 0 :=
    List.countP_eq_zero.mpr fun x hx => by simp [h x hx t]
  unfold Transfer.pending at hpos
  rw [hzero] at hpos
  simp at hpos

private theorem counter_value_append_one (init : Counter → Nat) (tr : Trace) (x : Agent × Event) (c : Counter) :
    Counter.value init (tr ++ [x]) c =
      match x.2.bump? with
      | some b => if b.counter = c then b.op.apply (Counter.value init tr c) b.amount else Counter.value init tr c
      | none => Counter.value init tr c := by
  simp only [Counter.value, List.foldl_append, List.foldl_cons, List.foldl_nil]
  cases x.2.bump? <;> rfl

private def cursorSteps : Option (Dist.Cursor BarrierPC) → Nat
  | none => 0
  | some (.ready .post) => 1
  | some (.waiting h _ _) => if h.event.bump?.isSome then 4 else 2
  | some (.ready .barrierWait) => 3
  | some (.ready .start) => 5

private theorem sum_range_update_lt {gridSize p : Nat} (hp : p < gridSize) (f g : Nat → Nat)
    (heq : ∀ q < gridSize, q ≠ p → g q = f q) (hlt : g p < f p) :
    ∑ q ∈ Finset.range gridSize, g q < ∑ q ∈ Finset.range gridSize, f q := by
  apply Finset.sum_lt_sum
  · intro q hq
    by_cases hqp : q = p
    · subst hqp; exact Nat.le_of_lt hlt
    · rw [heq q (Finset.mem_range.mp hq) hqp]
  · exact ⟨p, Finset.mem_range.mpr hp, hlt⟩

-- `gsrc` is the opaque A20 registration; as for `consumer_launch`, the proof does not use it.
set_option linter.unusedVariables false in
/-- **Headline theorem (frontend launch across `__syncthreads()`):** On the multi-CTA frontend
launch `barrierLaunch` of the complete quoted `Fixed.kernel` (with the barrier site lowered by
`agentProgramLocal` / `Cursor.prepare` / `Cursor.resume`), using **ONLY** the existing premises
of `consumer_launch` (`HostLaunch`, `LaunchBuffers`, the grid's `numPids`, `RoutingTables`,
`Gathered`, and A20 `d6_fixed_allgather_gathered`), proves the exact same full 6-part distributed
judgment: `SoundLaunch`, `DRF`, fault freedom (`¬ Fault`), `ImplementsAll` against the output
specification, `CanCompleteFromEveryPrefix`, and `Completes`. -/
theorem consumer_barrier_launch (σ₀ : DistState) (rank : Rank) (g : Shape)
    (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN G N sam sak sbe sbk sbn scm scn nbm ntp : Nat)
    (x : RankTensor g.w (Fin g.rows × Fin g.K)) (r : Fin g.w) (expertOf : Nat → Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (host : HostLaunch g BN G N scm scn) (bufs : LaunchBuffers a b c sorted experts tiled ntiles)
    (hgrid : ∀ p < nbm * ((N + BN - 1) / BN),
      (σ₀.view (gridAgent rank p)).numPids 0 = nbm * ((N + BN - 1) / BN))
    (hntp : tbl (σ₀.view (gridAgent rank 0)) ntiles 0 = ntp)
    (hroute : RoutingTables g.M BM ntp nbm (tbl (σ₀.view (gridAgent rank 0)) tiled)
      (tbl (σ₀.view (gridAgent rank 0)) sorted) (tbl (σ₀.view (gridAgent rank 0)) experts) expertOf)
    (hgather : Gathered g x r (bufOf (σ₀.view (gridAgent rank 0)) a sam sak))
    (gsrc : Assumption.d6_fixed_allgather_gathered) :
    let l := barrierLaunch a b c bar sorted experts tiled segS segE ntiles BM BN g.bk G g.topk g.M
      N g.K sam sak sbe sbk sbn scm scn rank (nbm * ((N + BN - 1) / BN)) symm reach w
    SoundLaunch l ∧ DRF l σ₀ ∧ (∀ sched f, Run l (l.initial σ₀) sched f → ¬ Fault l f) ∧
    ImplementsAll l σ₀ (fun f =>
      (∀ (t : Fin g.M) (n : Nat), n < N → f.mem.cell ⟨.global rank, c, t.val * scm + n * scn⟩ =
        MemCell.of .fp16 (some (expected g x r (wOf (σ₀.view (gridAgent rank 0)) b sbe sbk sbn)
          expertOf t n))) ∧
      (∀ y : Addr, (∀ (t : Fin g.M) (n : Nat), n < N → y ≠ ⟨.global rank, c, t.val * scm + n * scn⟩) →
        f.mem.cell y = σ₀.cell y)) ∧
    CanCompleteFromEveryPrefix l σ₀ ∧ Completes l σ₀ := by
  intro l
  set nbn := (N + BN - 1) / BN with hnbn
  set gridSize := nbm * nbn with hgridSize
  set v₀ := σ₀.view (gridAgent rank 0) with hv₀
  have hplain := bufs.plain
  simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq] at hplain
  obtain ⟨pa, pb, pc_plain, ps, pe, pt, pn_plain⟩ := hplain
  have hout := bufs.out_ne
  simp only [List.mem_cons, List.not_mem_nil, or_false, not_or] at hout
  obtain ⟨ca, cb, cs, ce, ct, cn⟩ := hout
  have hInPlain : ∀ q, Inputs a b sorted experts tiled ntiles q → PlainRegion q := by
    rintro q (rfl | rfl | rfl | rfl | rfl | rfl) <;> assumption
  have hInNe : ∀ q, Inputs a b sorted experts tiled ntiles q → q ≠ c := by
    rintro q (rfl | rfl | rfl | rfl | rfl | rfl) <;> exact Ne.symm (by assumption)
  have hnbnPos : 0 < nbn := Nat.div_pos (by have := host.posN; omega) host.posBN
  obtain ⟨perm, hperm⟩ := swizzle_perm (nbm := nbm) hnbnPos host.posG
  let R : Nat → Set Addr := fun _ =>
    {y | y.space = .global rank ∧ Inputs a b sorted experts tiled ntiles y.region}
  let W : Nat → Set Addr := fun p =>
    {y | y.space = .global rank ∧ y.region = c ∧
      Stores g.M BM BN N scm scn ntp (tbl v₀ tiled) (tbl v₀ sorted)
        (swizzle nbm nbn G p).1 (swizzle nbm nbn G p).2 y.offset}
  let E := expectedCell g x r (wOf v₀ b sbe sbk sbn) expertOf N scm scn
  have hSound : SoundLaunch l := barrierLaunch_sound a b c bar sorted experts tiled segS segE ntiles
    BM BN g.bk G g.topk g.M N g.K sam sak sbe sbk sbn scm scn rank gridSize symm reach w g.posTopk host.posN
  have hmemIn : ∀ (σ : DistState) p, DistState.AgreesOn (R p) σ₀ σ → ∀ q,
      Inputs a b sorted experts tiled ntiles q → (σ.view (gridAgent rank p)).mem q = v₀.mem q := by
    intro σ p hag q hq
    funext o
    rw [view_mem_plain σ rank p (hInPlain q hq), view_mem_plain σ₀ rank 0 (hInPlain q hq)]
    exact (hag _ ⟨rfl, hq⟩).symm
  have hDisjWW : ∀ p < gridSize, ∀ q < gridSize, p ≠ q → ∀ y, y ∈ W p → y ∈ W q → False := by
    intro p hp q hq hne y ⟨_, _, hyp⟩ ⟨_, _, hyq⟩
    obtain ⟨h1, h2⟩ := stores_disjoint hroute host.layout hyp hyq
    have hpq : perm ⟨q, hq⟩ = perm ⟨p, hp⟩ := by
      have e1 := hperm ⟨p, hp⟩
      have e2 := hperm ⟨q, hq⟩
      apply Prod.ext <;> apply Fin.ext
      · have := congrArg Prod.fst e1; have := congrArg Prod.fst e2; simp_all
      · have := congrArg Prod.snd e1; have := congrArg Prod.snd e2; simp_all
    exact hne (congrArg Fin.val (perm.injective hpq)).symm
  have hDisjWR : ∀ p < gridSize, ∀ q < gridSize, ∀ y, y ∈ W p → y ∈ R q → False := by
    intro p _ q _ y ⟨_, hyc, _⟩ ⟨_, hyin⟩
    exact hInNe _ hyin hyc
  have hAcc : ∀ p < gridSize, ∀ y ∈ R p ∪ W p, AccessibleAt symm (gridAgent rank p) y := by
    rintro p _ ⟨sp, rg, o⟩ (⟨hsp, _⟩ | ⟨hsp, _⟩) <;> (simp only at hsp; subst hsp) <;>
      exact ⟨trivial, Or.inl rfl⟩
  -- Per-CTA stage 1 (`.start`) behavior from any state agreeing on `R p` and locally matching `σ₀`.
  have hStartStage : ∀ p < gridSize, ∀ σ : DistState,
      DistState.AgreesOn (R p) σ₀ σ → DistState.SameLocal (gridAgent rank p) σ₀ σ →
      let prog := l.program (gridAgent rank p)
      (prog.segment .start).reads σ ⊆ R p ∧ (prog.segment .start).writes σ = ∅ ∧
      if (swizzle nbm nbn G p).1 < ntp then
        ∃ σm σ1 σ',
          (Segment.ofStmts (gridAgent rank p) (topStmts ntiles BN G N)).run σ₀ = some σm ∧
          (Segment.ofStmts (gridAgent rank p) (preStmts a sorted experts tiled BM BN g.bk g.topk g.M N sam sak)).run σm = some σ1 ∧
          (prog.segment .start).run σ = some σ' ∧
          prog.next .start σ = .emitGroup (arriveEmission rank p) [] (fun _ => .barrierWait) ∧
          DistState.SameLocal (gridAgent rank p) σ1 σ' ∧
          (∀ y, σ'.cell y = σ.cell y) ∧
          (∀ q, q ≠ p → DistState.SameLocal (gridAgent rank q) σ σ')
      else
        ∃ σ',
          (prog.segment .start).run σ = some σ' ∧
          prog.next .start σ = .finish ∧
          (∀ y, σ'.cell y = σ.cell y) ∧
          (∀ q, q ≠ p → DistState.SameLocal (gridAgent rank q) σ σ') := by
    intro p hp σ hag hloc prog
    have hprog : prog = barrierCtaProgram a b c bar sorted experts tiled segS segE ntiles BM BN
        g.bk G g.topk g.M N g.K sam sak sbe sbk sbn scm scn rank p symm :=
      barrierLaunch_program_active a b c bar sorted experts tiled segS segE ntiles BM BN g.bk G
        g.topk g.M N g.K sam sak sbe sbk sbn scm scn rank gridSize symm reach w hp
    have hm_σ := hmemIn σ p hag
    have hm_0 := hmemIn σ₀ p (fun _ _ => rfl)
    have hT0 : tbl (σ₀.view (gridAgent rank p)) tiled = tbl v₀ tiled := tbl_region (hm_0 _ (by simp [Inputs]))
    have hNσ : tbl (σ.view (gridAgent rank p)) ntiles = tbl v₀ ntiles := tbl_region (hm_σ _ (by simp [Inputs]))
    have hN0 : tbl (σ₀.view (gridAgent rank p)) ntiles = tbl v₀ ntiles := tbl_region (hm_0 _ (by simp [Inputs]))
    have hpid : (σ.view (gridAgent rank p)).pids 0 = p := rfl
    have hnp_σ : (σ.view (gridAgent rank p)).numPids 0 = gridSize := by
      rw [← hgrid p hp]; exact (congrArg (fun s => s.numPids 0) hloc).symm
    obtain ⟨s0, htop_σ, hmem0, -, hpm0, hpn0, hcond0⟩ :=
      top_run (σ.view (gridAgent rank p)) ntiles BN G N nbm p host.posN host.posBN host.posG hpid hnp_σ hp
    have hcond0' : s0.regs .bool [] topCond =
        some (Tile.scalar (decide ((swizzle nbm nbn G p).1 < ntp))) := by
      rw [hcond0, hNσ, hntp]
      congr 1; congr 1
      apply decide_eq_decide.mpr
      exact Int.ofNat_lt
    have hT_foot : (Segment.ofStmts (gridAgent rank p) (topStmts ntiles BN G N)).reads σ ⊆ R p := by
      rintro y ⟨q, hq, rfl⟩
      have hq' := (top_foot ntiles BN G N (σ.view (gridAgent rank p))).1 hq
      simp only [Set.mem_setOf_eq] at hq'
      have hqIn : Inputs a b sorted experts tiled ntiles q.1 := by simp [Inputs, hq']
      exact ⟨by rw [address_plain_gridAgent rank p (hInPlain _ hqIn)],
        by rw [address_plain_gridAgent rank p (hInPlain _ hqIn)]; exact hqIn⟩
    by_cases hrun : (swizzle nbm nbn G p).1 < ntp
    · have hcond_t : s0.regs .bool [] topCond = some (Tile.scalar Bool.true) := by
        rw [hcond0']; simp [hrun]
      have htile_σ : 0 ≤ tbl s0 tiled (swizzle nbm nbn G p).1 := by
        rw [tbl_congr hmem0, tbl_region (hm_σ _ (by simp [Inputs]))]
        exact hroute.tiled_nonneg _ hrun
      obtain ⟨s1, hpre_σ, -⟩ :=
        pre_run s0 a sorted experts tiled BM BN g.bk g.topk g.M N sam sak
          (swizzle nbm nbn G p).1 (swizzle nbm nbn G p).2 hpm0 hpn0 htile_σ g.posTopk host.posN
      obtain ⟨hR, hRd, hW, hNx⟩ := barrierCta_start_true a b c bar sorted experts tiled segS segE
        ntiles BM BN g.bk G g.topk g.M N g.K sam sak sbe sbk sbn scm scn rank p symm htop_σ hcond_t hpre_σ
      have hTP_reads : (Segment.ofStmts (gridAgent rank p) (topStmts ntiles BN G N ++
          preStmts a sorted experts tiled BM BN g.bk g.topk g.M N sam sak)).reads σ ⊆ R p := by
        rintro y ⟨q, hq, rfl⟩
        rw [stmtsFoot_append _ _ htop_σ] at hq
        rcases hq with hq | hq
        · have hq' := (top_foot ntiles BN G N (σ.view (gridAgent rank p))).1 hq
          simp only [Set.mem_setOf_eq] at hq'
          have hqIn : Inputs a b sorted experts tiled ntiles q.1 := by simp [Inputs, hq']
          exact ⟨by rw [address_plain_gridAgent rank p (hInPlain _ hqIn)],
            by rw [address_plain_gridAgent rank p (hInPlain _ hqIn)]; exact hqIn⟩
        · have hq' := (pre_foot a sorted experts tiled BM BN g.bk g.topk g.M N sam sak s0).1 hq
          simp only [Set.mem_setOf_eq] at hq'
          have hqIn : Inputs a b sorted experts tiled ntiles q.1 := by
            rcases hq' with h | h | h <;> simp [Inputs, h]
          exact ⟨by rw [address_plain_gridAgent rank p (hInPlain _ hqIn)],
            by rw [address_plain_gridAgent rank p (hInPlain _ hqIn)]; exact hqIn⟩
      have hTP_writes := ofStmts_top_pre_writes_empty (gridAgent rank p) a sorted experts tiled
        ntiles BM BN g.bk G g.topk g.M N sam sak σ
      -- Also run `topStmts` and `preStmts` on `σ₀`
      obtain ⟨s0_0, htop_0, hmem0_0, -, hpm0_0, hpn0_0, -⟩ :=
        top_run (σ₀.view (gridAgent rank p)) ntiles BN G N nbm p host.posN host.posBN host.posG rfl (hgrid p hp) hp
      have htile_0 : 0 ≤ tbl s0_0 tiled (swizzle nbm nbn G p).1 := by
        rw [tbl_congr hmem0_0, hT0]; exact hroute.tiled_nonneg _ hrun
      obtain ⟨s1_0, hpre_0, -⟩ :=
        pre_run s0_0 a sorted experts tiled BM BN g.bk g.topk g.M N sam sak
          (swizzle nbm nbn G p).1 (swizzle nbm nbn G p).2 hpm0_0 hpn0_0 htile_0 g.posTopk host.posN
      let σm := σ₀.setView (gridAgent rank p) s0_0
      let σ1 := σm.setView (gridAgent rank p) s1_0
      have hrun_m : (Segment.ofStmts (gridAgent rank p) (topStmts ntiles BN G N)).run σ₀ = some σm := by
        rw [Segment.ofStmts_run_view, htop_0]; rfl
      have hv_m : σm.view (gridAgent rank p) = s0_0 :=
        DistState.view_setView_after_stepStmts (c := gridCta rank p) rfl σ₀ _ htop_0
      have hrun_1 : (Segment.ofStmts (gridAgent rank p)
          (preStmts a sorted experts tiled BM BN g.bk g.topk g.M N sam sak)).run σm = some σ1 := by
        rw [Segment.ofStmts_run_view, hv_m, hpre_0]; rfl
      have hv_1 : σ1.view (gridAgent rank p) = s1_0 :=
        DistState.view_setView_after_stepStmts (c := gridCta rank p) rfl σm _ (by rw [hv_m]; exact hpre_0)
      have hrun_01 : (Segment.ofStmts (gridAgent rank p) (topStmts ntiles BN G N ++
          preStmts a sorted experts tiled BM BN g.bk g.topk g.M N sam sak)).run σ₀ =
          some (σ₀.setView (gridAgent rank p) s1_0) := by
        rw [Segment.ofStmts_run_view, stepStmts.append_some htop_0, hpre_0]; rfl
      have hrun_σ1 : (Segment.ofStmts (gridAgent rank p) (topStmts ntiles BN G N ++
          preStmts a sorted experts tiled BM BN g.bk g.topk g.M N sam sak)).run σ =
          some (σ.setView (gridAgent rank p) s1) := by
        rw [Segment.ofStmts_run_view, stepStmts.append_some htop_σ, hpre_σ]; rfl
      have hfs := Segment.ofStmts_footprintSound (gridCta rank p) (topStmts ntiles BN G N ++
        preStmts a sorted experts tiled BM BN g.bk g.topk g.M N sam sak)
      have hTP_reads0 : (Segment.ofStmts (gridAgent rank p) (topStmts ntiles BN G N ++
          preStmts a sorted experts tiled BM BN g.bk g.topk g.M N sam sak)).reads σ₀ ⊆ R p := by
        rintro y ⟨q, hq, rfl⟩
        rw [stmtsFoot_append _ _ htop_0] at hq
        rcases hq with hq | hq
        · have hq' := (top_foot ntiles BN G N (σ₀.view (gridAgent rank p))).1 hq
          simp only [Set.mem_setOf_eq] at hq'
          have hqIn : Inputs a b sorted experts tiled ntiles q.1 := by simp [Inputs, hq']
          exact ⟨by rw [address_plain_gridAgent rank p (hInPlain _ hqIn)],
            by rw [address_plain_gridAgent rank p (hInPlain _ hqIn)]; exact hqIn⟩
        · have hq' := (pre_foot a sorted experts tiled BM BN g.bk g.topk g.M N sam sak s0_0).1 hq
          simp only [Set.mem_setOf_eq] at hq'
          have hqIn : Inputs a b sorted experts tiled ntiles q.1 := by
            rcases hq' with h | h | h <;> simp [Inputs, h]
          exact ⟨by rw [address_plain_gridAgent rank p (hInPlain _ hqIn)],
            by rw [address_plain_gridAgent rank p (hInPlain _ hqIn)]; exact hqIn⟩
      have hdet := hfs.reads_determine σ₀ σ (fun y hy => hag y (hTP_reads0 hy)) hloc
      obtain ⟨σ'', hrun'', -, hloc''⟩ := hdet.2.2 _ hrun_01
      change (Segment.ofStmts (gridAgent rank p) _).run σ = some σ'' at hrun''
      rw [hrun_σ1] at hrun''
      cases Option.some.inj hrun''
      have hv_01 : (σ₀.setView (gridAgent rank p) s1_0).view (gridAgent rank p) = s1_0 :=
        DistState.view_setView_after_stepStmts (c := gridCta rank p) rfl σ₀ _ (by rw [stepStmts.append_some htop_0, hpre_0])
      have hloc_σ1 : DistState.SameLocal (gridAgent rank p) σ1 (σ₀.setView (gridAgent rank p) s1_0) := by
        unfold DistState.SameLocal; rw [hv_1, hv_01]
      refine ⟨by rw [hprog, hRd]; exact hTP_reads, by rw [hprog, hW]; exact hTP_writes, ?_⟩
      rw [if_pos hrun]
      refine ⟨σm, σ1, σ.setView (gridAgent rank p) s1, hrun_m, hrun_1,
        by rw [hprog, hR]; exact hrun_σ1, by rw [hprog]; exact hNx,
        sameLocal_trans hloc_σ1 hloc'', ?_, ?_⟩
      · intro y
        exact hfs.frame σ _ hrun_σ1 y (by change y ∉ (Segment.ofStmts (gridAgent rank p) _).writes σ; rw [hTP_writes]; simp)
      · intro q hne
        obtain ⟨h1, h2⟩ := gridAgent_not_within_ne hne.symm
        exact (hfs.confined σ _ hrun_σ1).2 (gridAgent rank q) h1 h2
    · have hcond_f : s0.regs .bool [] topCond = some (Tile.scalar Bool.false) := by
        rw [hcond0']; simp [hrun]
      obtain ⟨hR, hRd, hW, hNx⟩ := barrierCta_start_false a b c bar sorted experts tiled segS segE
        ntiles BM BN g.bk G g.topk g.M N g.K sam sak sbe sbk sbn scm scn rank p symm htop_σ hcond_f
      have hT_writes := ofStmts_top_writes_empty (gridAgent rank p) ntiles BN G N σ
      have hrun_σ0 : (Segment.ofStmts (gridAgent rank p) (topStmts ntiles BN G N)).run σ =
          some (σ.setView (gridAgent rank p) s0) := by
        rw [Segment.ofStmts_run_view, htop_σ]; rfl
      have hfs := Segment.ofStmts_footprintSound (gridCta rank p) (topStmts ntiles BN G N)
      refine ⟨by rw [hprog, hRd]; exact hT_foot, by rw [hprog, hW]; exact hT_writes, ?_⟩
      rw [if_neg hrun]
      refine ⟨σ.setView (gridAgent rank p) s0, by rw [hprog, hR]; exact hrun_σ0,
        by rw [hprog]; exact hNx, ?_, ?_⟩
      · intro y
        exact hfs.frame σ _ hrun_σ0 y (by change y ∉ (Segment.ofStmts (gridAgent rank p) _).writes σ; rw [hT_writes]; simp)
      · intro q hne
        obtain ⟨h1, h2⟩ := gridAgent_not_within_ne hne.symm
        exact (hfs.confined σ _ hrun_σ0).2 (gridAgent rank q) h1 h2
  -- Per-CTA stage 3 (`.post`) behavior when `pm p < ntp`, reusing `launch_cta` on `σ₀` directly!
  have hPostStage : ∀ p < gridSize, (swizzle nbm nbn G p).1 < ntp →
      ∀ σ σm σ1 : DistState,
        (Segment.ofStmts (gridAgent rank p) (topStmts ntiles BN G N)).run σ₀ = some σm →
        (Segment.ofStmts (gridAgent rank p) (preStmts a sorted experts tiled BM BN g.bk g.topk g.M N sam sak)).run σm = some σ1 →
        DistState.AgreesOn (R p) σ₀ σ →
        DistState.SameLocal (gridAgent rank p) σ1 σ →
        (∀ y ∈ W p, σ.cell y = σ₀.cell y) →
        let prog := l.program (gridAgent rank p)
        (prog.segment .post).reads σ ⊆ R p ∧ (prog.segment .post).writes σ ⊆ W p ∧
        ∃ σ', (prog.segment .post).run σ = some σ' ∧
          prog.next .post σ = .finish ∧
          (∀ y ∈ W p, σ'.cell y = E y) ∧
          (∀ y, y ∉ W p → σ'.cell y = σ.cell y) ∧
          (∀ q, q ≠ p → DistState.SameLocal (gridAgent rank q) σ σ') := by
    intro p hp hrun σ σm σ1 hrun_m hrun_1 hag hloc hWp_eq prog
    have hprog : prog = barrierCtaProgram a b c bar sorted experts tiled segS segE ntiles BM BN
        g.bk G g.topk g.M N g.K sam sak sbe sbk sbn scm scn rank p symm :=
      barrierLaunch_program_active a b c bar sorted experts tiled segS segE ntiles BM BN g.bk G
        g.topk g.M N g.K sam sak sbe sbk sbn scm scn rank gridSize symm reach w hp
    have hm_0 := hmemIn σ₀ p (fun _ _ => rfl)
    have hT0 : tbl (σ₀.view (gridAgent rank p)) tiled = tbl v₀ tiled := tbl_region (hm_0 _ (by simp [Inputs]))
    have hS0 : tbl (σ₀.view (gridAgent rank p)) sorted = tbl v₀ sorted := tbl_region (hm_0 _ (by simp [Inputs]))
    have hX0 : tbl (σ₀.view (gridAgent rank p)) experts = tbl v₀ experts := tbl_region (hm_0 _ (by simp [Inputs]))
    have hN0 : tbl (σ₀.view (gridAgent rank p)) ntiles = tbl v₀ ntiles := tbl_region (hm_0 _ (by simp [Inputs]))
    have hB0 : wOf (σ₀.view (gridAgent rank p)) b sbe sbk sbn = wOf v₀ b sbe sbk sbn := wOf_region (hm_0 _ (by simp [Inputs])) _ _ _
    have hA0 : bufOf (σ₀.view (gridAgent rank p)) a sam sak = bufOf v₀ a sam sak := bufOf_region (hm_0 _ (by simp [Inputs])) _ _
    have hntp0 : tbl (σ₀.view (gridAgent rank p)) ntiles 0 = ntp := by rw [hN0]; exact hntp
    have hroute0 : RoutingTables g.M BM ntp nbm (tbl (σ₀.view (gridAgent rank p)) tiled)
        (tbl (σ₀.view (gridAgent rank p)) sorted) (tbl (σ₀.view (gridAgent rank p)) experts) expertOf := by
      rw [hT0, hS0, hX0]; exact hroute
    -- Invoke `launch_cta` on `σ₀`
    obtain ⟨σm', h0', -, -, hrest⟩ := launch_cta σ₀ (gridCta rank p) g a b c sorted experts tiled
      ntiles BM BN G N sam sak sbe sbk sbn scm scn nbm p ntp x r expertOf host rfl (hgrid p hp) hp
      hntp0 hroute0 (by change Gathered g x r (bufOf (σ₀.view (gridAgent rank p)) a sam sak); rw [hA0]; exact hgather)
    change (Segment.ofStmts (gridAgent rank p) _).run σ₀ = some σm' at h0'
    rw [hrun_m] at h0'; cases Option.some.inj h0'
    obtain ⟨σ1', σ2, h1', h2', -, hst⟩ := hrest hrun
    change (Segment.ofStmts (gridAgent rank p) _).run σm = some σ1' at h1'
    rw [hrun_1] at h1'; cases Option.some.inj h1'
    change (Segment.ofStmts (gridAgent rank p) _).run σ1 = some σ2 at h2'
    -- `σ1` has the exact same cells as `σ₀` (top and pre write nothing)
    have hcell_m : ∀ y, σm.cell y = σ₀.cell y := fun y =>
      (Segment.ofStmts_footprintSound (gridCta rank p) _).frame σ₀ σm hrun_m y
        (by change y ∉ (Segment.ofStmts (gridAgent rank p) _).writes σ₀; rw [ofStmts_top_writes_empty]; simp)
    have hcell_1 : ∀ y, σ1.cell y = σ₀.cell y := fun y =>
      ((Segment.ofStmts_footprintSound (gridCta rank p) _).frame σm σ1 hrun_1 y
        (by change y ∉ (Segment.ofStmts (gridAgent rank p) _).writes σm; rw [ofStmts_pre_writes_empty]; simp)).trans (hcell_m y)
    -- Footprint of `postStmts` at `σ1` (⊆ `R p`, `⊆ W p`)
    have hpost_foot1 : (Segment.ofStmts (gridAgent rank p) (postStmts b c BM BN g.bk N g.K sak sbe sbk sbn scm scn)).reads σ1 ⊆ R p ∧
        (Segment.ofStmts (gridAgent rank p) (postStmts b c BM BN g.bk N g.K sak sbe sbk sbn scm scn)).writes σ1 ⊆ W p := by
      -- Obtain `s0`, `s1` from `hrun_m`, `hrun_1` and apply `post_run`
      rw [Segment.ofStmts_run_view, Option.map_eq_some_iff] at hrun_m
      obtain ⟨s0, htop0, rfl⟩ := hrun_m
      have hvm := DistState.view_setView_after_stepStmts (c := gridCta rank p) rfl σ₀ _ htop0
      rw [Segment.ofStmts_run_view, hvm, Option.map_eq_some_iff] at hrun_1
      obtain ⟨s1, hpre0, rfl⟩ := hrun_1
      have hv1 := DistState.view_setView_after_stepStmts (c := gridCta rank p) rfl (σ₀.setView (gridAgent rank p) s0) _ (by rw [hvm]; exact hpre0)
      obtain ⟨s0', htop0', hmem0', -, hpm0', hpn0', -⟩ :=
        top_run (σ₀.view (gridAgent rank p)) ntiles BN G N nbm p host.posN host.posBN host.posG rfl (hgrid p hp) hp
      rw [htop0] at htop0'; cases Option.some.inj htop0'
      have htile0 : 0 ≤ tbl s0 tiled (swizzle nbm nbn G p).1 := by
        rw [tbl_congr hmem0', hT0]; exact hroute.tiled_nonneg _ hrun
      obtain ⟨s1', hpre0', -, -, hfr1, hbe1, hok1, hbn1, htok1, htm1, aP, haPr1, haReg, haP1⟩ :=
        pre_run s0 a sorted experts tiled BM BN g.bk g.topk g.M N sam sak
          (swizzle nbm nbn G p).1 (swizzle nbm nbn G p).2 hpm0' hpn0' htile0 g.posTopk host.posN
      rw [hpre0] at hpre0'; cases Option.some.inj hpre0'
      have hbe : s1.regs .int [] "offs_be" =
          some (Tile.scalar (((tbl s0 experts (swizzle nbm nbn G p).1).toNat : Nat) : Int)) := by
        rw [hbe1, Int.toNat_of_nonneg (by rw [tbl_congr hmem0', hX0]; exact hroute.expert_nonneg _ hrun)]
      obtain ⟨-, -, -, -, hpR, hpW⟩ := post_run s1 a b c BM BN g.bk g.K N sam sak sbe sbk sbn scm scn
        (tbl s0 experts (swizzle nbm nbn G p).1).toNat (swizzle nbm nbn G p).2
        (fun i => ((tokTile s0 sorted tiled BM (swizzle nbm nbn G p).1).data (i, PUnit.unit)).toNat / g.topk)
        (fun j => ((swizzle nbm nbn G p).2 * BN + j.val) % N)
        (maskTile g.M (tokTile s0 sorted tiled BM (swizzle nbm nbn G p).1))
        (tokTile s0 sorted tiled BM (swizzle nbm nbn G p).1) aP hbe hok1 hbn1 haPr1
        (fun i k hi => haP1 i k ((maskTile_true _ i).mp hi).1) htm1 htok1
        ((hfr1 _ _ _ (by simp [preRegs])).trans hpn0') host.sizeBound g.posBk
      constructor
      · rintro y ⟨q, hq, rfl⟩
        rw [hv1] at hq
        have hqIn : Inputs a b sorted experts tiled ntiles q.1 := by
          rcases hpR q hq with h | ⟨idx, h⟩
          · simp [Inputs, h]
          · simp [Inputs, h, haReg]
        exact ⟨by rw [address_plain_gridAgent rank p (hInPlain _ hqIn)],
          by rw [address_plain_gridAgent rank p (hInPlain _ hqIn)]; exact hqIn⟩
      · rintro y ⟨q, hq, rfl⟩
        rw [hv1] at hq
        obtain ⟨i, j, hi, hj, hqeq⟩ := hpW q hq
        obtain ⟨h0, hM⟩ := (maskTile_true _ i).mp hi
        obtain ⟨t, ht⟩ := Int.eq_ofNat_of_zero_le h0
        have htM : t < g.M := by rw [ht] at hM; exact Int.ofNat_lt.mp hM
        rw [hqeq, address_plain_gridAgent rank p pc_plain]
        refine ⟨rfl, rfl, hrun, i.val, i.isLt, j.val, j.isLt, t, htM, ?_, hj, ?_⟩
        · rw [← hT0, ← hS0, ← tbl_congr hmem0']; exact ht
        · simp only [cOff, ht]; exact toNat_eq (by push_cast; ring)
    -- Transfer from `σ1` to `σ` via `Segment.ofStmts_footprintSound.reads_determine`!
    have hfs := Segment.ofStmts_footprintSound (gridCta rank p)
      (postStmts b c BM BN g.bk N g.K sak sbe sbk sbn scm scn)
    have hag1 : DistState.AgreesOn ((Segment.ofStmts (gridAgent rank p)
        (postStmts b c BM BN g.bk N g.K sak sbe sbk sbn scm scn)).reads σ1) σ1 σ := fun y hy =>
      (hcell_1 y).trans (hag y (hpost_foot1.1 hy))
    have hdet := hfs.reads_determine σ1 σ hag1 hloc
    obtain ⟨σ', hrun', hAgW, -⟩ := hdet.2.2 σ2 h2'
    change (Segment.ofStmts (gridAgent rank p) _).run σ = some σ' at hrun'
    have hstep_post : ∃ v2, stepStmts (postStmts b c BM BN g.bk N g.K sak sbe sbk sbn scm scn) (σ.view (gridAgent rank p)) = some v2 := by
      rw [Segment.ofStmts_run_view, Option.map_eq_some_iff] at hrun'
      obtain ⟨v2, hv2, -⟩ := hrun'
      exact ⟨v2, hv2⟩
    obtain ⟨v2, hv2⟩ := hstep_post
    obtain ⟨hR, hRd, hW, hNx⟩ := barrierCta_post_some a b c bar sorted experts tiled segS segE
      ntiles BM BN g.bk G g.topk g.M N g.K sam sak sbe sbk sbn scm scn rank p symm hv2
    have hReads_eq : (Segment.ofStmts (gridAgent rank p) _).reads σ = (Segment.ofStmts (gridAgent rank p) _).reads σ1 := hdet.1
    have hWrites_eq : (Segment.ofStmts (gridAgent rank p) _).writes σ = (Segment.ofStmts (gridAgent rank p) _).writes σ1 := hdet.2.1
    refine ⟨by rw [hprog, hRd, hReads_eq]; exact hpost_foot1.1,
            by rw [hprog, hW, hWrites_eq]; exact hpost_foot1.2,
            σ', by rw [hprog, hR]; exact hrun', by rw [hprog]; exact hNx, ?_, ?_, ?_⟩
    · intro y hyW
      -- First prove `σ2.cell y = E y` from `hst` (from `launch_cta`)
      have hσ2_E : σ2.cell y = E y := by
        rcases y with ⟨sp, rg, o⟩
        obtain ⟨hsp, hrg, hstW⟩ := hyW
        simp only at hsp hrg hstW
        subst hsp
        rw [hrg]
        obtain ⟨_, i, hi, j, hj, t, ht, hs, hcol, rfl⟩ := hstW
        rw [← hT0, ← hS0] at hs
        have hlane := hst ⟨i, hi⟩ ⟨j, hj⟩ ⟨t, ht⟩ hs hcol
        have hB0' : wOf (σ₀.view (Agent.cta (gridCta rank p))) b sbe sbk sbn = wOf v₀ b sbe sbk sbn := hB0
        rw [hB0'] at hlane
        rw [← view_mem_plain σ2 rank p pc_plain]
        exact hlane.trans (expectedCell_eq g x r _ expertOf host.layout _ c ⟨t, ht⟩ hcol).symm
      by_cases hyInW1 : y ∈ (Segment.ofStmts (gridAgent rank p) (postStmts b c BM BN g.bk N g.K sak sbe sbk sbn scm scn)).writes σ1
      · exact (hAgW y hyInW1).symm.trans hσ2_E
      · have h1 := hfs.frame σ σ' hrun' y (by change y ∉ (Segment.ofStmts (gridAgent rank p) _).writes σ; rw [hWrites_eq]; exact hyInW1)
        have h2 := hfs.frame σ1 σ2 h2' y hyInW1
        rw [h1, hWp_eq y hyW, ← hcell_1 y, ← h2, hσ2_E]
    · intro y hyNotW
      exact hfs.frame σ σ' hrun' y (fun hy => hyNotW (hpost_foot1.2 (hWrites_eq ▸ hy)))
    · intro q hne
      obtain ⟨h1, h2⟩ := gridAgent_not_within_ne hne.symm
      exact (hfs.confined σ σ' hrun').2 (gridAgent rank q) h1 h2
  -- Main execution invariant over all reachable configurations of `barrierLaunch`
  let BarrierInv (s : Config BarrierPC) : Prop :=
    s.pending = [] ∧
    (∀ ag, (∀ p < gridSize, ag ≠ gridAgent rank p) → s.pc ag = none) ∧
    (∀ y, (∀ p < gridSize, y ∉ W p) → s.mem.cell y = σ₀.cell y) ∧
    (∀ p < gridSize,
      match s.pc (gridAgent rank p) with
      | some (.ready .start) =>
        DistState.SameLocal (gridAgent rank p) σ₀ s.mem ∧
        Counter.value l.initialCount s.trace (.phase (gridCta rank p) 0) = 0 ∧
        ∀ y ∈ W p, s.mem.cell y = σ₀.cell y
      | some (.waiting h t k) =>
        (swizzle nbm nbn G p).1 < ntp ∧
        (∃ σm σ1,
          (Segment.ofStmts (gridAgent rank p) (topStmts ntiles BN G N)).run σ₀ = some σm ∧
          (Segment.ofStmts (gridAgent rank p) (preStmts a sorted experts tiled BM BN g.bk g.topk g.M N sam sak)).run σm = some σ1 ∧
          DistState.SameLocal (gridAgent rank p) σ1 s.mem) ∧
        (∀ y ∈ W p, s.mem.cell y = σ₀.cell y) ∧
        ((h = arriveEmission rank p ∧ t = [] ∧ (∀ vs, k vs = .barrierWait) ∧
            Counter.value l.initialCount s.trace (.phase (gridCta rank p) 0) = 0) ∨
         (h = waitEmission rank p ∧ t = [] ∧ (∀ vs, k vs = .post) ∧
            Counter.value l.initialCount s.trace (.phase (gridCta rank p) 0) = 1))
      | some (.ready .barrierWait) =>
        (swizzle nbm nbn G p).1 < ntp ∧
        (∃ σm σ1,
          (Segment.ofStmts (gridAgent rank p) (topStmts ntiles BN G N)).run σ₀ = some σm ∧
          (Segment.ofStmts (gridAgent rank p) (preStmts a sorted experts tiled BM BN g.bk g.topk g.M N sam sak)).run σm = some σ1 ∧
          DistState.SameLocal (gridAgent rank p) σ1 s.mem) ∧
        Counter.value l.initialCount s.trace (.phase (gridCta rank p) 0) = 1 ∧
        ∀ y ∈ W p, s.mem.cell y = σ₀.cell y
      | some (.ready .post) =>
        (swizzle nbm nbn G p).1 < ntp ∧
        (∃ σm σ1,
          (Segment.ofStmts (gridAgent rank p) (topStmts ntiles BN G N)).run σ₀ = some σm ∧
          (Segment.ofStmts (gridAgent rank p) (preStmts a sorted experts tiled BM BN g.bk g.topk g.M N sam sak)).run σm = some σ1 ∧
          DistState.SameLocal (gridAgent rank p) σ1 s.mem) ∧
        Counter.value l.initialCount s.trace (.phase (gridCta rank p) 0) = 1 ∧
        ∀ y ∈ W p, s.mem.cell y = σ₀.cell y
      | none => ∀ y ∈ W p, s.mem.cell y = E y) ∧
    (∀ ox ∈ s.history,
      (∃ p < gridSize, ∃ rs ws, ox = .segment (gridAgent rank p) rs ws ∧ rs ⊆ R p ∧ ws ⊆ W p) ∨
      (∃ p < gridSize, ∃ e, ox = .issued (gridAgent rank p) e ∧ e.event.accesses = [])) ∧
    (∀ ev ∈ s.trace, ∀ tr, ev.2 ≠ .initiate tr)
  have hInv_init : BarrierInv (l.initial σ₀) := by
    refine ⟨rfl, ?_, fun _ _ => rfl, ?_, by simp [Launch.initial], by simp [Launch.initial, Machine.trace]⟩
    · intro ag hag
      cases ag with
      | rank _ | group _ _ | thread _ _ _ => rfl
      | cta cta =>
        rcases cta with ⟨r', pids⟩
        cases pids with
        | nil => rfl
        | cons p rest =>
          cases rest with
          | cons _ _ => rfl
          | nil =>
            by_cases h : r' = rank ∧ p < gridSize
            · obtain ⟨rfl, hp⟩ := h; exact absurd rfl (hag p hp)
            · change Option.map Dist.Cursor.ready (if r' = rank ∧ p < gridSize then some BarrierPC.start else none) = none
              rw [if_neg h]; rfl
    · intro p hp
      have hpc0 : (l.initial σ₀).pc (gridAgent rank p) = some (.ready .start) := by
        change Option.map Dist.Cursor.ready (if rank = rank ∧ p < gridSize then some BarrierPC.start else none) = _
        rw [if_pos ⟨rfl, hp⟩]; rfl
      rw [hpc0]
      exact ⟨sameLocal_refl _ _, rfl, fun _ _ => rfl⟩
  have hInv_agreesR : ∀ {s}, BarrierInv s → ∀ p < gridSize, DistState.AgreesOn (R p) σ₀ s.mem := by
    intro s hinv p hp y hy
    exact (hinv.2.2.1 y (fun q hq hyW => hDisjWR q hq p hp y hyW hy)).symm
  have hInv_step : ∀ {s u ch}, BarrierInv s → step l s ch u → BarrierInv u := by
    intro s u ch hinv hst
    obtain ⟨hpending, hidle, hext, hpc, hhist, hnoinit⟩ := hinv
    cases hst with
    | deliver outstanding => rw [hpending] at outstanding; simp at outstanding
    | @segment ag pc seg mem atPC code owner access success =>
      have hactive : ∃ p < gridSize, ag = gridAgent rank p := by
        by_contra hnot; push Not at hnot; rw [hidle ag hnot] at atPC; cases atPC
      obtain ⟨p, hp, rfl⟩ := hactive
      have htr : ∀ (m : DistState) (rs ws : Set Addr) (p' : List Outstanding),
          Machine.trace ⟨m, s.history ++ [.segment (gridAgent rank p) rs ws], p'⟩ = s.trace := fun _ _ _ _ => by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?]
      have hpc_p := hpc p hp
      rw [atPC] at hpc_p
      have hag_p : DistState.AgreesOn (R p) σ₀ s.mem :=
        hInv_agreesR ⟨hpending, hidle, hext, hpc, hhist, hnoinit⟩ p hp
      cases pc with
      | start =>
        obtain ⟨hloc_p, hctr_p, hWp_p⟩ := hpc_p
        obtain ⟨hRd_sub, hW_emp, hbranch⟩ := hStartStage p hp s.mem hag_p hloc_p
        rw [code] at success ⊢
        have hW_sub : ((l.program (gridAgent rank p)).segment .start).writes s.mem ⊆ W p := by
          rw [hW_emp]; exact Set.empty_subset _
        by_cases hrun : (swizzle nbm nbn G p).1 < ntp
        · rw [if_pos hrun] at hbranch
          obtain ⟨σm, σ1, σ', hrm, hr1, hrun', hnx', hloc', hcells', hother'⟩ := hbranch
          rw [hrun'] at success; cases Option.some.inj success
          refine ⟨hpending, ?_, ?_, ?_, ?_, ?_⟩
          · intro ag' hag'; simp [Function.update_of_ne (hag' p hp), hidle ag' hag']
          · intro y hy; rw [hcells' y]; exact hext y hy
          · intro q hq
            simp only [htr]
            by_cases hqp : q = p
            · subst hqp
              rw [Function.update_self, hnx']; dsimp only [Next.cursor]
              exact ⟨hrun, ⟨σm, σ1, hrm, hr1, hloc'⟩, fun y hy => (hcells' y).trans (hWp_p y hy),
                Or.inl ⟨rfl, rfl, fun _ => rfl, hctr_p⟩⟩
            · have hne : gridAgent rank q ≠ gridAgent rank p := fun h => hqp ((gridAgent_eq_iff ..).mp h).2
              simp only [Function.update_of_ne hne]
              have hpc_q := hpc q hq
              have hloc_q := hother' q hqp
              cases hpcq : s.pc (gridAgent rank q) with
              | none =>
                rw [hpcq] at hpc_q; intro y hy; rw [hcells' y]; exact hpc_q y hy
              | some cur =>
                rw [hpcq] at hpc_q
                cases cur with
                | ready pcq =>
                  cases pcq
                  · exact ⟨sameLocal_trans hpc_q.1 hloc_q, hpc_q.2.1, fun y hy => (hcells' y).trans (hpc_q.2.2 y hy)⟩
                  · obtain ⟨hrq, ⟨σmq, σ1q, hrmq, hr1q, hlocq⟩, hctrq, hWq⟩ := hpc_q
                    exact ⟨hrq, ⟨σmq, σ1q, hrmq, hr1q, sameLocal_trans hlocq hloc_q⟩, hctrq, fun y hy => (hcells' y).trans (hWq y hy)⟩
                  · obtain ⟨hrq, ⟨σmq, σ1q, hrmq, hr1q, hlocq⟩, hctrq, hWq⟩ := hpc_q
                    exact ⟨hrq, ⟨σmq, σ1q, hrmq, hr1q, sameLocal_trans hlocq hloc_q⟩, hctrq, fun y hy => (hcells' y).trans (hWq y hy)⟩
                | waiting h' t' k' =>
                  obtain ⟨hrq, ⟨σmq, σ1q, hrmq, hr1q, hlocq⟩, hWq, hbrq⟩ := hpc_q
                  exact ⟨hrq, ⟨σmq, σ1q, hrmq, hr1q, sameLocal_trans hlocq hloc_q⟩,
                    fun y hy => (hcells' y).trans (hWq y hy), hbrq⟩
          · intro ox hox
            simp only [List.mem_append, List.mem_singleton] at hox
            rcases hox with hox | rfl
            · exact hhist ox hox
            · exact Or.inl ⟨p, hp, _, _, rfl, hRd_sub, hW_sub⟩
          · simp only [htr]; exact hnoinit
        · rw [if_neg hrun] at hbranch
          obtain ⟨σ', hrun', hnx', hcells', hother'⟩ := hbranch
          rw [hrun'] at success; cases Option.some.inj success
          refine ⟨hpending, ?_, ?_, ?_, ?_, ?_⟩
          · intro ag' hag'; simp [Function.update_of_ne (hag' p hp), hidle ag' hag']
          · intro y hy; rw [hcells' y]; exact hext y hy
          · intro q hq
            simp only [htr]
            by_cases hqp : q = p
            · subst hqp
              simp only [Function.update_self, hnx', Next.cursor]
              intro y ⟨_, _, hrun', _⟩
              exact absurd hrun' hrun
            · have hne : gridAgent rank q ≠ gridAgent rank p := fun h => hqp ((gridAgent_eq_iff ..).mp h).2
              simp only [Function.update_of_ne hne]
              have hpc_q := hpc q hq
              have hloc_q := hother' q hqp
              cases hpcq : s.pc (gridAgent rank q) with
              | none => rw [hpcq] at hpc_q; intro y hy; rw [hcells' y]; exact hpc_q y hy
              | some cur =>
                rw [hpcq] at hpc_q
                cases cur with
                | ready pcq =>
                  cases pcq
                  · exact ⟨sameLocal_trans hpc_q.1 hloc_q, hpc_q.2.1, fun y hy => (hcells' y).trans (hpc_q.2.2 y hy)⟩
                  · obtain ⟨hrq, ⟨σmq, σ1q, hrmq, hr1q, hlocq⟩, hctrq, hWq⟩ := hpc_q
                    exact ⟨hrq, ⟨σmq, σ1q, hrmq, hr1q, sameLocal_trans hlocq hloc_q⟩, hctrq, fun y hy => (hcells' y).trans (hWq y hy)⟩
                  · obtain ⟨hrq, ⟨σmq, σ1q, hrmq, hr1q, hlocq⟩, hctrq, hWq⟩ := hpc_q
                    exact ⟨hrq, ⟨σmq, σ1q, hrmq, hr1q, sameLocal_trans hlocq hloc_q⟩, hctrq, fun y hy => (hcells' y).trans (hWq y hy)⟩
                | waiting h' t' k' =>
                  obtain ⟨hrq, ⟨σmq, σ1q, hrmq, hr1q, hlocq⟩, hWq, hbrq⟩ := hpc_q
                  exact ⟨hrq, ⟨σmq, σ1q, hrmq, hr1q, sameLocal_trans hlocq hloc_q⟩,
                    fun y hy => (hcells' y).trans (hWq y hy), hbrq⟩
          · intro ox hox
            simp only [List.mem_append, List.mem_singleton] at hox
            rcases hox with hox | rfl
            · exact hhist ox hox
            · exact Or.inl ⟨p, hp, _, _, rfl, hRd_sub, hW_sub⟩
          · simp only [htr]; exact hnoinit
      | barrierWait =>
        obtain ⟨hrun_p, ⟨σm, σ1, hrm, hr1, hloc_p⟩, hctr_p, hWp_p⟩ := hpc_p
        have hprog := barrierLaunch_program_active a b c bar sorted experts tiled segS segE ntiles
          BM BN g.bk G g.topk g.M N g.K sam sak sbe sbk sbn scm scn rank gridSize symm reach w hp
        obtain ⟨hR, hRd, hW, hNx⟩ := barrierCta_barrierWait a b c bar sorted experts tiled segS segE
          ntiles BM BN g.bk G g.topk g.M N g.K sam sak sbe sbk sbn scm scn rank p symm s.mem
        rw [code, hprog, hR] at success
        have hfs_nil := Segment.ofStmts_footprintSound (gridCta rank p) []
        have hcells' : ∀ y, mem.cell y = s.mem.cell y := fun y =>
          hfs_nil.frame s.mem mem success y (by change y ∉ (Segment.ofStmts (gridAgent rank p) []).writes s.mem; rw [ofStmts_nil_writes_empty]; simp)
        have hloc_self : DistState.SameLocal (gridAgent rank p) s.mem mem := by
          rw [Segment.ofStmts_run_view, stepStmts.nil] at success
          simp only [Option.map_some, Option.some.injEq] at success
          subst success
          have hv := DistState.view_setView_after_stepStmts (c := gridCta rank p) rfl s.mem _ (stepStmts.nil (s := s.mem.view (gridAgent rank p)))
          unfold DistState.SameLocal; rw [hv]
        have hother' : ∀ q, q ≠ p → DistState.SameLocal (gridAgent rank q) s.mem mem := fun q hne => by
          obtain ⟨h1, h2⟩ := gridAgent_not_within_ne hne.symm
          exact (hfs_nil.confined s.mem mem success).2 (gridAgent rank q) h1 h2
        refine ⟨hpending, ?_, ?_, ?_, ?_, ?_⟩
        · intro ag' hag'; simp [Function.update_of_ne (hag' p hp), hidle ag' hag']
        · intro y hy; rw [hcells' y]; exact hext y hy
        · intro q hq
          simp only [htr]
          by_cases hqp : q = p
          · subst hqp
            rw [Function.update_self]; dsimp only [l]; rw [hprog, hNx]; dsimp only [Next.cursor]
            exact ⟨hrun_p, ⟨σm, σ1, hrm, hr1, sameLocal_trans hloc_p hloc_self⟩,
              fun y hy => (hcells' y).trans (hWp_p y hy), Or.inr ⟨rfl, rfl, fun _ => rfl, hctr_p⟩⟩
          · have hne : gridAgent rank q ≠ gridAgent rank p := fun h => hqp ((gridAgent_eq_iff ..).mp h).2
            simp only [Function.update_of_ne hne]
            have hpc_q := hpc q hq
            have hloc_q := hother' q hqp
            cases hpcq : s.pc (gridAgent rank q) with
            | none => rw [hpcq] at hpc_q; intro y hy; rw [hcells' y]; exact hpc_q y hy
            | some cur =>
              rw [hpcq] at hpc_q
              cases cur with
              | ready pcq =>
                cases pcq
                · exact ⟨sameLocal_trans hpc_q.1 hloc_q, hpc_q.2.1, fun y hy => (hcells' y).trans (hpc_q.2.2 y hy)⟩
                · obtain ⟨hrq, ⟨σmq, σ1q, hrmq, hr1q, hlocq⟩, hctrq, hWq⟩ := hpc_q
                  exact ⟨hrq, ⟨σmq, σ1q, hrmq, hr1q, sameLocal_trans hlocq hloc_q⟩, hctrq, fun y hy => (hcells' y).trans (hWq y hy)⟩
                · obtain ⟨hrq, ⟨σmq, σ1q, hrmq, hr1q, hlocq⟩, hctrq, hWq⟩ := hpc_q
                  exact ⟨hrq, ⟨σmq, σ1q, hrmq, hr1q, sameLocal_trans hlocq hloc_q⟩, hctrq, fun y hy => (hcells' y).trans (hWq y hy)⟩
              | waiting h' t' k' =>
                obtain ⟨hrq, ⟨σmq, σ1q, hrmq, hr1q, hlocq⟩, hWq, hbrq⟩ := hpc_q
                exact ⟨hrq, ⟨σmq, σ1q, hrmq, hr1q, sameLocal_trans hlocq hloc_q⟩,
                  fun y hy => (hcells' y).trans (hWq y hy), hbrq⟩
        · intro ox hox
          simp only [List.mem_append, List.mem_singleton] at hox
          rcases hox with hox | rfl
          · exact hhist ox hox
          · refine Or.inl ⟨p, hp, _, _, rfl, ?_, ?_⟩
            · rw [code, hprog, hRd, ofStmts_nil_reads_empty]; exact Set.empty_subset _
            · rw [code, hprog, hW, ofStmts_nil_writes_empty]; exact Set.empty_subset _
        · simp only [htr]; exact hnoinit
      | post =>
        obtain ⟨hrun_p, ⟨σm, σ1, hrm, hr1, hloc_p⟩, hctr_p, hWp_p⟩ := hpc_p
        obtain ⟨hRd_sub, hW_sub, σ', hrun', hnx', hE', hFrame', hother'⟩ :=
          hPostStage p hp hrun_p s.mem σm σ1 hrm hr1 hag_p hloc_p hWp_p
        rw [code] at success ⊢
        rw [hrun'] at success
        rcases Option.some.inj success with rfl
        refine ⟨hpending, ?_, ?_, ?_, ?_, ?_⟩
        · intro ag' hag'; simp [Function.update_of_ne (hag' p hp), hidle ag' hag']
        · intro y hy; rw [hFrame' y (hy p hp)]; exact hext y hy
        · intro q hq
          simp only [htr]
          by_cases hqp : q = p
          · subst hqp
            simp only [Function.update_self, hnx', Next.cursor]
            exact hE'
          · have hne : gridAgent rank q ≠ gridAgent rank p := fun h => hqp ((gridAgent_eq_iff ..).mp h).2
            simp only [Function.update_of_ne hne]
            have hpc_q := hpc q hq
            have hloc_q := hother' q hqp
            have hcells_q : ∀ y ∈ W q, σ'.cell y = s.mem.cell y := fun y hy =>
              hFrame' y (fun hyp => hDisjWW q hq p hp hqp y hy hyp)
            cases hpcq : s.pc (gridAgent rank q) with
            | none => rw [hpcq] at hpc_q; intro y hy; rw [hcells_q y hy]; exact hpc_q y hy
            | some cur =>
              rw [hpcq] at hpc_q
              cases cur with
              | ready pcq =>
                cases pcq
                · exact ⟨sameLocal_trans hpc_q.1 hloc_q, hpc_q.2.1, fun y hy => (hcells_q y hy).trans (hpc_q.2.2 y hy)⟩
                · obtain ⟨hrq, ⟨σmq, σ1q, hrmq, hr1q, hlocq⟩, hctrq, hWq⟩ := hpc_q
                  exact ⟨hrq, ⟨σmq, σ1q, hrmq, hr1q, sameLocal_trans hlocq hloc_q⟩, hctrq, fun y hy => (hcells_q y hy).trans (hWq y hy)⟩
                · obtain ⟨hrq, ⟨σmq, σ1q, hrmq, hr1q, hlocq⟩, hctrq, hWq⟩ := hpc_q
                  exact ⟨hrq, ⟨σmq, σ1q, hrmq, hr1q, sameLocal_trans hlocq hloc_q⟩, hctrq, fun y hy => (hcells_q y hy).trans (hWq y hy)⟩
              | waiting h' t' k' =>
                obtain ⟨hrq, ⟨σmq, σ1q, hrmq, hr1q, hlocq⟩, hWq, hbrq⟩ := hpc_q
                exact ⟨hrq, ⟨σmq, σ1q, hrmq, hr1q, sameLocal_trans hlocq hloc_q⟩,
                  fun y hy => (hcells_q y hy).trans (hWq y hy), hbrq⟩
        · intro ox hox
          simp only [List.mem_append, List.mem_singleton] at hox
          rcases hox with hox | rfl
          · exact hhist ox hox
          · exact Or.inl ⟨p, hp, _, _, rfl, hRd_sub, hW_sub⟩
        · simp only [htr]; exact hnoinit
    | @fire ag h t k final values atPC owned events =>
      have hactive : ∃ p < gridSize, ag = gridAgent rank p := by
        by_contra hnot; push Not at hnot; rw [hidle ag hnot] at atPC; cases atPC
      obtain ⟨p, hp, rfl⟩ := hactive
      have hpc_p := hpc p hp
      rw [atPC] at hpc_p
      obtain ⟨hrun_p, hmid_p, hWp_p, hbr⟩ := hpc_p
      rcases hbr with ⟨rfl, rfl, hk, hctr_p⟩ | ⟨rfl, rfl, hk, hctr_p⟩
      · -- arriveEmission firing
        cases events with
        | cons _ _ _ fire rest =>
          cases rest
          cases fire with
          | bump _ _ _ _ =>
            have htr : ∀ m, Machine.trace ⟨m, s.history ++ [.issued (gridAgent rank p) (arriveEmission rank p)], s.pending⟩ =
                s.trace ++ [(gridAgent rank p, .bump ⟨.phase (gridCta rank p) 0, .add, 1, .atomic .cta .release⟩)] := fun m => by
              simp [Machine.trace, List.filterMap_append, Occurrence.event?, arriveEmission,
                ctaBarrierArriveEvent, SiteEvent.emission]
            refine ⟨hpending, ?_, hext, ?_, ?_, ?_⟩
            · intro ag' hag'; simp [Function.update_of_ne (hag' p hp), hidle ag' hag']
            · intro q hq
              simp only [htr]
              by_cases hqp : q = p
              · subst hqp
                simp only [Function.update_self, hk]
                refine ⟨hrun_p, hmid_p, ?_, hWp_p⟩
                rw [counter_value_append_one]; simp [Event.bump?, SignalOp.apply, hctr_p]
              · have hne : gridAgent rank q ≠ gridAgent rank p := fun h => hqp ((gridAgent_eq_iff ..).mp h).2
                simp only [Function.update_of_ne hne]
                have hctr_q : Counter.value l.initialCount
                    (s.trace ++ [(gridAgent rank p, .bump ⟨.phase (gridCta rank p) 0, .add, 1, .atomic .cta .release⟩)])
                    (.phase (gridCta rank q) 0) =
                    Counter.value l.initialCount s.trace (.phase (gridCta rank q) 0) := by
                  rw [counter_value_append_one]
                  have hne_c : Counter.phase (gridCta rank p) 0 ≠ Counter.phase (gridCta rank q) 0 := by
                    intro h; simp [gridCta] at h; exact hqp h.symm
                  simp [Event.bump?, hne_c]
                have hpc_q := hpc q hq
                cases hpcq : s.pc (gridAgent rank q) with
                | none => rw [hpcq] at hpc_q; exact hpc_q
                | some cur =>
                  rw [hpcq] at hpc_q
                  cases cur with
                  | ready pcq => cases pcq <;> simpa [hctr_q] using hpc_q
                  | waiting h' t' k' =>
                    obtain ⟨hrq, hmidq, hWq, hbrq⟩ := hpc_q
                    refine ⟨hrq, hmidq, hWq, ?_⟩
                    rcases hbrq with ⟨h1, h2, h3, h4⟩ | ⟨h1, h2, h3, h4⟩
                    · exact Or.inl ⟨h1, h2, h3, by rw [hctr_q]; exact h4⟩
                    · exact Or.inr ⟨h1, h2, h3, by rw [hctr_q]; exact h4⟩
            · intro ox hox
              simp only [List.mem_append, List.mem_singleton] at hox
              rcases hox with hox | rfl
              · exact hhist ox hox
              · exact Or.inr ⟨p, hp, arriveEmission rank p, rfl, rfl⟩
            · simp only [htr]
              intro ev hev tr
              simp only [List.mem_append, List.mem_singleton] at hev
              rcases hev with hev | rfl
              · exact hnoinit ev hev tr
              · intro h; cases h
      · -- waitEmission firing
        cases events with
        | cons _ _ _ fire rest =>
          cases rest
          cases fire with
          | wait _ _ _ _ _ _ _ _ =>
            have htr : Machine.trace ⟨s.mem, s.history ++ [.issued (gridAgent rank p) (waitEmission rank p)], s.pending⟩ =
                s.trace ++ [(gridAgent rank p, .wait (.phase (gridCta rank p) 0) .ge 1 (.atomic .cta .acquire))] := by
              simp [Machine.trace, List.filterMap_append, Occurrence.event?, waitEmission,
                ctaBarrierWaitEvent, SiteEvent.emission]
            have hctr_eq : ∀ ctr, Counter.value l.initialCount
                (s.trace ++ [(gridAgent rank p, .wait (.phase (gridCta rank p) 0) .ge 1 (.atomic .cta .acquire))]) ctr =
                Counter.value l.initialCount s.trace ctr := fun ctr => by
              rw [counter_value_append_one]; simp [Event.bump?]
            refine ⟨hpending, ?_, hext, ?_, ?_, ?_⟩
            · intro ag' hag'; simp [Function.update_of_ne (hag' p hp), hidle ag' hag']
            · intro q hq
              simp only [htr]
              by_cases hqp : q = p
              · subst hqp
                simp only [Function.update_self, hk]
                exact ⟨hrun_p, hmid_p, by rw [hctr_eq]; exact hctr_p, hWp_p⟩
              · have hne : gridAgent rank q ≠ gridAgent rank p := fun h => hqp ((gridAgent_eq_iff ..).mp h).2
                simp only [Function.update_of_ne hne]
                have hpc_q := hpc q hq
                cases hpcq : s.pc (gridAgent rank q) with
                | none => rw [hpcq] at hpc_q; exact hpc_q
                | some cur =>
                  rw [hpcq] at hpc_q
                  cases cur with
                  | ready pcq => cases pcq <;> simpa [hctr_eq] using hpc_q
                  | waiting h' t' k' =>
                    obtain ⟨hrq, hmidq, hWq, hbrq⟩ := hpc_q
                    refine ⟨hrq, hmidq, hWq, ?_⟩
                    rcases hbrq with ⟨h1, h2, h3, h4⟩ | ⟨h1, h2, h3, h4⟩
                    · exact Or.inl ⟨h1, h2, h3, by rw [hctr_eq]; exact h4⟩
                    · exact Or.inr ⟨h1, h2, h3, by rw [hctr_eq]; exact h4⟩
            · intro ox hox
              simp only [List.mem_append, List.mem_singleton] at hox
              rcases hox with hox | rfl
              · exact hhist ox hox
              · exact Or.inr ⟨p, hp, waitEmission rank p, rfl, rfl⟩
            · simp only [htr]
              intro ev hev tr
              simp only [List.mem_append, List.mem_singleton] at hev
              rcases hev with hev | rfl
              · exact hnoinit ev hev tr
              · intro h; cases h
  have hInv_run : ∀ {s t cs}, BarrierInv s → Run l s cs t → BarrierInv t := by
    intro s t cs hi hr
    induction hr with
    | nil => exact hi
    | cons st _ ih => exact ih (hInv_step hi st)
  -- Every active CTA in a `BarrierInv` state has an enabled step that decreases `cursorSteps`!
  have hEnabled : ∀ {s}, BarrierInv s → ∀ p < gridSize, ∀ cur,
      s.pc (gridAgent rank p) = some cur →
      ∃ s', step l s (.agent (gridAgent rank p)) s' ∧
        cursorSteps (s'.pc (gridAgent rank p)) < cursorSteps (s.pc (gridAgent rank p)) ∧
        ∀ q < gridSize, q ≠ p → s'.pc (gridAgent rank q) = s.pc (gridAgent rank q) := by
    intro s hinv p hp cur hpc_eq
    obtain ⟨hpending, hidle, hext, hpc, hhist, hnoinit⟩ := hinv
    have hpc_p := hpc p hp
    rw [hpc_eq] at hpc_p
    have hag_p := hInv_agreesR ⟨hpending, hidle, hext, hpc, hhist, hnoinit⟩ p hp
    have hprog := barrierLaunch_program_active a b c bar sorted experts tiled segS segE ntiles
      BM BN g.bk G g.topk g.M N g.K sam sak sbe sbk sbn scm scn rank gridSize symm reach w hp
    cases cur with
    | ready pc =>
      cases pc with
      | start =>
        obtain ⟨hRd_sub, hW_emp, hbranch⟩ := hStartStage p hp s.mem hag_p hpc_p.1
        have haccess : ∀ y ∈ ((l.program (gridAgent rank p)).segment .start).reads s.mem ∪
            ((l.program (gridAgent rank p)).segment .start).writes s.mem,
            AccessibleAt l.symm (gridAgent rank p) y ∧ ¬ InFlight s.trace y := fun y hy => by
          rw [hW_emp, Set.union_empty] at hy
          exact ⟨hAcc p hp y (Set.mem_union_left _ (hRd_sub hy)), inFlight_false_of_no_initiate hnoinit y⟩
        by_cases hrun : (swizzle nbm nbn G p).1 < ntp
        · rw [if_pos hrun] at hbranch
          obtain ⟨-, -, σ', -, -, hrun', hnx', -⟩ := hbranch
          refine ⟨_, step.segment hpc_eq rfl (by rw [hprog]; rfl) haccess hrun', ?_, ?_⟩
          · simp [hpc_eq, hnx', Next.cursor, cursorSteps, arriveEmission, ctaBarrierArriveEvent,
              SiteEvent.emission, Event.bump?]
          · intro q _ hqp
            exact Function.update_of_ne (fun h => hqp ((gridAgent_eq_iff ..).mp h).2) _ _
        · rw [if_neg hrun] at hbranch
          obtain ⟨σ', hrun', hnx', -⟩ := hbranch
          refine ⟨_, step.segment hpc_eq rfl (by rw [hprog]; rfl) haccess hrun', ?_, ?_⟩
          · simp [hpc_eq, hnx', Next.cursor, cursorSteps]
          · intro q _ hqp
            exact Function.update_of_ne (fun h => hqp ((gridAgent_eq_iff ..).mp h).2) _ _
      | barrierWait =>
        obtain ⟨hR, hRd, hW, hNx⟩ := barrierCta_barrierWait a b c bar sorted experts tiled segS segE
          ntiles BM BN g.bk G g.topk g.M N g.K sam sak sbe sbk sbn scm scn rank p symm s.mem
        have hrun' : ((l.program (gridAgent rank p)).segment .barrierWait).run s.mem =
            some (s.mem.setView (gridAgent rank p) (s.mem.view (gridAgent rank p))) := by
          rw [hprog, hR, Segment.ofStmts_run_view, stepStmts.nil]; rfl
        have haccess : ∀ y ∈ ((l.program (gridAgent rank p)).segment .barrierWait).reads s.mem ∪
            ((l.program (gridAgent rank p)).segment .barrierWait).writes s.mem,
            AccessibleAt l.symm (gridAgent rank p) y ∧ ¬ InFlight s.trace y := fun y hy => by
          rw [hprog, hRd, hW, ofStmts_nil_reads_empty, ofStmts_nil_writes_empty] at hy; simp at hy
        refine ⟨_, step.segment hpc_eq rfl (by rw [hprog]; rfl) haccess hrun', ?_, ?_⟩
        · dsimp only
          rw [Function.update_self, hpc_eq, hprog, hNx]
          simp [Next.cursor, cursorSteps, waitEmission, ctaBarrierWaitEvent, SiteEvent.emission, Event.bump?]
        · intro q _ hqp
          exact Function.update_of_ne (fun h => hqp ((gridAgent_eq_iff ..).mp h).2) _ _
      | post =>
        obtain ⟨hrun_p, ⟨σm, σ1, hrm, hr1, hloc_p⟩, -, hWp_p⟩ := hpc_p
        obtain ⟨hRd_sub, hW_sub, σ', hrun', hnx', -⟩ :=
          hPostStage p hp hrun_p s.mem σm σ1 hrm hr1 hag_p hloc_p hWp_p
        have haccess : ∀ y ∈ ((l.program (gridAgent rank p)).segment .post).reads s.mem ∪
            ((l.program (gridAgent rank p)).segment .post).writes s.mem,
            AccessibleAt l.symm (gridAgent rank p) y ∧ ¬ InFlight s.trace y := fun y hy => by
          refine ⟨hAcc p hp y ?_, inFlight_false_of_no_initiate hnoinit y⟩
          rcases hy with hy | hy
          · exact Set.mem_union_left _ (hRd_sub hy)
          · exact Set.mem_union_right _ (hW_sub hy)
        refine ⟨_, step.segment hpc_eq rfl (by rw [hprog]; rfl) haccess hrun', ?_, ?_⟩
        · simp [hpc_eq, hnx', Next.cursor, cursorSteps]
        · intro q _ hqp
          exact Function.update_of_ne (fun h => hqp ((gridAgent_eq_iff ..).mp h).2) _ _
    | waiting h t k =>
      obtain ⟨-, -, -, hbr⟩ := hpc_p
      rcases hbr with ⟨rfl, rfl, hk, hctr_p⟩ | ⟨rfl, rfl, hk, hctr_p⟩
      · -- fire arriveEmission
        have hfire : Fire l s.toMachine (arriveEmission rank p) s.mem s.pending none := by
          have hread : SignalOp.add = SignalOp.add →
              s.toMachine.count? l.initialCount (.phase (gridCta rank p) 0) = some 0 := fun _ => by
            simp [Machine.count?, hctr_p]
          exact Fire.bump (gridAgent rank p) ⟨.phase (gridCta rank p) 0, .add, 1, .atomic .cta .release⟩ 0 hread
        have hfg : FireGroup l (gridAgent rank p) s.toMachine [arriveEmission rank p]
            ⟨s.mem, s.history ++ [.issued (gridAgent rank p) (arriveEmission rank p)], s.pending⟩ [none] := by
          refine FireGroup.cons ?_ ?_ ?_ hfire (FireGroup.nil _)
          · intro _ _ _ h; cases h
          · intro _ _ _ h; cases h
          · rintro (⟨old, hold, _⟩ | ⟨_, old, hold, _⟩) <;> rw [hpending] at hold <;> cases hold
        refine ⟨_, step.fire hpc_eq (fun y hy => by simp at hy; subst hy; rfl) hfg, ?_, ?_⟩
        · simp [hpc_eq, hk, cursorSteps, arriveEmission, ctaBarrierArriveEvent, SiteEvent.emission, Event.bump?]
        · intro q _ hqp
          exact Function.update_of_ne (fun h => hqp ((gridAgent_eq_iff ..).mp h).2) _ _
      · -- fire waitEmission
        have hfire : Fire l s.toMachine (waitEmission rank p) s.mem s.pending none := by
          have hread : s.toMachine.count? l.initialCount (.phase (gridCta rank p) 0) = some 1 := by
            simp [Machine.count?, hctr_p]
          exact Fire.wait (gridAgent rank p) (.phase (gridCta rank p) 0) .ge 1 (.atomic .cta .acquire) 1 hread (Nat.le_refl 1)
        have hfg : FireGroup l (gridAgent rank p) s.toMachine [waitEmission rank p]
            ⟨s.mem, s.history ++ [.issued (gridAgent rank p) (waitEmission rank p)], s.pending⟩ [none] := by
          refine FireGroup.cons ?_ ?_ ?_ hfire (FireGroup.nil _)
          · intro _ _ _ h; cases h
          · intro _ _ _ h; cases h
          · rintro (⟨old, hold, _⟩ | ⟨_, old, hold, _⟩) <;> rw [hpending] at hold <;> cases hold
        refine ⟨_, step.fire hpc_eq (fun y hy => by simp at hy; subst hy; rfl) hfg, ?_, ?_⟩
        · simp [hpc_eq, hk, cursorSteps, waitEmission, ctaBarrierWaitEvent, SiteEvent.emission, Event.bump?]
        · intro q _ hqp
          exact Function.update_of_ne (fun h => hqp ((gridAgent_eq_iff ..).mp h).2) _ _
  -- 1. DRF
  have hDRF : DRF l σ₀ := by
    intro sched f hrun ⟨i, j, ox, oy, y, k1, k2, m1, m2, hij, hi, hj, hacc1, hacc2, hwr, _, hnohb⟩
    have hhist := (hInv_run hInv_init hrun).2.2.2.2.1
    have hmx := hhist ox (List.mem_of_getElem? hi)
    have hmy := hhist oy (List.mem_of_getElem? hj)
    rcases hmx with ⟨p1, hp1, rs1, ws1, rfl, hrs1, hws1⟩ | ⟨_, _, e1, rfl, he1⟩
    · rcases hmy with ⟨p2, hp2, rs2, ws2, rfl, hrs2, hws2⟩ | ⟨_, _, e2, rfl, he2⟩
      · by_cases hpq : p1 = p2
        · subst hpq
          exact hnohb (.single ⟨_, _, hi, hj, hij, Or.inl ⟨gridAgent rank p1, rfl, rfl⟩⟩)
        · cases k1 <;> cases m1 <;> simp only [Occurrence.access] at hacc1 <;>
          cases k2 <;> cases m2 <;> simp only [Occurrence.access] at hacc2 <;>
          simp only [AccessKind.writes, Bool.false_eq_true, or_self] at hwr
          · exact hDisjWR p2 hp2 p1 hp1 y (hws2 hacc2) (hrs1 hacc1)
          · exact hDisjWR p1 hp1 p2 hp2 y (hws1 hacc1) (hrs2 hacc2)
          · exact hDisjWW p1 hp1 p2 hp2 hpq y (hws1 hacc1) (hws2 hacc2)
      · simp only [Occurrence.access, he2] at hacc2; cases hacc2
    · simp only [Occurrence.access, he1] at hacc1; cases hacc1
  -- 2. Fault freedom
  have hNoFault : ∀ sched f, Run l (l.initial σ₀) sched f → ¬ Fault l f := by
    intro sched f hrun hfault
    have hinv := hInv_run hInv_init hrun
    rcases hfault with ⟨ag, cur, hpc_eq, hnostep, _⟩ | ⟨o, ho, _⟩
    · have hactive : ∃ p < gridSize, ag = gridAgent rank p := by
        by_contra hnot; push Not at hnot; rw [hinv.2.1 ag hnot] at hpc_eq; cases hpc_eq
      obtain ⟨p, hp, rfl⟩ := hactive
      obtain ⟨s', hst, -⟩ := hEnabled hinv p hp cur hpc_eq
      exact hnostep ⟨s', hst⟩
    · rw [hinv.1] at ho; cases ho
  -- 3. ImplementsAll
  have hImpl : ImplementsAll l σ₀ (fun f =>
      (∀ (t : Fin g.M) (n : Nat), n < N → f.mem.cell ⟨.global rank, c, t.val * scm + n * scn⟩ =
        MemCell.of .fp16 (some (expected g x r (wOf v₀ b sbe sbk sbn) expertOf t n))) ∧
      (∀ y : Addr, (∀ (t : Fin g.M) (n : Nat), n < N → y ≠ ⟨.global rank, c, t.val * scm + n * scn⟩) →
        f.mem.cell y = σ₀.cell y)) := by
    refine ⟨⟨hSound, hDRF, hNoFault⟩, fun sched f hrun hdone => ?_⟩
    have hinv := hInv_run hInv_init hrun
    refine ⟨fun t n hn => ?_, fun y hy => hinv.2.2.1 y (fun p _ hyW => ?_)⟩
    · obtain ⟨pid, hpid, -⟩ := grid_cell_unique (scm := scm) (scn := scn) hroute host.layout
        host.posBN host.posG t.isLt hn
      have hpc_pid := hinv.2.2.2.1 pid.val pid.isLt
      rw [hdone.1 (gridAgent rank pid.val)] at hpc_pid
      have hmem : (⟨.global rank, c, t.val * scm + n * scn⟩ : Addr) ∈ W pid.val := ⟨rfl, rfl, hpid⟩
      rw [hpc_pid _ hmem]
      exact expectedCell_eq g x r _ expertOf host.layout _ c t hn
    · obtain ⟨hsp, hrg, -, i, hi, j, hj, t, ht, hs, hcol, ho⟩ := hyW
      apply hy ⟨t, ht⟩ _ hcol
      rcases y with ⟨sp, rg, o⟩
      simp only at hsp hrg ho
      subst hsp hrg ho
      rfl
  -- 4. CanCompleteFromEveryPrefix
  have hCanComplete : CanCompleteFromEveryPrefix l σ₀ := by
    have hDrain : ∀ (n : Nat) (s : Config BarrierPC), BarrierInv s →
        (∑ q ∈ Finset.range gridSize, cursorSteps (s.pc (gridAgent rank q))) ≤ n →
        ∃ rest g', Run l s rest g' ∧ Complete g' := by
      intro n
      induction n with
      | zero =>
        intro s hinv hle
        have hzero : ∀ q < gridSize, cursorSteps (s.pc (gridAgent rank q)) = 0 := fun q hq => by
          have h1 := Finset.single_le_sum (f := fun i => cursorSteps (s.pc (gridAgent rank i)))
            (fun _ _ => Nat.zero_le _) (Finset.mem_range.mpr hq)
          exact Nat.eq_zero_of_le_zero (Nat.le_trans h1 hle)
        refine ⟨[], s, Run.nil s, ⟨?_, fun o ho => by rw [hinv.1] at ho; cases ho⟩⟩
        intro ag
        by_cases hact : ∃ p < gridSize, ag = gridAgent rank p
        · obtain ⟨p, hp, rfl⟩ := hact
          have hz := hzero p hp
          cases hpc_eq : s.pc (gridAgent rank p) with
          | none => rfl
          | some cur =>
            rw [hpc_eq] at hz
            cases cur with
            | ready pc => cases pc <;> simp [cursorSteps] at hz
            | waiting h t k => simp only [cursorSteps] at hz; split_ifs at hz
        · push Not at hact; exact hinv.2.1 ag hact
      | succ n ih =>
        intro s hinv hle
        by_cases hall : ∀ q < gridSize, s.pc (gridAgent rank q) = none
        · refine ⟨[], s, Run.nil s, ⟨?_, fun o ho => by rw [hinv.1] at ho; cases ho⟩⟩
          intro ag
          by_cases hact : ∃ p < gridSize, ag = gridAgent rank p
          · obtain ⟨p, hp, rfl⟩ := hact; exact hall p hp
          · push Not at hact; exact hinv.2.1 ag hact
        · push Not at hall
          obtain ⟨p, hp, hne⟩ := hall
          cases hpc_eq : s.pc (gridAgent rank p) with
          | none => exact absurd hpc_eq hne
          | some cur =>
            obtain ⟨s', hst, hlt, hother⟩ := hEnabled hinv p hp cur hpc_eq
            have hsum_lt := sum_range_update_lt hp
              (fun q => cursorSteps (s.pc (gridAgent rank q)))
              (fun q => cursorSteps (s'.pc (gridAgent rank q)))
              (fun q hq hqp => congrArg cursorSteps (hother q hq hqp)) hlt
            obtain ⟨rest, g', hrest, hdone⟩ := ih s' (hInv_step hinv hst) (Nat.le_of_lt_succ (Nat.lt_of_lt_of_le hsum_lt hle))
            exact ⟨.agent (gridAgent rank p) :: rest, g', Run.cons hst hrest, hdone⟩
    intro sched f hrun
    exact hDrain _ f (hInv_run hInv_init hrun) (Nat.le_refl _)
  -- 5. Completes
  have hCompletes : Completes l σ₀ := by
    obtain ⟨sched, final, hrun, hdone⟩ := hCanComplete [] (l.initial σ₀) (Run.nil _)
    exact ⟨sched, final, hrun, hdone, hDRF sched final hrun⟩
  exact ⟨hSound, hDRF, hNoFault, hImpl, hCanComplete, hCompletes⟩

#axiomsClean consumer_barrier_launch

/--
info: Trust assumptions used by consumer_barrier_launch:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in
#print_trust_assumptions consumer_barrier_launch

/-! ## Correspondence with the signed `consumer_launch` -/

-- `gsrc` is the opaque A20 registration; as for `consumer_launch`, the proof does not use it.
set_option linter.unusedVariables false in
/-- **Correspondence theorem (`barrierLaunch` vs. signed `consumerLaunch`):** Under the exact
same premises as `consumer_launch`, the frontend launch `barrierLaunch` (which cuts at
`__syncthreads()`) and the signed `consumerLaunch` (which erases the barrier site) both satisfy
the full 6-part distributed judgment (`SoundLaunch`, `DRF`, `¬ Fault`, `ImplementsAll`,
`CanCompleteFromEveryPrefix`, `Completes`), and every complete run of `barrierLaunch` agrees
cell-for-cell at every `y : Addr` with every complete run of `consumerLaunch`. -/
theorem consumer_barrier_corresponds_to_consumer_launch (σ₀ : DistState) (rank : Rank) (g : Shape)
    (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN G N sam sak sbe sbk sbn scm scn nbm ntp : Nat)
    (x : RankTensor g.w (Fin g.rows × Fin g.K)) (r : Fin g.w) (expertOf : Nat → Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (host : HostLaunch g BN G N scm scn) (bufs : LaunchBuffers a b c sorted experts tiled ntiles)
    (hgrid : ∀ p < nbm * ((N + BN - 1) / BN),
      (σ₀.view (gridAgent rank p)).numPids 0 = nbm * ((N + BN - 1) / BN))
    (hntp : tbl (σ₀.view (gridAgent rank 0)) ntiles 0 = ntp)
    (hroute : RoutingTables g.M BM ntp nbm (tbl (σ₀.view (gridAgent rank 0)) tiled)
      (tbl (σ₀.view (gridAgent rank 0)) sorted) (tbl (σ₀.view (gridAgent rank 0)) experts) expertOf)
    (hgather : Gathered g x r (bufOf (σ₀.view (gridAgent rank 0)) a sam sak))
    (gsrc : Assumption.d6_fixed_allgather_gathered) :
    let lB := barrierLaunch a b c bar sorted experts tiled segS segE ntiles BM BN g.bk G g.topk g.M
      N g.K sam sak sbe sbk sbn scm scn rank (nbm * ((N + BN - 1) / BN)) symm reach w
    let lC := consumerLaunch a b c sorted experts tiled ntiles BM BN g.bk G g.topk g.M N g.K sam sak
      sbe sbk sbn scm scn rank (nbm * ((N + BN - 1) / BN)) symm reach w
    (SoundLaunch lB ∧ DRF lB σ₀ ∧ (∀ sched f, Run lB (lB.initial σ₀) sched f → ¬ Fault lB f) ∧
      CanCompleteFromEveryPrefix lB σ₀ ∧ Completes lB σ₀) ∧
    (∀ schedB fB, Run lB (lB.initial σ₀) schedB fB → Complete fB →
      ∀ schedC fC, Run lC (lC.initial σ₀) schedC fC → Complete fC →
        ∀ y : Addr, fB.mem.cell y = fC.mem.cell y) := by
  intro lB lC
  obtain ⟨hSB, hDB, hFB, hIB, hCB, hCompB⟩ := consumer_barrier_launch σ₀ rank g a b c bar sorted
    experts tiled segS segE ntiles BM BN G N sam sak sbe sbk sbn scm scn nbm ntp x r expertOf
    symm reach w host bufs hgrid hntp hroute hgather gsrc
  obtain ⟨-, -, -, hIC, -, -⟩ := consumer_launch σ₀ rank g a b c sorted experts tiled ntiles BM BN
    G N sam sak sbe sbk sbn scm scn nbm ntp x r expertOf symm reach w host bufs hgrid hntp hroute
    hgather gsrc
  refine ⟨⟨hSB, hDB, hFB, hCB, hCompB⟩, fun schedB fB hrunB hdoneB schedC fC hrunC hdoneC y => ?_⟩
  obtain ⟨hOutB, hFrameB⟩ := hIB.2 schedB fB hrunB hdoneB
  obtain ⟨hOutC, hFrameC⟩ := hIC.2 schedC fC hrunC hdoneC
  by_cases hy : ∃ (t : Fin g.M) (n : Nat), n < N ∧ y = ⟨.global rank, c, t.val * scm + n * scn⟩
  · obtain ⟨t, n, hn, rfl⟩ := hy
    rw [hOutB t n hn, hOutC t n hn]
  · push Not at hy
    rw [hFrameB y hy, hFrameC y hy]

#axiomsClean consumer_barrier_corresponds_to_consumer_launch

/--
info: Trust assumptions used by consumer_barrier_corresponds_to_consumer_launch:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in
#print_trust_assumptions consumer_barrier_corresponds_to_consumer_launch

/-! ## Exact 1-to-1 lockstep bisimulation with `rawFrontendLaunch : Launch Cursor` -/

/-- Lift a `BarrierPC` cursor to the raw frontend `Cursor` for agent `ag`. -/
def liftDistCursor (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn : Nat)
    (ag : Agent) : Option (Dist.Cursor BarrierPC) → Option (Dist.Cursor Cursor)
  | none => none
  | some (.ready pc) =>
    match ag with
    | .cta ⟨r, [p]⟩ =>
      some (.ready (barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
        M N K sam sak sbe sbk sbn scm scn r p pc))
    | _ => none
  | some (.waiting h t k) =>
    match ag with
    | .cta ⟨r, [p]⟩ =>
      some (.waiting h t (fun vs => barrierCursor a b c bar sorted experts tiled segS segE ntiles
        BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn r p (k vs)))
    | _ => none

/-- Lift a `Config BarrierPC` to a `Config Cursor` preserving `mem`, `history`, and `pending`. -/
def liftConfig (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn : Nat)
    (s : Config BarrierPC) : Config Cursor :=
  { s.toMachine with
    pc := fun ag => liftDistCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
      M N K sam sak sbe sbk sbn scm scn ag (s.pc ag) }

private theorem liftDistCursor_none (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn : Nat) (ag : Agent) :
    liftDistCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak
      sbe sbk sbn scm scn ag none = none := rfl

private theorem liftDistCursor_ready (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p : Nat) (pc : BarrierPC) :
    liftDistCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak
      sbe sbk sbn scm scn (gridAgent rank p) (some (.ready pc)) =
      some (.ready (barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
        M N K sam sak sbe sbk sbn scm scn rank p pc)) := rfl

private theorem liftDistCursor_waiting (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p : Nat)
    (h : Emission) (t : List Emission) (k : List (Option MemCell) → BarrierPC) :
    liftDistCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak
      sbe sbk sbn scm scn (gridAgent rank p) (some (.waiting h t k)) =
      some (.waiting h t (fun vs => barrierCursor a b c bar sorted experts tiled segS segE ntiles
        BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p (k vs))) := rfl

private theorem run_append {P : Type} {l : Launch P} {s t u : Config P} {cs1 cs2 : Schedule}
    (h1 : Run l s cs1 t) (h2 : Run l t cs2 u) : Run l s (cs1 ++ cs2) u := by
  induction h1 with
  | nil => exact h2
  | cons st _ ih => exact .cons st (ih h2)

private theorem fire_launch_equiv {P Q : Type} {l1 : Launch P} {l2 : Launch Q}
    (hinit : l1.initialCount = l2.initialCount) (hcells : l1.cells = l2.cells)
    {s : Machine} {e : Emission} {m : DistState} {pend : List Outstanding} {v : Option MemCell} :
    Fire l1 s e m pend v ↔ Fire l2 s e m pend v := by
  constructor
  · intro h; cases h with
    | load a p m => exact .load a p m
    | store a p m v => rw [hcells]; exact .store a p m v
    | update a p m f => rw [hcells]; exact .update a p m f
    | fence a m => exact .fence a m
    | wait a c cmp n m old hr he =>
      exact .wait a c cmp n m old (by simpa [hinit] using hr) he
    | bump a b old hr =>
      rw [hcells]; exact .bump a b old (fun hop => by simpa [hinit] using hr hop)
    | discardAdd a p n m old hr =>
      rw [hcells]; exact .discardAdd a p n m old (by simpa [hinit] using hr)
    | initiate a t hs => exact .initiate a t hs
  · intro h; cases h with
    | load a p m => exact .load a p m
    | store a p m v => rw [← hcells]; exact .store a p m v
    | update a p m f => rw [← hcells]; exact .update a p m f
    | fence a m => exact .fence a m
    | wait a c cmp n m old hr he =>
      exact .wait a c cmp n m old (by simpa [hinit] using hr) he
    | bump a b old hr =>
      rw [← hcells]; exact .bump a b old (fun hop => by simpa [hinit] using hr hop)
    | discardAdd a p n m old hr =>
      rw [← hcells]; exact .discardAdd a p n m old (by simpa [hinit] using hr)
    | initiate a t hs => exact .initiate a t hs

private theorem fireGroup_launch_equiv {P Q : Type} {l1 : Launch P} {l2 : Launch Q}
    (hsymm : l1.symm = l2.symm) (hinit : l1.initialCount = l2.initialCount)
    (hcells : l1.cells = l2.cells)
    {ag : Agent} {s final : Machine} {es : List Emission} {vs : List (Option MemCell)} :
    FireGroup l1 ag s es final vs ↔ FireGroup l2 ag s es final vs := by
  constructor <;> intro h
  · induction h with
    | nil s => exact .nil s
    | cons acc av ord f _ ih =>
      exact .cons (by simpa [hsymm] using acc) av ord ((fire_launch_equiv hinit hcells).mp f) ih
  · induction h with
    | nil s => exact .nil s
    | cons acc av ord f _ ih =>
      exact .cons (by simpa [hsymm] using acc) av ord ((fire_launch_equiv hinit.symm hcells.symm).mp f) ih

private theorem directHB_launch_equiv {P Q : Type} {l1 : Launch P} {l2 : Launch Q}
    (hreach : l1.reach = l2.reach) (hroster : l1.roster = l2.roster)
    (hinit : l1.initialCount = l2.initialCount)
    {h : History} {p : Addr} {i j : Nat} :
    DirectHB l1 h p i j ↔ DirectHB l2 h p i j := by
  have hRound : ∀ i j, RoundEdge l1 h p i j ↔ RoundEdge l2 h p i j := fun i j => by
    simp [RoundEdge, hreach, hroster, hinit]
  have hCount : ∀ i j, CountingEdge l1 h p i j ↔ CountingEdge l2 h p i j := fun i j => by
    simp [CountingEdge, hreach]
  have hBar : ∀ i j, BarrierCompletionEdge l1 h p i j ↔ BarrierCompletionEdge l2 h p i j := fun i j => by
    simp [BarrierCompletionEdge, hRound]
  have hQuiet : ∀ i j, QuietCompletionEdge l1 h p i j ↔ QuietCompletionEdge l2 h p i j := fun i j => by
    unfold QuietCompletionEdge
    have hCG : ∀ i q, CountingEdge { l1 with reach := .global } h p i q ↔
        CountingEdge { l2 with reach := .global } h p i q := fun i q => by
      simp [CountingEdge]
    simp [hreach, hCount, hCG]
  simp [DirectHB, hreach, hRound, hCount, hBar, hQuiet]

private theorem dataRace_launch_equiv {P Q : Type} {l1 : Launch P} {l2 : Launch Q}
    (hreach : l1.reach = l2.reach) (hroster : l1.roster = l2.roster)
    (hinit : l1.initialCount = l2.initialCount) {h : History} :
    DataRace l1 h ↔ DataRace l2 h := by
  have hHB : ∀ p i j, HB l1 h p i j ↔ HB l2 h p i j := fun p i j => by
    constructor <;> intro hb
    · induction hb with
      | single e => exact .single ((directHB_launch_equiv hreach hroster hinit).mp e)
      | tail _ e ih => exact .tail ih ((directHB_launch_equiv hreach hroster hinit).mp e)
    · induction hb with
      | single e => exact .single ((directHB_launch_equiv hreach.symm hroster.symm hinit.symm).mp e)
      | tail _ e ih => exact .tail ih ((directHB_launch_equiv hreach.symm hroster.symm hinit.symm).mp e)
  simp [DataRace, hHB]

private theorem rawFrontend_next_cursor_eq (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p : Nat)
    (symm : RegionName → Bool) (pc : BarrierPC) (σ : DistState) :
    ((agentProgramLocal (consumerArgs rank p symm)).next
      (barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
        sam sak sbe sbk sbn scm scn rank p pc) σ).cursor =
    liftDistCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
      sam sak sbe sbk sbn scm scn (gridAgent rank p)
      (((barrierCtaProgram a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
        sam sak sbe sbk sbn scm scn rank p symm).next pc σ).cursor) := by
  cases pc with
  | start =>
    obtain ⟨cut, -⟩ := fixedBody_barrier_cut a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm (σ.view (gridAgent rank p))
    rcases cut with bad | ⟨s0, bval, htop, hcond, branch⟩
    · rw [ap_next_eq, bad, (barrierCta_start_none a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm bad).2.2.2]
      rfl
    rcases branch with ⟨rfl, _⟩ | ⟨rfl, s1, hpre, _⟩
    · have hp := prepare_start_false a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
        M N K sam sak sbe sbk sbn scm scn rank p symm htop hcond
      rw [ap_next_eq, hp]
      rw [(barrierCta_start_false a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
        M N K sam sak sbe sbk sbn scm scn rank p symm htop hcond).2.2.2]
      rfl
    · have hp := prepare_start_true a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
        M N K sam sak sbe sbk sbn scm scn rank p symm htop hcond hpre
      rw [ap_next_eq, hp]
      rw [(barrierCta_start_true a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
        M N K sam sak sbe sbk sbn scm scn rank p symm htop hcond hpre).2.2.2]
      rfl
  | barrierWait =>
    have hp := prepare_barrierWait a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
      M N K sam sak sbe sbk sbn scm scn rank p symm (σ.view (gridAgent rank p))
    rw [ap_next_eq, hp]
    rw [(barrierCta_barrierWait a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
      M N K sam sak sbe sbk sbn scm scn rank p symm σ).2.2.2]
    rfl
  | post =>
    cases hpost : stepStmts (postStmts b c BM BN BK N K sak sbe sbk sbn scm scn) (σ.view (gridAgent rank p)) with
    | none =>
      have hp := prepare_post a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
        M N K sam sak sbe sbk sbn scm scn rank p symm (σ.view (gridAgent rank p))
      rw [hpost, Option.map_none] at hp
      rw [ap_next_eq, hp]
      rw [(barrierCta_post_none a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
        M N K sam sak sbe sbk sbn scm scn rank p symm hpost).2.2.2]
      rfl
    | some s2 =>
      have hp := prepare_post a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
        M N K sam sak sbe sbk sbn scm scn rank p symm (σ.view (gridAgent rank p))
      rw [hpost, Option.map_some] at hp
      rw [ap_next_eq, hp]
      rw [(barrierCta_post_some a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
        M N K sam sak sbe sbk sbn scm scn rank p symm hpost).2.2.2]
      rfl

private theorem rawFrontendLaunch_bisim (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn : Nat) (rank : Rank) (gridSize : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) (σ₀ : DistState) :
    let lB := barrierLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
      sam sak sbe sbk sbn scm scn rank gridSize symm reach w
    let lR := rawFrontendLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
      sam sak sbe sbk sbn scm scn rank gridSize symm reach w
    let lift := liftConfig a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
      sam sak sbe sbk sbn scm scn
    lift (lB.initial σ₀) = lR.initial σ₀ ∧
    (∀ s ch s', (∀ ag, (∀ p < gridSize, ag ≠ gridAgent rank p) → s.pc ag = none) →
      s.pending = [] →
      step lB s ch s' → step lR (lift s) ch (lift s')) ∧
    (∀ s ch u, (∀ ag, (∀ p < gridSize, ag ≠ gridAgent rank p) → s.pc ag = none) →
      s.pending = [] →
      step lR (lift s) ch u → ∃ s', step lB s ch s' ∧ u = lift s') := by
  intro lB lR lift
  have hinit_eq : lB.initialCount = lR.initialCount := by funext ctr; cases ctr <;> rfl
  refine ⟨?_, ?_, ?_⟩
  · -- initial states match
    change Config.mk (lB.initial σ₀).toMachine _ = Config.mk (lR.initial σ₀).toMachine _
    have hm : (lB.initial σ₀).toMachine = (lR.initial σ₀).toMachine := rfl
    rw [hm]
    congr 1
    funext ag
    cases ag with
    | rank _ | group _ _ | thread _ _ _ => rfl
    | cta cta =>
      rcases cta with ⟨r, pids⟩
      cases pids with
      | nil => rfl
      | cons p rest =>
        cases rest with
        | cons _ _ => rfl
        | nil =>
          by_cases h : r = rank ∧ p < gridSize
          · obtain ⟨rfl, hp⟩ := h; simp [Launch.initial, lB, lR, barrierLaunch, rawFrontendLaunch,
              liftDistCursor, barrierCursor, hp]
          · simp [Launch.initial, lB, lR, barrierLaunch, rawFrontendLaunch, liftDistCursor, h]
  · -- forward step simulation: lB → lR
    intro s ch s' hidle hpend hst
    cases hst with
    | deliver outstanding => rw [hpend] at outstanding; simp at outstanding
    | @segment ag pc seg mem atPC code owner access success =>
      have hactive : ∃ p < gridSize, ag = gridAgent rank p := by
        by_contra hnot; push Not at hnot; rw [hidle ag hnot] at atPC; cases atPC
      obtain ⟨p, hp, rfl⟩ := hactive
      have hprogB : lB.program (gridAgent rank p) = barrierCtaProgram a b c bar sorted experts tiled
          segS segE ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm :=
        barrierLaunch_program_active a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
          M N K sam sak sbe sbk sbn scm scn rank gridSize symm reach w hp
      have hprogR : lR.program (gridAgent rank p) = agentProgramLocal (consumerArgs rank p symm) := by
        simp [lR, rawFrontendLaunch, gridAgent, gridCta, hp]
      have hatPC_R : (lift s).pc (gridAgent rank p) = some (.ready (barrierCursor a b c bar sorted
          experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p pc)) := by
        dsimp only [lift, liftConfig]; rw [atPC]; rfl
      have hseg_eq : seg = (lR.program (gridAgent rank p)).segment (barrierCursor a b c bar sorted
          experts tiled segS segE ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p pc) := by
        rw [code, hprogB, hprogR]; rfl
      have hpc_upd : Function.update (lift s).pc (gridAgent rank p)
          (((lR.program (gridAgent rank p)).next (barrierCursor a b c bar sorted experts tiled segS segE
            ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p pc) s.mem).cursor) =
          (lift { s with
            mem := mem
            history := s.history ++ [.segment (gridAgent rank p) (seg.reads s.mem) (seg.writes s.mem)]
            pc := Function.update s.pc (gridAgent rank p) ((lB.program (gridAgent rank p)).next pc s.mem).cursor }).pc := by
        funext ag'
        by_cases heq : ag' = gridAgent rank p
        · subst heq
          simp only [Function.update_self, lift, liftConfig, hprogR, hprogB]
          exact rawFrontend_next_cursor_eq a b c bar sorted experts tiled segS segE ntiles BM BN BK
            G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm pc s.mem
        · simp [Function.update_of_ne heq, lift, liftConfig]
      have hstepR := step.segment (l := lR) (s := lift s) hatPC_R hseg_eq owner access success
      have hcfg : ({ lift s with
          mem := mem
          history := (lift s).history ++ [.segment (gridAgent rank p) (seg.reads (lift s).mem) (seg.writes (lift s).mem)]
          pc := Function.update (lift s).pc (gridAgent rank p)
            (((lR.program (gridAgent rank p)).next (barrierCursor a b c bar sorted experts tiled segS segE
              ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p pc) (lift s).mem).cursor) } : Config Cursor) =
          lift { s with
            mem := mem
            history := s.history ++ [.segment (gridAgent rank p) (seg.reads s.mem) (seg.writes s.mem)]
            pc := Function.update s.pc (gridAgent rank p) ((lB.program (gridAgent rank p)).next pc s.mem).cursor } := by
        change Config.mk _ _ = Config.mk _ _
        congr 1
      rw [← hcfg]; exact hstepR
    | @fire ag h t k final values atPC owned events =>
      have hactive : ∃ p < gridSize, ag = gridAgent rank p := by
        by_contra hnot; push Not at hnot; rw [hidle ag hnot] at atPC; cases atPC
      obtain ⟨p, hp, rfl⟩ := hactive
      have hatPC_R : (lift s).pc (gridAgent rank p) = some (.waiting h t (fun vs =>
          barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
            sam sak sbe sbk sbn scm scn rank p (k vs))) := by
        dsimp only [lift, liftConfig]; rw [atPC]; rfl
      have hevR : FireGroup lR (gridAgent rank p) (lift s).toMachine (h :: t) final values :=
        (fireGroup_launch_equiv (l1 := lB) (l2 := lR) rfl hinit_eq rfl).mp events
      have hpc_upd : Function.update (lift s).pc (gridAgent rank p)
          (some (.ready (barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
            M N K sam sak sbe sbk sbn scm scn rank p (k values)))) =
          (lift { final with pc := Function.update s.pc (gridAgent rank p) (some (.ready (k values))) }).pc := by
        funext ag'
        by_cases heq : ag' = gridAgent rank p
        · subst heq; simp only [Function.update_self, lift, liftConfig, gridAgent, gridCta, liftDistCursor]
        · simp [Function.update_of_ne heq, lift, liftConfig]
      have hstepR := step.fire (l := lR) (s := lift s) hatPC_R owned hevR
      have hcfg : ({ final with
          pc := Function.update (lift s).pc (gridAgent rank p)
            (some (.ready (barrierCursor a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
              M N K sam sak sbe sbk sbn scm scn rank p (k values)))) } : Config Cursor) =
          lift { final with pc := Function.update s.pc (gridAgent rank p) (some (.ready (k values))) } := by
        change Config.mk final _ = Config.mk final _
        congr 1
      rw [← hcfg]; exact hstepR
  · -- backward step simulation: lR → lB
    intro s ch u hidle hpend hst
    cases hst with
    | deliver outstanding =>
      simp only [lift, liftConfig] at outstanding; rw [hpend] at outstanding; simp at outstanding
    | @segment ag cur seg mem atPC code owner access success =>
      have hactive : ∃ p < gridSize, ag = gridAgent rank p := by
        by_contra hnot; push Not at hnot
        simp [lift, liftConfig, liftDistCursor, hidle ag hnot] at atPC
      obtain ⟨p, hp, rfl⟩ := hactive
      cases hpcB : s.pc (gridAgent rank p) with
      | none =>
        dsimp only [lift, liftConfig] at atPC; rw [hpcB, liftDistCursor_none] at atPC; cases atPC
      | some cB =>
        cases cB with
        | waiting hW tW kW =>
          dsimp only [lift, liftConfig] at atPC; rw [hpcB, liftDistCursor_waiting] at atPC; cases atPC
        | ready pc =>
          dsimp only [lift, liftConfig] at atPC; rw [hpcB, liftDistCursor_ready] at atPC
          simp only [Option.some.injEq, Dist.Cursor.ready.injEq] at atPC
          rcases atPC with rfl
          have hprogB : lB.program (gridAgent rank p) = barrierCtaProgram a b c bar sorted experts tiled
              segS segE ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm :=
            barrierLaunch_program_active a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
              M N K sam sak sbe sbk sbn scm scn rank gridSize symm reach w hp
          have hprogR : lR.program (gridAgent rank p) = agentProgramLocal (consumerArgs rank p symm) := by
            simp [lR, rawFrontendLaunch, gridAgent, gridCta, hp]
          have hseg_eq : seg = (lB.program (gridAgent rank p)).segment pc := by
            rw [code, hprogR, hprogB]; rfl
          have hstepB := step.segment (l := lB) (s := s) hpcB hseg_eq owner access success
          refine ⟨_, hstepB, ?_⟩
          change Config.mk _ _ = Config.mk _ _
          congr 1
          funext ag'
          by_cases heq : ag' = gridAgent rank p
          · subst heq
            simp only [Function.update_self, lift, liftConfig, hprogR, hprogB]
            exact rawFrontend_next_cursor_eq a b c bar sorted experts tiled segS segE ntiles BM BN BK
              G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm pc s.mem
          · simp [Function.update_of_ne heq, lift, liftConfig]
    | @fire ag h t kR final values atPC owned events =>
      have hactive : ∃ p < gridSize, ag = gridAgent rank p := by
        by_contra hnot; push Not at hnot
        simp [lift, liftConfig, liftDistCursor, hidle ag hnot] at atPC
      obtain ⟨p, hp, rfl⟩ := hactive
      cases hpcB : s.pc (gridAgent rank p) with
      | none =>
        dsimp only [lift, liftConfig] at atPC; rw [hpcB, liftDistCursor_none] at atPC; cases atPC
      | some cB =>
        cases cB with
        | ready pcW =>
          dsimp only [lift, liftConfig] at atPC; rw [hpcB, liftDistCursor_ready] at atPC; cases atPC
        | waiting hB tB kB =>
          dsimp only [lift, liftConfig] at atPC; rw [hpcB, liftDistCursor_waiting] at atPC
          simp only [Option.some.injEq, Dist.Cursor.waiting.injEq] at atPC
          obtain ⟨rfl, rfl, hk⟩ := atPC
          rcases hk with rfl
          have hevB : FireGroup lB (gridAgent rank p) s.toMachine (hB :: tB) final values :=
            (fireGroup_launch_equiv (l1 := lB) (l2 := lR) rfl hinit_eq rfl).mpr events
          have hstepB := step.fire (l := lB) (s := s) hpcB owned hevB
          refine ⟨_, hstepB, ?_⟩
          change Config.mk final _ = Config.mk final _
          congr 1
          funext ag'
          by_cases heq : ag' = gridAgent rank p
          · subst heq; simp only [Function.update_self, lift, liftConfig, gridAgent, gridCta, liftDistCursor]
          · simp [Function.update_of_ne heq, lift, liftConfig]

-- `gsrc` is the opaque A20 registration; as for `consumer_launch`, the proof does not use it.
set_option linter.unusedVariables false in
/-- **Raw `Launch Cursor` transfer theorem:** Via exact 1-to-1 lockstep bisimulation with
`barrierLaunch`, the raw frontend launch `rawFrontendLaunch : Launch Cursor` (running
`agentProgramLocal (consumerArgs rank p symm)` directly from `(Fixed.kernel ...).start` with zero
wrapper) inherits `DRF`, `¬ Fault`, exact output postcondition, exact cell-by-cell final-memory
correspondence with signed `consumerLaunch`, `CanCompleteFromEveryPrefix`, and `Completes`, using
**ONLY** the existing premises of `consumer_launch`. -/
theorem rawFrontendLaunch_transfers (σ₀ : DistState) (rank : Rank) (g : Shape)
    (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN G N sam sak sbe sbk sbn scm scn nbm ntp : Nat)
    (x : RankTensor g.w (Fin g.rows × Fin g.K)) (r : Fin g.w) (expertOf : Nat → Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (host : HostLaunch g BN G N scm scn) (bufs : LaunchBuffers a b c sorted experts tiled ntiles)
    (hgrid : ∀ p < nbm * ((N + BN - 1) / BN),
      (σ₀.view (gridAgent rank p)).numPids 0 = nbm * ((N + BN - 1) / BN))
    (hntp : tbl (σ₀.view (gridAgent rank 0)) ntiles 0 = ntp)
    (hroute : RoutingTables g.M BM ntp nbm (tbl (σ₀.view (gridAgent rank 0)) tiled)
      (tbl (σ₀.view (gridAgent rank 0)) sorted) (tbl (σ₀.view (gridAgent rank 0)) experts) expertOf)
    (hgather : Gathered g x r (bufOf (σ₀.view (gridAgent rank 0)) a sam sak))
    (gsrc : Assumption.d6_fixed_allgather_gathered) :
    let lR := rawFrontendLaunch a b c bar sorted experts tiled segS segE ntiles BM BN g.bk G g.topk
      g.M N g.K sam sak sbe sbk sbn scm scn rank (nbm * ((N + BN - 1) / BN)) symm reach w
    let lC := consumerLaunch a b c sorted experts tiled ntiles BM BN g.bk G g.topk g.M N g.K sam sak
      sbe sbk sbn scm scn rank (nbm * ((N + BN - 1) / BN)) symm reach w
    DRF lR σ₀ ∧ (∀ sched f, Run lR (lR.initial σ₀) sched f → ¬ Fault lR f) ∧
    (∀ sched f, Run lR (lR.initial σ₀) sched f → Complete f →
      (∀ (t : Fin g.M) (n : Nat), n < N → f.mem.cell ⟨.global rank, c, t.val * scm + n * scn⟩ =
        MemCell.of .fp16 (some (expected g x r (wOf (σ₀.view (gridAgent rank 0)) b sbe sbk sbn)
          expertOf t n))) ∧
      (∀ y : Addr, (∀ (t : Fin g.M) (n : Nat), n < N → y ≠ ⟨.global rank, c, t.val * scm + n * scn⟩) →
        f.mem.cell y = σ₀.cell y)) ∧
    (∀ schedR fR, Run lR (lR.initial σ₀) schedR fR → Complete fR →
      ∀ schedC fC, Run lC (lC.initial σ₀) schedC fC → Complete fC →
        ∀ y : Addr, fR.mem.cell y = fC.mem.cell y) ∧
    CanCompleteFromEveryPrefix lR σ₀ ∧ Completes lR σ₀ := by
  intro lR lC
  set gridSize := nbm * ((N + BN - 1) / BN)
  let lB := barrierLaunch a b c bar sorted experts tiled segS segE ntiles BM BN g.bk G g.topk g.M
    N g.K sam sak sbe sbk sbn scm scn rank gridSize symm reach w
  let lift := liftConfig a b c bar sorted experts tiled segS segE ntiles BM BN g.bk G g.topk g.M
    N g.K sam sak sbe sbk sbn scm scn
  obtain ⟨hInitEq, hFwd, hBwd⟩ := rawFrontendLaunch_bisim a b c bar sorted experts tiled segS segE
    ntiles BM BN g.bk G g.topk g.M N g.K sam sak sbe sbk sbn scm scn rank gridSize symm reach w σ₀
  obtain ⟨-, hDB, hFB, hIB, hCB, hCompB⟩ := consumer_barrier_launch σ₀ rank g a b c bar sorted
    experts tiled segS segE ntiles BM BN G N sam sak sbe sbk sbn scm scn nbm ntp x r expertOf
    symm reach w host bufs hgrid hntp hroute hgather gsrc
  obtain ⟨-, hCorr⟩ := consumer_barrier_corresponds_to_consumer_launch σ₀ rank g a b c bar sorted
    experts tiled segS segE ntiles BM BN G N sam sak sbe sbk sbn scm scn nbm ntp x r expertOf
    symm reach w host bufs hgrid hntp hroute hgather gsrc
  have hinit_eq : lB.initialCount = lR.initialCount := by funext ctr; cases ctr <;> rfl
  have hRunFwd : ∀ {s t cs}, Run lB (lB.initial σ₀) [] s ∨ (∃ cs0, Run lB (lB.initial σ₀) cs0 s) →
      Run lB s cs t → Run lR (lift s) cs (lift t) := by
    intro s t cs hreach hr
    induction hr with
    | nil => exact .nil _
    | @cons s1 s2 s3 ch cs st rest ih =>
      have hst0 : ∃ cs0, Run lB (lB.initial σ₀) cs0 s1 := by
        rcases hreach with h | h
        · exact ⟨[], h⟩
        · exact h
      obtain ⟨cs0, hcs0⟩ := hst0
      have hinv := soundTraceInv_run a b c bar sorted experts tiled segS segE ntiles BM BN g.bk G
        g.topk g.M N g.K sam sak sbe sbk sbn scm scn rank gridSize symm reach w σ₀ hcs0
      have hstR := hFwd s1 ch s2 hinv.2.2.1 hinv.1 st
      have hcs1 : Run lB (lB.initial σ₀) (cs0 ++ [ch]) s2 := run_append hcs0 (.cons st (.nil _))
      exact .cons hstR (ih (Or.inr ⟨cs0 ++ [ch], hcs1⟩))
  have hRunBwd : ∀ {cs u}, Run lR (lR.initial σ₀) cs u →
      ∃ s, Run lB (lB.initial σ₀) cs s ∧ u = lift s := by
    have go : ∀ {u1 u2 cs}, Run lR u1 cs u2 → ∀ s1,
        (∃ cs0, Run lB (lB.initial σ₀) cs0 s1) → u1 = lift s1 →
        ∃ s2, Run lB s1 cs s2 ∧ u2 = lift s2 := by
      intro u1 u2 cs hr
      induction hr with
      | nil => intro s1 _ heq; exact ⟨s1, .nil s1, heq⟩
      | @cons u1 u2 u3 ch cs st rest ih =>
        intro s1 ⟨cs0, hcs0⟩ heq
        subst heq
        have hinv := soundTraceInv_run a b c bar sorted experts tiled segS segE ntiles BM BN g.bk G
          g.topk g.M N g.K sam sak sbe sbk sbn scm scn rank gridSize symm reach w σ₀ hcs0
        obtain ⟨s2, hstB, rfl⟩ := hBwd s1 ch u2 hinv.2.2.1 hinv.1 st
        have hcs1 : Run lB (lB.initial σ₀) (cs0 ++ [ch]) s2 := run_append hcs0 (.cons hstB (.nil _))
        obtain ⟨s3, hrestB, rfl⟩ := ih s2 ⟨cs0 ++ [ch], hcs1⟩ rfl
        exact ⟨s3, .cons hstB hrestB, rfl⟩
    intro cs u hr
    exact go hr (lB.initial σ₀) ⟨[], .nil _⟩ hInitEq.symm
  have hComplete_iff : ∀ s,
      (∀ ag, (∀ p < gridSize, ag ≠ gridAgent rank p) → s.pc ag = none) →
      (Complete (lift s) ↔ Complete s) := by
    intro s hidle
    refine ⟨fun ⟨hpc, hpend⟩ => ⟨fun ag => ?_, hpend⟩, fun ⟨hpc, hpend⟩ => ⟨fun ag => ?_, hpend⟩⟩
    · by_cases hact : ∃ p < gridSize, ag = gridAgent rank p
      · obtain ⟨p, _, rfl⟩ := hact
        have h := hpc (gridAgent rank p)
        cases hpcB : s.pc (gridAgent rank p) with
        | none => rfl
        | some cur =>
          dsimp only [lift, liftConfig] at h
          cases cur with
          | ready pc => rw [hpcB, liftDistCursor_ready] at h; cases h
          | waiting _ _ _ => rw [hpcB, liftDistCursor_waiting] at h; cases h
      · push Not at hact; exact hidle ag hact
    · simp [lift, liftConfig, liftDistCursor, hpc ag]
  have hDRF_R : DRF lR σ₀ := by
    intro sched f hrun hrace
    obtain ⟨s, hs, rfl⟩ := hRunBwd hrun
    exact hDB sched s hs ((dataRace_launch_equiv rfl rfl hinit_eq).mpr hrace)
  have hNoFault_R : ∀ sched f, Run lR (lR.initial σ₀) sched f → ¬ Fault lR f := by
    intro sched f hrun hfault
    obtain ⟨s, hs, rfl⟩ := hRunBwd hrun
    have hinv := soundTraceInv_run a b c bar sorted experts tiled segS segE ntiles BM BN g.bk G
      g.topk g.M N g.K sam sak sbe sbk sbn scm scn rank gridSize symm reach w σ₀ hs
    rcases hfault with ⟨ag, curR, hpcR, hnostepR, hbody⟩ | ⟨o, ho, _⟩
    · have hactive : ∃ p < gridSize, ag = gridAgent rank p := by
        by_contra hnot; push Not at hnot
        simp [lift, liftConfig, liftDistCursor, hinv.2.2.1 ag hnot] at hpcR
      obtain ⟨p, hp, rfl⟩ := hactive
      cases hpcB : s.pc (gridAgent rank p) with
      | none => simp [lift, liftConfig, liftDistCursor, hpcB] at hpcR
      | some curB =>
        have hnotFB := hFB sched s hs
        by_contra _
        apply hnotFB
        refine Or.inl ⟨gridAgent rank p, curB, hpcB, ?_, ?_⟩
        · intro ⟨s', hstB⟩
          exact hnostepR ⟨lift s', hFwd s (.agent (gridAgent rank p)) s' hinv.2.2.1 hinv.1 hstB⟩
        · cases curB with
          | ready _ => trivial
          | waiting hB tB kB =>
            dsimp only [lift, liftConfig] at hpcR
            rw [hpcB, liftDistCursor_waiting] at hpcR
            simp only [Option.some.injEq] at hpcR
            rcases hpcR with rfl
            intro ⟨hownB, pre, x', post, mid, vs, heq, hfgB, hbmB⟩
            apply hbody
            refine ⟨hownB, pre, x', post, mid, vs, heq, (fireGroup_launch_equiv (l1 := lB) (l2 := lR) rfl hinit_eq rfl).mp hfgB, ?_⟩
            obtain ⟨hacc, hav, hpend_or⟩ := hbmB
            refine ⟨hacc, hav, ?_⟩
            rcases hpend_or with hpf | ⟨ctr, cmp, n, m, act, hd, he, hcnt, hnh⟩
            · exact Or.inl hpf
            · exact Or.inr ⟨ctr, cmp, n, m, act, hd, he, by simpa [hinit_eq] using hcnt, hnh⟩
    · simp only [lift, liftConfig] at ho; rw [hinv.1] at ho; cases ho
  have hPost_R : ∀ sched f, Run lR (lR.initial σ₀) sched f → Complete f →
      (∀ (t : Fin g.M) (n : Nat), n < N → f.mem.cell ⟨.global rank, c, t.val * scm + n * scn⟩ =
        MemCell.of .fp16 (some (expected g x r (wOf (σ₀.view (gridAgent rank 0)) b sbe sbk sbn)
          expertOf t n))) ∧
      (∀ y : Addr, (∀ (t : Fin g.M) (n : Nat), n < N → y ≠ ⟨.global rank, c, t.val * scm + n * scn⟩) →
        f.mem.cell y = σ₀.cell y) := by
    intro sched f hrun hdone
    obtain ⟨s, hs, rfl⟩ := hRunBwd hrun
    have hinv := soundTraceInv_run a b c bar sorted experts tiled segS segE ntiles BM BN g.bk G
      g.topk g.M N g.K sam sak sbe sbk sbn scm scn rank gridSize symm reach w σ₀ hs
    exact hIB.2 sched s hs ((hComplete_iff s hinv.2.2.1).mp hdone)
  have hCorr_R : ∀ schedR fR, Run lR (lR.initial σ₀) schedR fR → Complete fR →
      ∀ schedC fC, Run lC (lC.initial σ₀) schedC fC → Complete fC →
        ∀ y : Addr, fR.mem.cell y = fC.mem.cell y := by
    intro schedR fR hrunR hdoneR schedC fC hrunC hdoneC y
    obtain ⟨s, hs, rfl⟩ := hRunBwd hrunR
    have hinv := soundTraceInv_run a b c bar sorted experts tiled segS segE ntiles BM BN g.bk G
      g.topk g.M N g.K sam sak sbe sbk sbn scm scn rank gridSize symm reach w σ₀ hs
    exact hCorr schedR s hs ((hComplete_iff s hinv.2.2.1).mp hdoneR) schedC fC hrunC hdoneC y
  have hCan_R : CanCompleteFromEveryPrefix lR σ₀ := by
    intro sched f hrun
    obtain ⟨s, hs, rfl⟩ := hRunBwd hrun
    obtain ⟨rest, g', hrest, hdone⟩ := hCB sched s hs
    have hrun_end : Run lB (lB.initial σ₀) (sched ++ rest) g' := run_append hs hrest
    have hinv_end := soundTraceInv_run a b c bar sorted experts tiled segS segE ntiles BM BN g.bk G
      g.topk g.M N g.K sam sak sbe sbk sbn scm scn rank gridSize symm reach w σ₀ hrun_end
    exact ⟨rest, lift g', hRunFwd (Or.inr ⟨sched, hs⟩) hrest, (hComplete_iff g' hinv_end.2.2.1).mpr hdone⟩
  have hComp_R : Completes lR σ₀ := by
    obtain ⟨sched, final, hrun, hdone⟩ := hCan_R [] (lR.initial σ₀) (Run.nil _)
    exact ⟨sched, final, hrun, hdone, hDRF_R sched final hrun⟩
  exact ⟨hDRF_R, hNoFault_R, hPost_R, hCorr_R, hCan_R, hComp_R⟩

#axiomsClean rawFrontendLaunch_transfers

/--
info: Trust assumptions used by rawFrontendLaunch_transfers:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in
#print_trust_assumptions rawFrontendLaunch_transfers

/-! ## Non-vacuous concrete instance (`barrier_launch_values`) -/

/-- Non-vacuous concrete instance of `consumer_barrier_launch` and `rawFrontendLaunch_transfers`
on `valState` (mirroring `launch_values` in `Proofs/Launch.lean`): the 2-CTA grid on rank 0 runs
`Fixed.kernel` across its `__syncthreads()` barrier site, satisfies `SoundLaunch`, `DRF`,
`Completes`, and on every complete run stores 2 at C offset 0 (PE 0's token) and 3 at C offset 1
(PE 1's token), carrying ONLY the registered assumption A20 (`d6_fixed_allgather_gathered`). -/
theorem barrier_launch_values (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (gsrc : Assumption.d6_fixed_allgather_gathered) :
    let l := barrierLaunch ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩
      ntilesR 1 1 fixture.bk 1 fixture.topk fixture.M 1 fixture.K 1 1 1 1 1 1 1 0
      (2 * ((1 + 1 - 1) / 1)) symm reach w
    let lR := rawFrontendLaunch ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩
      ntilesR 1 1 fixture.bk 1 fixture.topk fixture.M 1 fixture.K 1 1 1 1 1 1 1 0
      (2 * ((1 + 1 - 1) / 1)) symm reach w
    (SoundLaunch l ∧ DRF l (DistState.single valState) ∧ Completes l (DistState.single valState) ∧
      ∀ sched f, Run l (l.initial (DistState.single valState)) sched f → Complete f →
        f.mem.cell ⟨.global 0, ⟨"c"⟩, 0⟩ = MemCell.of .fp16 (some 2) ∧
        f.mem.cell ⟨.global 0, ⟨"c"⟩, 1⟩ = MemCell.of .fp16 (some 3)) ∧
    (DRF lR (DistState.single valState) ∧ Completes lR (DistState.single valState) ∧
      ∀ sched f, Run lR (lR.initial (DistState.single valState)) sched f → Complete f →
        f.mem.cell ⟨.global 0, ⟨"c"⟩, 0⟩ = MemCell.of .fp16 (some 2) ∧
        f.mem.cell ⟨.global 0, ⟨"c"⟩, 1⟩ = MemCell.of .fp16 (some 3)) := by
  intro l lR
  have hv : ∀ p, ((DistState.single valState).view (gridAgent 0 p)).mem = valState.mem :=
    view_single_mem valState
  have htbl : tbl ((DistState.single valState).view (gridAgent 0 0)) = tbl valState := tbl_congr (hv 0)
  have hs : tbl valState sortedR = tbl tileState sortedR := by
    rw [tbl_valState (by decide) (by decide)]; exact tbl_gridState_ne (by decide)
  have ht : tbl valState tiledR = tbl tileState tiledR := by
    rw [tbl_valState (by decide) (by decide)]; exact tbl_gridState_ne (by decide)
  have he : tbl valState expertsR = tbl tileState expertsR := by
    rw [tbl_valState (by decide) (by decide)]; exact tbl_gridState_ne (by decide)
  have hhost : HostLaunch fixture 1 1 1 1 1 :=
    ⟨by decide, by decide, by decide, by decide, by decide, ⟨by decide, by decide⟩⟩
  have hbufs : LaunchBuffers ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ sortedR expertsR tiledR ntilesR :=
    ⟨by
      intro r hr
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
      rcases hr with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> (unfold PlainRegion; decide),
     by decide⟩
  have hntp : tbl ((DistState.single valState).view (gridAgent 0 0)) ntilesR 0 = 2 := by
    rw [htbl, tbl_valState (by decide) (by decide), tbl_gridState,
      if_pos (⟨rfl, rfl⟩ : ntilesR = ntilesR ∧ 0 = 0)]
  have hroute : RoutingTables fixture.M 1 2 2
      (tbl ((DistState.single valState).view (gridAgent 0 0)) tiledR)
      (tbl ((DistState.single valState).view (gridAgent 0 0)) sortedR)
      (tbl ((DistState.single valState).view (gridAgent 0 0)) expertsR) (fun _ => 0) := by
    rw [htbl, hs, ht, he]; exact tileState_routing
  have hgather : Gathered fixture
      (fun q ik => bufOf valState ⟨"a"⟩ 1 1 (finProdFinEquiv (q, ik.1)).val ik.2.val) pe0
      (bufOf ((DistState.single valState).view (gridAgent 0 0)) ⟨"a"⟩ 1 1) := by
    rw [bufOf_congr (hv 0)]; exact gathered_of_buf _ _ _
  have hval : ∀ t : Fin fixture.M, expected fixture
      (fun q ik => bufOf valState ⟨"a"⟩ 1 1 (finProdFinEquiv (q, ik.1)).val ik.2.val) pe0
      (wOf ((DistState.single valState).view (gridAgent 0 0)) ⟨"b"⟩ 1 1 1) (fun _ => 0) t 0 =
        (t.val : ℝ) + 2 := by
    intro t
    rw [wOf_congr (hv 0), expected, gemmSum]
    simp only [show fixture.K = 1 from rfl, Finset.range_one, Finset.sum_singleton, dif_pos Nat.one_pos]
    rw [← gathered_of_buf fixture pe0 (bufOf valState ⟨"a"⟩ 1 1) (fixture.tokenRow t) ⟨0, Nat.one_pos⟩]
    simp [bufOf, wOf, memVal_valState_a, memVal_valState_b, Shape.tokenRow, show fixture.topk = 1 from rfl]
  obtain ⟨hSound, hDRF, -, hImpl, -, hComp⟩ := consumer_barrier_launch (DistState.single valState) 0
    fixture ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩ ntilesR
    1 1 1 1 1 1 1 1 1 1 1 2 2
    (fun q ik => bufOf valState ⟨"a"⟩ 1 1 (finProdFinEquiv (q, ik.1)).val ik.2.val) pe0 (fun _ => 0)
    symm reach w hhost hbufs (fun _ _ => rfl) hntp hroute hgather gsrc
  obtain ⟨hDRF_R, -, hPost_R, -, -, hComp_R⟩ := rawFrontendLaunch_transfers (DistState.single valState) 0
    fixture ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩ ntilesR
    1 1 1 1 1 1 1 1 1 1 1 2 2
    (fun q ik => bufOf valState ⟨"a"⟩ 1 1 (finProdFinEquiv (q, ik.1)).val ik.2.val) pe0 (fun _ => 0)
    symm reach w hhost hbufs (fun _ _ => rfl) hntp hroute hgather gsrc
  refine ⟨⟨hSound, hDRF, hComp, fun sched f hrun hdone => ?_⟩,
          ⟨hDRF_R, hComp_R, fun sched f hrun hdone => ?_⟩⟩
  · have hcell := (hImpl.2 sched f hrun hdone).1
    constructor
    · have := hcell ⟨0, by decide⟩ 0 (by decide); rw [hval] at this; simpa using this
    · have := hcell ⟨1, by decide⟩ 0 (by decide); rw [hval] at this; norm_num at this; exact this
  · have hcell := (hPost_R sched f hrun hdone).1
    constructor
    · have := hcell ⟨0, by decide⟩ 0 (by decide); rw [hval] at this; simpa using this
    · have := hcell ⟨1, by decide⟩ 0 (by decide); rw [hval] at this; norm_num at this; exact this

#axiomsClean barrier_launch_values

/--
info: Trust assumptions used by barrier_launch_values:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in
#print_trust_assumptions barrier_launch_values

end VeriTile.Bench.MoeAGGroupGemm.Consumer
