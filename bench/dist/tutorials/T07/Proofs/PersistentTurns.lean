import bench.dist.tutorials.T07.Contract
import bench.dist.tutorials.T07.Proofs.GemmSegment
import VeriTile.Dist.Footprint.Stmt
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Symbolic per-turn execution of the full quoted `repairedConsumer` (K17) through
the distributed frontend's `Cursor.prepare` (`visitWork`, `visitNodes`, `visitNode`,
`visitIterations`) and `Cursor.resume`.

For any accepted launch geometry with positive `N` and `K` and any active CTA `pid`,
this module establishes:
1. `prepare_start`: full 26-statement prologue + turn-0 tile selection + entry into the
   `source_pe` wait loop via `visitNode`, pausing at `rankBeg pid` with empty footprint.
2. `prepare_next_wait`: returning `value` from wait `q < rankEnd t`, updating `tile_ready`,
   and advancing via `visitNode` to wait `q + 1` with empty footprint.
3. `prepare_turn_finish`: returning `value` from the final wait `q = rankEnd t` of turn
   `turn`, running all `k_tiles` K-blocks (guarded A load, B load, transposed FP16 dot,
   predicated FP16 C store, accumulator reset) with exact local read/write footprints,
   and either rolling over into turn `turn + 1`'s first wait via `visitNode` or retiring
   (`next = none`) after the final turn. -/

namespace VeriTile.Bench.T07.PersistentTurns
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open private seti divi vr ni modi addi subi muli slot eval_divi eval_modi eval_addi eval_muli eval_remi nat_step literal
  oneOps manyOps intervalOps groupedOps smallest eval_last nz eval_nz
  from bench.dist.tutorials.T07.Proofs.SupportedShape
open private turnOps turns budgetState budget_run boundOps first last stride
  from bench.dist.tutorials.T07.Contract
open private visitWork visitNodes visitNode visitIterations visitSite lowerSite lowerShmem
  shmemEventWork iterationBindings intBindings natReg intReg Prefix.run Advance Advance.cut Advance.more
  scalarAddress operandAddress operandValue bytesAt nvSignalOperand operandNat readOperand pointerAddr
  CallSite.operandType CallSite.checkedReading SignalStorage.agrees validResultWord
  from VeriTile.Dist.Frontend.TritonDist.Segments
open private remoteWord from VeriTile.Dist.Frontend.TritonDist.Shmem
open private eval_contract from bench.dist.tutorials.T07.Proofs.GemmSegment

noncomputable section
set_option maxRecDepth 8000
set_option maxHeartbeats 4000000

/-- Admitted K17 launch geometry with positive output columns and contraction depth,
and a valid 64-bit signal target value. -/
structure Shape where
  w : Nat
  l : Nat
  rows : Nat
  bm : Nat
  rank : Nat
  N : Nat
  K : Nat
  bn : Nat
  bk : Nat
  sms : Fin (2^31)
  value : Nat
  accepted : Geometry.launchAccepts w l rows bm rank N K bn bk sms = Bool.true
  posN : 0 < N
  posK : 0 < K
  valFits : value < 2^64

namespace Shape
variable (cfg : Shape)

def M : Nat := cfg.w * cfg.rows
def nr : Nat := Geometry.cdiv cfg.M cfg.bm
def nc : Nat := Geometry.cdiv cfg.N cfg.bn
def nk : Nat := Geometry.cdiv cfg.K cfg.bk
def total : Nat := cfg.nr * cfg.nc
def perRank : Nat := Geometry.cdiv cfg.rows cfg.bm
def activeCtas : Nat := min cfg.sms.val cfg.total

def body : Body :=
  repairedConsumer "A" "B" "C" "ready" "comm"
    cfg.M cfg.N cfg.K cfg.rank cfg.w cfg.bm cfg.bn cfg.bk 8 cfg.sms.val cfg.value cfg.l cfg.sms.isLt

def ctaTurns (pid : Nat) : Nat := turns cfg.total cfg.sms.val pid

def tileId (pid turn : Nat) : Nat := pid + turn * cfg.sms.val
def rawRow (t : Nat) : Nat := (Grouped.coords cfg.nr cfg.nc 8 t).1
def colTile (t : Nat) : Nat := (Grouped.coords cfg.nr cfg.nc 8 t).2
def physRow (t : Nat) : Nat := Geometry.swizzle cfg.w cfg.l cfg.rows cfg.bm cfg.rank (cfg.rawRow t)
def offM (t : Nat) : Nat := cfg.physRow t * cfg.bm
def offN (t : Nat) : Nat := cfg.colTile t * cfg.bn
def rankBeg (t : Nat) : Nat := cfg.offM t / cfg.rows
def rankEnd (t : Nat) : Nat := (min (cfg.offM t + cfg.bm) cfg.M - 1) / cfg.rows

theorem host_props :
    cfg.rank < cfg.w ∧ 0 < cfg.l ∧ 0 < cfg.rows ∧ 0 < cfg.bm ∧
    Geometry.Supported cfg.w cfg.l cfg.rows cfg.bm := by
  have h := cfg.accepted
  simp only [Geometry.launchAccepts, Bool.and_eq_true, decide_eq_true_eq] at h
  exact (Geometry.hostAccepts_iff ..).mp h.1

theorem posW : 0 < cfg.w := by have := cfg.host_props.1; omega
theorem posL : 0 < cfg.l := cfg.host_props.2.1
theorem posRows : 0 < cfg.rows := cfg.host_props.2.2.1
theorem posBM : 0 < cfg.bm := cfg.host_props.2.2.2.1
theorem supported : Geometry.Supported cfg.w cfg.l cfg.rows cfg.bm := cfg.host_props.2.2.2.2

theorem launch_props :
    0 < cfg.bn ∧ 0 < cfg.bk ∧ 0 < cfg.sms.val ∧
    max (max (cfg.M + cfg.bm) (cfg.N + cfg.bn)) (cfg.K + cfg.bk) ≤ 2^31 ∧
    max (max cfg.total (8 * cfg.nc)) (cfg.nk * Geometry.cdiv cfg.total cfg.sms.val) < 2^31 := by
  have h := cfg.accepted
  simp only [Geometry.launchAccepts, Bool.and_eq_true, decide_eq_true_eq] at h
  exact h.2

theorem posBN : 0 < cfg.bn := cfg.launch_props.1
theorem posBK : 0 < cfg.bk := cfg.launch_props.2.1
theorem posSMS : 0 < cfg.sms.val := cfg.launch_props.2.2.1
theorem total_lt : cfg.total < 2^31 := by
  have h := cfg.launch_props.2.2.2.2
  simp only [max_lt_iff] at h
  exact h.1.1

theorem posNR : 0 < cfg.nr := by
  unfold nr Geometry.cdiv
  exact (Nat.le_div_iff_mul_le cfg.posBM).mpr (by have := Nat.mul_pos cfg.posW cfg.posRows; unfold M; omega)

theorem posNC : 0 < cfg.nc := by
  unfold nc Geometry.cdiv
  exact (Nat.le_div_iff_mul_le cfg.posBN).mpr (by have := cfg.posN; omega)

theorem posNK : 0 < cfg.nk := by
  unfold nk Geometry.cdiv
  exact (Nat.le_div_iff_mul_le cfg.posBK).mpr (by have := cfg.posK; omega)

theorem posTotal : 0 < cfg.total := Nat.mul_pos cfg.posNR cfg.posNC

-- Positive divisors for the ported zero-divisor checks.
theorem posPerRank : 0 < cfg.perRank := by
  unfold perRank Geometry.cdiv
  exact Nat.div_pos (by have := cfg.posRows; have := cfg.posBM; omega) cfg.posBM
theorem posNodes : 0 < cfg.w / cfg.l := by
  refine Nat.div_pos ?_ cfg.posL
  rcases cfg.supported with e | ⟨_, d⟩
  · omega
  · exact Nat.le_of_dvd cfg.posW d

theorem tile_lt_total {pid turn : Nat} (hpid : pid < cfg.activeCtas) (hturn : turn < cfg.ctaTurns pid) :
    cfg.tileId pid turn < cfg.total := by
  unfold tileId ctaTurns turns at *
  have hps : pid < cfg.sms.val := lt_of_lt_of_le hpid (min_le_left ..)
  have hdiv := Nat.div_add_mod cfg.total cfg.sms.val
  split at hturn
  · rename_i hrem
    have : turn ≤ cfg.total / cfg.sms.val := by omega
    have hmul : turn * cfg.sms.val ≤ (cfg.total / cfg.sms.val) * cfg.sms.val := Nat.mul_le_mul_right _ this
    rw [Nat.mul_comm] at hdiv
    omega
  · rename_i hrem
    have hle : turn + 1 ≤ cfg.total / cfg.sms.val := by omega
    have hmul := Nat.mul_le_mul_right cfg.sms.val hle
    rw [Nat.add_mul, one_mul] at hmul
    rw [Nat.mul_comm] at hdiv
    omega

theorem ctaTurns_pos {pid : Nat} (hpid : pid < cfg.activeCtas) : 0 < cfg.ctaTurns pid := by
  unfold ctaTurns turns activeCtas at *
  have hps : pid < cfg.sms.val := lt_of_lt_of_le hpid (min_le_left ..)
  have hpt : pid < cfg.total := lt_of_lt_of_le hpid (min_le_right ..)
  have hdiv := Nat.div_add_mod cfg.total cfg.sms.val
  by_cases hq : cfg.total / cfg.sms.val = 0
  · simp only [hq, mul_zero, zero_add] at hdiv
    rw [← hdiv] at hpt
    simp [hq, hpt]
  · have : 0 < cfg.total / cfg.sms.val := Nat.pos_of_ne_zero hq
    omega

theorem tile_coverage {t : Nat} (ht : t < cfg.total) :
    cfg.rawRow t < cfg.nr ∧ cfg.colTile t < cfg.nc ∧
    cfg.physRow t < cfg.nr ∧
    cfg.offM t < cfg.M ∧ cfg.rankBeg t ≤ cfg.rankEnd t ∧ cfg.rankEnd t < cfg.w ∧
    ∀ x, cfg.offM t ≤ x → x < cfg.offM t + cfg.bm → x < cfg.M →
      cfg.rankBeg t ≤ x / cfg.rows ∧ x / cfg.rows ≤ cfg.rankEnd t := by
  obtain ⟨gperm, hg⟩ := Grouped.permutation (rows := cfg.nr) cfg.posNC (by decide : 0 < 8)
  have hcoords := hg ⟨t, ht⟩
  have hrr : cfg.rawRow t = (gperm ⟨t, ht⟩).1.val := by
    unfold rawRow; exact (congrArg Prod.fst hcoords).symm
  have hcc : cfg.colTile t = (gperm ⟨t, ht⟩).2.val := by
    unfold colTile; exact (congrArg Prod.snd hcoords).symm
  have hrr_lt : cfg.rawRow t < cfg.nr := hrr ▸ (gperm ⟨t, ht⟩).1.isLt
  have hcc_lt : cfg.colTile t < cfg.nc := hcc ▸ (gperm ⟨t, ht⟩).2.isLt
  obtain ⟨sperm, hs⟩ := Geometry.swizzle_permutation cfg.supported cfg.posW cfg.posL cfg.posRows cfg.posBM ⟨cfg.rank, cfg.host_props.1⟩
  have hpr : cfg.physRow t = (sperm ⟨cfg.rawRow t, hrr_lt⟩).val := by
    unfold physRow; exact (hs ⟨cfg.rawRow t, hrr_lt⟩).symm
  have hpr_lt : cfg.physRow t < cfg.nr := hpr ▸ (sperm ⟨cfg.rawRow t, hrr_lt⟩).isLt
  have hwc := Geometry.wait_coverage cfg.supported cfg.posW cfg.posL cfg.posRows cfg.posBM ⟨cfg.rank, cfg.host_props.1⟩ ⟨cfg.rawRow t, hrr_lt⟩
  exact ⟨hrr_lt, hcc_lt, hpr_lt, hwc⟩

/-- Standard `LaunchArgs` for a K17 consumer CTA on rank `cfg.rank`. -/
def k17Args (agent : Agent) : LaunchArgs where
  agent := agent
  numRanks := cfg.w
  symmetric := fun name => name == "A" || name == "ready"
  waitReading := .eq
  order := fun _ _ => Equiv.refl _
  wholeCta := Bool.true
  signalRegion := fun p => if p.region == "ready" && p.offset < cfg.w then some (.nvshmem Bool.true) else none
  byteRange := fun _ p off n =>
    if off.isNone && n == 8 && p.region == "ready" && p.offset < cfg.w then some [p] else none

/-! ### Exact structural decomposition of `cfg.body` -/

private def preCode : List Stmt :=
  match cfg.body.nodes with
  | [.code pre, _] => pre
  | _ => []

private def outerIter : List Node :=
  match cfg.body.nodes with
  | [_, .loop _ _ iter] => iter
  | _ => []

private def headerCode : List Stmt :=
  match cfg.outerIter with
  | [.code h, _, _] => h
  | _ => []

private def selectCode : List Stmt :=
  match cfg.outerIter with
  | [_, .branch _ [.code sel, _] [], _] => sel
  | _ => []

private def innerNode : Node :=
  match cfg.outerIter with
  | [_, .branch _ [_, inner] [], _] => inner
  | _ => .code []

private def innerBody : List Node :=
  match cfg.innerNode with
  | .loop _ _ ib => ib
  | _ => []

private def preWaitCode : List Stmt :=
  match cfg.innerBody with
  | [.code pw, _, _] => pw
  | _ => []

private def waitSite : CallSite :=
  match cfg.innerBody with
  | [_, .site ws, _] => ws
  | _ => { id := 0, call := .selectRole "", operands := [], dest := none, waitSource := none, operandTypes := [], sourceStorage := [] }

private def postWaitCode : List Stmt :=
  match cfg.innerBody with
  | [_, _, .code aw] => aw
  | _ => []

private def workCode : List Stmt :=
  match cfg.outerIter with
  | [_, _, .code w] => w
  | _ => []

private abbrev condReg : RegName := "__triton_dist_control_23_0_1_condition"
private abbrev innerStart : RegName := "__triton_dist_control_23_0_1_0_12_start"
private abbrev innerStop : RegName := "__triton_dist_control_23_0_1_0_12_stop"
private abbrev innerStep : RegName := "__triton_dist_control_23_0_1_0_12_step"
private abbrev siteArg0 : RegName := "__triton_dist_site0_arg0"
private abbrev siteArg1 : RegName := "__triton_dist_site0_arg1"
private abbrev siteRes : RegName := "__triton_dist_site0_result"

private theorem body_nodes_eq :
    cfg.body.nodes = [.code cfg.preCode, .loop "_" (.intRange first last stride) cfg.outerIter] := rfl

private theorem outerIter_eq :
    cfg.outerIter = [.code cfg.headerCode, .branch condReg [.code cfg.selectCode, cfg.innerNode] [],
      .code cfg.workCode] := rfl

private theorem innerNode_eq :
    cfg.innerNode = .loop "source_pe" (.intRange innerStart innerStop innerStep) cfg.innerBody := rfl

private theorem innerBody_eq :
    cfg.innerBody = [.code cfg.preWaitCode, .site cfg.waitSite, .code cfg.postWaitCode] := rfl

private def outerBinding (i : Nat) : Stmt := .assign .int [] "_" (.constInt i)
private def innerBinding (q : Nat) : Stmt := .assign .int [] "source_pe" (.constInt q)

private def outerRange (start count : Nat) : List Stmt :=
  (List.range count).map fun j => outerBinding (start + j)

private def innerRange (lo hi : Nat) : List Stmt :=
  (List.range (hi + 1 - lo)).map fun j => innerBinding (lo + j)

/-- Exact wait event emitted for source PE `q` on rank `cfg.rank`. -/
def waitEvent (q : Nat) : Event :=
  .wait (.word ⟨.global cfg.rank, "ready", q⟩) .eq cfg.value (.shmem .acquire)

/-- Exact `SiteGroup` emitted by `cfg.waitSite` for source PE `q`. -/
def waitSiteGroup (q : Nat) : SiteGroup :=
  { head := .mk (cfg.waitEvent q) none
    tail := []
    readLane := some ⟨⟨siteRes, .nat, []⟩, 0, Bool.true, none⟩ }

/-- Exact continuation cursor work stack after cutting at `source_pe = q` in `turn`. -/
def waitWork (pid turn q : Nat) : List Work :=
  let t := cfg.tileId pid turn
  let re := cfg.rankEnd t
  let innerRest := if q < re then innerRange (q + 1) re else []
  let afterTurn := (turn + 1) * cfg.nk
  let kRest := outerRange (turn * cfg.nk + 1) (cfg.nk - 1)
  let laterRest := outerRange afterTurn ((cfg.ctaTurns pid - (turn + 1)) * cfg.nk)
  [.code [.code cfg.postWaitCode],
   .iterations innerRest cfg.innerBody,
   .code [],
   .code [.code cfg.workCode],
   .iterations (kRest ++ laterRest) cfg.outerIter,
   .code []]

/-- Exact cursor returned by `Cursor.prepare` when paused at `wait(ready[rank][q])`
during `turn` of CTA `pid`. -/
def waitCursor (pid turn q : Nat) : Cursor :=
  { cfg.body.start with work := cfg.waitWork pid turn q }

/-- Cursor after `Fire.wait` returns `cfg.value` for `waitSiteGroup q`. -/
def resumedCursor (pid turn q : Nat) : Cursor :=
  (cfg.waitCursor pid turn q).resume (cfg.waitSiteGroup q) [some (.of .nat cfg.value)]

/-! ### Register invariants -/

private def zeroAcc : Tile .real [cfg.bm, cfg.bn] := ⟨fun _ => some 0⟩

/-- Static scalar and descriptor registers established by the prologue and preserved
throughout the persistent loop. -/
structure StaticRegs (s : BlockState) : Prop where
  regM : s.regs .int [] "M" = some (Tile.scalar (cfg.M : Int))
  regN : s.regs .int [] "N" = some (Tile.scalar (cfg.N : Int))
  regK : s.regs .int [] "K" = some (Tile.scalar (cfg.K : Int))
  numM : s.regs .int [] "num_pid_m" = some (Tile.scalar (cfg.nr : Int))
  numN : s.regs .int [] "num_pid_n" = some (Tile.scalar (cfg.nc : Int))
  kTiles : s.regs .int [] "k_tiles" = some (Tile.scalar (cfg.nk : Int))
  numTiles : s.regs .int [] "num_tiles" = some (Tile.scalar (cfg.total : Int))
  nodeId : s.regs .nat [] "node_id" = some (Tile.scalar (cfg.rank / cfg.l))
  nnodes : s.regs .nat [] "nnodes" = some (Tile.scalar (cfg.w / cfg.l))
  descA : s.regs .blockPtr [cfg.bm, cfg.bk] "a_desc" = some (GemmSegment.descriptor "A" 0 cfg.M cfg.K cfg.bm cfg.bk)
  descB : s.regs .blockPtr [cfg.bn, cfg.bk] "b_desc" = some (GemmSegment.descriptor "B" 0 cfg.N cfg.K cfg.bn cfg.bk)
  descC : s.regs .blockPtr [cfg.bm, cfg.bn] "c_desc" = some (GemmSegment.descriptor "C" 0 cfg.M cfg.N cfg.bm cfg.bn)
  mPerRank : s.regs .int [] "M_per_rank" = some (Tile.scalar (cfg.rows : Int))
  perRankReg : s.regs .int [] "pid_ms_per_rank" = some (Tile.scalar (cfg.perRank : Int))
  groupSpan : s.regs .int [] "num_pid_in_group" = some (Tile.scalar ((8 * cfg.nc : Nat) : Int))

/-- Register invariant at the entry of turn `turn` (before `header`). -/
structure TurnEntry (pid turn : Nat) (s : BlockState) : Prop where
  stat : cfg.StaticRegs s
  tileIdReg : s.regs .int [] "tile_id" = some (Tile.scalar ((cfg.tileId pid turn : Int) - (cfg.sms.val : Int)))
  kiReg : s.regs .int [] "ki" = some (Tile.scalar (-1)) ∨
    s.regs .int [] "ki" = some (Tile.scalar ((cfg.nk : Int) - 1))
  accReg : s.regs .real [cfg.bm, cfg.bn] "accumulator" = some cfg.zeroAcc

/-- Register invariant immediately when paused at wait `q` during `turn`. -/
structure WaitReady (pid turn : Nat) (s : BlockState) : Prop where
  stat : cfg.StaticRegs s
  tileIdReg : s.regs .int [] "tile_id" = some (Tile.scalar (cfg.tileId pid turn : Int))
  kiReg : s.regs .int [] "ki" = some (Tile.scalar 0)
  offMReg : s.regs .int [] "offs_am" = some (Tile.scalar (cfg.offM (cfg.tileId pid turn) : Int))
  offNReg : s.regs .int [] "offs_bn" = some (Tile.scalar (cfg.offN (cfg.tileId pid turn) : Int))
  readyReg : s.regs .bool [] "tile_ready" = some (Tile.scalar Bool.true)
  accReg : s.regs .real [cfg.bm, cfg.bn] "accumulator" = some cfg.zeroAcc

/-- Local backing hypothesis for tile `t`: only rows `[offM t, min(offM t + bm, M))` of `A`
and columns `[offN t, min(offN t + bn, N))` of `B` need finite FP16 values. -/
def TileBacked (t : Nat) (s : BlockState) (a b : Nat → Nat → ℝ) : Prop :=
  (∀ r, cfg.offM t ≤ r → r < cfg.offM t + cfg.bm → r < cfg.M → ∀ k < cfg.K,
    (s.mem "A" (r * cfg.K + k)).readAs .fp16 = some (some (a r k))) ∧
  (∀ c, cfg.offN t ≤ c → c < cfg.offN t + cfg.bn → c < cfg.N → ∀ k < cfg.K,
    (s.mem "B" (c * cfg.K + k)).readAs .fp16 = some (some (b c k)))

/-- Memory cells read by tile `t` (rows of `A` in tile `t`, columns of `B` in tile `t`). -/
def tileReadSet (t : Nat) : Set BlockCell :=
  { c | (c.1 = "A" ∧ ∃ r k, c.2 = r * cfg.K + k ∧ cfg.offM t ≤ r ∧ r < cfg.offM t + cfg.bm ∧ r < cfg.M ∧ k < cfg.K) ∨
        (c.1 = "B" ∧ ∃ col k, c.2 = col * cfg.K + k ∧ cfg.offN t ≤ col ∧ col < cfg.offN t + cfg.bn ∧ col < cfg.N ∧ k < cfg.K) }

/-- Memory cells written by tile `t` (valid lanes of `C` in tile `t`). -/
def tileWriteSet (t : Nat) : Set BlockCell :=
  { c | c.1 = "C" ∧ ∃ r col, c.2 = r * cfg.N + col ∧
    cfg.offM t ≤ r ∧ r < cfg.offM t + cfg.bm ∧ r < cfg.M ∧
    cfg.offN t ≤ col ∧ col < cfg.offN t + cfg.bn ∧ col < cfg.N }

private abbrev staticNames : List RegName :=
  ["M", "N", "K", "num_pid_m", "num_pid_n", "k_tiles", "num_tiles",
   "node_id", "nnodes", "a_desc", "b_desc", "c_desc",
   "M_per_rank", "pid_ms_per_rank", "num_pid_in_group"]

private theorem StaticRegs.setReg {cfg : Shape} {s : BlockState} (h : cfg.StaticRegs s)
    {nm : RegName} (hfree : nm ∉ staticNames) {d sh} (v : Tile d sh) :
    cfg.StaticRegs (s.setReg nm d sh v) := by
  simp only [staticNames, List.mem_cons, List.not_mem_nil, or_false, not_or] at hfree
  obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15⟩ := hfree
  exact ⟨by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (Ne.symm h1)]; exact h.regM,
    by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (Ne.symm h2)]; exact h.regN,
    by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (Ne.symm h3)]; exact h.regK,
    by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (Ne.symm h4)]; exact h.numM,
    by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (Ne.symm h5)]; exact h.numN,
    by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (Ne.symm h6)]; exact h.kTiles,
    by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (Ne.symm h7)]; exact h.numTiles,
    by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (Ne.symm h8)]; exact h.nodeId,
    by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (Ne.symm h9)]; exact h.nnodes,
    by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (Ne.symm h10)]; exact h.descA,
    by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (Ne.symm h11)]; exact h.descB,
    by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (Ne.symm h12)]; exact h.descC,
    by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (Ne.symm h13)]; exact h.mPerRank,
    by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (Ne.symm h14)]; exact h.perRankReg,
    by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (Ne.symm h15)]; exact h.groupSpan⟩

private theorem StaticRegs.setMem {cfg : Shape} {s : BlockState} (h : cfg.StaticRegs s) (m) :
    cfg.StaticRegs { s with mem := m } :=
  ⟨h.regM, h.regN, h.regK, h.numM, h.numN, h.kTiles, h.numTiles, h.nodeId, h.nnodes,
   h.descA, h.descB, h.descC, h.mPerRank, h.perRankReg, h.groupSpan⟩

private theorem WaitReady.setReg {cfg : Shape} {pid turn : Nat} {s : BlockState} (h : cfg.WaitReady pid turn s)
    {nm : RegName} (hfree : nm ∉ staticNames)
    (h1 : nm ≠ "tile_id") (h2 : nm ≠ "ki") (h3 : nm ≠ "offs_am") (h4 : nm ≠ "offs_bn")
    (h5 : nm ≠ "tile_ready") (h6 : nm ≠ "accumulator") {d sh} (v : Tile d sh) :
    cfg.WaitReady pid turn (s.setReg nm d sh v) :=
  ⟨h.stat.setReg hfree v,
   by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (Ne.symm h1)]; exact h.tileIdReg,
   by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (Ne.symm h2)]; exact h.kiReg,
   by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (Ne.symm h3)]; exact h.offMReg,
   by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (Ne.symm h4)]; exact h.offNReg,
   by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (Ne.symm h5)]; exact h.readyReg,
   by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (Ne.symm h6)]; exact h.accReg⟩

private theorem TurnEntry.setReg {cfg : Shape} {pid turn : Nat} {s : BlockState} (h : cfg.TurnEntry pid turn s)
    {nm : RegName} (hfree : nm ∉ staticNames)
    (h1 : nm ≠ "tile_id") (h2 : nm ≠ "ki") (h3 : nm ≠ "accumulator") {d sh} (v : Tile d sh) :
    cfg.TurnEntry pid turn (s.setReg nm d sh v) :=
  ⟨h.stat.setReg hfree v,
   by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (Ne.symm h1)]; exact h.tileIdReg,
   by rcases h.kiReg with hk | hk
      · left; rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (Ne.symm h2)]; exact hk
      · right; rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (Ne.symm h2)]; exact hk,
   by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (Ne.symm h3)]; exact h.accReg⟩

/-! ### Helper lemmas for `Prefix.run`, `intBindings`, and pure-code footprints -/

private theorem prefix_run_of_step {p : Prefix} {ss : List Stmt} {t : BlockState}
    (hno : noAtomicStmts ss = Bool.true) (hstep : stepStmts ss p.state = some t) :
    Prefix.run p ss = some ⟨t, p.code ++ ss⟩ := by
  rw [Concurrent.prefix_exact]
  unfold Concurrent.fastPrefix
  rw [Concurrent.fold_eq _ (Concurrent.stage_eq 3), hno, hstep]
  rfl

private theorem intBindings_step1 (idx : RegName) (lo hi : Nat) (hle : lo ≤ hi) :
    intBindings idx lo hi 1 = (List.range (hi - lo)).map fun j => .assign .int [] idx (.constInt (↑(lo + j) : Int)) := by
  have hdiff : ((hi : Int) - (lo : Int)).toNat = hi - lo := by omega
  have hcnt : (hi - lo + 1 - 1) / 1 = hi - lo := by omega
  have hflat : (do let a ← List.range (hi - lo); pure (a : Int)) = (List.range (hi - lo)).map (fun a : Nat => (a : Int)) := by
    induction (List.range (hi - lo)) with
    | nil => rfl
    | cons x xs ih =>
      change (x : Int) :: (do let a ← xs; pure (a : Int)) = (x : Int) :: xs.map (fun a : Nat => (a : Int))
      rw [ih]
  unfold intBindings
  simp only [Nat.one_ne_zero, ↓reduceIte, hdiff, hcnt]
  rw [hflat, List.map_map]
  apply List.map_congr_left
  intro j _
  simp only [Function.comp_def, Nat.cast_one, mul_one, Int.natCast_add]

private theorem outerRange_split (start a b : Nat) :
    outerRange start (a + b) = outerRange start a ++ outerRange (start + a) b := by
  unfold outerRange
  rw [List.range_add, List.map_append, List.map_map]
  congr 1
  apply List.map_congr_left
  intro j _
  simp only [Function.comp_def, Nat.add_assoc]

private theorem outerRange_succ (start n : Nat) :
    outerRange start (n + 1) = outerBinding start :: outerRange (start + 1) n := by
  have h : n + 1 = 1 + n := by omega
  rw [h, outerRange_split]
  rfl

private theorem innerRange_cons {lo hi : Nat} (hle : lo ≤ hi) :
    innerRange lo hi = innerBinding lo :: (if lo < hi then innerRange (lo + 1) hi else []) := by
  unfold innerRange
  by_cases hlt : lo < hi
  · have hlen : hi + 1 - lo = 1 + (hi + 1 - (lo + 1)) := by omega
    rw [if_pos hlt, hlen, List.range_add, List.map_append, List.map_map]
    simp only [List.range_one, List.map_singleton, Nat.add_zero, List.singleton_append]
    congr 1
    apply List.map_congr_left
    intro j _
    simp only [Function.comp_def, Nat.add_assoc]
  · have heq : lo = hi := by omega
    subst heq
    simp

private theorem stmtsFoot_append (a b : List Stmt) (s : BlockState) :
    stmtsFoot (a ++ b) s = Foot.seq (stmtsFoot a s)
      (match stepStmts a s with | some t => stmtsFoot b t | none => (∅, ∅)) := by
  induction a generalizing s with
  | nil => simp [stmtsFoot, Foot.seq]
  | cons st rest ih =>
    simp only [List.cons_append, stmtsFoot, stepStmts]
    cases hs : stepStmt st s with
    | none => simp [Foot.seq]
    | some m =>
      simp only []
      rw [ih m]
      cases stepStmts rest m <;> simp [Foot.seq, Set.union_assoc]

private theorem stmtsFoot_empty_append {a b : List Stmt} {s t : BlockState}
    (he : Concurrent.Footprint.Empty a) (hr : stepStmts a s = some t) :
    stmtsFoot (a ++ b) s = stmtsFoot b t := by
  rw [stmtsFoot_append, he s, hr]
  simp [Foot.seq]

private theorem stmtsFoot_append_empty {a b : List Stmt} {s : BlockState}
    (he : Concurrent.Footprint.Empty b) :
    stmtsFoot (a ++ b) s = stmtsFoot a s := by
  rw [stmtsFoot_append]
  cases stepStmts a s with
  | none => simp [Foot.seq]
  | some t => simp only [he t, Foot.seq, Set.union_empty]

private theorem empty_assign_int (nm : RegName) (v : Int) :
    Concurrent.Footprint.Empty [.assign .int [] nm (.constInt v)] :=
  Concurrent.Footprint.cons (Concurrent.Footprint.assign (fun _ => by simp [opReads])) Concurrent.Footprint.nil

/-! ### Step 1: Prologue evaluation (`cfg.preCode`) -/

private theorem preCode_noAtomic : noAtomicStmts cfg.preCode = Bool.true := rfl
private theorem headerCode_noAtomic : noAtomicStmts cfg.headerCode = Bool.true := rfl
private theorem selectCode_noAtomic : noAtomicStmts cfg.selectCode = Bool.true := rfl
private theorem preWaitCode_noAtomic : noAtomicStmts cfg.preWaitCode = Bool.true := rfl
private theorem postWaitCode_noAtomic : noAtomicStmts cfg.postWaitCode = Bool.true := rfl
private theorem workCode_noAtomic : noAtomicStmts cfg.workCode = Bool.true := rfl

private theorem preCode_empty : Concurrent.Footprint.Empty cfg.preCode := by
  apply Concurrent.Footprint.all_pure (Concurrent.Footprint.statement_empty 4)
  rfl

private theorem headerCode_empty : Concurrent.Footprint.Empty cfg.headerCode := by
  apply Concurrent.Footprint.all_pure (Concurrent.Footprint.statement_empty 4)
  rfl

private theorem selectCode_empty : Concurrent.Footprint.Empty cfg.selectCode := by
  apply Concurrent.Footprint.all_pure (Concurrent.Footprint.statement_empty 4)
  rfl

private theorem preWaitCode_empty : Concurrent.Footprint.Empty cfg.preWaitCode := by
  apply Concurrent.Footprint.all_pure (Concurrent.Footprint.statement_empty 4)
  rfl

private theorem postWaitCode_empty : Concurrent.Footprint.Empty cfg.postWaitCode := by
  have hcode : cfg.postWaitCode =
      [.assign .nat [] "observed" (.ref .nat [] siteRes),
       .assign .bool [] "tile_ready" (.boolAnd .nil (.ref .bool [] "tile_ready")
         (.eq .nat .nil (.ref .nat [] "observed") (.constNat cfg.value)))] := rfl
  rw [hcode]
  exact Concurrent.Footprint.cons (Concurrent.Footprint.assign (fun _ => by simp [opReads]))
    (Concurrent.Footprint.cons (Concurrent.Footprint.assign (fun _ => by simp [opReads]))
      Concurrent.Footprint.nil)

private theorem eval_ceil (s : BlockState) (dim : RegName) (d b : Nat)
    (hreg : s.regs .int [] dim = some (Tile.scalar (d : Int))) (hb : 0 < b) :
    evalOp (divi (addi (vr dim) (subi (ni b) (.constInt 1))) (ni b)) s =
      some (Tile.scalar (Geometry.cdiv d b : Int)) := by
  have ev := literal s b
  have num : evalOp (addi (vr dim) (subi (ni b) (.constInt 1))) s =
      some (Tile.scalar (dtype := .int) ((d : Int) + ((b : Int) - 1))) := by
    rw [addi, subi, evalOp_add, evalOp_sub, vr, evalOp_ref, hreg, ev, evalOp]; rfl
  rw [divi, eval_truncDiv_of_eq _ _ _ s _ _ num (eval_nz _ _ _ ev hb)]
  apply congrArg some; ext _
  change ((d : Int) + ((b : Int) - 1)).tdiv b = _
  rw [Geometry.cdiv, Int.ofNat_tdiv, Int.ofNat_sub (by omega : 1 ≤ d + b), Int.natCast_add]
  congr 1; omega

private theorem eval_mkDesc (s : BlockState) (region : RegionName) (strideReg : RegName) (r c br bc : Nat)
    (reg : s.regs .int [] strideReg = some (Tile.scalar (c : Int))) :
    evalOp (.makeBlockPtrDynMetadata region (.constNat 0) [r, c] [br, bc]
      [.castIntToNat (.ref .int [] strideReg), .constNat 1] [.constNat 0, .constNat 0]) s =
      some (GemmSegment.descriptor region 0 r c br bc) := by
  rw [evalOp]; simp only [List.mapM_cons, List.mapM_nil, evalOp_constNat, Option.bind_eq_bind, Option.bind]
  erw [evalOp, evalOp_ref, reg]; rfl

private theorem eval_prologue (s : BlockState) (pid : Nat)
    (hpid : s.pids 0 = pid) (hpidLt : pid < cfg.sms.val)
    (hm : s.regs .int [] "M" = some (Tile.scalar (cfg.M : Int)))
    (hn : s.regs .int [] "N" = some (Tile.scalar (cfg.N : Int)))
    (hk : s.regs .int [] "K" = some (Tile.scalar (cfg.K : Int))) :
    ∃ out, stepStmts cfg.preCode s = some out ∧
      out.mem = s.mem ∧
      cfg.TurnEntry pid 0 out ∧
      iterationBindings out "_" (.intRange first last stride) =
        some (outerRange 0 (cfg.ctaTurns pid * cfg.nk)) := by
  have hpre : cfg.preCode =
      [.assign .nat [] "start_pid" (.programId 0),
       seti "num_pid_m" (divi (addi (vr "M") (subi (ni cfg.bm) (.constInt 1))) (ni cfg.bm)),
       seti "num_pid_n" (divi (addi (vr "N") (subi (ni cfg.bn) (.constInt 1))) (ni cfg.bn)),
       seti "k_tiles" (divi (addi (vr "K") (subi (ni cfg.bk) (.constInt 1))) (ni cfg.bk)),
       seti "num_tiles" (muli (vr "num_pid_m") (vr "num_pid_n")),
       .assign .nat [] "node_id" (.floorDiv .nat .nil (.constNat cfg.rank) (.constNat cfg.l)),
       .assign .nat [] "nnodes" (.floorDiv .nat .nil (.constNat cfg.w) (.constNat cfg.l)),
       .assign .blockPtr [cfg.bm, cfg.bk] "a_desc" (.makeBlockPtrDynMetadata "A" (.constNat 0) [cfg.M, cfg.K] [cfg.bm, cfg.bk] [.castIntToNat (vr "K"), .constNat 1] [.constNat 0, .constNat 0]),
       .assign .blockPtr [cfg.bn, cfg.bk] "b_desc" (.makeBlockPtrDynMetadata "B" (.constNat 0) [cfg.N, cfg.K] [cfg.bn, cfg.bk] [.castIntToNat (vr "K"), .constNat 1] [.constNat 0, .constNat 0]),
       .assign .blockPtr [cfg.bm, cfg.bn] "c_desc" (.makeBlockPtrDynMetadata "C" (.constNat 0) [cfg.M, cfg.N] [cfg.bm, cfg.bn] [.castIntToNat (vr "N"), .constNat 1] [.constNat 0, .constNat 0])] ++
      turnOps cfg.sms.val ++
      [seti "tile_id" (.intToSigned 32 (subi (.intToSigned 32 (.castNatToInt (.ref .nat [] "start_pid"))) (.constInt cfg.sms.val))),
       seti "ki" (.constInt (-1)),
       .assign .bool [] "tile_ready" (.constBool Bool.false),
       .assign .int [] "pid_m" (.constInt 0),
       .assign .int [] "pid_n" (.constInt 0),
       .assign .int [] "offs_am" (.constInt 0),
       .assign .int [] "offs_bn" (.constInt 0),
       seti "M_per_rank" (divi (vr "M") (ni cfg.w)),
       seti "pid_ms_per_rank" (divi (addi (vr "M_per_rank") (subi (ni cfg.bm) (.constInt 1))) (ni cfg.bm)),
       seti "num_pid_in_group" (muli (ni 8) (vr "num_pid_n")),
       .assign .real [cfg.bm, cfg.bn] "accumulator" (.full [cfg.bm, cfg.bn] (.const 0))] ++
      boundOps := rfl
  let s0 := s.setReg "start_pid" .nat [] (Tile.scalar pid)
  let s1 := slot s0 "num_pid_m" cfg.nr
  let s2 := slot s1 "num_pid_n" cfg.nc
  let s3 := slot s2 "k_tiles" cfg.nk
  let s4 := slot s3 "num_tiles" cfg.total
  let s5 := s4.setReg "node_id" .nat [] (Tile.scalar (cfg.rank / cfg.l))
  let s6 := s5.setReg "nnodes" .nat [] (Tile.scalar (cfg.w / cfg.l))
  let s7 := s6.setReg "a_desc" .blockPtr [cfg.bm, cfg.bk] (GemmSegment.descriptor "A" 0 cfg.M cfg.K cfg.bm cfg.bk)
  let s8 := s7.setReg "b_desc" .blockPtr [cfg.bn, cfg.bk] (GemmSegment.descriptor "B" 0 cfg.N cfg.K cfg.bn cfg.bk)
  let s9 := s8.setReg "c_desc" .blockPtr [cfg.bm, cfg.bn] (GemmSegment.descriptor "C" 0 cfg.M cfg.N cfg.bm cfg.bn)
  have h0 : stepStmt (.assign .nat [] "start_pid" (.programId 0)) s = some s0 := by simp [stepStmt, hpid, s0]
  have h1 := nat_step s0 "num_pid_m" _ cfg.nr (eval_ceil s0 "M" cfg.M cfg.bm (by simpa [s0] using hm) cfg.posBM)
  have h2 := nat_step s1 "num_pid_n" _ cfg.nc (eval_ceil s1 "N" cfg.N cfg.bn (by simpa [s1, s0] using hn) cfg.posBN)
  have h3 := nat_step s2 "k_tiles" _ cfg.nk (eval_ceil s2 "K" cfg.K cfg.bk (by simpa [s2, s1, s0] using hk) cfg.posBK)
  have h4 := nat_step s3 "num_tiles" _ cfg.total (eval_muli (vr "num_pid_m") (vr "num_pid_n") s3 cfg.nr cfg.nc
    (by simp [vr, s3, s2, s1, slot]) (by simp [vr, s3, s2, slot]))
  have h5 : stepStmt (.assign .nat [] "node_id" (.floorDiv .nat .nil (.constNat cfg.rank) (.constNat cfg.l))) s4 = some s5 := by
    simp [stepStmt, evalOp, Tile.bop, IntegralDType.floorDiv, s5]
  have h6 : stepStmt (.assign .nat [] "nnodes" (.floorDiv .nat .nil (.constNat cfg.w) (.constNat cfg.l))) s5 = some s6 := by
    simp [stepStmt, evalOp, Tile.bop, IntegralDType.floorDiv, s6]
  have h7 : stepStmt (.assign .blockPtr [cfg.bm, cfg.bk] "a_desc" _) s6 = some s7 :=
    stepStmt_assign_eq_some (eval_mkDesc s6 "A" "K" cfg.M cfg.K cfg.bm cfg.bk (by simpa [s6, s5, s4, s3, s2, s1, s0] using hk))
  have h8 : stepStmt (.assign .blockPtr [cfg.bn, cfg.bk] "b_desc" _) s7 = some s8 :=
    stepStmt_assign_eq_some (eval_mkDesc s7 "B" "K" cfg.N cfg.K cfg.bn cfg.bk (by simpa [s7, s6, s5, s4, s3, s2, s1, s0] using hk))
  have h9 : stepStmt (.assign .blockPtr [cfg.bm, cfg.bn] "c_desc" _) s8 = some s9 :=
    stepStmt_assign_eq_some (eval_mkDesc s8 "C" "N" cfg.M cfg.N cfg.bm cfg.bn (by simpa [s8, s7, s6, s5, s4, s3, s2, s1, s0] using hn))
  have hpart1 : stepStmts _ s = some s9 :=
    (stepStmts.cons_some h0).trans ((stepStmts.cons_some h1).trans ((stepStmts.cons_some h2).trans
    ((stepStmts.cons_some h3).trans ((stepStmts.cons_some h4).trans ((stepStmts.cons_some h5).trans
    ((stepStmts.cons_some h6).trans ((stepStmts.cons_some h7).trans ((stepStmts.cons_some h8).trans
    ((stepStmts.cons_some h9).trans stepStmts.nil)))))))))
  let s10 := budgetState s9 cfg.total cfg.sms.val pid
  have hpart2 : stepStmts (turnOps cfg.sms.val) s9 = some s10 :=
    budget_run s9 cfg.total pid cfg.sms.val
      (by simp [s9, s8, s7, s6, s5, s4, slot])
      (by simp [s9, s8, s7, s6, s5, s4, s3, s2, s1, s0, slot]) cfg.posSMS
  have h10_start : s10.regs .nat [] "start_pid" = some (Tile.scalar pid) := by
    dsimp only [s10, budgetState]; split <;> simp [s9, s8, s7, s6, s5, s4, s3, s2, s1, s0, slot]
  have h10_M : s10.regs .int [] "M" = some (Tile.scalar (cfg.M : Int)) := by
    dsimp only [s10, budgetState]; split <;> simpa [s9, s8, s7, s6, s5, s4, s3, s2, s1, s0, slot] using hm
  have h10_N : s10.regs .int [] "N" = some (Tile.scalar (cfg.N : Int)) := by
    dsimp only [s10, budgetState]; split <;> simpa [s9, s8, s7, s6, s5, s4, s3, s2, s1, s0, slot] using hn
  have h10_K : s10.regs .int [] "K" = some (Tile.scalar (cfg.K : Int)) := by
    dsimp only [s10, budgetState]; split <;> simpa [s9, s8, s7, s6, s5, s4, s3, s2, s1, s0, slot] using hk
  have h10_nr : s10.regs .int [] "num_pid_m" = some (Tile.scalar (cfg.nr : Int)) := by
    dsimp only [s10, budgetState]; split <;> simp [s9, s8, s7, s6, s5, s4, s3, s2, s1, slot]
  have h10_nc : s10.regs .int [] "num_pid_n" = some (Tile.scalar (cfg.nc : Int)) := by
    dsimp only [s10, budgetState]; split <;> simp [s9, s8, s7, s6, s5, s4, s3, s2, slot]
  have h10_nk : s10.regs .int [] "k_tiles" = some (Tile.scalar (cfg.nk : Int)) := by
    dsimp only [s10, budgetState]; split <;> simp [s9, s8, s7, s6, s5, s4, s3, slot]
  have h10_tot : s10.regs .int [] "num_tiles" = some (Tile.scalar (cfg.total : Int)) := by
    dsimp only [s10, budgetState]; split <;> simp [s9, s8, s7, s6, s5, s4, slot]
  have h10_nid : s10.regs .nat [] "node_id" = some (Tile.scalar (cfg.rank / cfg.l)) := by
    dsimp only [s10, budgetState]; split <;> simp [s9, s8, s7, s6, s5, slot]
  have h10_nn : s10.regs .nat [] "nnodes" = some (Tile.scalar (cfg.w / cfg.l)) := by
    dsimp only [s10, budgetState]; split <;> simp [s9, s8, s7, s6, slot]
  have h10_dA : s10.regs .blockPtr [cfg.bm, cfg.bk] "a_desc" = some (GemmSegment.descriptor "A" 0 cfg.M cfg.K cfg.bm cfg.bk) := by
    dsimp only [s10, budgetState]; split <;> simp [s9, s8, s7, slot]
  have h10_dB : s10.regs .blockPtr [cfg.bn, cfg.bk] "b_desc" = some (GemmSegment.descriptor "B" 0 cfg.N cfg.K cfg.bn cfg.bk) := by
    dsimp only [s10, budgetState]; split <;> simp [s9, s8, slot]
  have h10_dC : s10.regs .blockPtr [cfg.bm, cfg.bn] "c_desc" = some (GemmSegment.descriptor "C" 0 cfg.M cfg.N cfg.bm cfg.bn) := by
    dsimp only [s10, budgetState]; split <;> simp [s9, slot]
  have h10_tpsm : s10.regs .int [] "tiles_per_SM" = some (Tile.scalar (cfg.ctaTurns pid : Int)) := by
    dsimp only [s10, budgetState, ctaTurns, turns]; split <;> simp [slot, BlockState.setReg_same]
  have h10_mem : s10.mem = s.mem := by dsimp only [s10, budgetState]; split <;> rfl
  have h10_stat12 :
      s10.regs .int [] "M" = some (Tile.scalar (cfg.M : Int)) ∧
      s10.regs .int [] "N" = some (Tile.scalar (cfg.N : Int)) ∧
      s10.regs .int [] "K" = some (Tile.scalar (cfg.K : Int)) ∧
      s10.regs .int [] "num_pid_m" = some (Tile.scalar (cfg.nr : Int)) ∧
      s10.regs .int [] "num_pid_n" = some (Tile.scalar (cfg.nc : Int)) ∧
      s10.regs .int [] "k_tiles" = some (Tile.scalar (cfg.nk : Int)) ∧
      s10.regs .int [] "num_tiles" = some (Tile.scalar (cfg.total : Int)) ∧
      s10.regs .nat [] "node_id" = some (Tile.scalar (cfg.rank / cfg.l)) ∧
      s10.regs .nat [] "nnodes" = some (Tile.scalar (cfg.w / cfg.l)) ∧
      s10.regs .blockPtr [cfg.bm, cfg.bk] "a_desc" = some (GemmSegment.descriptor "A" 0 cfg.M cfg.K cfg.bm cfg.bk) ∧
      s10.regs .blockPtr [cfg.bn, cfg.bk] "b_desc" = some (GemmSegment.descriptor "B" 0 cfg.N cfg.K cfg.bn cfg.bk) ∧
      s10.regs .blockPtr [cfg.bm, cfg.bn] "c_desc" = some (GemmSegment.descriptor "C" 0 cfg.M cfg.N cfg.bm cfg.bn) :=
    ⟨h10_M, h10_N, h10_K, h10_nr, h10_nc, h10_nk, h10_tot, h10_nid, h10_nn, h10_dA, h10_dB, h10_dC⟩
  let tail11 : List Stmt :=
    [seti "tile_id" (.intToSigned 32 (subi (.intToSigned 32 (.castNatToInt (.ref .nat [] "start_pid"))) (.constInt cfg.sms.val))),
     seti "ki" (.constInt (-1)),
     .assign .bool [] "tile_ready" (.constBool Bool.false),
     .assign .int [] "pid_m" (.constInt 0),
     .assign .int [] "pid_n" (.constInt 0),
     .assign .int [] "offs_am" (.constInt 0),
     .assign .int [] "offs_bn" (.constInt 0),
     seti "M_per_rank" (divi (vr "M") (ni cfg.w)),
     seti "pid_ms_per_rank" (divi (addi (vr "M_per_rank") (subi (ni cfg.bm) (.constInt 1))) (ni cfg.bm)),
     seti "num_pid_in_group" (muli (ni 8) (vr "num_pid_n")),
     .assign .real [cfg.bm, cfg.bn] "accumulator" (.full [cfg.bm, cfg.bn] (.const 0))]
  have hkeep : ∀ (ss : List Stmt) (a b : BlockState) (nm : RegName) {d : TileDType} {sh : TileShape},
      ss.all (fun st => match st with | .assign _ _ dst _ => decide (dst ≠ nm) | _ => Bool.false) = Bool.true →
      stepStmts ss a = some b → b.regs d sh nm = a.regs d sh nm := by
    intro ss; induction ss with
    | nil => intro a b _ _ _ _ hr; simp only [stepStmts, Option.some.injEq] at hr; subst b; rfl
    | cons st rest ih =>
      intro a b nm d sh hall hr
      simp only [List.all_cons, Bool.and_eq_true] at hall
      rw [stepStmts] at hr
      cases hst : stepStmt st a with
      | none => simp [hst] at hr
      | some m =>
        refine (ih m b nm hall.2 (by simpa [hst] using hr)).trans ?_
        cases st with
        | assign d' sh' dst val =>
          simp only [decide_eq_true_eq] at hall
          rw [stepStmt] at hst
          cases hev : evalOp val a <;> simp [hev] at hst
          cases hst
          exact BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (Ne.symm hall.1)
        | _ => cases hall.1
  let s11 := slot s10 "tile_id" ((pid : Int) - (cfg.sms.val : Int))
  have h11 : stepStmt (seti "tile_id" (.intToSigned 32 (subi (.intToSigned 32 (.castNatToInt (.ref .nat [] "start_pid"))) (.constInt cfg.sms.val)))) s10 = some s11 := by
    apply stepStmt_assign_eq_some
    have hpid32 : (BitVec.ofInt 32 (pid : Int)).toInt = (pid : Int) := by
      apply BitVec.toInt_ofInt_eq_self (by decide)
      · have := cfg.sms.isLt; omega
      · have := cfg.sms.isLt; omega
    have hsub32 : (BitVec.ofInt 32 ((pid : Int) - (cfg.sms.val : Int))).toInt = (pid : Int) - (cfg.sms.val : Int) := by
      apply BitVec.toInt_ofInt_eq_self (by decide)
      · have := cfg.sms.isLt; omega
      · have := cfg.sms.isLt; omega
    have hcast : evalOp (.castNatToInt (.ref .nat [] "start_pid")) s10 = some (Tile.scalar (pid : Int)) := by
      rw [evalOp, evalOp_ref, h10_start]; rfl
    have hinner : evalOp (.intToSigned 32 (.castNatToInt (.ref .nat [] "start_pid"))) s10 = some (Tile.scalar (pid : Int)) := by
      rw [eval_intToSigned, hcast]; apply congrArg some; ext _; exact hpid32
    have hdiff : evalOp (subi (.intToSigned 32 (.castNatToInt (.ref .nat [] "start_pid"))) (.constInt cfg.sms.val)) s10 =
        some (Tile.scalar ((pid : Int) - (cfg.sms.val : Int))) := by
      rw [subi, evalOp_sub, hinner, evalOp]; rfl
    rw [eval_intToSigned, hdiff]; apply congrArg some; ext _; exact hsub32
  let s12 := slot s11 "ki" (-1)
  let s13 := s12.setReg "tile_ready" .bool [] (Tile.scalar Bool.false)
  let s14 := s13.setReg "pid_m" .int [] (Tile.scalar 0)
  let s15 := s14.setReg "pid_n" .int [] (Tile.scalar 0)
  let s16 := s15.setReg "offs_am" .int [] (Tile.scalar 0)
  let s17 := s16.setReg "offs_bn" .int [] (Tile.scalar 0)
  let s18 := slot s17 "M_per_rank" cfg.rows
  let s19 := slot s18 "pid_ms_per_rank" cfg.perRank
  let s20 := slot s19 "num_pid_in_group" (8 * cfg.nc : Nat)
  let s21 := s20.setReg "accumulator" .real [cfg.bm, cfg.bn] cfg.zeroAcc
  let s22 := slot s21 first 0
  let s23 := slot s22 last ((cfg.nk * cfg.ctaTurns pid : Nat) : Int)
  let s24 := s23.setReg stride .nat [] (Tile.scalar 1)
  have h12 : stepStmt (seti "ki" (.constInt (-1))) s11 = some s12 := by simp [seti, stepStmt, evalOp, s12, slot]
  have h13 : stepStmt (.assign .bool [] "tile_ready" (.constBool Bool.false)) s12 = some s13 := by simp [stepStmt, evalOp, s13]
  have h14 : stepStmt (.assign .int [] "pid_m" (.constInt 0)) s13 = some s14 := by simp only [stepStmt, evalOp, s14]; rfl'
  have h15 : stepStmt (.assign .int [] "pid_n" (.constInt 0)) s14 = some s15 := by simp only [stepStmt, evalOp, s15]; rfl'
  have h16 : stepStmt (.assign .int [] "offs_am" (.constInt 0)) s15 = some s16 := by simp only [stepStmt, evalOp, s16]; rfl'
  have h17 : stepStmt (.assign .int [] "offs_bn" (.constInt 0)) s16 = some s17 := by simp only [stepStmt, evalOp, s17]; rfl'
  have h10_to_17 : stepStmts (tail11.take 7) s10 = some s17 :=
    (stepStmts.cons_some h11).trans ((stepStmts.cons_some h12).trans ((stepStmts.cons_some h13).trans
    ((stepStmts.cons_some h14).trans ((stepStmts.cons_some h15).trans ((stepStmts.cons_some h16).trans
    ((stepStmts.cons_some h17).trans stepStmts.nil))))))
  have h17_M : s17.regs .int [] "M" = some (Tile.scalar (cfg.M : Int)) :=
    (hkeep _ s10 s17 "M" (by rfl) h10_to_17).trans h10_M
  have h18 : stepStmt (seti "M_per_rank" (divi (vr "M") (ni cfg.w))) s17 = some s18 := by
    have hq : cfg.M / cfg.w = cfg.rows := Nat.mul_div_cancel_left cfg.rows cfg.posW
    have := nat_step s17 "M_per_rank" _ (cfg.M / cfg.w) (eval_divi (hb := cfg.posW) (vr "M") (ni cfg.w) s17 cfg.M cfg.w
      (by rw [vr, evalOp_ref]; exact h17_M) (literal s17 cfg.w))
    simpa [hq, s18] using this
  have h19 : stepStmt (seti "pid_ms_per_rank" (divi (addi (vr "M_per_rank") (subi (ni cfg.bm) (.constInt 1))) (ni cfg.bm))) s18 = some s19 :=
    nat_step s18 "pid_ms_per_rank" _ cfg.perRank (eval_ceil s18 "M_per_rank" cfg.rows cfg.bm (BlockState.setReg_same ..) cfg.posBM)
  have h10_to_19 : stepStmts (tail11.take 9) s10 = some s19 :=
    stepStmts.append_some_iff.mpr ⟨s17, h10_to_17, (stepStmts.cons_some h18).trans ((stepStmts.cons_some h19).trans stepStmts.nil)⟩
  have h19_nc : s19.regs .int [] "num_pid_n" = some (Tile.scalar (cfg.nc : Int)) :=
    (hkeep _ s10 s19 "num_pid_n" (by rfl) h10_to_19).trans h10_nc
  have h20 : stepStmt (seti "num_pid_in_group" (muli (ni 8) (vr "num_pid_n"))) s19 = some s20 :=
    nat_step s19 "num_pid_in_group" _ (8 * cfg.nc) (eval_muli (ni 8) (vr "num_pid_n") s19 8 cfg.nc (literal s19 8)
      (by rw [vr, evalOp_ref]; exact h19_nc))
  have h21 : stepStmt (.assign .real [cfg.bm, cfg.bn] "accumulator" (.full [cfg.bm, cfg.bn] (.const 0))) s20 = some s21 := by
    apply stepStmt_assign_eq_some; erw [evalOp_full, evalOp_const]; rfl
  have hpart3 : stepStmts tail11 s10 = some s21 :=
    stepStmts.append_some_iff.mpr ⟨s19, h10_to_19, (stepStmts.cons_some h20).trans ((stepStmts.cons_some h21).trans stepStmts.nil)⟩
  have h22 : stepStmt (seti first (.constInt 0)) s21 = some s22 := by simp [seti, stepStmt, evalOp, s22, slot]
  have h10_to_22 : stepStmts (tail11 ++ [seti first (.constInt 0)]) s10 = some s22 :=
    stepStmts.append_some_iff.mpr ⟨s21, hpart3, (stepStmts.cons_some h22).trans stepStmts.nil⟩
  have h22_nk : s22.regs .int [] "k_tiles" = some (Tile.scalar (cfg.nk : Int)) :=
    (hkeep _ s10 s22 "k_tiles" (by rfl) h10_to_22).trans h10_nk
  have h22_tpsm : s22.regs .int [] "tiles_per_SM" = some (Tile.scalar (cfg.ctaTurns pid : Int)) :=
    (hkeep _ s10 s22 "tiles_per_SM" (by rfl) h10_to_22).trans h10_tpsm
  have h23 : stepStmt (seti last (muli (vr "k_tiles") (vr "tiles_per_SM"))) s22 = some s23 :=
    nat_step s22 last _ (cfg.nk * cfg.ctaTurns pid) (eval_muli (vr "k_tiles") (vr "tiles_per_SM") s22 cfg.nk (cfg.ctaTurns pid)
      (by rw [vr, evalOp_ref]; exact h22_nk) (by rw [vr, evalOp_ref]; exact h22_tpsm))
  have h24 : stepStmt (.assign .nat [] stride (.constNat 1)) s23 = some s24 := by simp [stepStmt, s24]
  have hpart4 : stepStmts boundOps s21 = some s24 :=
    (stepStmts.cons_some h22).trans ((stepStmts.cons_some h23).trans ((stepStmts.cons_some h24).trans stepStmts.nil))
  have h10_to_24 : stepStmts (tail11 ++ boundOps) s10 = some s24 :=
    stepStmts.append_some_iff.mpr ⟨s21, hpart3, hpart4⟩
  have hfull : stepStmts cfg.preCode s = some s24 := by
    rw [hpre]
    exact stepStmts.append_some_iff.mpr ⟨s21,
      stepStmts.append_some_iff.mpr ⟨s10,
        stepStmts.append_some_iff.mpr ⟨s9, hpart1, hpart2⟩, hpart3⟩, hpart4⟩
  have h18_to_24 : stepStmts (tail11.drop 8 ++ boundOps) s18 = some s24 :=
    stepStmts.append_some_iff.mpr ⟨s21,
      (stepStmts.cons_some h19).trans ((stepStmts.cons_some h20).trans ((stepStmts.cons_some h21).trans stepStmts.nil)), hpart4⟩
  have h19_to_24 : stepStmts (tail11.drop 9 ++ boundOps) s19 = some s24 :=
    stepStmts.append_some_iff.mpr ⟨s21, (stepStmts.cons_some h20).trans ((stepStmts.cons_some h21).trans stepStmts.nil), hpart4⟩
  have h20_to_24 : stepStmts (tail11.drop 10 ++ boundOps) s20 = some s24 :=
    stepStmts.append_some_iff.mpr ⟨s21, (stepStmts.cons_some h21).trans stepStmts.nil, hpart4⟩
  have h11_to_24 : stepStmts (tail11.drop 1 ++ boundOps) s11 = some s24 := by
    have htail1 : tail11 = tail11.take 1 ++ tail11.drop 1 := (List.take_append_drop 1 tail11).symm
    have hrun := h10_to_24
    rw [htail1, List.append_assoc] at hrun
    have htake : stepStmts (tail11.take 1) s10 = some s11 := (stepStmts.cons_some h11).trans stepStmts.nil
    rw [stepStmts.append_some htake] at hrun
    exact hrun
  have h12_to_24 : stepStmts (tail11.drop 2 ++ boundOps) s12 = some s24 := by
    have htail2 : tail11 = tail11.take 2 ++ tail11.drop 2 := (List.take_append_drop 2 tail11).symm
    have hrun := h10_to_24
    rw [htail2, List.append_assoc] at hrun
    have htake : stepStmts (tail11.take 2) s10 = some s12 := (stepStmts.cons_some h11).trans ((stepStmts.cons_some h12).trans stepStmts.nil)
    rw [stepStmts.append_some htake] at hrun
    exact hrun
  refine ⟨s24, hfull, h10_mem, ?_, ?_⟩
  · have hstat : cfg.StaticRegs s24 :=
      ⟨(hkeep _ s10 s24 "M" (by rfl) h10_to_24).trans h10_stat12.1,
       (hkeep _ s10 s24 "N" (by rfl) h10_to_24).trans h10_stat12.2.1,
       (hkeep _ s10 s24 "K" (by rfl) h10_to_24).trans h10_stat12.2.2.1,
       (hkeep _ s10 s24 "num_pid_m" (by rfl) h10_to_24).trans h10_stat12.2.2.2.1,
       (hkeep _ s10 s24 "num_pid_n" (by rfl) h10_to_24).trans h10_stat12.2.2.2.2.1,
       (hkeep _ s10 s24 "k_tiles" (by rfl) h10_to_24).trans h10_stat12.2.2.2.2.2.1,
       (hkeep _ s10 s24 "num_tiles" (by rfl) h10_to_24).trans h10_stat12.2.2.2.2.2.2.1,
       (hkeep _ s10 s24 "node_id" (by rfl) h10_to_24).trans h10_stat12.2.2.2.2.2.2.2.1,
       (hkeep _ s10 s24 "nnodes" (by rfl) h10_to_24).trans h10_stat12.2.2.2.2.2.2.2.2.1,
       (hkeep _ s10 s24 "a_desc" (by rfl) h10_to_24).trans h10_stat12.2.2.2.2.2.2.2.2.2.1,
       (hkeep _ s10 s24 "b_desc" (by rfl) h10_to_24).trans h10_stat12.2.2.2.2.2.2.2.2.2.2.1,
       (hkeep _ s10 s24 "c_desc" (by rfl) h10_to_24).trans h10_stat12.2.2.2.2.2.2.2.2.2.2.2,
       (hkeep _ s18 s24 "M_per_rank" (by rfl) h18_to_24).trans (BlockState.setReg_same ..),
       (hkeep _ s19 s24 "pid_ms_per_rank" (by rfl) h19_to_24).trans (BlockState.setReg_same ..),
       (hkeep _ s20 s24 "num_pid_in_group" (by rfl) h20_to_24).trans (BlockState.setReg_same ..)⟩
    refine ⟨hstat, ?_, Or.inl ((hkeep _ s12 s24 "ki" (by rfl) h12_to_24).trans (BlockState.setReg_same ..)),
      (hkeep _ s21 s24 "accumulator" (by rfl) hpart4).trans (BlockState.setReg_same ..)⟩
    have htid24 : s24.regs .int [] "tile_id" = some (Tile.scalar ((pid : Int) - (cfg.sms.val : Int))) :=
      (hkeep _ s11 s24 "tile_id" (by rfl) h11_to_24).trans (BlockState.setReg_same ..)
    change s24.regs .int [] "tile_id" = some (Tile.scalar (((pid + 0 * cfg.sms.val : Nat) : Int) - (cfg.sms.val : Int)))
    simpa only [Nat.zero_mul, Nat.add_zero] using htid24
  · have hf : intReg s24 first = some 0 := by
      unfold intReg
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_same]; rfl
    have hl : intReg s24 last = some ((cfg.nk * cfg.ctaTurns pid : Nat) : Int) := by
      unfold intReg
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_same]; rfl
    have hs : natReg s24 stride = some 1 := by unfold natReg; rw [BlockState.setReg_same]; rfl
    simp only [iterationBindings, hf, hl, hs, bind, Option.bind_some, pure, guard, ne_eq, one_ne_zero,
      not_false_eq_true, if_true]
    congr 1
    have hstep := intBindings_step1 "_" 0 (cfg.nk * cfg.ctaTurns pid) (Nat.zero_le _)
    simp only [Nat.sub_zero, Nat.zero_add, Int.natCast_zero] at hstep
    rw [hstep, Nat.mul_comm cfg.nk]
    unfold outerRange outerBinding
    simp only [Nat.zero_add]

/-! ### Step 2: Turn selection (`header` + `select`) on a general `TurnEntry` state -/

private theorem eval_header_first {s : BlockState} {pid turn : Nat} (he : cfg.TurnEntry pid turn s) :
    ∃ out, stepStmts cfg.headerCode s = some out ∧ out.mem = s.mem ∧
      out.regs .int [] "ki" = some (Tile.scalar 0) ∧
      out.regs .bool [] condReg = some (Tile.scalar Bool.true) ∧
      cfg.StaticRegs out ∧
      out.regs .int [] "tile_id" = s.regs .int [] "tile_id" ∧
      out.regs .real [cfg.bm, cfg.bn] "accumulator" = some cfg.zeroAcc := by
  have hcode : cfg.headerCode = [
      .assign .int [] "ki" (.where (.eq .int .nil (vr "ki") (subi (vr "k_tiles") (.constInt 1)))
        (.constInt 0) (addi (vr "ki") (.constInt 1))),
      .assign .bool [] condReg (.eq .int .nil (vr "ki") (.constInt 0))] := rfl
  let s1 := s.setReg "ki" .int [] (Tile.scalar 0)
  let s2 := s1.setReg condReg .bool [] (Tile.scalar Bool.true)
  have h1 : stepStmt (.assign .int [] "ki" (.where (.eq .int .nil (vr "ki") (subi (vr "k_tiles") (.constInt 1)))
        (.constInt 0) (addi (vr "ki") (.constInt 1)))) s = some s1 := by
    apply stepStmt_assign_eq_some
    unfold vr subi addi
    rcases he.kiReg with hk | hk
    · rw [evalOp_where]
      simp only [evalOp, evalOp_ref, hk, he.stat.kTiles, Tile.bop, Tile.cop,
        Tile.select, Tile.scalar, ComparableDType.eq, NumericDType.sub, NumericDType.add]
      apply congrArg some; ext _
      change (if decide ((-1 : Int) = (cfg.nk : Int) - 1) then (0 : Int) else (-1 : Int) + 1) = 0
      split <;> omega
    · rw [evalOp_where]
      simp only [evalOp, evalOp_ref, hk, he.stat.kTiles, Tile.bop, Tile.cop,
        Tile.select, Tile.scalar, ComparableDType.eq, NumericDType.sub, NumericDType.add]
      apply congrArg some; ext _
      change (if decide ((cfg.nk : Int) - 1 = (cfg.nk : Int) - 1) then (0 : Int) else ((cfg.nk : Int) - 1) + 1) = 0
      simp
  have h2 : stepStmt (.assign .bool [] condReg (.eq .int .nil (vr "ki") (.constInt 0))) s1 = some s2 := by
    apply stepStmt_assign_eq_some
    unfold vr; rw [evalOp]; erw [evalOp_ref, BlockState.setReg_same, evalOp]; rfl
  have h12 : stepStmts cfg.headerCode s = some s2 := by
    rw [hcode]
    exact (stepStmts.cons_some h1).trans ((stepStmts.cons_some h2).trans stepStmts.nil)
  exact ⟨s2, h12, rfl,
    by rw [show s2 = s1.setReg condReg .bool [] (Tile.scalar Bool.true) from rfl,
           BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]; exact BlockState.setReg_same ..,
    BlockState.setReg_same .., (he.stat.setReg (by decide) _).setReg (by decide) _,
    by rw [show s2 = s1.setReg condReg .bool [] (Tile.scalar Bool.true) from rfl,
           BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
           show s1 = s.setReg "ki" .int [] (Tile.scalar 0) from rfl,
           BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)],
    by rw [show s2 = s1.setReg condReg .bool [] (Tile.scalar Bool.true) from rfl,
           BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
           show s1 = s.setReg "ki" .int [] (Tile.scalar 0) from rfl,
           BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]; exact he.accReg⟩

private theorem eval_select {s : BlockState} {pid turn : Nat}
    (hpid : pid < cfg.activeCtas) (hturn : turn < cfg.ctaTurns pid)
    (hstat : cfg.StaticRegs s)
    (htid : s.regs .int [] "tile_id" = some (Tile.scalar ((cfg.tileId pid turn : Int) - (cfg.sms.val : Int))))
    (hki : s.regs .int [] "ki" = some (Tile.scalar 0))
    (hacc : s.regs .real [cfg.bm, cfg.bn] "accumulator" = some cfg.zeroAcc) :
    let t := cfg.tileId pid turn
    ∃ out, stepStmts cfg.selectCode s = some out ∧ out.mem = s.mem ∧
      cfg.WaitReady pid turn out ∧
      iterationBindings out "source_pe" (.intRange innerStart innerStop innerStep) =
        some (innerRange (cfg.rankBeg t) (cfg.rankEnd t)) := by
  intro t
  have htLt : t < cfg.total := cfg.tile_lt_total hpid hturn
  have htFit : t < 2^31 := lt_trans htLt cfg.total_lt
  have hcov := cfg.tile_coverage htLt
  have hsel : cfg.selectCode =
      groupedOps 8 cfg.sms.val ++
      [.ifThenElse (.eq .nat .nil (.ref .nat [] "nnodes") (.constNat 1))
        (oneOps cfg.rank cfg.w) (manyOps cfg.rank cfg.l)] ++
      intervalOps cfg.bm cfg.bn ++
      [.assign .bool [] "tile_ready" (.constBool Bool.true),
       seti innerStart (vr "rank_beg"),
       seti innerStop (addi (vr "rank_end") (.constInt 1)),
       .assign .nat [] innerStep (.constNat 1)] := rfl
  -- Part A: 6 grouped ops
  have hinside := (Grouped.bounds cfg.posNC (by decide : 0 < 8) htLt).1
  let span := 8 * cfg.nc
  let firstR := Grouped.firstRow cfg.nc 8 t
  let gsize := Grouped.height cfg.nr cfg.nc 8 t
  have hspan : 0 < span := Nat.mul_pos (by decide) cfg.posNC
  have hgsize : 0 < gsize := (Grouped.bounds cfg.posNC (by decide : 0 < 8) htLt).2.1
  let g1 := slot s "tile_id" t
  let g2 := slot g1 "group_id" (t / span : Nat)
  let g3 := slot g2 "first_pid_m" firstR
  let g4 := slot g3 "group_size_m" gsize
  let g5 := slot g4 "pid_m" (cfg.rawRow t)
  let g6 := slot g5 "pid_n" (cfg.colTile t)
  have hnarrow : evalOp (.intToSigned 32 (addi (vr "tile_id") (.constInt cfg.sms.val))) s =
      some (Tile.scalar (t : Int)) := by
    have hinc : evalOp (addi (vr "tile_id") (.constInt cfg.sms.val)) s = some (Tile.scalar (t : Int)) := by
      rw [addi, evalOp_add, vr, evalOp_ref, htid, evalOp]
      apply congrArg some; ext _
      change ((t : Int) - (cfg.sms.val : Int)) + (cfg.sms.val : Int) = (t : Int); omega
    rw [eval_intToSigned, hinc]
    have hfit : (BitVec.ofInt 32 (t : Int)).toInt = (t : Int) := by
      apply BitVec.toInt_ofInt_eq_self (by decide) <;> omega
    apply congrArg some; ext _; exact hfit
  have hrem : evalOp (subi (vr "num_pid_m") (vr "first_pid_m")) g3 =
      some (Tile.scalar ((cfg.nr - firstR : Nat) : Int)) := by
    have hle := Nat.le_of_lt hinside
    rw [subi, evalOp_sub, vr, evalOp_ref, evalOp_ref]
    have hnr3 : g3.regs .int [] "num_pid_m" = some (Tile.scalar (cfg.nr : Int)) := by
      simpa [g3, g2, g1, slot] using hstat.numM
    rw [hnr3, BlockState.setReg_same]
    apply congrArg some; ext _
    change (cfg.nr : Int) - (firstR : Int) = ((cfg.nr - firstR : Nat) : Int)
    omega
  have hmin : evalOp (smallest (subi (vr "num_pid_m") (vr "first_pid_m")) (ni 8)) g3 =
      some (Tile.scalar (gsize : Int)) := by
    simp only [smallest, evalOp, hrem, literal, bind, Option.bind_some, Tile.scalar, Tile.select,
      Tile.cop, ComparableDType.lt]
    apply congrArg some; ext _
    change (if decide (((cfg.nr - firstR : Nat) : Int) < (8 : Int)) then ((cfg.nr - firstR : Nat) : Int) else 8) =
      ((min (cfg.nr - firstR) 8 : Nat) : Int)
    simp only [decide_eq_true_eq]
    split <;> rename_i h
    · rw [min_eq_left (by omega : cfg.nr - firstR ≤ 8)]
    · rw [min_eq_right (by omega : 8 ≤ cfg.nr - firstR)]; rfl
  have hg_run : stepStmts (groupedOps 8 cfg.sms.val) s = some g6 := by
    unfold groupedOps
    have ha := nat_step s "tile_id" _ t hnarrow
    have hb := nat_step g1 "group_id" _ (t / span) (eval_divi (hb := hspan) (vr "tile_id") (vr "num_pid_in_group") g1 t span
      (by simp [vr, g1, slot])
      (by rw [vr, evalOp_ref]; simpa [g1, slot] using hstat.groupSpan))
    have hc := nat_step g2 "first_pid_m" _ firstR (eval_muli (vr "group_id") (ni 8) g2 (t / span) 8
      (by simp [vr, g2, slot]) (literal g2 8))
    have hd := nat_step g3 "group_size_m" _ gsize hmin
    have he := nat_step g4 "pid_m" _ (cfg.rawRow t) (eval_addi (vr "first_pid_m") (modi (vr "tile_id") (vr "group_size_m")) g4 firstR (t % gsize)
      (by rw [vr, evalOp_ref]; simp [g4, g3, slot])
      (eval_modi (hb := hgsize) (vr "tile_id") (vr "group_size_m") g4 t gsize (by rw [vr, evalOp_ref]; simp [g4, g3, g2, g1, slot]) (by simp [vr, g4, slot])))
    have hf := nat_step g5 "pid_n" _ (cfg.colTile t) (eval_divi (hb := hgsize) (modi (vr "tile_id") (vr "num_pid_in_group")) (vr "group_size_m") g5 (t % span) gsize
      (eval_modi (hb := hspan) (vr "tile_id") (vr "num_pid_in_group") g5 t span (by rw [vr, evalOp_ref]; simp [g5, g4, g3, g2, g1, slot])
        (by rw [vr, evalOp_ref]; simpa [g5, g4, g3, g2, g1, slot] using hstat.groupSpan))
      (by rw [vr, evalOp_ref]; simp [g5, g4, slot]))
    exact (stepStmts.cons_some ha).trans ((stepStmts.cons_some hb).trans ((stepStmts.cons_some hc).trans
      ((stepStmts.cons_some hd).trans ((stepStmts.cons_some he).trans ((stepStmts.cons_some hf).trans stepStmts.nil)))))
  have hg6_stat : cfg.StaticRegs g6 :=
    (((((hstat.setReg (by decide) _).setReg (by decide) _).setReg (by decide) _).setReg
      (by decide) _).setReg (by decide) _).setReg (by decide) _
  -- Part B: swizzle ifThenElse
  have hsw : ∃ ssw, stepStmt (.ifThenElse (.eq .nat .nil (.ref .nat [] "nnodes") (.constNat 1))
        (oneOps cfg.rank cfg.w) (manyOps cfg.rank cfg.l)) g6 = some ssw ∧
      ssw.mem = s.mem ∧ cfg.StaticRegs ssw ∧
      ssw.regs .int [] "tile_id" = some (Tile.scalar (t : Int)) ∧
      ssw.regs .int [] "ki" = some (Tile.scalar 0) ∧
      ssw.regs .int [] "pid_m" = some (Tile.scalar (cfg.physRow t : Int)) ∧
      ssw.regs .int [] "pid_n" = some (Tile.scalar (cfg.colTile t : Int)) ∧
      ssw.regs .real [cfg.bm, cfg.bn] "accumulator" = some cfg.zeroAcc := by
    have hcond : evalOp (.eq .nat .nil (.ref .nat [] "nnodes") (.constNat 1)) g6 =
        some (Tile.scalar (decide (cfg.w / cfg.l = 1))) := by
      rw [evalOp, evalOp_ref, hg6_stat.nnodes, evalOp]; rfl
    rw [stepStmt, hcond]
    by_cases h1 : cfg.w / cfg.l = 1
    · simp only [h1, decide_true, Tile.scalar]
      let a1 := g6.setReg "alpha" .int [] (Tile.scalar 0)
      let a2 := a1.setReg "beta" .int [] (Tile.scalar 0)
      let a3 := slot a2 "pid_m" (cfg.physRow t)
      -- The ported frontend types these Python integer literals as int.
      have ha1 : stepStmt (.assign .int [] "alpha" (.constInt 0)) g6 = some a1 := by simp only [stepStmt, evalOp, a1]; rfl'
      have ha2 : stepStmt (.assign .int [] "beta" (.constInt 0)) a1 = some a2 := by simp only [stepStmt, evalOp, a2]; rfl'
      have hrm : evalOp (.castNatToInt (.mod .nat .nil (.constNat cfg.rank) (.constNat cfg.w))) a2 =
          some (Tile.scalar ((cfg.rank % cfg.w : Nat) : Int)) := by
        simp only [evalOp, bind, Option.bind_some, Tile.bop, Tile.scalar, IntegralDType.mod, Int.ofNat_eq_natCast]
      have ha3 : stepStmt (seti "pid_m" (modi (addi (vr "pid_m") (muli
          (.castNatToInt (.mod .nat .nil (.constNat cfg.rank) (.constNat cfg.w)))
          (vr "pid_ms_per_rank"))) (vr "num_pid_m"))) a2 = some a3 := by
        have hpr : cfg.physRow t = (cfg.rawRow t + (cfg.rank % cfg.w) * cfg.perRank) % cfg.nr := by
          simp [physRow, Geometry.swizzle, h1, perRank, nr, M]
        rw [show a3 = slot a2 "pid_m" (((cfg.rawRow t + (cfg.rank % cfg.w) * cfg.perRank) % cfg.nr : Nat) : Int) by rw [← hpr]]
        exact nat_step a2 "pid_m" _ _ (eval_modi (hb := cfg.posNR) _ _ a2 (cfg.rawRow t + (cfg.rank % cfg.w) * cfg.perRank) cfg.nr
          (eval_addi _ _ a2 (cfg.rawRow t) ((cfg.rank % cfg.w) * cfg.perRank)
            (by rw [vr, evalOp_ref]; simp [a2, a1, g6, g5, slot])
            (eval_muli _ _ a2 (cfg.rank % cfg.w) cfg.perRank hrm
              (by rw [vr, evalOp_ref]; simpa [a2, a1] using hg6_stat.perRankReg)))
          (by rw [vr, evalOp_ref]; simpa [a2, a1] using hg6_stat.numM))
      refine ⟨a3, (stepStmts.cons_some ha1).trans ((stepStmts.cons_some ha2).trans ((stepStmts.cons_some ha3).trans stepStmts.nil)),
        rfl, ((hg6_stat.setReg (by decide) _).setReg (by decide) _).setReg (by decide) _,
        by simp [a3, a2, a1, g6, g5, g4, g3, g2, g1, slot],
        by simpa [a3, a2, a1, g6, g5, g4, g3, g2, g1, slot] using hki,
        BlockState.setReg_same ..,
        by simp [a3, a2, a1, g6, slot],
        by simpa [a3, a2, a1, g6, g5, g4, g3, g2, g1, slot] using hacc⟩
    · simp only [h1, decide_false, Tile.scalar]
      let own := cfg.rawRow t / cfg.perRank
      let node := (own / cfg.l + cfg.rank / cfg.l) % (cfg.w / cfg.l)
      let lane := (own % cfg.l + cfg.rank) % cfg.l
      let m1 := slot g6 "m_rank" own
      let m2 := slot m1 "pid_m_intra_rank" (cfg.rawRow t % cfg.perRank)
      let m3 := slot m2 "m_node_id" (own / cfg.l)
      let m4 := slot m3 "m_local_rank" (own % cfg.l)
      let m5 := slot m4 "swizzle_m_node_id" node
      let m6 := slot m5 "swizzle_m_local_rank" lane
      let m7 := slot m6 "swizzle_m_rank" (node * cfg.l + lane)
      let m8 := slot m7 "pid_m" (cfg.physRow t)
      have hm1 := nat_step g6 "m_rank" _ own (eval_divi (hb := cfg.posPerRank) (vr "pid_m") (vr "pid_ms_per_rank") g6 (cfg.rawRow t) cfg.perRank
        (by rw [vr, evalOp_ref]; simp [g6, g5, slot]) (by rw [vr, evalOp_ref]; exact hg6_stat.perRankReg))
      have hm2 := nat_step m1 "pid_m_intra_rank" _ (cfg.rawRow t % cfg.perRank)
        (eval_remi (vr "pid_m") (vr "m_rank") (vr "pid_ms_per_rank") m1 (cfg.rawRow t) cfg.perRank
          (by rw [vr, evalOp_ref]; change (slot g6 "m_rank" _).regs .int [] "pid_m" = _;
              rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
                  BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_same])
          (by rw [vr, evalOp_ref]; exact BlockState.setReg_same ..)
          (by rw [vr, evalOp_ref]; simpa [m1, slot] using hg6_stat.perRankReg))
      have hm3 := nat_step m2 "m_node_id" _ (own / cfg.l) (eval_divi (hb := cfg.posL) (vr "m_rank") (ni cfg.l) m2 own cfg.l
        (by rw [vr, evalOp_ref]; simp [m2, m1, slot]) (literal m2 cfg.l))
      have hm4 := nat_step m3 "m_local_rank" _ (own % cfg.l) (eval_modi (hb := cfg.posL) (vr "m_rank") (ni cfg.l) m3 own cfg.l
        (by rw [vr, evalOp_ref]; simp [m3, m2, m1, slot]) (literal m3 cfg.l))
      have hm5 := nat_step m4 "swizzle_m_node_id" _ node (eval_modi (hb := cfg.posNodes) (addi (vr "m_node_id") (.castNatToInt (.ref .nat [] "node_id"))) (.castNatToInt (.ref .nat [] "nnodes")) m4 (own / cfg.l + cfg.rank / cfg.l) (cfg.w / cfg.l)
        (eval_addi (vr "m_node_id") (.castNatToInt (.ref .nat [] "node_id")) m4 (own / cfg.l) (cfg.rank / cfg.l)
          (by rw [vr, evalOp_ref]; simp [m4, m3, slot])
          (by rw [evalOp, evalOp_ref, show m4.regs .nat [] "node_id" = some (Tile.scalar (cfg.rank / cfg.l)) by simpa [m4, m3, m2, m1, slot] using hg6_stat.nodeId]; rfl))
        (by rw [evalOp, evalOp_ref, show m4.regs .nat [] "nnodes" = some (Tile.scalar (cfg.w / cfg.l)) by simpa [m4, m3, m2, m1, slot] using hg6_stat.nnodes]; rfl))
      have hm6 := nat_step m5 "swizzle_m_local_rank" _ lane (eval_modi (hb := cfg.posL) (addi (vr "m_local_rank") (ni cfg.rank)) (ni cfg.l) m5 (own % cfg.l + cfg.rank) cfg.l
        (eval_addi (vr "m_local_rank") (ni cfg.rank) m5 (own % cfg.l) cfg.rank (by simp [vr, m5, m4, slot]) (literal m5 cfg.rank)) (literal m5 cfg.l))
      have hm7 := nat_step m6 "swizzle_m_rank" _ (node * cfg.l + lane)
        (eval_addi (muli (vr "swizzle_m_node_id") (ni cfg.l)) (vr "swizzle_m_local_rank") m6 (node * cfg.l) lane
          (eval_muli (vr "swizzle_m_node_id") (ni cfg.l) m6 node cfg.l (by simp [vr, m6, m5, slot]) (literal m6 cfg.l))
          (by simp [vr, m6, slot]))
      have hpr : cfg.physRow t = (node * cfg.l + lane) * cfg.perRank + cfg.rawRow t % cfg.perRank := by
        simp [physRow, Geometry.swizzle, h1, perRank, own, node, lane]
      have hm8 : stepStmt (seti "pid_m" (addi (muli (vr "swizzle_m_rank") (vr "pid_ms_per_rank")) (vr "pid_m_intra_rank"))) m7 = some m8 := by
        rw [show m8 = slot m7 "pid_m" (((node * cfg.l + lane) * cfg.perRank + cfg.rawRow t % cfg.perRank : Nat) : Int) by rw [← hpr]]
        exact nat_step m7 "pid_m" _ _ (eval_addi (muli (vr "swizzle_m_rank") (vr "pid_ms_per_rank")) (vr "pid_m_intra_rank") m7 ((node * cfg.l + lane) * cfg.perRank) (cfg.rawRow t % cfg.perRank)
          (eval_muli (vr "swizzle_m_rank") (vr "pid_ms_per_rank") m7 (node * cfg.l + lane) cfg.perRank (by simp [vr, m7, slot])
            (by rw [vr, evalOp_ref]; simpa [m7, m6, m5, m4, m3, m2, m1, slot] using hg6_stat.perRankReg))
          (by rw [vr, evalOp_ref]; simp [m7, m6, m5, m4, m3, m2, slot]))
      refine ⟨m8,
        (stepStmts.cons_some hm1).trans ((stepStmts.cons_some hm2).trans ((stepStmts.cons_some hm3).trans
        ((stepStmts.cons_some hm4).trans ((stepStmts.cons_some hm5).trans ((stepStmts.cons_some hm6).trans
        ((stepStmts.cons_some hm7).trans ((stepStmts.cons_some hm8).trans stepStmts.nil))))))),
        rfl,
        (((((((hg6_stat.setReg (by decide) _).setReg (by decide) _).setReg (by decide) _).setReg (by decide) _).setReg
          (by decide) _).setReg (by decide) _).setReg (by decide) _).setReg (by decide) _,
        by simp [m8, m7, m6, m5, m4, m3, m2, m1, g6, g5, g4, g3, g2, g1, slot],
        by simpa [m8, m7, m6, m5, m4, m3, m2, m1, g6, g5, g4, g3, g2, g1, slot] using hki,
        BlockState.setReg_same ..,
        by simp [m8, m7, m6, m5, m4, m3, m2, m1, g6, slot],
        by simpa [m8, m7, m6, m5, m4, m3, m2, m1, g6, g5, g4, g3, g2, g1, slot] using hacc⟩
  obtain ⟨ssw, hsw_run, hsw_mem, hsw_stat, hsw_tid, hsw_ki, hsw_pm, hsw_pn, hsw_acc⟩ := hsw
  -- Part C: 4 interval ops + tile_ready + 3 inner bounds
  have hlive : 0 < min (cfg.offM t + cfg.bm) cfg.M := lt_min (by have := cfg.posBM; omega) (Nat.mul_pos cfg.posW cfg.posRows)
  let i1 := slot ssw "offs_am" (cfg.offM t)
  let i2 := slot i1 "offs_bn" (cfg.offN t)
  let i3 := slot i2 "rank_beg" (cfg.rankBeg t)
  let i4 := slot i3 "rank_end" (cfg.rankEnd t)
  let i5 := i4.setReg "tile_ready" .bool [] (Tile.scalar Bool.true)
  let i6 := slot i5 innerStart (cfg.rankBeg t)
  let i7 := slot i6 innerStop ((cfg.rankEnd t + 1 : Nat) : Int)
  let i8 := i7.setReg innerStep .nat [] (Tile.scalar 1)
  have hi1 := nat_step ssw "offs_am" _ (cfg.offM t) (eval_muli (vr "pid_m") (ni cfg.bm) ssw (cfg.physRow t) cfg.bm
    (by rw [vr, evalOp_ref]; exact hsw_pm) (literal ssw cfg.bm))
  have hi2 := nat_step i1 "offs_bn" _ (cfg.offN t) (eval_muli (vr "pid_n") (ni cfg.bn) i1 (cfg.colTile t) cfg.bn
    (by rw [vr, evalOp_ref]; simpa [i1, slot] using hsw_pn) (literal i1 cfg.bn))
  have hi3 := nat_step i2 "rank_beg" _ (cfg.rankBeg t) (eval_divi (hb := cfg.posRows) (vr "offs_am") (vr "M_per_rank") i2 (cfg.offM t) cfg.rows
    (by rw [vr, evalOp_ref]; simp [i2, i1, slot]) (by rw [vr, evalOp_ref]; simpa [i2, i1, slot] using hsw_stat.mPerRank))
  have hi4 := nat_step i3 "rank_end" _ (cfg.rankEnd t) (eval_divi (hb := cfg.posRows) (subi (smallest (addi (vr "offs_am") (ni cfg.bm)) (vr "M")) (.constInt 1)) (vr "M_per_rank") i3 (min (cfg.offM t + cfg.bm) cfg.M - 1) cfg.rows
    (eval_last (addi (vr "offs_am") (ni cfg.bm)) (vr "M") i3 (cfg.offM t + cfg.bm) cfg.M hlive
      (eval_addi (vr "offs_am") (ni cfg.bm) i3 (cfg.offM t) cfg.bm (by rw [vr, evalOp_ref]; simp [i3, i2, i1, slot]) (literal i3 cfg.bm))
      (by rw [vr, evalOp_ref]; simpa [i3, i2, i1, slot] using hsw_stat.regM))
    (by rw [vr, evalOp_ref]; simpa [i3, i2, i1, slot] using hsw_stat.mPerRank))
  have hi5 : stepStmt (.assign .bool [] "tile_ready" (.constBool Bool.true)) i4 = some i5 := by simp [stepStmt, evalOp, i5]
  have hi6 := nat_step i5 innerStart (vr "rank_beg") (cfg.rankBeg t)
    (by rw [vr, evalOp_ref]; dsimp only [i5, i4, i3, slot]
        rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
            BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_same])
  have hi7 := nat_step i6 innerStop (addi (vr "rank_end") (.constInt 1)) (cfg.rankEnd t + 1)
    (eval_addi (vr "rank_end") (.constInt 1) i6 (cfg.rankEnd t) 1
      (by rw [vr, evalOp_ref]; dsimp only [i6, i5, i4, slot]
          rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
              BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_same])
      (by rw [evalOp]; rfl))
  have hi8 : stepStmt (.assign .nat [] innerStep (.constNat 1)) i7 = some i8 := by simp [stepStmt, i8]
  have htail_run : stepStmts (intervalOps cfg.bm cfg.bn ++
      [.assign .bool [] "tile_ready" (.constBool Bool.true),
       seti innerStart (vr "rank_beg"),
       seti innerStop (addi (vr "rank_end") (.constInt 1)),
       .assign .nat [] innerStep (.constNat 1)]) ssw = some i8 := by
    unfold intervalOps
    exact (stepStmts.cons_some hi1).trans ((stepStmts.cons_some hi2).trans ((stepStmts.cons_some hi3).trans
      ((stepStmts.cons_some hi4).trans ((stepStmts.cons_some hi5).trans ((stepStmts.cons_some hi6).trans
      ((stepStmts.cons_some hi7).trans ((stepStmts.cons_some hi8).trans stepStmts.nil)))))))
  have hfull : stepStmts cfg.selectCode s = some i8 := by
    rw [hsel, List.append_assoc, List.append_assoc]
    exact stepStmts.append_some_iff.mpr ⟨g6, hg_run,
      stepStmts.cons_some hsw_run |>.trans htail_run⟩
  have hi8_stat : cfg.StaticRegs i8 :=
    (((((((hsw_stat.setReg (by decide) _).setReg (by decide) _).setReg (by decide) _).setReg (by decide) _).setReg
      (by decide) _).setReg (by decide) _).setReg (by decide) _).setReg (by decide) _
  have hwr : cfg.WaitReady pid turn i8 :=
    ⟨hi8_stat,
     by simpa [i8, i7, i6, i5, i4, i3, i2, i1, slot] using hsw_tid,
     by simpa [i8, i7, i6, i5, i4, i3, i2, i1, slot] using hsw_ki,
     by dsimp only [i8, i7, i6, i5, i4, i3, i2, i1, slot]
        repeat rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
        exact BlockState.setReg_same ..,
     by dsimp only [i8, i7, i6, i5, i4, i3, i2, slot]
        repeat rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
        exact BlockState.setReg_same ..,
     by dsimp only [i8, i7, i6, i5, slot]
        repeat rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
        exact BlockState.setReg_same ..,
     by simpa [i8, i7, i6, i5, i4, i3, i2, i1, slot] using hsw_acc⟩
  have hbind : iterationBindings i8 "source_pe" (.intRange innerStart innerStop innerStep) =
      some (innerRange (cfg.rankBeg t) (cfg.rankEnd t)) := by
    have hf : intReg i8 innerStart = some (cfg.rankBeg t : Int) := by
      unfold intReg; dsimp only [i8, i7, i6, slot]
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_same]; rfl
    have hl : intReg i8 innerStop = some ((cfg.rankEnd t + 1 : Nat) : Int) := by
      unfold intReg; dsimp only [i8, i7, slot]
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_same]; rfl
    have hs : natReg i8 innerStep = some 1 := by unfold natReg; dsimp only [i8]; rw [BlockState.setReg_same]; rfl
    simp only [iterationBindings, hf, hl, hs, bind, Option.bind_some, pure, guard, ne_eq, one_ne_zero,
      not_false_eq_true, if_true]
    congr 1
    exact intBindings_step1 "source_pe" (cfg.rankBeg t) (cfg.rankEnd t + 1) (by have := hcov.2.2.2.2.1; omega)
  exact ⟨i8, hfull, hsw_mem, hwr, hbind⟩

/-! ### Step 3: `visitNode` lowering of `preWait` + `waitSite` + `postWait` -/

private theorem eval_preWait (s : BlockState) (q : Nat)
    (hq : s.regs .int [] "source_pe" = some (Tile.scalar (q : Int))) :
    let s1 := s.setReg siteArg0 .ptr [] (Tile.scalar (("ready" : RegionName), q))
    let s2 := s1.setReg siteArg1 .nat [] (Tile.scalar cfg.value)
    stepStmts cfg.preWaitCode s = some s2 := by
  have hcode : cfg.preWaitCode =
      [.assign .ptr [] siteArg0 (.ptrAdd .nil (.ptrBase ("ready" : RegionName)) (.castIntToNat (vr "source_pe"))),
       .assign .nat [] siteArg1 (.constNat cfg.value)] := rfl
  have h1 : stepStmt (.assign .ptr [] siteArg0 (.ptrAdd .nil (.ptrBase ("ready" : RegionName)) (.castIntToNat (vr "source_pe")))) s =
      some (s.setReg siteArg0 .ptr [] (Tile.scalar (("ready" : RegionName), q))) := by
    apply stepStmt_assign_eq_some
    rw [evalOp_ptrAdd, evalOp, evalOp, hq]
    simp [-Tile.scalar_eta, evalOp, Tile.ptrAdd, Tile.scalar]
  have h2 : stepStmt (.assign .nat [] siteArg1 (.constNat cfg.value))
      (s.setReg siteArg0 .ptr [] (Tile.scalar (("ready" : RegionName), q))) =
      some ((s.setReg siteArg0 .ptr [] (Tile.scalar (("ready" : RegionName), q))).setReg siteArg1 .nat [] (Tile.scalar cfg.value)) := by
    simp [stepStmt]
  rw [hcode]
  exact (stepStmts.cons_some h1).trans ((stepStmts.cons_some h2).trans stepStmts.nil)

private theorem lower_waitSite {a : Agent} (_hcta : a.cta?.isSome = Bool.true) (hrank : a.rankOf = cfg.rank)
    (pc : Cursor) (s : BlockState) (q : Nat) (hq : q < cfg.w)
    (h0 : s.regs .ptr [] siteArg0 = some (Tile.scalar (("ready" : RegionName), q)))
    (h1 : s.regs .nat [] siteArg1 = some (Tile.scalar cfg.value)) :
    lowerSite (cfg.k17Args a) pc s cfg.waitSite = some (pc, [.emit (cfg.waitSiteGroup q)]) := by
  have hp_acc : AccessibleAt (cfg.k17Args a).symmetric a ⟨.global cfg.rank, "ready", q⟩ := by
    simp [AccessibleAt, Accessible, k17Args, hrank]
  cases hcall : cfg.waitSite.call with
  | shmem shcall =>
    cases shcall with
    | signalWait syn0 syn1 cmp =>
      have hcmp : cmp = .eq := by
        have h' : (match cfg.waitSite.call with | .shmem (.signalWait _ _ c) => some c | _ => none) = some .eq := rfl
        rw [hcall] at h'; exact Option.some.inj h'
      subst hcmp
      have htype0 : CallSite.operandType cfg.waitSite syn0 = some (⟨siteArg0, .ptr, []⟩ : ResultRegister) := by
        have h' : (match cfg.waitSite.call with | .shmem (.signalWait s0 _ _) => CallSite.operandType cfg.waitSite s0 | _ => none) =
            some (⟨siteArg0, .ptr, []⟩ : ResultRegister) := rfl
        rw [hcall] at h'; exact h'
      have htype1 : CallSite.operandType cfg.waitSite syn1 = some (⟨siteArg1, .nat, []⟩ : ResultRegister) := by
        have h' : (match cfg.waitSite.call with | .shmem (.signalWait _ s1 _) => CallSite.operandType cfg.waitSite s1 | _ => none) =
            some (⟨siteArg1, .nat, []⟩ : ResultRegister) := rfl
        rw [hcall] at h'; exact h'
      have hnot : syn0.isOfKind ``VeriTile.Dist.Frontend.TritonDist.shmemByteView = Bool.false := by
        have h' : (match cfg.waitSite.call with | .shmem (.signalWait s0 _ _) => s0.isOfKind ``VeriTile.Dist.Frontend.TritonDist.shmemByteView | _ => Bool.true) =
            Bool.false := rfl
        rw [hcall] at h'; exact h'
      have haddr : scalarAddress s cfg.waitSite (cfg.k17Args a) syn0 =
          some ⟨.global cfg.rank, "ready", q⟩ := by
        unfold scalarAddress operandAddress operandValue
        have haddr_r : ViewName.address a "ready" q = ⟨.global cfg.rank, "ready", q⟩ := by
          have h1 : ViewName.ofSpace a (.global a.rankOf) "ready" = "ready" :=
            ViewName.plain_home a "ready" (by decide)
          have h2 := ViewName.address_name a ⟨.global a.rankOf, "ready", q⟩ (ViewName.visible_global a a.rankOf "ready" q)
          change ViewName.address a (ViewName.ofSpace a (.global a.rankOf) "ready") q = ⟨.global a.rankOf, "ready", q⟩ at h2
          rw [h1, hrank] at h2
          exact h2
        have hptr : pointerAddr a (MemCell.of .ptr (("ready" : RegionName), q)) = some (⟨.global cfg.rank, "ready", q⟩ : Addr) := by
          simp [pointerAddr, MemCell.readAs, MemCell.of, haddr_r]
        have hagent : (cfg.k17Args a).agent = a := rfl
        simp [htype0, readOperand, h0, hagent, hptr, hp_acc]
      have hval : nvSignalOperand s cfg.waitSite syn1 = some cfg.value := by
        have hro : readOperand s ⟨siteArg1, .nat, []⟩ 0 = some ⟨.nat, cfg.value⟩ := by
          unfold readOperand; rw [h1]; rfl
        have hgen (f : Int → Option Nat) :
            (do
              guard ([] : TileShape).isEmpty
              let v ← readOperand s ⟨siteArg1, .nat, []⟩ 0
              let i : Int ← match v with
                | ⟨.int, i⟩ => some i
                | ⟨.nat, n⟩ => some (Int.ofNat n)
                | _ => none
              f i) = f (Int.ofNat cfg.value) := by
          rw [hro]; rfl
        have hnv : (do return (← Frontend.SignalRegion.nvOperand (Int.ofNat cfg.value)).toNat) = some cfg.value := by
          unfold Frontend.SignalRegion.nvOperand
          have h1' : (-(2^63 : Int) ≤ (cfg.value : Int) && (cfg.value : Int) < 2^64) = Bool.true := by
            have := cfg.valFits; simp only [Bool.and_eq_true, decide_eq_true_eq]; omega
          rw [Int.ofNat_eq_natCast, h1']
          simp only [guard, ite_true, bind, Option.bind_some, pure, BitVec.ofInt_natCast,
            BitVec.toNat_ofNat, Nat.mod_eq_of_lt cfg.valFits]
        unfold nvSignalOperand
        rw [htype1]
        exact (hgen (fun i => do return (← Frontend.SignalRegion.nvOperand i).toNat)).trans hnv
      have hbytes : bytesAt s cfg.waitSite (cfg.k17Args a) syn0 8 =
          some [⟨.global cfg.rank, "ready", q⟩] := by
        unfold bytesAt
        rw [hnot]; simp only [Bool.false_eq_true, ↓reduceIte, haddr, bind, Option.bind_some]
        simp [k17Args, hq]
      have hsig : CallSite.checkedReading cfg.waitSite (cfg.k17Args a).signalRegion ⟨.global cfg.rank, "ready", q⟩ =
          some (some (.nvshmem Bool.true)) := by
        have hok : (cfg.waitSite.sourceStorage.all fun x =>
            x.1 != ("ready" : RegionName) || SignalStorage.agrees x.2 (.nvshmem Bool.true)) = Bool.true := rfl
        simp [CallSite.checkedReading, k17Args, hq, hok]
      have hdest : cfg.waitSite.dest = some ⟨siteRes, .nat, []⟩ := rfl
      unfold lowerSite
      rw [hcall]
      unfold lowerShmem
      simp only [Shmem.Call.lower, remoteWord, symmAt, Option.getD_some, haddr, hval,
        bind, Option.bind_some, pure, guard]
      simp only [k17Args, hrank, ite_true, beq_self_eq_true, Bool.or_true, Option.bind_some]
      have hsig' : CallSite.checkedReading cfg.waitSite (cfg.k17Args a).signalRegion ⟨.global cfg.rank, "ready", q⟩ =
          some (some (.nvshmem Bool.true)) := hsig
      dsimp only [k17Args] at hsig'
      rw [hsig']
      have hbytes' : bytesAt s cfg.waitSite (cfg.k17Args a) syn0 8 =
          some [⟨.global cfg.rank, "ready", q⟩] := hbytes
      dsimp only [k17Args] at hbytes'
      simp only [Option.join_some, Option.bind_some, pure, shmemEventWork, hdest, hbytes',
        cfg.valFits, beq_self_eq_true, true_and, guard, ite_true]
      rfl
    | _ =>
      have h' : (match cfg.waitSite.call with | .shmem (.signalWait _ _ _) => Bool.true | _ => Bool.false) = Bool.true := rfl
      rw [hcall] at h'; cases h'
  | _ =>
    have h' : (match cfg.waitSite.call with | .shmem (.signalWait _ _ _) => Bool.true | _ => Bool.false) = Bool.true := rfl
    rw [hcall] at h'; cases h'

private theorem eval_postWait (s : BlockState)
    (hres : s.regs .nat [] siteRes = some (Tile.scalar cfg.value))
    (hready : s.regs .bool [] "tile_ready" = some (Tile.scalar Bool.true)) :
    let s1 := s.setReg "observed" .nat [] (Tile.scalar cfg.value)
    let s2 := s1.setReg "tile_ready" .bool [] (Tile.scalar Bool.true)
    stepStmts cfg.postWaitCode s = some s2 := by
  have hcode : cfg.postWaitCode =
      [.assign .nat [] "observed" (.ref .nat [] siteRes),
       .assign .bool [] "tile_ready" (.boolAnd .nil (.ref .bool [] "tile_ready")
         (.eq .nat .nil (.ref .nat [] "observed") (.constNat cfg.value)))] := rfl
  have h1 : stepStmt (.assign .nat [] "observed" (.ref .nat [] siteRes)) s =
      some (s.setReg "observed" .nat [] (Tile.scalar cfg.value)) := by
    apply stepStmt_assign_eq_some; rw [evalOp_ref, hres]
  have h2 : stepStmt (.assign .bool [] "tile_ready" (.boolAnd .nil (.ref .bool [] "tile_ready")
      (.eq .nat .nil (.ref .nat [] "observed") (.constNat cfg.value))))
      (s.setReg "observed" .nat [] (Tile.scalar cfg.value)) =
      some ((s.setReg "observed" .nat [] (Tile.scalar cfg.value)).setReg "tile_ready" .bool [] (Tile.scalar Bool.true)) := by
    apply stepStmt_assign_eq_some
    rw [evalOp, evalOp_ref, evalOp, evalOp_ref, BlockState.setReg_same, evalOp]
    have htr : (s.setReg "observed" .nat [] (Tile.scalar cfg.value)).regs .bool [] "tile_ready" =
        some (Tile.scalar Bool.true) := by simpa using hready
    rw [htr]; apply congrArg some; ext _
    simp only [Tile.bop, Tile.cop, Tile.scalar, ComparableDType.eq, decide_true, Bool.and_self]
  rw [hcode]
  exact (stepStmts.cons_some h1).trans ((stepStmts.cons_some h2).trans stepStmts.nil)

/-- Entering the inner loop at `q` cuts at `waitSiteGroup q` via `visitNode` / `visitIterations`. -/
private theorem visit_inner_cut {a : Agent} (hcta : a.cta?.isSome = Bool.true) (hrank : a.rankOf = cfg.rank)
    (p : Prefix) (pc : Cursor) (pid turn q : Nat)
    (hq : q < cfg.w) (hwr : cfg.WaitReady pid turn p.state) (restInner : List Stmt) :
    ∃ st', visitIterations (visitNodes (cfg.k17Args a) cfg.innerBody) cfg.innerBody
        (innerBinding q :: restInner) p pc =
      some (Advance.cut ⟨st', p.code ++ [innerBinding q] ++ cfg.preWaitCode⟩ (cfg.waitSiteGroup q)
        { pc with work := [.code [.code cfg.postWaitCode], .iterations restInner cfg.innerBody] }) ∧
      st'.mem = p.state.mem ∧ cfg.WaitReady pid turn st' := by
  let s1 := p.state.setReg "source_pe" .int [] (Tile.scalar (q : Int))
  let s2 := (s1.setReg siteArg0 .ptr [] (Tile.scalar (("ready" : RegionName), q))).setReg siteArg1 .nat [] (Tile.scalar cfg.value)
  have hb_run : stepStmts [innerBinding q] p.state = some s1 := by
    simp [innerBinding, stepStmts, stepStmt, evalOp, s1]
  have hp1 : Prefix.run p [innerBinding q] = some ⟨s1, p.code ++ [innerBinding q]⟩ :=
    prefix_run_of_step rfl hb_run
  have hpw_run : stepStmts cfg.preWaitCode s1 = some s2 :=
    cfg.eval_preWait s1 q (BlockState.setReg_same ..)
  have hp2 : Prefix.run ⟨s1, p.code ++ [innerBinding q]⟩ cfg.preWaitCode =
      some ⟨s2, (p.code ++ [innerBinding q]) ++ cfg.preWaitCode⟩ :=
    prefix_run_of_step cfg.preWaitCode_noAtomic hpw_run
  have hlow : lowerSite (cfg.k17Args a) pc s2 cfg.waitSite = some (pc, [.emit (cfg.waitSiteGroup q)]) :=
    cfg.lower_waitSite hcta hrank pc s2 q hq
      (by dsimp only [s2]; rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]; exact BlockState.setReg_same ..)
      (BlockState.setReg_same ..)
  refine ⟨s2, ?_, rfl, ?_⟩
  · rw [visitIterations, hp1]
    simp only [bind, Option.bind_some]
    conv => lhs; arg 1; rw [cfg.innerBody_eq]
    simp only [visitNodes, visitNode, hp2, hlow, visitSite, bind, Option.bind_some, pure,
      List.nil_append, List.cons_append]
  · exact ((hwr.setReg (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) _).setReg
      (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) _).setReg
      (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) _

/-- Entering turn `turn` at `TurnEntry pid turn` runs `header`, `select`, and cuts via `visitNode`
at the first wait `rankBeg (tileId pid turn)`. -/
private theorem visit_turn_enter {a : Agent} (hcta : a.cta?.isSome = Bool.true) (hrank : a.rankOf = cfg.rank)
    (p : Prefix) (pc : Cursor) (pid turn : Nat)
    (hpid : pid < cfg.activeCtas) (hturn : turn < cfg.ctaTurns pid)
    (he : cfg.TurnEntry pid turn p.state) (b0 : Stmt) (hb0 : ∃ idx : Nat, b0 = outerBinding idx)
    (restOuter : List Stmt) :
    let t := cfg.tileId pid turn
    let rb := cfg.rankBeg t
    let re := cfg.rankEnd t
    let innerRest := if rb < re then innerRange (rb + 1) re else []
    ∃ code' st',
      visitIterations (visitNodes (cfg.k17Args a) cfg.outerIter) cfg.outerIter (b0 :: restOuter) p pc =
        some (Advance.cut ⟨st', p.code ++ code'⟩ (cfg.waitSiteGroup rb)
          { pc with work := [.code [.code cfg.postWaitCode],
                             .iterations innerRest cfg.innerBody,
                             .code [],
                             .code [.code cfg.workCode],
                             .iterations restOuter cfg.outerIter] }) ∧
      Concurrent.Footprint.Empty code' ∧ st'.mem = p.state.mem ∧ cfg.WaitReady pid turn st' := by
  intro t rb re innerRest
  obtain ⟨idx, rfl⟩ := hb0
  have htLt : t < cfg.total := cfg.tile_lt_total hpid hturn
  have hcov := cfg.tile_coverage htLt
  have hrbLt : rb < cfg.w := lt_of_le_of_lt hcov.2.2.2.2.1 hcov.2.2.2.2.2.1
  let sb := p.state.setReg "_" .int [] (Tile.scalar (idx : Int))
  have hb_run : stepStmts [outerBinding idx] p.state = some sb := by
    simp [outerBinding, stepStmts, stepStmt, evalOp, sb]
  have hp0 : Prefix.run p [outerBinding idx] = some ⟨sb, p.code ++ [outerBinding idx]⟩ :=
    prefix_run_of_step rfl hb_run
  have he_sb : cfg.TurnEntry pid turn sb :=
    he.setReg (by decide) (by decide) (by decide) (by decide) _
  obtain ⟨sh, hh_run, hh_mem, hh_ki, hh_cond, hh_stat, hh_tid, hh_acc⟩ := cfg.eval_header_first he_sb
  have htid_sh : sh.regs .int [] "tile_id" = some (Tile.scalar ((t : Int) - (cfg.sms.val : Int))) :=
    hh_tid.trans he_sb.tileIdReg
  have hp1 : Prefix.run ⟨sb, p.code ++ [outerBinding idx]⟩ cfg.headerCode =
      some ⟨sh, (p.code ++ [outerBinding idx]) ++ cfg.headerCode⟩ :=
    prefix_run_of_step cfg.headerCode_noAtomic hh_run
  obtain ⟨ssel, hs_run, hs_mem, hs_wr, hs_bind⟩ := cfg.eval_select hpid hturn hh_stat htid_sh hh_ki hh_acc
  have hp2 : Prefix.run ⟨sh, (p.code ++ [outerBinding idx]) ++ cfg.headerCode⟩ cfg.selectCode =
      some ⟨ssel, ((p.code ++ [outerBinding idx]) ++ cfg.headerCode) ++ cfg.selectCode⟩ :=
    prefix_run_of_step cfg.selectCode_noAtomic hs_run
  have hir : innerRange rb re = innerBinding rb :: innerRest := innerRange_cons hcov.2.2.2.2.1
  obtain ⟨st', hin_cut, hin_mem, hin_wr⟩ :=
    cfg.visit_inner_cut hcta hrank ⟨ssel, ((p.code ++ [outerBinding idx]) ++ cfg.headerCode) ++ cfg.selectCode⟩
      pc pid turn rb hrbLt hs_wr innerRest
  refine ⟨[outerBinding idx] ++ cfg.headerCode ++ cfg.selectCode ++ [innerBinding rb] ++ cfg.preWaitCode, st',
    ?_, ?_, hin_mem.trans (hs_mem.trans hh_mem), hin_wr⟩
  · rw [visitIterations, hp0]
    simp only [bind, Option.bind_some]
    conv => lhs; arg 1; rw [cfg.outerIter_eq]
    simp only [visitNodes, visitNode, hp1, hh_cond, Tile.scalar, ite_true, hp2,
      cfg.innerNode_eq, hs_bind, bind, Option.bind_some, pure]
    dsimp only [t, rb, re] at hir hin_cut ⊢
    rw [hir, hin_cut]
    simp only [Option.bind_some, List.append_assoc, List.nil_append, List.cons_append]
  · intro st
    have hstep1 : Concurrent.Footprint.Empty [outerBinding idx] := empty_assign_int "_" idx
    have hstep2 : Concurrent.Footprint.Empty [innerBinding rb] := empty_assign_int "source_pe" rb
    rw [List.append_assoc, List.append_assoc, List.append_assoc, stmtsFoot_append, hstep1]
    cases stepStmts [outerBinding idx] st <;> simp only [Foot.seq, Set.empty_union]
    rw [stmtsFoot_append, cfg.headerCode_empty]
    cases stepStmts cfg.headerCode _ <;> simp only [Foot.seq, Set.empty_union]
    rw [stmtsFoot_append, cfg.selectCode_empty]
    cases stepStmts cfg.selectCode _ <;> simp only [Foot.seq, Set.empty_union]
    rw [stmtsFoot_append, hstep2]
    cases stepStmts [innerBinding rb] _ <;> simp only [Foot.seq, Set.empty_union]
    exact cfg.preWaitCode_empty _

/-! ### Step 4: K-block execution (`workCode` + remaining `nk - 1` iterations) with local footprints -/

private def planOf (t : Nat) : GemmSegment.TilePlan where
  a := "A"
  b := "B"
  c := "C"
  m := cfg.M
  n := cfg.N
  k := cfg.K
  bm := cfg.bm
  bn := cfg.bn
  bk := cfg.bk
  row := cfg.offM t
  col := cfg.offN t
  tiles := cfg.nk
  ready := Bool.true

private theorem workCode_eq :
    cfg.workCode =
      [.assign .int [] "offs_k" (.mul .int .nil (vr "ki") (ni cfg.bk)),
       GemmSegment.readA cfg.bm cfg.bk,
       GemmSegment.readB cfg.bn cfg.bk,
       GemmSegment.contractStmt cfg.bm cfg.bn cfg.bk,
       .ifThen (.eq .int .nil (vr "ki") (subi (vr "k_tiles") (.constInt 1)))
         [.assign .fp16 [cfg.bm, cfg.bn] "c"
            (.castFloat .real .fp16 (.withPrecision .real .fp32 (.ref .real [cfg.bm, cfg.bn] "accumulator"))),
          .store .fp16 [cfg.bm, cfg.bn]
            (.blockPtr (GemmSegment.descAt [cfg.bm, cfg.bn] "c_desc" "offs_am" "offs_bn") [0, 1])
            (.ref .fp16 [cfg.bm, cfg.bn] "c") .none,
          .assign .real [cfg.bm, cfg.bn] "accumulator" (.full [cfg.bm, cfg.bn] (.const 0))]] := rfl

private theorem loadAt_reads_subset (s : BlockState) (region : RegionName) (desc major : RegName)
    (rows cols br bc row col : Nat)
    (hd : s.regs .blockPtr [br, bc] desc = some (GemmSegment.descriptor region 0 rows cols br bc))
    (hr : s.regs .int [] major = some (Tile.scalar (row : Int)))
    (hk : s.regs .int [] "offs_k" = some (Tile.scalar (col : Int))) :
    opReads (GemmSegment.loadAt [br, bc] desc major) s ⊆
      { c | c.1 = region ∧ ∃ r k, c.2 = r * cols + k ∧ row ≤ r ∧ r < row + br ∧ r < rows ∧ k < cols } := by
  have hptr : evalOp (GemmSegment.descAt [br, bc] desc major "offs_k") s = some
      (⟨fun _ => ⟨region, 0, [rows, cols], [br, bc], [cols, 1], [row, col]⟩⟩ : Tile .blockPtr [br, bc]) := by
    simp only [GemmSegment.descAt, advanceBlockPtrDyn_eval, evalOp_ref, hd, hr, hk, List.mapM_cons, List.mapM_nil,
      Option.bind_eq_bind, Option.bind, Option.pure_def, Tile.scalar, GemmSegment.descriptor,
      BlockPtr.advance_2d_offsets, Nat.zero_add]
  have hdesc : opReads (GemmSegment.descAt [br, bc] desc major "offs_k") s = ∅ := by
    ext x; simp [GemmSegment.descAt, opReads]
  intro c hc
  simp only [GemmSegment.loadAt, opReads, hdesc, Set.empty_union, accessCells, hptr,
    Option.some.injEq, exists_eq_left', Set.mem_setOf_eq] at hc
  obtain ⟨i, _, hinb, rfl⟩ := hc
  rw [TileShape.blockPtr_inBounds_2d_offsets_index] at hinb
  rw [TileShape.blockPtr_address_2d_offsets_index]
  simp only [decide_eq_true_eq, Nat.zero_add, Nat.mul_one] at hinb ⊢
  exact ⟨rfl, row + i.1.val, col + i.2.1.val, rfl, Nat.le_add_right .., Nat.add_lt_add_left i.1.isLt _, hinb.1, hinb.2⟩

private theorem storeC_writes_subset (s : BlockState) (t : Nat)
    (hd : s.regs .blockPtr [cfg.bm, cfg.bn] "c_desc" = some (GemmSegment.descriptor "C" 0 cfg.M cfg.N cfg.bm cfg.bn))
    (hr : s.regs .int [] "offs_am" = some (Tile.scalar (cfg.offM t : Int)))
    (hn : s.regs .int [] "offs_bn" = some (Tile.scalar (cfg.offN t : Int))) :
    accessCells (d := .fp16) (.blockPtr (d := .fp16) (GemmSegment.descAt [cfg.bm, cfg.bn] "c_desc" "offs_am" "offs_bn") [0, 1]) s
      ((MaskOpt.none : MaskOpt .fp16 [cfg.bm, cfg.bn]).Active s) ⊆ cfg.tileWriteSet t := by
  have hptr : evalOp (GemmSegment.descAt [cfg.bm, cfg.bn] "c_desc" "offs_am" "offs_bn") s = some
      (⟨fun _ => ⟨"C", 0, [cfg.M, cfg.N], [cfg.bm, cfg.bn], [cfg.N, 1], [cfg.offM t, cfg.offN t]⟩⟩ : Tile .blockPtr [cfg.bm, cfg.bn]) := by
    simp only [GemmSegment.descAt, advanceBlockPtrDyn_eval, evalOp_ref, hd, hr, hn, List.mapM_cons, List.mapM_nil,
      Option.bind_eq_bind, Option.bind, Option.pure_def, Tile.scalar, GemmSegment.descriptor,
      BlockPtr.advance_2d_offsets, Nat.zero_add]
  intro c hc
  simp only [accessCells, hptr, Option.some.injEq, exists_eq_left', Set.mem_setOf_eq] at hc
  obtain ⟨i, _, hinb, rfl⟩ := hc
  rw [TileShape.blockPtr_inBounds_2d_offsets_index] at hinb
  rw [TileShape.blockPtr_address_2d_offsets_index]
  simp only [decide_eq_true_eq, Nat.zero_add, Nat.mul_one] at hinb ⊢
  exact ⟨rfl, cfg.offM t + i.1.val, cfg.offN t + i.2.1.val, rfl,
    Nat.le_add_right .., Nat.add_lt_add_left i.1.isLt _, hinb.1,
    Nat.le_add_right .., Nat.add_lt_add_left i.2.1.isLt _, hinb.2⟩

private def localLeft (t : Nat) (a : Nat → Nat → ℝ) (i : Fin cfg.bm) (k : Nat) : ℝ :=
  if cfg.offM t + i.val < cfg.M ∧ k < cfg.K then a (cfg.offM t + i.val) k else 0

private def localRight (t : Nat) (b : Nat → Nat → ℝ) (j : Fin cfg.bn) (k : Nat) : ℝ :=
  if cfg.offN t + j.val < cfg.N ∧ k < cfg.K then b (cfg.offN t + j.val) k else 0

private theorem readTile_localA {s : BlockState} {t : Nat} {a b : Nat → Nat → ℝ}
    (hbk : cfg.TileBacked t s a b) (q : Nat) (i : Fin cfg.bm) (e : Fin cfg.bk) :
    (GemmSegment.readTile s "A" 0 cfg.M cfg.K cfg.bm cfg.bk (cfg.offM t) (q * cfg.bk)).data (i, e, PUnit.unit) =
      some (cfg.localLeft t a i (q * cfg.bk + e.val)) := by
  simp only [GemmSegment.readTile, localLeft, Nat.zero_add]
  split
  · rename_i hb
    have hread := hbk.1 (cfg.offM t + i.val) (Nat.le_add_right ..) (Nat.add_lt_add_left i.isLt _) hb.1 (q * cfg.bk + e.val) hb.2
    change s.readMemAs .fp16 "A" _ = _
    unfold BlockState.readMemAs; erw [hread]; rfl
  · rfl

private theorem readTile_localB {s : BlockState} {t : Nat} {a b : Nat → Nat → ℝ}
    (hbk : cfg.TileBacked t s a b) (q : Nat) (j : Fin cfg.bn) (e : Fin cfg.bk) :
    (GemmSegment.readTile s "B" 0 cfg.N cfg.K cfg.bn cfg.bk (cfg.offN t) (q * cfg.bk)).data (j, e, PUnit.unit) =
      some (cfg.localRight t b j (q * cfg.bk + e.val)) := by
  simp only [GemmSegment.readTile, localRight, Nat.zero_add]
  split
  · rename_i hb
    have hread := hbk.2 (cfg.offN t + j.val) (Nat.le_add_right ..) (Nat.add_lt_add_left j.isLt _) hb.1 (q * cfg.bk + e.val) hb.2
    change s.readMemAs .fp16 "B" _ = _
    unfold BlockState.readMemAs; erw [hread]; rfl
  · rfl

private theorem local_trim (t : Nat) {keys : Nat} (hcov : cfg.K ≤ keys) (a b : Nat → Nat → ℝ)
    (i : Fin cfg.bm) (j : Fin cfg.bn) (hr : cfg.offM t + i.val < cfg.M) (hc : cfg.offN t + j.val < cfg.N) :
    gemmSum (cfg.localLeft t a i) (cfg.localRight t b j) keys =
      gemmSum (a (cfg.offM t + i.val)) (b (cfg.offN t + j.val)) cfg.K := by
  have htrunc : gemmSum (cfg.localLeft t a i) (cfg.localRight t b j) keys =
      gemmSum (cfg.localLeft t a i) (cfg.localRight t b j) cfg.K := by
    symm; apply Finset.sum_subset (Finset.range_mono hcov)
    intro k _ hout
    have hnk : ¬ k < cfg.K := by simpa using hout
    simp [localLeft, hnk]
  rw [htrunc]; unfold gemmSum
  apply Finset.sum_congr rfl
  intro k hk
  have hlt := Finset.mem_range.mp hk
  simp [localLeft, localRight, hr, hc, hlt]

private theorem eval_one_k_block (s : BlockState) (t q : Nat) (acc : Tile .real [cfg.bm, cfg.bn])
    (hstat : cfg.StaticRegs s)
    (htid : s.regs .int [] "tile_id" = some (Tile.scalar (t : Int)))
    (hki : s.regs .int [] "ki" = some (Tile.scalar (q : Int)))
    (hofM : s.regs .int [] "offs_am" = some (Tile.scalar (cfg.offM t : Int)))
    (hofN : s.regs .int [] "offs_bn" = some (Tile.scalar (cfg.offN t : Int)))
    (hready : s.regs .bool [] "tile_ready" = some (Tile.scalar Bool.true))
    (hacc : s.regs .real [cfg.bm, cfg.bn] "accumulator" = some acc)
    (_hqLt : q < cfg.nk) :
    let x := GemmSegment.readTile s "A" 0 cfg.M cfg.K cfg.bm cfg.bk (cfg.offM t) (q * cfg.bk)
    let y := GemmSegment.readTile s "B" 0 cfg.N cfg.K cfg.bn cfg.bk (cfg.offN t) (q * cfg.bk)
    let nextAcc : Tile .real [cfg.bm, cfg.bn] :=
      ⟨fun ix => WithBot.realAdd
        ((Tile.dot [] (M := cfg.bm) (K := cfg.bk) (N := cfg.bn)
          ⟨fun i => x.data i⟩ ⟨fun i => y.data (i.2.1, i.1, PUnit.unit)⟩).data ix) (acc.data ix)⟩
    ∃ out, stepStmts cfg.workCode s = some out ∧
      (stmtsFoot cfg.workCode s).1 ⊆ cfg.tileReadSet t ∧
      (stmtsFoot cfg.workCode s).2 ⊆ (if q + 1 = cfg.nk then cfg.tileWriteSet t else ∅) ∧
      cfg.StaticRegs out ∧
      out.regs .int [] "tile_id" = some (Tile.scalar (t : Int)) ∧
      out.regs .int [] "ki" = some (Tile.scalar (q : Int)) ∧
      out.regs .int [] "offs_am" = some (Tile.scalar (cfg.offM t : Int)) ∧
      out.regs .int [] "offs_bn" = some (Tile.scalar (cfg.offN t : Int)) ∧
      out.regs .bool [] "tile_ready" = some (Tile.scalar Bool.true) ∧
      (if q + 1 = cfg.nk then
        out.regs .real [cfg.bm, cfg.bn] "accumulator" = some cfg.zeroAcc ∧
        (∀ (i : Fin cfg.bm) (j : Fin cfg.bn), cfg.offM t + i.val < cfg.M → cfg.offN t + j.val < cfg.N →
          out.mem "C" ((cfg.offM t + i.val) * cfg.N + (cfg.offN t + j.val)) =
            MemCell.of .fp16 (FloatDType.fp16.ofReal (FloatDType.fp16.storeValue (nextAcc.data (i, j, PUnit.unit))))) ∧
        (∀ r off, (r, off) ∉ cfg.tileWriteSet t → out.mem r off = s.mem r off)
      else
        out.mem = s.mem ∧ out.regs .real [cfg.bm, cfg.bn] "accumulator" = some nextAcc) := by
  intro x y nextAcc
  let s1 := s.setReg "offs_k" .int [] (Tile.scalar ((q * cfg.bk : Nat) : Int))
  let s2 := s1.setReg "a" .fp16 [cfg.bm, cfg.bk] x
  let s3 := s2.setReg "b" .fp16 [cfg.bn, cfg.bk] y
  let s4 := s3.setReg "accumulator" .real [cfg.bm, cfg.bn] nextAcc
  have h1 : stepStmt (.assign .int [] "offs_k" (.mul .int .nil (vr "ki") (ni cfg.bk))) s = some s1 :=
    nat_step s "offs_k" _ (q * cfg.bk) (eval_muli _ _ s q cfg.bk (by rw [vr, evalOp_ref]; exact hki) (literal s cfg.bk))
  have hloadA : evalOp (GemmSegment.loadAt [cfg.bm, cfg.bk] "a_desc" "offs_am") s1 = some x :=
    GemmSegment.descriptor_read s1 "A" "a_desc" "offs_am" 0 cfg.M cfg.K cfg.bm cfg.bk (cfg.offM t) (q * cfg.bk)
      (by simpa [s1] using hstat.descA) (by simpa [s1] using hofM) (BlockState.setReg_same ..)
  have h2 : stepStmt (GemmSegment.readA cfg.bm cfg.bk) s1 = some s2 := by
    rw [GemmSegment.readA, stepStmt]; erw [evalOp_ref, show s1.regs .bool [] "tile_ready" = some (Tile.scalar Bool.true) by simpa [s1] using hready]
    exact (stepStmts.cons_some (stepStmt_assign_eq_some hloadA)).trans stepStmts.nil
  have hloadB : evalOp (GemmSegment.loadAt [cfg.bn, cfg.bk] "b_desc" "offs_bn") s2 = some y :=
    GemmSegment.descriptor_read s2 "B" "b_desc" "offs_bn" 0 cfg.N cfg.K cfg.bn cfg.bk (cfg.offN t) (q * cfg.bk)
      (by simpa [s2, s1] using hstat.descB) (by simpa [s2, s1] using hofN) (by simp [s2, s1])
  have h3 : stepStmt (GemmSegment.readB cfg.bn cfg.bk) s2 = some s3 := stepStmt_assign_eq_some hloadB
  have h4 : stepStmt (GemmSegment.contractStmt cfg.bm cfg.bn cfg.bk) s3 = some s4 :=
    stepStmt_assign_eq_some (eval_contract s3 x y acc (by simp [s3, s2]) (by simp [s3]) (by simpa [s3, s2, s1] using hacc))
  have hfoot1 : stmtFoot (.assign .int [] "offs_k" (.mul .int .nil (vr "ki") (ni cfg.bk))) s = (∅, ∅) := by
    simp [stmtFoot, opReads, vr, ni]
  have hfoot2 : (stmtFoot (GemmSegment.readA cfg.bm cfg.bk) s1).1 ⊆ cfg.tileReadSet t ∧
      (stmtFoot (GemmSegment.readA cfg.bm cfg.bk) s1).2 = ∅ := by
    have htr : s1.regs .bool [] "tile_ready" = some (Tile.scalar Bool.true) := by simpa [s1] using hready
    have hsub := loadAt_reads_subset s1 "A" "a_desc" "offs_am" cfg.M cfg.K cfg.bm cfg.bk (cfg.offM t) (q * cfg.bk)
      (by simpa [s1] using hstat.descA) (by simpa [s1] using hofM) (BlockState.setReg_same ..)
    have hrf : stmtFoot (GemmSegment.readA cfg.bm cfg.bk) s1 =
        (opReads (GemmSegment.loadAt [cfg.bm, cfg.bk] "a_desc" "offs_am") s1, ∅) := by
      rw [GemmSegment.readA, stmtFoot]; erw [evalOp_ref, htr]
      simp [opReads, stmtFoot, Foot.seq]
    rw [hrf]
    exact ⟨fun c hc => Or.inl (hsub hc), rfl⟩
  have hfoot3 : (stmtFoot (GemmSegment.readB cfg.bn cfg.bk) s2).1 ⊆ cfg.tileReadSet t ∧
      (stmtFoot (GemmSegment.readB cfg.bn cfg.bk) s2).2 = ∅ := by
    have hsub := loadAt_reads_subset s2 "B" "b_desc" "offs_bn" cfg.N cfg.K cfg.bn cfg.bk (cfg.offN t) (q * cfg.bk)
      (by simpa [s2, s1] using hstat.descB) (by simpa [s2, s1] using hofN) (by simp [s2, s1])
    have hrf : stmtFoot (GemmSegment.readB cfg.bn cfg.bk) s2 =
        (opReads (GemmSegment.loadAt [cfg.bn, cfg.bk] "b_desc" "offs_bn") s2, ∅) := by
      simp [GemmSegment.readB, stmtFoot]
    rw [hrf]
    exact ⟨fun c hc => Or.inr (hsub hc), rfl⟩
  have hfoot4 : stmtFoot (GemmSegment.contractStmt cfg.bm cfg.bn cfg.bk) s3 = (∅, ∅) := by
    rw [GemmSegment.contractStmt, GemmSegment.contractOp, stmtFoot]
    simp only [opReads.eq_def, Set.empty_union]
  have hs4_stat : cfg.StaticRegs s4 :=
    (((hstat.setReg (by decide) _).setReg (by decide) _).setReg (by decide) _).setReg (by decide) _
  have hs4_ki : s4.regs .int [] "ki" = some (Tile.scalar (q : Int)) := by simpa [s4, s3, s2, s1] using hki
  have hs4_cond : evalOp (.eq .int .nil (vr "ki") (subi (vr "k_tiles") (.constInt 1))) s4 =
      some (Tile.scalar (decide ((q : Int) = (cfg.nk : Int) - 1))) := by
    rw [evalOp, evalOp_sub, vr, evalOp_ref, hs4_ki, evalOp_ref, hs4_stat.kTiles, evalOp]; rfl
  let epStmt := (cfg.workCode)[4]!
  have hwc_eq : cfg.workCode =
      [.assign .int [] "offs_k" (.mul .int .nil (vr "ki") (ni cfg.bk)),
       GemmSegment.readA cfg.bm cfg.bk, GemmSegment.readB cfg.bn cfg.bk,
       GemmSegment.contractStmt cfg.bm cfg.bn cfg.bk, epStmt] := rfl
  have hpre4_foot : (stmtsFoot (cfg.workCode.take 4) s).1 ⊆ cfg.tileReadSet t ∧
      (stmtsFoot (cfg.workCode.take 4) s).2 = ∅ := by
    have htk : cfg.workCode.take 4 =
        [.assign .int [] "offs_k" (.mul .int .nil (vr "ki") (ni cfg.bk)),
         GemmSegment.readA cfg.bm cfg.bk, GemmSegment.readB cfg.bn cfg.bk,
         GemmSegment.contractStmt cfg.bm cfg.bn cfg.bk] := rfl
    rw [htk]
    simp only [stmtsFoot, h1, h2, h3, h4, hfoot1, hfoot4, Foot.seq, Set.empty_union, Set.union_empty]
    exact ⟨Set.union_subset hfoot2.1 hfoot3.1, by rw [hfoot2.2, hfoot3.2, Set.empty_union]⟩
  by_cases hlast : q + 1 = cfg.nk
  · have hdec : decide ((q : Int) = (cfg.nk : Int) - 1) = Bool.true := decide_eq_true (by omega)
    let cv : Tile .fp16 [cfg.bm, cfg.bn] := ⟨nextAcc.data⟩
    let sc := s4.setReg "c" .fp16 [cfg.bm, cfg.bn] cv
    let p := cfg.planOf t
    let writeLane := fun (st : BlockState) (i : TileIndex [cfg.bm, cfg.bn]) =>
      if cfg.offM t + i.1.val < cfg.M ∧ cfg.offN t + i.2.1.val < cfg.N
      then st.writeMemTyped .fp16 "C" ((cfg.offM t + i.1.val) * cfg.N + (cfg.offN t + i.2.1.val)) (cv.data i)
      else st
    let sw := (TileShape.allIndices [cfg.bm, cfg.bn]).foldl writeLane sc
    let out := sw.setReg "accumulator" .real [cfg.bm, cfg.bn] cfg.zeroAcc
    have hcast : stepStmt (.assign .fp16 [cfg.bm, cfg.bn] "c"
        (.castFloat .real .fp16 (.withPrecision .real .fp32 (.ref .real [cfg.bm, cfg.bn] "accumulator")))) s4 = some sc := by
      apply stepStmt_assign_eq_some; erw [evalOp_castFloat, evalOp, evalOp_ref, BlockState.setReg_same]; rfl
    have hptrC : evalOp (GemmSegment.descAt [cfg.bm, cfg.bn] "c_desc" "offs_am" "offs_bn") sc = some
        (⟨fun _ => ⟨"C", 0, [cfg.M, cfg.N], [cfg.bm, cfg.bn], [cfg.N, 1], [cfg.offM t, cfg.offN t]⟩⟩ : Tile .blockPtr [cfg.bm, cfg.bn]) := by
      simp only [GemmSegment.descAt, advanceBlockPtrDyn_eval, evalOp_ref,
        show sc.regs .blockPtr [cfg.bm, cfg.bn] "c_desc" = _ by simpa [sc] using hs4_stat.descC,
        show sc.regs .int [] "offs_am" = _ by simpa [sc, s4, s3, s2, s1] using hofM,
        show sc.regs .int [] "offs_bn" = _ by simpa [sc, s4, s3, s2, s1] using hofN,
        List.mapM_cons, List.mapM_nil, Option.bind_eq_bind, Option.bind, Option.pure_def,
        Tile.scalar, GemmSegment.descriptor, BlockPtr.advance_2d_offsets, Nat.zero_add]
    have hstore : stepStmt (.store .fp16 [cfg.bm, cfg.bn]
        (.blockPtr (GemmSegment.descAt [cfg.bm, cfg.bn] "c_desc" "offs_am" "offs_bn") [0, 1])
        (.ref .fp16 [cfg.bm, cfg.bn] "c") .none) sc = some sw := by
      rw [stepStmt]; erw [evalOp_ref, BlockState.setReg_same]
      simp only [Option.bind_eq_bind, Option.bind, hptrC]
      apply congrArg some
      apply congrArg (fun f => (TileShape.allIndices [cfg.bm, cfg.bn]).foldl f sc)
      funext st i
      simp [writeLane, TileShape.blockPtr_inBounds_2d_offsets_index, TileShape.blockPtr_address_2d_offsets_index]
    have hzero : stepStmt (.assign .real [cfg.bm, cfg.bn] "accumulator" (.full [cfg.bm, cfg.bn] (.const 0))) sw = some out := by
      apply stepStmt_assign_eq_some; erw [evalOp_full, evalOp_const]; rfl
    have hep : stepStmt epStmt s4 = some out := by
      change stepStmt (.ifThen _ _) s4 = some out
      rw [stepStmt, hs4_cond, hdec]
      exact (stepStmts.cons_some hcast).trans ((stepStmts.cons_some hstore).trans ((stepStmts.cons_some hzero).trans stepStmts.nil))
    have hfull : stepStmts cfg.workCode s = some out := by
      rw [hwc_eq]
      exact (stepStmts.cons_some h1).trans ((stepStmts.cons_some h2).trans ((stepStmts.cons_some h3).trans
        ((stepStmts.cons_some h4).trans ((stepStmts.cons_some hep).trans stepStmts.nil))))
    have hep_foot : (stmtFoot epStmt s4).1 = ∅ ∧ (stmtFoot epStmt s4).2 ⊆ cfg.tileWriteSet t := by
      have hwsub := storeC_writes_subset cfg sc t (by simpa [sc] using hs4_stat.descC)
        (by simpa [sc, s4, s3, s2, s1] using hofM) (by simpa [sc, s4, s3, s2, s1] using hofN)
      have hsf : stmtFoot epStmt s4 = (∅, accessCells (d := .fp16) (.blockPtr (d := .fp16) (GemmSegment.descAt [cfg.bm, cfg.bn] "c_desc" "offs_am" "offs_bn") [0, 1]) sc ((MaskOpt.none : MaskOpt .fp16 [cfg.bm, cfg.bn]).Active sc)) := by
        have hep_def : epStmt = .ifThen (.eq .int .nil (vr "ki") (subi (vr "k_tiles") (.constInt 1)))
            [.assign .fp16 [cfg.bm, cfg.bn] "c" (.castFloat .real .fp16 (.withPrecision .real .fp32 (.ref .real [cfg.bm, cfg.bn] "accumulator"))),
             .store .fp16 [cfg.bm, cfg.bn] (.blockPtr (GemmSegment.descAt [cfg.bm, cfg.bn] "c_desc" "offs_am" "offs_bn") [0, 1]) (.ref .fp16 [cfg.bm, cfg.bn] "c") .none,
             .assign .real [cfg.bm, cfg.bn] "accumulator" (.full [cfg.bm, cfg.bn] (.const 0))] := rfl
        have hdesc0 : opReads (GemmSegment.descAt [cfg.bm, cfg.bn] "c_desc" "offs_am" "offs_bn") sc = ∅ := by
          ext x; simp [GemmSegment.descAt, opReads]
        rw [hep_def, stmtFoot, hs4_cond, hdec]
        simp only [Tile.scalar, ite_true, stmtsFoot, hcast, hstore, hzero, stmtFoot, memReads, maskReads,
          hdesc0, opReads.eq_def, Foot.seq, Set.empty_union, Set.union_empty]
      rw [hsf]; exact ⟨rfl, hwsub⟩
    have hwc_foot : (stmtsFoot cfg.workCode s).1 ⊆ cfg.tileReadSet t ∧ (stmtsFoot cfg.workCode s).2 ⊆ cfg.tileWriteSet t := by
      have hsplit : cfg.workCode = cfg.workCode.take 4 ++ [epStmt] := rfl
      have hpre4_run : stepStmts (cfg.workCode.take 4) s = some s4 :=
        (stepStmts.cons_some h1).trans ((stepStmts.cons_some h2).trans ((stepStmts.cons_some h3).trans ((stepStmts.cons_some h4).trans stepStmts.nil)))
      rw [hsplit, stmtsFoot_append, hpre4_run]
      simp only [stmtsFoot, hep, Foot.seq, Set.union_empty]
      exact ⟨by rw [hep_foot.1, Set.union_empty]; exact hpre4_foot.1,
             by rw [hpre4_foot.2, Set.empty_union]; exact hep_foot.2⟩
    have hsw_regs : sw.regs = sc.regs := by
      have go : ∀ (l : List (TileIndex [cfg.bm, cfg.bn])) (st : BlockState), (l.foldl writeLane st).regs = st.regs := by
        intro l; induction l with
        | nil => intro _; rfl
        | cons x xs ih =>
          intro st; rw [List.foldl_cons, ih]
          dsimp only [writeLane]; split <;> rfl
      exact go _ sc
    have hwrite_mem : ∀ (i : Fin cfg.bm) (j : Fin cfg.bn), cfg.offM t + i.val < cfg.M → cfg.offN t + j.val < cfg.N →
        sw.mem "C" ((cfg.offM t + i.val) * cfg.N + (cfg.offN t + j.val)) =
          MemCell.of .fp16 (FloatDType.fp16.ofReal (FloatDType.fp16.storeValue (nextAcc.data (i, j, PUnit.unit)))) := by
      intro i j hr hc
      have hcell : ∀ (st : BlockState) (idx : TileIndex [cfg.bm, cfg.bn]) (r : RegionName) (off : Nat),
          (writeLane st idx).mem r off =
            if (cfg.offM t + idx.1.val < cfg.M ∧ cfg.offN t + idx.2.1.val < cfg.N) ∧ r = "C" ∧
               off = (cfg.offM t + idx.1.val) * cfg.N + (cfg.offN t + idx.2.1.val)
            then MemCell.of .fp16 (FloatDType.fp16.ofReal (FloatDType.fp16.storeValue (cv.data idx)))
            else st.mem r off := by
        intro st idx r off
        dsimp only [writeLane]
        by_cases hin : cfg.offM t + idx.1.val < cfg.M ∧ cfg.offN t + idx.2.1.val < cfg.N
        · simp only [hin, true_and, if_true]
          change (if _ then _ else _) = _
          split <;> rfl
        · simp [hin]
      have hun : ∀ (l : List (TileIndex [cfg.bm, cfg.bn])) (st : BlockState) (r : RegionName) (off : Nat),
          (∀ idx ∈ l, cfg.offM t + idx.1.val < cfg.M → cfg.offN t + idx.2.1.val < cfg.N →
            ¬ (r = "C" ∧ off = (cfg.offM t + idx.1.val) * cfg.N + (cfg.offN t + idx.2.1.val))) →
          (l.foldl writeLane st).mem r off = st.mem r off := by
        intro l; induction l with
        | nil => intros; rfl
        | cons x xs ih =>
          intro st r off hmiss
          rw [List.foldl_cons, ih _ _ _ (fun y hy => hmiss y (List.mem_cons_of_mem _ hy)), hcell, if_neg]
          exact fun hit => hmiss x List.mem_cons_self hit.1.1 hit.1.2 hit.2
      obtain ⟨l1, l2, heq⟩ := List.append_of_mem (TileShape.mem_allIndices [cfg.bm, cfg.bn] (i, j, PUnit.unit))
      have hnd := TileShape.allIndices_nodup [cfg.bm, cfg.bn]
      rw [heq, List.nodup_append, List.nodup_cons] at hnd
      dsimp only [sw]
      rw [heq, List.foldl_append, List.foldl_cons, hun, hcell, if_pos ⟨⟨hr, hc⟩, rfl, rfl⟩]
      intro idx hmem hir hic hhit
      apply hnd.2.1.1
      have hcol_i : cfg.offN t + j.val < cfg.N := hc
      have hcol_idx : cfg.offN t + idx.2.1.val < cfg.N := hic
      have hrow_eq : i.val = idx.1.val := by
        have hq1 : ((cfg.offM t + i.val) * cfg.N + (cfg.offN t + j.val)) / cfg.N = cfg.offM t + i.val := by
          rw [Nat.add_comm, Nat.add_mul_div_right _ _ cfg.posN, Nat.div_eq_of_lt hcol_i, Nat.zero_add]
        have hq2 : ((cfg.offM t + idx.1.val) * cfg.N + (cfg.offN t + idx.2.1.val)) / cfg.N = cfg.offM t + idx.1.val := by
          rw [Nat.add_comm, Nat.add_mul_div_right _ _ cfg.posN, Nat.div_eq_of_lt hcol_idx, Nat.zero_add]
        have hdiv := congrArg (· / cfg.N) hhit.2
        dsimp only at hdiv
        rw [hq1, hq2] at hdiv; omega
      have hcol_eq : j.val = idx.2.1.val := by
        have hm1 : ((cfg.offM t + i.val) * cfg.N + (cfg.offN t + j.val)) % cfg.N = cfg.offN t + j.val := by
          rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hcol_i]
        have hm2 : ((cfg.offM t + idx.1.val) * cfg.N + (cfg.offN t + idx.2.1.val)) % cfg.N = cfg.offN t + idx.2.1.val := by
          rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hcol_idx]
        have hmod := congrArg (· % cfg.N) hhit.2
        dsimp only at hmod
        rw [hm1, hm2] at hmod; omega
      have heq_idx : idx = (i, j, PUnit.unit) := by
        rcases idx with ⟨ir, jc, ⟨⟩⟩
        exact Prod.ext (Fin.ext hrow_eq.symm) (Prod.ext (Fin.ext hcol_eq.symm) rfl)
      exact heq_idx ▸ hmem
    have hframe_mem : ∀ r off, (r, off) ∉ cfg.tileWriteSet t → sw.mem r off = s.mem r off := by
      intro r off hnot
      have go : ∀ (l : List (TileIndex [cfg.bm, cfg.bn])) (st : BlockState),
          st.mem r off = s.mem r off → (l.foldl writeLane st).mem r off = s.mem r off := by
        intro l; induction l with
        | nil => intro st h; exact h
        | cons idx xs ih =>
          intro st hst; rw [List.foldl_cons]; apply ih
          dsimp only [writeLane]
          by_cases hin : cfg.offM t + idx.1.val < cfg.M ∧ cfg.offN t + idx.2.1.val < cfg.N
          · rw [if_pos hin]
            change (if r = "C" ∧ off = (cfg.offM t + idx.1.val) * cfg.N + (cfg.offN t + idx.2.1.val) then _ else st.mem r off) = _
            rw [if_neg]; exact hst
            rintro ⟨rfl, rfl⟩
            exact hnot ⟨rfl, cfg.offM t + idx.1.val, cfg.offN t + idx.2.1.val, rfl,
              Nat.le_add_right .., Nat.add_lt_add_left idx.1.isLt _, hin.1,
              Nat.le_add_right .., Nat.add_lt_add_left idx.2.1.isLt _, hin.2⟩
          · rw [if_neg hin]; exact hst
      exact go _ sc rfl
    have hout_stat : cfg.StaticRegs out := by
      have hsw_stat : cfg.StaticRegs sw := by
        have hsc_stat : cfg.StaticRegs sc := hs4_stat.setReg (by decide) _
        exact ⟨by rw [hsw_regs]; exact hsc_stat.regM, by rw [hsw_regs]; exact hsc_stat.regN,
          by rw [hsw_regs]; exact hsc_stat.regK, by rw [hsw_regs]; exact hsc_stat.numM,
          by rw [hsw_regs]; exact hsc_stat.numN, by rw [hsw_regs]; exact hsc_stat.kTiles,
          by rw [hsw_regs]; exact hsc_stat.numTiles, by rw [hsw_regs]; exact hsc_stat.nodeId,
          by rw [hsw_regs]; exact hsc_stat.nnodes, by rw [hsw_regs]; exact hsc_stat.descA,
          by rw [hsw_regs]; exact hsc_stat.descB, by rw [hsw_regs]; exact hsc_stat.descC,
          by rw [hsw_regs]; exact hsc_stat.mPerRank, by rw [hsw_regs]; exact hsc_stat.perRankReg,
          by rw [hsw_regs]; exact hsc_stat.groupSpan⟩
      exact hsw_stat.setReg (by decide) _
    refine ⟨out, hfull, hwc_foot.1, by simp [hlast, hwc_foot.2], hout_stat,
      ?_, ?_, ?_, ?_, ?_, by simp only [hlast, ite_true]; exact ⟨BlockState.setReg_same .., hwrite_mem, hframe_mem⟩⟩
    · change (sw.setReg "accumulator" ..).regs .int [] "tile_id" = _
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hsw_regs]; simpa [sc, s4, s3, s2, s1] using htid
    · change (sw.setReg "accumulator" ..).regs .int [] "ki" = _
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hsw_regs]; simpa [sc] using hs4_ki
    · change (sw.setReg "accumulator" ..).regs .int [] "offs_am" = _
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hsw_regs]; simpa [sc, s4, s3, s2, s1] using hofM
    · change (sw.setReg "accumulator" ..).regs .int [] "offs_bn" = _
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hsw_regs]; simpa [sc, s4, s3, s2, s1] using hofN
    · change (sw.setReg "accumulator" ..).regs .bool [] "tile_ready" = _
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hsw_regs]; simpa [sc, s4, s3, s2, s1] using hready
  · have hdec : decide ((q : Int) = (cfg.nk : Int) - 1) = Bool.false := decide_eq_false (by omega)
    have hep : stepStmt epStmt s4 = some s4 := by
      change stepStmt (.ifThen _ _) s4 = some s4
      rw [stepStmt, hs4_cond, hdec]; rfl
    have hfull : stepStmts cfg.workCode s = some s4 := by
      rw [hwc_eq]
      exact (stepStmts.cons_some h1).trans ((stepStmts.cons_some h2).trans ((stepStmts.cons_some h3).trans
        ((stepStmts.cons_some h4).trans ((stepStmts.cons_some hep).trans stepStmts.nil))))
    have hep_foot : stmtFoot epStmt s4 = (∅, ∅) := by
      change stmtFoot (.ifThen _ _) s4 = _
      rw [stmtFoot, hs4_cond, hdec]
      simp [opReads, Foot.seq]
    have hwc_foot : (stmtsFoot cfg.workCode s).1 ⊆ cfg.tileReadSet t ∧ (stmtsFoot cfg.workCode s).2 ⊆ ∅ := by
      have hsplit : cfg.workCode = cfg.workCode.take 4 ++ [epStmt] := rfl
      have hpre4_run : stepStmts (cfg.workCode.take 4) s = some s4 :=
        (stepStmts.cons_some h1).trans ((stepStmts.cons_some h2).trans ((stepStmts.cons_some h3).trans ((stepStmts.cons_some h4).trans stepStmts.nil)))
      rw [hsplit, stmtsFoot_append, hpre4_run]
      simp only [stmtsFoot, hep, hep_foot, Foot.seq, Set.union_empty]
      exact ⟨hpre4_foot.1, by rw [hpre4_foot.2]⟩
    refine ⟨s4, hfull, hwc_foot.1, by simp [hlast, hwc_foot.2], hs4_stat,
      by simpa [s4, s3, s2, s1] using htid, hs4_ki,
      by simpa [s4, s3, s2, s1] using hofM, by simpa [s4, s3, s2, s1] using hofN,
      by simpa [s4, s3, s2, s1] using hready,
      by simp only [hlast, ite_false]; exact ⟨rfl, BlockState.setReg_same ..⟩⟩

private theorem eval_header_mid (s : BlockState) (t q : Nat) (acc : Tile .real [cfg.bm, cfg.bn])
    (hstat : cfg.StaticRegs s)
    (htid : s.regs .int [] "tile_id" = some (Tile.scalar (t : Int)))
    (hki : s.regs .int [] "ki" = some (Tile.scalar (q : Int)))
    (hofM : s.regs .int [] "offs_am" = some (Tile.scalar (cfg.offM t : Int)))
    (hofN : s.regs .int [] "offs_bn" = some (Tile.scalar (cfg.offN t : Int)))
    (hready : s.regs .bool [] "tile_ready" = some (Tile.scalar Bool.true))
    (hacc : s.regs .real [cfg.bm, cfg.bn] "accumulator" = some acc)
    (hqLt : q + 1 < cfg.nk) :
    ∃ out, stepStmts cfg.headerCode s = some out ∧ out.mem = s.mem ∧
      cfg.StaticRegs out ∧
      out.regs .int [] "tile_id" = some (Tile.scalar (t : Int)) ∧
      out.regs .int [] "ki" = some (Tile.scalar ((q + 1 : Nat) : Int)) ∧
      out.regs .bool [] condReg = some (Tile.scalar Bool.false) ∧
      out.regs .int [] "offs_am" = some (Tile.scalar (cfg.offM t : Int)) ∧
      out.regs .int [] "offs_bn" = some (Tile.scalar (cfg.offN t : Int)) ∧
      out.regs .bool [] "tile_ready" = some (Tile.scalar Bool.true) ∧
      out.regs .real [cfg.bm, cfg.bn] "accumulator" = some acc := by
  have hcode : cfg.headerCode = [
      .assign .int [] "ki" (.where (.eq .int .nil (vr "ki") (subi (vr "k_tiles") (.constInt 1)))
        (.constInt 0) (addi (vr "ki") (.constInt 1))),
      .assign .bool [] condReg (.eq .int .nil (vr "ki") (.constInt 0))] := rfl
  let s1 := s.setReg "ki" .int [] (Tile.scalar ((q + 1 : Nat) : Int))
  let s2 := s1.setReg condReg .bool [] (Tile.scalar Bool.false)
  have h1 : stepStmt (.assign .int [] "ki" (.where (.eq .int .nil (vr "ki") (subi (vr "k_tiles") (.constInt 1)))
        (.constInt 0) (addi (vr "ki") (.constInt 1)))) s = some s1 := by
    apply stepStmt_assign_eq_some
    unfold vr subi addi
    rw [evalOp_where]
    simp only [evalOp, evalOp_ref, hki, hstat.kTiles, Tile.bop, Tile.cop, Tile.select,
      Tile.scalar, ComparableDType.eq, NumericDType.sub, NumericDType.add]
    apply congrArg some; ext _
    have hne : (q : Int) ≠ (cfg.nk : Int) - 1 := by omega
    change (if decide ((q : Int) = (cfg.nk : Int) - 1) then (0 : Int) else (q : Int) + 1) = ((q + 1 : Nat) : Int)
    rw [decide_eq_false hne]; simp
  have h2 : stepStmt (.assign .bool [] condReg (.eq .int .nil (vr "ki") (.constInt 0))) s1 = some s2 := by
    apply stepStmt_assign_eq_some
    unfold vr; rw [evalOp]; erw [evalOp_ref, BlockState.setReg_same, evalOp]
    apply congrArg some; ext _
    change decide (((q + 1 : Nat) : Int) = 0) = Bool.false
    exact decide_eq_false (by omega)
  have h12 : stepStmts cfg.headerCode s = some s2 := by
    rw [hcode]
    exact (stepStmts.cons_some h1).trans ((stepStmts.cons_some h2).trans stepStmts.nil)
  exact ⟨s2, h12, rfl,
    (hstat.setReg (by decide) _).setReg (by decide) _,
    by simpa [s2, s1] using htid,
    by dsimp only [s2, s1]; rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_same],
    BlockState.setReg_same ..,
    by simpa [s2, s1] using hofM, by simpa [s2, s1] using hofN,
    by simpa [s2, s1] using hready, by simpa [s2, s1] using hacc⟩

/-- Run the remaining `rem` K-blocks (from index `q + 1` through `cfg.nk - 1`, where
`q + 1 + rem = cfg.nk`) via `visitIterations` without any site cut. -/
private theorem visit_rest_k {a : Agent} (p : Prefix) (pc : Cursor) (t q rem startIdx : Nat)
    (acc : Tile .real [cfg.bm, cfg.bn])
    (hsum : q + 1 + rem = cfg.nk)
    (hstat : cfg.StaticRegs p.state)
    (htid : p.state.regs .int [] "tile_id" = some (Tile.scalar (t : Int)))
    (hki : p.state.regs .int [] "ki" = some (Tile.scalar (q : Int)))
    (hofM : p.state.regs .int [] "offs_am" = some (Tile.scalar (cfg.offM t : Int)))
    (hofN : p.state.regs .int [] "offs_bn" = some (Tile.scalar (cfg.offN t : Int)))
    (hready : p.state.regs .bool [] "tile_ready" = some (Tile.scalar Bool.true))
    (hacc : p.state.regs .real [cfg.bm, cfg.bn] "accumulator" = some acc)
    (hremPos : 0 < rem) :
    ∃ code' out,
      visitIterations (visitNodes (cfg.k17Args a) cfg.outerIter) cfg.outerIter
        (outerRange startIdx rem) p pc = some (Advance.more ⟨out, p.code ++ code'⟩ pc) ∧
      stepStmts code' p.state = some out ∧
      (stmtsFoot code' p.state).1 ⊆ cfg.tileReadSet t ∧
      (stmtsFoot code' p.state).2 ⊆ cfg.tileWriteSet t ∧
      cfg.StaticRegs out ∧
      out.regs .int [] "tile_id" = some (Tile.scalar (t : Int)) ∧
      out.regs .int [] "ki" = some (Tile.scalar ((cfg.nk : Int) - 1)) ∧
      out.regs .real [cfg.bm, cfg.bn] "accumulator" = some cfg.zeroAcc ∧
      (∀ r off, (r, off) ∉ cfg.tileWriteSet t → out.mem r off = p.state.mem r off) ∧
      (∀ (aM bM : Nat → Nat → ℝ), cfg.TileBacked t p.state aM bM →
        (∀ i j, acc.data (i, j, PUnit.unit) =
          some (gemmSum (cfg.localLeft t aM i) (cfg.localRight t bM j) ((q + 1) * cfg.bk))) →
        ∀ (i : Fin cfg.bm) (j : Fin cfg.bn), cfg.offM t + i.val < cfg.M → cfg.offN t + j.val < cfg.N →
          out.mem "C" ((cfg.offM t + i.val) * cfg.N + (cfg.offN t + j.val)) =
            MemCell.of .fp16 (some (gemmSum (aM (cfg.offM t + i.val)) (bM (cfg.offN t + j.val)) cfg.K))) := by
  induction rem generalizing p q startIdx acc with
  | zero => omega
  | succ r ih =>
    rw [outerRange_succ]
    let sb := p.state.setReg "_" .int [] (Tile.scalar (startIdx : Int))
    have hb_run : stepStmts [outerBinding startIdx] p.state = some sb := by
      simp [outerBinding, stepStmts, stepStmt, evalOp, sb]
    have hp0 : Prefix.run p [outerBinding startIdx] = some ⟨sb, p.code ++ [outerBinding startIdx]⟩ :=
      prefix_run_of_step rfl hb_run
    obtain ⟨sh, hh_run, hh_mem, hh_stat, hh_tid, hh_ki, hh_cond, hh_ofM, hh_ofN, hh_ready, hh_acc⟩ :=
      cfg.eval_header_mid sb t q acc (hstat.setReg (by decide) _)
        (by simpa [sb] using htid) (by simpa [sb] using hki)
        (by simpa [sb] using hofM) (by simpa [sb] using hofN)
        (by simpa [sb] using hready) (by simpa [sb] using hacc) (by omega)
    have hp1 : Prefix.run ⟨sb, p.code ++ [outerBinding startIdx]⟩ cfg.headerCode =
        some ⟨sh, (p.code ++ [outerBinding startIdx]) ++ cfg.headerCode⟩ :=
      prefix_run_of_step cfg.headerCode_noAtomic hh_run
    obtain ⟨sw, hw_run, hw_rd, hw_wr, hw_stat, hw_tid, hw_ki, hw_ofM, hw_ofN, hw_ready, hw_post⟩ :=
      cfg.eval_one_k_block sh t (q + 1) acc hh_stat hh_tid hh_ki hh_ofM hh_ofN hh_ready hh_acc (by omega)
    have hp2 : Prefix.run ⟨sh, (p.code ++ [outerBinding startIdx]) ++ cfg.headerCode⟩ cfg.workCode =
        some ⟨sw, ((p.code ++ [outerBinding startIdx]) ++ cfg.headerCode) ++ cfg.workCode⟩ :=
      prefix_run_of_step cfg.workCode_noAtomic hw_run
    have hiter_step : visitNodes (cfg.k17Args a) cfg.outerIter ⟨sb, p.code ++ [outerBinding startIdx]⟩ pc =
        some (Advance.more ⟨sw, ((p.code ++ [outerBinding startIdx]) ++ cfg.headerCode) ++ cfg.workCode⟩ pc) := by
      rw [cfg.outerIter_eq]
      simp only [visitNodes, visitNode, hp1, hh_cond, Tile.scalar, Bool.false_eq_true, ite_false, hp2,
        bind, Option.bind_some, pure]
    let stepCode := [outerBinding startIdx] ++ cfg.headerCode ++ cfg.workCode
    have hstep_run : stepStmts stepCode p.state = some sw :=
      stepStmts.append_some_iff.mpr ⟨sh, stepStmts.append_some_iff.mpr ⟨sb, hb_run, hh_run⟩, hw_run⟩
    have hstep_foot : (stmtsFoot stepCode p.state).1 ⊆ cfg.tileReadSet t ∧
        (stmtsFoot stepCode p.state).2 ⊆ (if q + 1 + 1 = cfg.nk then cfg.tileWriteSet t else ∅) := by
      have hf1 : stmtsFoot stepCode p.state = stmtsFoot cfg.workCode sh := by
        dsimp only [stepCode]
        have heb : Concurrent.Footprint.Empty [outerBinding startIdx] := empty_assign_int "_" startIdx
        rw [List.append_assoc, stmtsFoot_empty_append heb hb_run,
          stmtsFoot_empty_append cfg.headerCode_empty hh_run]
      rw [hf1]; exact ⟨hw_rd, hw_wr⟩
    cases r with
    | zero =>
      have hlast : q + 1 + 1 = cfg.nk := by omega
      simp only [hlast, ite_true] at hw_post hstep_foot
      obtain ⟨hw_acc, hw_store, hw_frame⟩ := hw_post
      have hki_fin : ((q + 1 : Nat) : Int) = (cfg.nk : Int) - 1 := by omega
      refine ⟨stepCode, sw, ?_, hstep_run, hstep_foot.1, hstep_foot.2, hw_stat, hw_tid,
        by rw [hw_ki, hki_fin], hw_acc,
        fun r off hn => (hw_frame r off hn).trans (congrFun (congrFun hh_mem r) off), ?_⟩
      · rw [visitIterations, hp0]
        simp only [bind, Option.bind_some, hiter_step, outerRange, List.range_zero, List.map_nil,
          visitIterations, pure, stepCode, List.append_assoc]
      · intro aM bM hbk hprior i j hi hj
        have hbk_sh : cfg.TileBacked t sh aM bM := by
          unfold TileBacked; rw [hh_mem]; exact hbk
        have hdot := tile_dot_data cfg.bm cfg.bk cfg.bn
          ⟨(GemmSegment.readTile sh "A" 0 cfg.M cfg.K cfg.bm cfg.bk (cfg.offM t) ((q + 1) * cfg.bk)).data⟩
          ⟨fun z => (GemmSegment.readTile sh "B" 0 cfg.N cfg.K cfg.bn cfg.bk (cfg.offN t) ((q + 1) * cfg.bk)).data (z.2.1, z.1, PUnit.unit)⟩
          i j _ _ (cfg.readTile_localA hbk_sh (q + 1) i) (cfg.readTile_localB hbk_sh (q + 1) j)
        have hcovK : cfg.K ≤ (q + 1 + 1) * cfg.bk := by
          rw [hlast, Nat.mul_comm]
          have h1 := Nat.mod_add_div (cfg.K + cfg.bk - 1) cfg.bk
          have h2 := Nat.mod_lt (cfg.K + cfg.bk - 1) cfg.posBK
          unfold nk Geometry.cdiv; omega
        rw [hw_store i j hi hj]
        have hval : WithBot.realAdd
            ((Tile.dot [] (M := cfg.bm) (K := cfg.bk) (N := cfg.bn)
              ⟨fun ix => (GemmSegment.readTile sh "A" 0 cfg.M cfg.K cfg.bm cfg.bk (cfg.offM t) ((q + 1) * cfg.bk)).data ix⟩
              ⟨fun ix => (GemmSegment.readTile sh "B" 0 cfg.N cfg.K cfg.bn cfg.bk (cfg.offN t) ((q + 1) * cfg.bk)).data (ix.2.1, ix.1, PUnit.unit)⟩).data (i, j, PUnit.unit))
            (acc.data (i, j, PUnit.unit)) =
            some (gemmSum (aM (cfg.offM t + i.val)) (bM (cfg.offN t + j.val)) cfg.K) := by
          erw [hdot, hprior i j]
          change some ((∑ e : Fin cfg.bk, _) + gemmSum _ _ _) = _
          rw [add_comm, ← gemmSum_blockSucc (cfg.localLeft t aM i) (cfg.localRight t bM j) cfg.bk (q + 1),
              cfg.local_trim t hcovK aM bM i j hi hj]
        rw [hval]; rfl
    | succ r' =>
      have hnlast : q + 1 + 1 ≠ cfg.nk := by omega
      simp only [hnlast, ite_false] at hw_post hstep_foot
      obtain ⟨hw_mem, hw_acc⟩ := hw_post
      let nextAcc : Tile .real [cfg.bm, cfg.bn] :=
        ⟨fun ix => WithBot.realAdd
          ((Tile.dot [] (M := cfg.bm) (K := cfg.bk) (N := cfg.bn)
            ⟨fun i => (GemmSegment.readTile sh "A" 0 cfg.M cfg.K cfg.bm cfg.bk (cfg.offM t) ((q + 1) * cfg.bk)).data i⟩
            ⟨fun i => (GemmSegment.readTile sh "B" 0 cfg.N cfg.K cfg.bn cfg.bk (cfg.offN t) ((q + 1) * cfg.bk)).data (i.2.1, i.1, PUnit.unit)⟩).data ix)
          (acc.data ix)⟩
      obtain ⟨codeRest, out, hrest_vis, hrest_run, hrest_rd, hrest_wr, hrest_stat, hrest_tid,
              hrest_ki, hrest_acc, hrest_frame, hrest_gemm⟩ :=
        ih ⟨sw, p.code ++ stepCode⟩ (q + 1) (startIdx + 1) nextAcc (by omega)
          hw_stat hw_tid hw_ki hw_ofM hw_ofN hw_ready hw_acc (by omega)
      have hmem_sw : sw.mem = p.state.mem := hw_mem.trans hh_mem
      refine ⟨stepCode ++ codeRest, out, ?_,
        stepStmts.append_some_iff.mpr ⟨sw, hstep_run, hrest_run⟩, ?_, ?_,
        hrest_stat, hrest_tid, hrest_ki, hrest_acc,
        fun r off hn => (hrest_frame r off hn).trans (congrFun (congrFun hmem_sw r) off), ?_⟩
      · rw [visitIterations, hp0]
        simp only [bind, Option.bind_some, hiter_step]
        simpa only [stepCode, List.append_assoc] using hrest_vis
      · rw [stmtsFoot_append, hstep_run]
        exact Set.union_subset hstep_foot.1 hrest_rd
      · rw [stmtsFoot_append, hstep_run]
        exact Set.union_subset (hstep_foot.2.trans (Set.empty_subset _)) hrest_wr
      · intro aM bM hbk hprior i j hi hj
        have hbk_sh : cfg.TileBacked t sh aM bM := by unfold TileBacked; rw [hh_mem]; exact hbk
        have hbk_sw : cfg.TileBacked t sw aM bM := by unfold TileBacked; rw [hmem_sw]; exact hbk
        apply hrest_gemm aM bM hbk_sw _ i j hi hj
        intro ii jj
        have hdot := tile_dot_data cfg.bm cfg.bk cfg.bn
          ⟨(GemmSegment.readTile sh "A" 0 cfg.M cfg.K cfg.bm cfg.bk (cfg.offM t) ((q + 1) * cfg.bk)).data⟩
          ⟨fun z => (GemmSegment.readTile sh "B" 0 cfg.N cfg.K cfg.bn cfg.bk (cfg.offN t) ((q + 1) * cfg.bk)).data (z.2.1, z.1, PUnit.unit)⟩
          ii jj _ _ (cfg.readTile_localA hbk_sh (q + 1) ii) (cfg.readTile_localB hbk_sh (q + 1) jj)
        change WithBot.realAdd _ _ = _
        erw [hdot, hprior ii jj]
        change some ((∑ e : Fin cfg.bk, _) + gemmSum _ _ _) = _
        rw [add_comm, ← gemmSum_blockSucc (cfg.localLeft t aM ii) (cfg.localRight t bM jj) cfg.bk (q + 1)]

/-! ### The three public per-turn `Cursor.prepare` theorems -/

/-- Starting from `cfg.body.start`, `Cursor.prepare` executes the complete 26-statement
prologue, selects turn 0's tile, enters the `source_pe` wait loop via `visitNode`, and
pauses at `rankBeg pid` with empty memory footprint. -/
theorem prepare_start {a : Agent} (hcta : a.cta?.isSome = Bool.true) (hrank : a.rankOf = cfg.rank)
    (s : BlockState) (pid : Nat)
    (hpid : s.pids 0 = pid) (hpidLt : pid < cfg.activeCtas)
    (hm : s.regs .int [] "M" = some (Tile.scalar (cfg.M : Int)))
    (hn : s.regs .int [] "N" = some (Tile.scalar (cfg.N : Int)))
    (hk : s.regs .int [] "K" = some (Tile.scalar (cfg.K : Int))) :
    ∃ cut, cfg.body.start.prepare (cfg.k17Args a) s = some cut ∧
      cut.evaluated.state.mem = s.mem ∧
      Concurrent.Footprint.Empty cut.evaluated.code ∧
      cfg.WaitReady pid 0 cut.evaluated.state ∧
      cut.next = some (cfg.waitSiteGroup (cfg.rankBeg pid), cfg.waitCursor pid 0 (cfg.rankBeg pid)) := by
  have hps : pid < cfg.sms.val := lt_of_lt_of_le hpidLt (min_le_left ..)
  have htpos : 0 < cfg.ctaTurns pid := cfg.ctaTurns_pos hpidLt
  obtain ⟨spre, hpre_run, hpre_mem, hpre_te, hpre_bind⟩ := cfg.eval_prologue s pid hpid hps hm hn hk
  have hsplit : cfg.ctaTurns pid * cfg.nk = cfg.nk + (cfg.ctaTurns pid - 1) * cfg.nk := by
    have : cfg.ctaTurns pid = 1 + (cfg.ctaTurns pid - 1) := by omega
    conv => lhs; rw [this, Nat.add_mul, one_mul]
  have hnk_split : cfg.nk = 1 + (cfg.nk - 1) := by have := cfg.posNK; omega
  have hrange : outerRange 0 (cfg.ctaTurns pid * cfg.nk) =
      outerBinding 0 :: (outerRange (0 * cfg.nk + 1) (cfg.nk - 1) ++
        outerRange ((0 + 1) * cfg.nk) ((cfg.ctaTurns pid - (0 + 1)) * cfg.nk)) := by
    rw [hsplit, outerRange_split]
    have hfirst : outerRange 0 cfg.nk = outerBinding 0 :: outerRange 1 (cfg.nk - 1) := by
      conv => lhs; rw [hnk_split, outerRange_split]
      rfl
    rw [hfirst]
    simp only [Nat.zero_add, Nat.zero_mul, one_mul, List.cons_append]
  let pPre : Prefix := ⟨spre, [] ++ cfg.preCode⟩
  have hpPre : Prefix.run ⟨s, []⟩ cfg.preCode = some pPre :=
    prefix_run_of_step cfg.preCode_noAtomic hpre_run
  obtain ⟨code', st', hcut, hcode'_empty, hst'_mem, hst'_wr⟩ :=
    cfg.visit_turn_enter hcta hrank pPre { cfg.body.start with work := [], returned := none }
      pid 0 hpidLt htpos hpre_te (outerBinding 0) ⟨0, rfl⟩
      (outerRange (0 * cfg.nk + 1) (cfg.nk - 1) ++
        outerRange ((0 + 1) * cfg.nk) ((cfg.ctaTurns pid - (0 + 1)) * cfg.nk))
  have hprep : cfg.body.start.prepare (cfg.k17Args a) s =
      some ⟨⟨st', ([] ++ cfg.preCode) ++ code'⟩,
        some (cfg.waitSiteGroup (cfg.rankBeg pid), cfg.waitCursor pid 0 (cfg.rankBeg pid))⟩ := by
    unfold Cursor.prepare
    have hws : cfg.body.start.wholeSimt = Bool.false := rfl
    have hent : cfg.body.start.enter s = some s := rfl
    simp only [hws, Bool.not_false, Bool.true_or, Bool.and_true, k17Args, hcta, hrank, cfg.host_props.1,
      decide_true, guard, ite_true, hent, bind, Option.bind_some, pure]
    change visitWork (cfg.k17Args a) [.code cfg.body.nodes] ⟨s, []⟩ { cfg.body.start with work := [], returned := none } = _
    rw [cfg.body_nodes_eq]
    simp only [visitWork, visitNodes, visitNode, hpPre, bind, Option.bind_some, pure]
    dsimp only [pPre] at hcut ⊢
    rw [hpre_bind, hrange]
    simp only [Option.bind_some]
    rw [hcut]
    simp only [Option.bind_some, List.append_nil, List.cons_append, List.nil_append,
      waitCursor, waitWork, tileId, Nat.zero_mul, Nat.add_zero]
    rfl
  refine ⟨_, hprep, hst'_mem.trans hpre_mem, ?_, hst'_wr, rfl⟩
  intro st
  rw [List.nil_append, stmtsFoot_append, cfg.preCode_empty]
  cases stepStmts cfg.preCode st with
  | none => simp only [Foot.seq, Set.empty_union]
  | some st1 => simp only [Foot.seq, Set.empty_union]; exact hcode'_empty st1

/-- Returning `cfg.value` from wait `q < rankEnd (tileId pid turn)` updates `tile_ready`
to `true` and advances via `visitNode` to wait `q + 1`, with empty memory footprint. -/
theorem prepare_next_wait {a : Agent} (hcta : a.cta?.isSome = Bool.true) (hrank : a.rankOf = cfg.rank)
    (s : BlockState) (pid turn q : Nat)
    (hpidLt : pid < cfg.activeCtas) (hturn : turn < cfg.ctaTurns pid)
    (hqLt : q < cfg.rankEnd (cfg.tileId pid turn))
    (hwr : cfg.WaitReady pid turn s) :
    ∃ cut, (cfg.resumedCursor pid turn q).prepare (cfg.k17Args a) s = some cut ∧
      cut.evaluated.state.mem = s.mem ∧
      Concurrent.Footprint.Empty cut.evaluated.code ∧
      cfg.WaitReady pid turn cut.evaluated.state ∧
      cut.next = some (cfg.waitSiteGroup (q + 1), cfg.waitCursor pid turn (q + 1)) := by
  have htLt := cfg.tile_lt_total hpidLt hturn
  have hcov := cfg.tile_coverage htLt
  have hq1Lt : q + 1 < cfg.w := lt_of_le_of_lt hqLt hcov.2.2.2.2.2.1
  have hres_eq : cfg.resumedCursor pid turn q =
      { cfg.waitCursor pid turn q with
        readLanes := [],
        returned := some (⟨siteRes, .nat, []⟩, [(0, MemCell.of .nat cfg.value)]) } := by
    have hlt : cfg.value < 18446744073709551616 := by have := cfg.valFits; omega
    simp [resumedCursor, waitCursor, waitSiteGroup, waitEvent, Cursor.resume, validResultWord, Option.filter, hlt]
    rfl
  let sEnt := s.setReg siteRes .nat [] (Tile.scalar cfg.value)
  have hent : (cfg.resumedCursor pid turn q).enter s = some sEnt := by
    rw [hres_eq]
    unfold Cursor.enter
    have hinv : (cfg.waitCursor pid turn q).invalid = Bool.false := rfl
    simp only [hinv, Bool.not_false, guard, ite_true, TileShape.product,
      List.range_one, List.mapM_cons, List.mapM_nil, List.lookup, beq_self_eq_true,
      Option.pure_def, sEnt]
    rfl
  let s1 := sEnt.setReg "observed" .nat [] (Tile.scalar cfg.value)
  let s2 := s1.setReg "tile_ready" .bool [] (Tile.scalar Bool.true)
  have hpost_run : stepStmts cfg.postWaitCode sEnt = some s2 :=
    cfg.eval_postWait sEnt (BlockState.setReg_same ..) (by simpa [sEnt] using hwr.readyReg)
  have hpPost : Prefix.run ⟨sEnt, []⟩ cfg.postWaitCode = some ⟨s2, [] ++ cfg.postWaitCode⟩ :=
    prefix_run_of_step cfg.postWaitCode_noAtomic hpost_run
  have hwr2 : cfg.WaitReady pid turn s2 := by
    have hwr0 : cfg.WaitReady pid turn sEnt :=
      hwr.setReg (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) _
    have hwr1 : cfg.WaitReady pid turn s1 :=
      hwr0.setReg (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) _
    exact ⟨hwr1.stat.setReg (by decide) _, by simpa [s2] using hwr1.tileIdReg, by simpa [s2] using hwr1.kiReg,
      by simpa [s2] using hwr1.offMReg, by simpa [s2] using hwr1.offNReg, BlockState.setReg_same ..,
      by simpa [s2] using hwr1.accReg⟩
  let re := cfg.rankEnd (cfg.tileId pid turn)
  let nextInner := if q + 1 < re then innerRange (q + 2) re else []
  have hir : (if q < re then innerRange (q + 1) re else []) = innerBinding (q + 1) :: nextInner := by
    rw [if_pos hqLt]
    exact innerRange_cons hqLt
  let basePC : Cursor := { cfg.body.start with work := [], returned := none }
  obtain ⟨st', hin_cut, hin_mem, hin_wr⟩ :=
    cfg.visit_inner_cut hcta hrank ⟨s2, [] ++ cfg.postWaitCode⟩ basePC pid turn (q + 1) hq1Lt hwr2 nextInner
  have hprep : (cfg.resumedCursor pid turn q).prepare (cfg.k17Args a) s =
      some ⟨⟨st', ([] ++ cfg.postWaitCode) ++ [innerBinding (q + 1)] ++ cfg.preWaitCode⟩,
        some (cfg.waitSiteGroup (q + 1), cfg.waitCursor pid turn (q + 1))⟩ := by
    unfold Cursor.prepare
    have hws : (cfg.resumedCursor pid turn q).wholeSimt = Bool.false := by rw [hres_eq]; rfl
    simp only [hws, Bool.not_false, Bool.true_or, Bool.and_true, k17Args, hcta, hrank, cfg.host_props.1,
      decide_true, guard, ite_true, hent, bind, Option.bind_some, pure]
    rw [hres_eq]
    change visitWork (cfg.k17Args a) (cfg.waitWork pid turn q) ⟨sEnt, []⟩ basePC = _
    unfold waitWork
    simp only [visitWork, visitNodes, visitNode, hpPost, bind, Option.bind_some, pure]
    rw [hir, hin_cut]
    simp only [Option.bind_some, List.cons_append, List.nil_append, List.append_assoc]
    rfl
  refine ⟨_, hprep, hin_mem, ?_, hin_wr, rfl⟩
  intro st
  have heb : Concurrent.Footprint.Empty [innerBinding (q + 1)] := by
    unfold innerBinding; exact empty_assign_int "source_pe" ((q + 1 : Nat) : Int)
  rw [List.nil_append, List.append_assoc, stmtsFoot_append, cfg.postWaitCode_empty]
  cases stepStmts cfg.postWaitCode st <;> simp only [Foot.seq, Set.empty_union]
  rw [stmtsFoot_append, heb]
  cases stepStmts [innerBinding (q + 1)] _ <;> simp only [Foot.seq, Set.empty_union]
  exact cfg.preWaitCode_empty _

/-- Returning `cfg.value` from the final wait `q = rankEnd (tileId pid turn)` of `turn`
executes all `cfg.nk` K-blocks of tile `t = pid + turn * sms`, writes the exact FP16 GEMM
result on every valid lane of tile `t` with exact local read/write footprints, preserves
all other cells, and either enters turn `turn + 1`'s first wait via `visitNode` or retires
(`cut.next = none`) on the final turn. -/
theorem prepare_turn_finish {a : Agent} (hcta : a.cta?.isSome = Bool.true) (hrank : a.rankOf = cfg.rank)
    (s : BlockState) (pid turn : Nat)
    (hpidLt : pid < cfg.activeCtas) (hturn : turn < cfg.ctaTurns pid)
    (hwr : cfg.WaitReady pid turn s) :
    let t := cfg.tileId pid turn
    let sEnt := s.setReg siteRes .nat [] (Tile.scalar cfg.value)
    ∃ cut, (cfg.resumedCursor pid turn (cfg.rankEnd t)).prepare (cfg.k17Args a) s = some cut ∧
      (cfg.resumedCursor pid turn (cfg.rankEnd t)).enter s = some sEnt ∧
      (stmtsFoot cut.evaluated.code sEnt).1 ⊆ cfg.tileReadSet t ∧
      (stmtsFoot cut.evaluated.code sEnt).2 ⊆ cfg.tileWriteSet t ∧
      (∀ r off, (r, off) ∉ cfg.tileWriteSet t → cut.evaluated.state.mem r off = s.mem r off) ∧
      (∀ (aM bM : Nat → Nat → ℝ), cfg.TileBacked t s aM bM →
        ∀ (i : Fin cfg.bm) (j : Fin cfg.bn), cfg.offM t + i.val < cfg.M → cfg.offN t + j.val < cfg.N →
          cut.evaluated.state.mem "C" ((cfg.offM t + i.val) * cfg.N + (cfg.offN t + j.val)) =
            MemCell.of .fp16 (some (gemmSum (aM (cfg.offM t + i.val)) (bM (cfg.offN t + j.val)) cfg.K))) ∧
      (if _hnext : turn + 1 < cfg.ctaTurns pid then
        cfg.WaitReady pid (turn + 1) cut.evaluated.state ∧
        cut.next = some (cfg.waitSiteGroup (cfg.rankBeg (cfg.tileId pid (turn + 1))),
          cfg.waitCursor pid (turn + 1) (cfg.rankBeg (cfg.tileId pid (turn + 1))))
      else cut.next = none) := by
  intro t sEnt
  let re := cfg.rankEnd t
  have hres_eq : cfg.resumedCursor pid turn re =
      { cfg.waitCursor pid turn re with
        readLanes := [],
        returned := some (⟨siteRes, .nat, []⟩, [(0, MemCell.of .nat cfg.value)]) } := by
    have hlt : cfg.value < 18446744073709551616 := by have := cfg.valFits; omega
    simp [resumedCursor, waitCursor, waitSiteGroup, waitEvent, Cursor.resume, validResultWord, Option.filter, hlt]
    rfl
  have hent : (cfg.resumedCursor pid turn re).enter s = some sEnt := by
    rw [hres_eq]
    unfold Cursor.enter
    have hinv : (cfg.waitCursor pid turn re).invalid = Bool.false := rfl
    simp only [hinv, Bool.not_false, guard, ite_true, TileShape.product,
      List.range_one, List.mapM_cons, List.mapM_nil, List.lookup, beq_self_eq_true,
      Option.pure_def, sEnt]
    rfl
  let s1 := sEnt.setReg "observed" .nat [] (Tile.scalar cfg.value)
  let s2 := s1.setReg "tile_ready" .bool [] (Tile.scalar Bool.true)
  have hpost_run : stepStmts cfg.postWaitCode sEnt = some s2 :=
    cfg.eval_postWait sEnt (BlockState.setReg_same ..) (by simpa [sEnt] using hwr.readyReg)
  have hpPost : Prefix.run ⟨sEnt, []⟩ cfg.postWaitCode = some ⟨s2, [] ++ cfg.postWaitCode⟩ :=
    prefix_run_of_step cfg.postWaitCode_noAtomic hpost_run
  have hwr2 : cfg.WaitReady pid turn s2 := by
    have hwr0 : cfg.WaitReady pid turn sEnt :=
      hwr.setReg (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) _
    have hwr1 : cfg.WaitReady pid turn s1 :=
      hwr0.setReg (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) _
    exact ⟨hwr1.stat.setReg (by decide) _, by simpa [s2] using hwr1.tileIdReg, by simpa [s2] using hwr1.kiReg,
      by simpa [s2] using hwr1.offMReg, by simpa [s2] using hwr1.offNReg, BlockState.setReg_same ..,
      by simpa [s2] using hwr1.accReg⟩
  obtain ⟨sw0, hw0_run, hw0_rd, hw0_wr, hw0_stat, hw0_tid, hw0_ki, hw0_ofM, hw0_ofN, hw0_ready, hw0_post⟩ :=
    cfg.eval_one_k_block s2 t 0 cfg.zeroAcc hwr2.stat hwr2.tileIdReg hwr2.kiReg hwr2.offMReg hwr2.offNReg hwr2.readyReg hwr2.accReg cfg.posNK
  have hpWork0 : Prefix.run ⟨s2, [] ++ cfg.postWaitCode⟩ cfg.workCode =
      some ⟨sw0, ([] ++ cfg.postWaitCode) ++ cfg.workCode⟩ :=
    prefix_run_of_step cfg.workCode_noAtomic hw0_run
  let basePC : Cursor := { cfg.body.start with work := [], returned := none }
  let kRest := outerRange (turn * cfg.nk + 1) (cfg.nk - 1)
  let laterRest := outerRange ((turn + 1) * cfg.nk) ((cfg.ctaTurns pid - (turn + 1)) * cfg.nk)
  -- Complete all `cfg.nk` K-blocks of turn `turn`, reaching `TurnEntry pid (turn + 1)`
  have htileDone :
      ∃ tileCode sDone,
        visitIterations (visitNodes (cfg.k17Args a) cfg.outerIter) cfg.outerIter kRest
          ⟨sw0, ([] ++ cfg.postWaitCode) ++ cfg.workCode⟩ basePC =
          some (Advance.more ⟨sDone, (([] ++ cfg.postWaitCode) ++ cfg.workCode) ++ tileCode⟩ basePC) ∧
        stepStmts (cfg.postWaitCode ++ cfg.workCode ++ tileCode) sEnt = some sDone ∧
        (stmtsFoot (cfg.postWaitCode ++ cfg.workCode ++ tileCode) sEnt).1 ⊆ cfg.tileReadSet t ∧
        (stmtsFoot (cfg.postWaitCode ++ cfg.workCode ++ tileCode) sEnt).2 ⊆ cfg.tileWriteSet t ∧
        cfg.TurnEntry pid (turn + 1) sDone ∧
        (∀ r off, (r, off) ∉ cfg.tileWriteSet t → sDone.mem r off = s.mem r off) ∧
        (∀ (aM bM : Nat → Nat → ℝ), cfg.TileBacked t s aM bM →
          ∀ (i : Fin cfg.bm) (j : Fin cfg.bn), cfg.offM t + i.val < cfg.M → cfg.offN t + j.val < cfg.N →
            sDone.mem "C" ((cfg.offM t + i.val) * cfg.N + (cfg.offN t + j.val)) =
              MemCell.of .fp16 (some (gemmSum (aM (cfg.offM t + i.val)) (bM (cfg.offN t + j.val)) cfg.K))) := by
    by_cases hnk1 : cfg.nk = 1
    · simp only [hnk1, ite_true] at hw0_post hw0_wr
      obtain ⟨hw0_acc, hw0_store, hw0_frame⟩ := hw0_post
      have hkRest_nil : kRest = [] := by simp [kRest, outerRange, hnk1]
      refine ⟨[], sw0, ?_, ?_, ?_, ?_, ?_, hw0_frame, ?_⟩
      · rw [hkRest_nil, visitIterations, List.append_nil]
      · rw [List.append_nil]
        exact stepStmts.append_some_iff.mpr ⟨s2, hpost_run, hw0_run⟩
      · rw [List.append_nil, stmtsFoot_empty_append cfg.postWaitCode_empty hpost_run]; exact hw0_rd
      · rw [List.append_nil, stmtsFoot_empty_append cfg.postWaitCode_empty hpost_run]; exact hw0_wr
      · refine ⟨hw0_stat, ?_, Or.inr (by rw [hw0_ki, hnk1]; rfl), hw0_acc⟩
        rw [hw0_tid]; apply congrArg some; apply congrArg Tile.scalar; simp only [t, tileId]; push_cast; ring
      · intro aM bM hbk i j hi hj
        have hbk2 : cfg.TileBacked t s2 aM bM := hbk
        have hdot := tile_dot_data cfg.bm cfg.bk cfg.bn
          ⟨(GemmSegment.readTile s2 "A" 0 cfg.M cfg.K cfg.bm cfg.bk (cfg.offM t) (0 * cfg.bk)).data⟩
          ⟨fun z => (GemmSegment.readTile s2 "B" 0 cfg.N cfg.K cfg.bn cfg.bk (cfg.offN t) (0 * cfg.bk)).data (z.2.1, z.1, PUnit.unit)⟩
          i j _ _ (cfg.readTile_localA hbk2 0 i) (cfg.readTile_localB hbk2 0 j)
        have hcovK : cfg.K ≤ 1 * cfg.bk := by
          have h1 := Nat.mod_add_div (cfg.K + cfg.bk - 1) cfg.bk
          have h2 := Nat.mod_lt (cfg.K + cfg.bk - 1) cfg.posBK
          have hnk_eq : (cfg.K + cfg.bk - 1) / cfg.bk = 1 := hnk1
          rw [hnk_eq, mul_one] at h1
          have hpk := cfg.posK
          omega
        rw [hw0_store i j hi hj]
        have hval : WithBot.realAdd
            ((Tile.dot [] (M := cfg.bm) (K := cfg.bk) (N := cfg.bn)
              ⟨fun ix => (GemmSegment.readTile s2 "A" 0 cfg.M cfg.K cfg.bm cfg.bk (cfg.offM t) (0 * cfg.bk)).data ix⟩
              ⟨fun ix => (GemmSegment.readTile s2 "B" 0 cfg.N cfg.K cfg.bn cfg.bk (cfg.offN t) (0 * cfg.bk)).data (ix.2.1, ix.1, PUnit.unit)⟩).data (i, j, PUnit.unit))
            (cfg.zeroAcc.data (i, j, PUnit.unit)) =
            some (gemmSum (aM (cfg.offM t + i.val)) (bM (cfg.offN t + j.val)) cfg.K) := by
          erw [hdot]
          have hgs : gemmSum (cfg.localLeft t aM i) (cfg.localRight t bM j) (1 * cfg.bk) =
              ∑ e : Fin cfg.bk, cfg.localLeft t aM i (0 * cfg.bk + e.val) * cfg.localRight t bM j (0 * cfg.bk + e.val) := by
            have h0 := gemmSum_blockSucc (cfg.localLeft t aM i) (cfg.localRight t bM j) cfg.bk 0
            have hz : gemmSum (cfg.localLeft t aM i) (cfg.localRight t bM j) (0 * cfg.bk) = 0 := by simp [gemmSum]
            rw [hz, @zero_add ℝ _, Nat.zero_add] at h0; exact h0
          change some ((∑ e : Fin cfg.bk, _) + 0) = _
          rw [add_zero, ← hgs, cfg.local_trim t hcovK aM bM i j hi hj]
        rw [hval]; rfl
    · have hnkGt : 1 < cfg.nk := by have := cfg.posNK; omega
      have hne1 : 0 + 1 ≠ cfg.nk := by omega
      simp only [hne1, ite_false] at hw0_post hw0_wr
      obtain ⟨hw0_mem, hw0_acc⟩ := hw0_post
      let acc1 : Tile .real [cfg.bm, cfg.bn] :=
        ⟨fun ix => WithBot.realAdd
          ((Tile.dot [] (M := cfg.bm) (K := cfg.bk) (N := cfg.bn)
            ⟨fun i => (GemmSegment.readTile s2 "A" 0 cfg.M cfg.K cfg.bm cfg.bk (cfg.offM t) (0 * cfg.bk)).data i⟩
            ⟨fun i => (GemmSegment.readTile s2 "B" 0 cfg.N cfg.K cfg.bn cfg.bk (cfg.offN t) (0 * cfg.bk)).data (i.2.1, i.1, PUnit.unit)⟩).data ix)
          (cfg.zeroAcc.data ix)⟩
      obtain ⟨codeRest, sDone, hrest_vis, hrest_run, hrest_rd, hrest_wr, hrest_stat, hrest_tid,
              hrest_ki, hrest_acc, hrest_frame, hrest_gemm⟩ :=
        cfg.visit_rest_k (a := a) ⟨sw0, ([] ++ cfg.postWaitCode) ++ cfg.workCode⟩ basePC
          t 0 (cfg.nk - 1) (turn * cfg.nk + 1) acc1 (by omega)
          hw0_stat hw0_tid hw0_ki hw0_ofM hw0_ofN hw0_ready hw0_acc (by omega)
      refine ⟨codeRest, sDone, hrest_vis,
        stepStmts.append_some_iff.mpr ⟨sw0, stepStmts.append_some_iff.mpr ⟨s2, hpost_run, hw0_run⟩, hrest_run⟩,
        ?_, ?_, ?_, fun r off hn => (hrest_frame r off hn).trans (congrFun (congrFun hw0_mem r) off), ?_⟩
      · rw [List.append_assoc, stmtsFoot_empty_append cfg.postWaitCode_empty hpost_run, stmtsFoot_append, hw0_run]
        exact Set.union_subset hw0_rd hrest_rd
      · rw [List.append_assoc, stmtsFoot_empty_append cfg.postWaitCode_empty hpost_run, stmtsFoot_append, hw0_run]
        exact Set.union_subset (hw0_wr.trans (Set.empty_subset _)) hrest_wr
      · refine ⟨hrest_stat, ?_, Or.inr hrest_ki, hrest_acc⟩
        rw [hrest_tid]; apply congrArg some; apply congrArg Tile.scalar; simp only [t, tileId]; push_cast; ring
      · intro aM bM hbk i j hi hj
        have hbk2 : cfg.TileBacked t s2 aM bM := hbk
        have hbk_sw0 : cfg.TileBacked t sw0 aM bM := by unfold TileBacked; rw [hw0_mem]; exact hbk
        apply hrest_gemm aM bM hbk_sw0 _ i j hi hj
        intro ii jj
        have hdot := tile_dot_data cfg.bm cfg.bk cfg.bn
          ⟨(GemmSegment.readTile s2 "A" 0 cfg.M cfg.K cfg.bm cfg.bk (cfg.offM t) (0 * cfg.bk)).data⟩
          ⟨fun z => (GemmSegment.readTile s2 "B" 0 cfg.N cfg.K cfg.bn cfg.bk (cfg.offN t) (0 * cfg.bk)).data (z.2.1, z.1, PUnit.unit)⟩
          ii jj _ _ (cfg.readTile_localA hbk2 0 ii) (cfg.readTile_localB hbk2 0 jj)
        have hgs := gemmSum_blockSucc (cfg.localLeft t aM ii) (cfg.localRight t bM jj) cfg.bk 0
        have hz : gemmSum (cfg.localLeft t aM ii) (cfg.localRight t bM jj) (0 * cfg.bk) = 0 := by simp [gemmSum]
        rw [hz, @zero_add ℝ _] at hgs
        change WithBot.realAdd _ (some 0) = _
        erw [hdot]
        change some ((∑ e : Fin cfg.bk, _) + 0) = _
        rw [add_zero, ← hgs]
  obtain ⟨tileCode, sDone, htile_vis, htile_run, htile_rd, htile_wr, htile_te, htile_frame, htile_gemm⟩ := htileDone
  -- Helper: `visitIterations` over `kRest ++ laterRest` splits cleanly after `kRest` returns `Advance.more`
  have hvis_append : ∀ (xs ys : List Stmt) (p0 p1 : Prefix) (c0 c1 : Cursor),
      visitIterations (visitNodes (cfg.k17Args a) cfg.outerIter) cfg.outerIter xs p0 c0 = some (Advance.more p1 c1) →
      visitIterations (visitNodes (cfg.k17Args a) cfg.outerIter) cfg.outerIter (xs ++ ys) p0 c0 =
        visitIterations (visitNodes (cfg.k17Args a) cfg.outerIter) cfg.outerIter ys p1 c1 := by
    intro xs; induction xs with
    | nil =>
      intro ys p0 p1 c0 c1 h
      simp only [visitIterations, Option.some.injEq] at h
      cases h; rfl
    | cons x rest ih =>
      intro ys p0 p1 c0 c1 h
      simp only [List.cons_append, visitIterations] at h ⊢
      cases hp : Prefix.run p0 [x] with
      | none => simp [hp] at h
      | some pm =>
        simp only [hp, bind, Option.bind_some] at h ⊢
        cases hv : visitNodes (cfg.k17Args a) cfg.outerIter pm c0 with
        | none => simp [hv] at h
        | some adv =>
          simp only [hv, Option.bind_some] at h ⊢
          cases adv with
          | cut p' e' k' => simp [pure] at h
          | more pm' cm' =>
            exact ih ys pm' p1 cm' c1 h
  have hprep_head : (cfg.resumedCursor pid turn re).prepare (cfg.k17Args a) s =
      visitWork (cfg.k17Args a) [.iterations laterRest cfg.outerIter, .code []]
        ⟨sDone, (([] ++ cfg.postWaitCode) ++ cfg.workCode) ++ tileCode⟩ basePC := by
    unfold Cursor.prepare
    have hws : (cfg.resumedCursor pid turn re).wholeSimt = Bool.false := by rw [hres_eq]; rfl
    have hag : (cfg.k17Args a).agent = a := rfl
    have hnr : (cfg.k17Args a).numRanks = cfg.w := rfl
    simp only [hws, Bool.not_false, Bool.true_or, Bool.and_true, hag, hnr, hcta, hrank, cfg.host_props.1,
      decide_true, guard, ite_true, hent, bind, Option.bind_some, pure]
    rw [hres_eq]
    change visitWork (cfg.k17Args a) (cfg.waitWork pid turn re) ⟨sEnt, []⟩ basePC = _
    unfold waitWork
    have hnotlt : ¬ cfg.rankEnd t < cfg.rankEnd (cfg.tileId pid turn) := Nat.lt_irrefl _
    simp only [re, hnotlt, ite_false, visitWork, visitNodes, visitNode, hpPost, visitIterations,
      hpWork0, bind, Option.bind_some, pure]
    dsimp only [kRest, laterRest] at htile_vis ⊢
    rw [hvis_append _ _ _ _ _ _ htile_vis]
  by_cases hnext : turn + 1 < cfg.ctaTurns pid
  · have hsplit2 : (cfg.ctaTurns pid - (turn + 1)) * cfg.nk =
        cfg.nk + (cfg.ctaTurns pid - (turn + 2)) * cfg.nk := by
      have : cfg.ctaTurns pid - (turn + 1) = 1 + (cfg.ctaTurns pid - (turn + 2)) := by omega
      conv => lhs; rw [this, Nat.add_mul, one_mul]
    have hnk_split : cfg.nk = 1 + (cfg.nk - 1) := by have := cfg.posNK; omega
    let kRest2 := outerRange ((turn + 1) * cfg.nk + 1) (cfg.nk - 1)
    let laterRest2 := outerRange ((turn + 2) * cfg.nk) ((cfg.ctaTurns pid - (turn + 2)) * cfg.nk)
    have hlat_eq : laterRest = outerBinding ((turn + 1) * cfg.nk) :: (kRest2 ++ laterRest2) := by
      dsimp only [laterRest, kRest2, laterRest2]
      rw [hsplit2, outerRange_split]
      have hfirst : outerRange ((turn + 1) * cfg.nk) cfg.nk =
          outerBinding ((turn + 1) * cfg.nk) :: outerRange ((turn + 1) * cfg.nk + 1) (cfg.nk - 1) := by
        conv => lhs; arg 2; rw [hnk_split]
        rw [outerRange_split]; rfl
      have hidx : (turn + 1) * cfg.nk + cfg.nk = (turn + 2) * cfg.nk := by ring
      rw [hfirst, hidx, List.cons_append]
    obtain ⟨codeNext, stNext, hcutNext, hcodeNext_empty, hstNext_mem, hstNext_wr⟩ :=
      cfg.visit_turn_enter hcta hrank
        ⟨sDone, (([] ++ cfg.postWaitCode) ++ cfg.workCode) ++ tileCode⟩ basePC
        pid (turn + 1) hpidLt hnext htile_te
        (outerBinding ((turn + 1) * cfg.nk)) ⟨(turn + 1) * cfg.nk, rfl⟩ (kRest2 ++ laterRest2)
    have hprep_fin : (cfg.resumedCursor pid turn re).prepare (cfg.k17Args a) s =
        some ⟨⟨stNext, ((([] ++ cfg.postWaitCode) ++ cfg.workCode) ++ tileCode) ++ codeNext⟩,
          some (cfg.waitSiteGroup (cfg.rankBeg (cfg.tileId pid (turn + 1))),
            cfg.waitCursor pid (turn + 1) (cfg.rankBeg (cfg.tileId pid (turn + 1))))⟩ := by
      rw [hprep_head, hlat_eq, visitWork, hcutNext]
      simp only [Option.pure_def, List.nil_append]
      rfl
    refine ⟨_, hprep_fin, hent, ?_, ?_,
      fun r off hn => (congrFun (congrFun hstNext_mem r) off).trans (htile_frame r off hn),
      fun aM bM hbk i j hi hj => (congrFun (congrFun hstNext_mem "C") _).trans (htile_gemm aM bM hbk i j hi hj),
      by rw [dif_pos hnext]; exact ⟨hstNext_wr, rfl⟩⟩
    · rw [List.nil_append, stmtsFoot_append_empty hcodeNext_empty]; exact htile_rd
    · rw [List.nil_append, stmtsFoot_append_empty hcodeNext_empty]; exact htile_wr
  · have hlat_nil : laterRest = [] := by
      have hz : cfg.ctaTurns pid - (turn + 1) = 0 := by omega
      simp [laterRest, hz, outerRange]
    have hprep_fin : (cfg.resumedCursor pid turn re).prepare (cfg.k17Args a) s =
        some ⟨⟨sDone, (([] ++ cfg.postWaitCode) ++ cfg.workCode) ++ tileCode⟩, none⟩ := by
      rw [hprep_head, hlat_nil]
      simp [visitWork, visitIterations, visitNodes]
    refine ⟨_, hprep_fin, hent, ?_, ?_, htile_frame, htile_gemm, by rw [dif_neg hnext]⟩
    · rw [List.nil_append]; exact htile_rd
    · rw [List.nil_append]; exact htile_wr

#axiomsClean prepare_start
#axiomsClean prepare_next_wait
#axiomsClean prepare_turn_finish
#print_trust_assumptions prepare_turn_finish

end Shape
end
end VeriTile.Bench.T07.PersistentTurns
