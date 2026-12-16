import bench.dist.tutorials.T01.Proofs.Symbolic.Launch
import bench.dist.tutorials.T01.Proofs.WholeBridge
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Symbolic K1. A CTA strides over the input dimension in the host state. The
source body specializes the rank count, while signal generation still advances by two. -/
namespace VeriTile.Bench.T01.Symbolic
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T01.Fixed
open private intBindings from VeriTile.Dist.Frontend.TritonDist.Segments
open private lanes from bench.dist.tutorials.T01.Proofs.Output

variable {g : Cfg}

def isProd (q : CTA g) : Bool := decide (q.2.val < producers)

def rolePid (q : CTA g) : Nat :=
  if q.2.val < producers then q.2.val else q.2.val - producers

def strideOf (q : CTA g) : Nat :=
  if q.2.val < producers then producers else consumers

def iterCount (q : CTA g) : Nat :=
  (g.D - rolePid q + strideOf q - 1) / strideOf q

def itemOf (q : CTA g) (j : Nat) : Nat :=
  rolePid q + j * strideOf q

def destRank (q : CTA g) : Fin g.n :=
  if q.2.val < producers then nextRank g q.1 else q.1

theorem iterCount_pos (q : CTA g) : 0 < iterCount q := by
  have hd := g.hItems
  have h := q.2.isLt
  unfold iterCount rolePid strideOf producers consumers
  split <;> omega

theorem itemOf_lt_iff (q : CTA g) (j : Nat) : itemOf q j < g.D ↔ j < iterCount q := by
  have hd := g.hItems
  have h := q.2.isLt
  unfold itemOf iterCount rolePid strideOf producers consumers
  split <;> omega

theorem itemOf_bound {q : CTA g} {j : Nat} (hj : j < iterCount q) : itemOf q j < g.D :=
  (itemOf_lt_iff q j).mpr hj

theorem itemOf_div_lt (q : CTA g) {j : Nat} (hj : j < iterCount q) : itemOf q j / slots < (g.D + 31) / 32 := by
  have h := itemOf_bound hj
  unfold slots at *; omega

def allBindings (q : CTA g) : List Stmt :=
  intBindings "i" (rolePid q) g.D (strideOf q)

private theorem castList (xs : List Nat) :
    (List.flatMap (fun (k : Nat) => [(k : Int)]) xs) = xs.map (fun (k : Nat) => (k : Int)) := by
  induction xs <;> simp_all

theorem allBindings_length (q : CTA g) : (allBindings q).length = iterCount q := by
  have hq := q.2.isLt
  have hne : strideOf q ≠ 0 := by unfold strideOf producers consumers; split <;> omega
  have hcnt : ((g.D - (rolePid q : Int)).toNat + strideOf q - 1) / strideOf q = iterCount q := by
    unfold iterCount rolePid strideOf producers consumers
    split <;> omega
  unfold allBindings intBindings
  simp only [hne, ite_false, hcnt, List.length_map]
  change (List.flatMap (fun (k : Nat) => [(k : Int)]) (List.range (iterCount q))).length = _
  rw [castList, List.length_map, List.length_range]

theorem allBindings_drop_lt (q : CTA g) {j : Nat} (hj : j < iterCount q) :
    (allBindings q).drop j =
      Stmt.assign .int [] "i" (.constInt (itemOf q j : Int)) :: (allBindings q).drop (j + 1) := by
  have hlen : j < (allBindings q).length := by rw [allBindings_length]; exact hj
  rw [List.drop_eq_getElem_cons hlen]
  congr 1
  have hq := q.2.isLt
  have hne : strideOf q ≠ 0 := by unfold strideOf producers consumers; split <;> omega
  have hcnt : ((g.D - (rolePid q : Int)).toNat + strideOf q - 1) / strideOf q = iterCount q := by
    unfold iterCount rolePid strideOf producers consumers
    split <;> omega
  unfold allBindings intBindings
  simp only [hne, ite_false, hcnt, List.getElem_map]
  apply congrArg (fun z : Int => Stmt.assign .int [] "i" (.constInt z))
  have hflat : (do let k ← List.range (iterCount q); pure (k : Int)) =
      (List.range (iterCount q)).map (fun k : Nat => (k : Int)) := by
    change List.flatMap (fun k : Nat => [(k : Int)]) (List.range (iterCount q)) = _
    exact castList _
  simp only [hflat, List.getElem_map, List.getElem_range]
  unfold itemOf
  push_cast
  rfl

theorem allBindings_drop_done (q : CTA g) : (allBindings q).drop (iterCount q) = [] := by
  rw [List.drop_eq_nil_iff, allBindings_length]

/-- The 12 micro-states inside one loop iteration of a T01 CTA. -/
inductive StepKind where
  | waitWait | waitReady
  | arrWait | arrReady
  | phaseWait | phaseReady
  | shmemWait | shmemReady
  | sysWait | sysReady
  | setWait | setReady
deriving DecidableEq

def StepKind.ord : StepKind → Nat
  | .waitWait => 0
  | .waitReady => 1
  | .arrWait => 2
  | .arrReady => 3
  | .phaseWait => 4
  | .phaseReady => 5
  | .shmemWait => 6
  | .shmemReady => 7
  | .sysWait => 8
  | .sysReady => 9
  | .setWait => 10
  | .setReady => 11

/-- Discrete phase of one compiled T01 CTA. -/
inductive Phase where
  | entry
  | iter (j : Nat) (kind : StepKind)
  | done
deriving DecidableEq

/-- Exact remaining scheduler steps for CTA `q` from phase `ph` to `done`. -/
def remaining (q : CTA g) : Phase → Nat
  | .entry => 12 * iterCount q + 1
  | .iter j k => 12 * (iterCount q - j - 1) + (12 - k.ord)
  | .done => 0

def Phase.valid (q : CTA g) : Phase → Prop
  | .entry => True
  | .iter j _ => j < iterCount q
  | .done => True

/-- Number of `__syncthreads()` arrivals issued so far by CTA `q` in phase `ph`. -/
def arrivalsOf (q : CTA g) : Phase → Nat
  | .entry => 0
  | .iter j k => if k.ord ≥ 3 then j + 1 else j
  | .done => iterCount q

/-! ## Section 2: Computable source AST decomposition for `(body g.n r).nodes` -/

def prodNodes (g : Cfg) (r : Nat) : List Node :=
  match (body g.n r).nodes with
  | [_, .branch _ [_, .loop _ _ pn] _] => pn
  | _ => []

def consNodes (g : Cfg) (r : Nat) : List Node :=
  match (body g.n r).nodes with
  | [_, .branch _ _ [_, .branch _ [_, .loop _ _ cn] []]] => cn
  | _ => []

def loopNodes (q : CTA g) : List Node :=
  if isProd q then prodNodes g q.1.val else consNodes g q.1.val

/-! ## Section 5: Canonical emissions, cursors, and live-register invariants -/

def waitSiteId (q : CTA g) : Nat := if isProd q then 0 else 9
def tailWork (q : CTA g) : List Work :=
  if isProd q then [.code [], .code []] else [.code [], .code [], .code []]
def waitBindWork (q : CTA g) : Work :=
  if isProd q then .code [.code [.assign .nat [] "__triton_dist_site0_result" (.constNat 0)]]
  else .code [.code [.assign .nat [] "__triton_dist_site9_result" (.constNat 9)]]

def waitEv (rd : DL.WaitReading) (q : CTA g) (j : Nat) : Emission :=
  let i := itemOf q j
  let val := if isProd q then 2 * (i / slots) else 2 * (i / slots) + 1
  ⟨ctaAgent q, firstWait rd (destRank q) (i % slots) val, .noValue⟩

def arrEv (q : CTA g) : Emission :=
  ⟨ctaAgent q, .bump ⟨.phase (ctaOf q) 0, .add, 1, .atomic .cta .release⟩, .noValue⟩

def phaseWaitEv (q : CTA g) (phase : Nat) : Emission :=
  ⟨ctaAgent q, .wait (.phase (ctaOf q) 0) .ge phase (.atomic .cta .acquire), .noValue⟩

def shmemEv (q : CTA g) : Emission :=
  ⟨ctaAgent q, .fence (.shmem .release), .noValue⟩

def sysEv (q : CTA g) : Emission :=
  ⟨ctaAgent q, .fence .plain, .noValue⟩

def setEv (q : CTA g) (j : Nat) : Emission :=
  let i := itemOf q j
  let val := if isProd q then 2 * (i / slots) + 1 else 2 * (i / slots) + 2
  ⟨ctaAgent q, .bump ⟨.word (sig (destRank q) (i % slots)), .set, val, .atomic .sys .release⟩, .noValue⟩

def afterWaitNodes (q : CTA g) : List Node :=
  if isProd q then (prodNodes g q.1.val).drop 4 else (consNodes g q.1.val).drop 2
def afterBarrierNodes (q : CTA g) : List Node :=
  if isProd q then (prodNodes g q.1.val).drop 12 else (consNodes g q.1.val).drop 6
def afterShmemNodes (q : CTA g) : List Node :=
  if isProd q then (prodNodes g q.1.val).drop 13 else (consNodes g q.1.val).drop 7
def afterSysNodes (q : CTA g) : List Node :=
  if isProd q then (prodNodes g q.1.val).drop 14 else (consNodes g q.1.val).drop 8

def curWaitReady (q : CTA g) (j : Nat) : Cursor :=
  { work := [.finishWait (waitSiteId q), waitBindWork q, .code (afterWaitNodes q),
             .iterations ((allBindings q).drop (j + 1)) (loopNodes q)] ++ tailWork q
    ctaPhase := j
    waits := List.replicate j (waitSiteId q) }

def curArrReady (q : CTA g) (j : Nat) : Cursor :=
  { work := [.emit { head := .mk (phaseWaitEv q (j + 1)).event none },
             .code (afterBarrierNodes q),
             .iterations ((allBindings q).drop (j + 1)) (loopNodes q)] ++ tailWork q
    ctaPhase := j + 1
    waits := List.replicate (j + 1) (waitSiteId q) }

def curPhaseReady (q : CTA g) (j : Nat) : Cursor :=
  { work := [.code (afterBarrierNodes q),
             .iterations ((allBindings q).drop (j + 1)) (loopNodes q)] ++ tailWork q
    ctaPhase := j + 1
    waits := List.replicate (j + 1) (waitSiteId q) }

def curShmemReady (q : CTA g) (j : Nat) : Cursor :=
  { work := [.code (afterShmemNodes q),
             .iterations ((allBindings q).drop (j + 1)) (loopNodes q)] ++ tailWork q
    ctaPhase := j + 1
    waits := List.replicate (j + 1) (waitSiteId q) }

def curSysReady (q : CTA g) (j : Nat) : Cursor :=
  { work := [.code (afterSysNodes q),
             .iterations ((allBindings q).drop (j + 1)) (loopNodes q)] ++ tailWork q
    ctaPhase := j + 1
    waits := List.replicate (j + 1) (waitSiteId q) }

def curSetReady (q : CTA g) (j : Nat) : Cursor :=
  { work := [.code [],
             .iterations ((allBindings q).drop (j + 1)) (loopNodes q)] ++ tailWork q
    ctaPhase := j + 1
    waits := List.replicate (j + 1) (waitSiteId q) }

def expectedPC (rd : DL.WaitReading) (q : CTA g) : Phase → Option (Dist.Cursor Cursor)
  | .entry => some (.ready (body g.n q.1.val).start)
  | .iter j .waitWait => some (.waiting (waitEv rd q j) [] (fun _ => curWaitReady q j))
  | .iter j .waitReady => some (.ready (curWaitReady q j))
  | .iter j .arrWait => some (.waiting (arrEv q) [] (fun _ => curArrReady q j))
  | .iter j .arrReady => some (.ready (curArrReady q j))
  | .iter j .phaseWait => some (.waiting (phaseWaitEv q (j + 1)) [] (fun _ => curPhaseReady q j))
  | .iter j .phaseReady => some (.ready (curPhaseReady q j))
  | .iter j .shmemWait => some (.waiting (shmemEv q) [] (fun _ => curShmemReady q j))
  | .iter j .shmemReady => some (.ready (curShmemReady q j))
  | .iter j .sysWait => some (.waiting (sysEv q) [] (fun _ => curSysReady q j))
  | .iter j .sysReady => some (.ready (curSysReady q j))
  | .iter j .setWait => some (.waiting (setEv q j) [] (fun _ => curSetReady q j))
  | .iter j .setReady => some (.ready (curSetReady q j))
  | .done => none

def LiveBase (q : CTA g) (b : BlockState) : Prop :=
  if isProd q then
    b.regs .nat [] "peer_rank" = some (Tile.scalar ((q.1.val + 1) % g.n)) ∧
    b.regs .nat [128] "offs" = some lanes ∧
    b.regs .ptr [] "input_ptr" = some (Tile.scalar (("input" : RegionName), (0 : Nat))) ∧
    b.regs .ptr [] "queue_ptr" = some (Tile.scalar (("queue" : RegionName), (0 : Nat)))
  else
    b.regs .nat [128] "offs" = some lanes ∧
    b.regs .ptr [] "queue_ptr" = some (Tile.scalar (("queue" : RegionName), (0 : Nat)))

def LiveRegs (q : CTA g) (j : Nat) (b : BlockState) : Prop :=
  LiveBase q b ∧
  b.regs .int [] "i" = some (Tile.scalar (itemOf q j : Int)) ∧
  b.regs .int [] "queue_offset" = some (Tile.scalar ((itemOf q j % 32 : Nat) : Int)) ∧
  b.regs .int [] "queue_repeat" = some (Tile.scalar ((itemOf q j / 32 : Nat) : Int))

def PhaseRegs (q : CTA g) (ph : Phase) (s : DistState) : Prop :=
  match ph with
  | .entry => DistState.SameLocal (ctaAgent q) (hostState g) s
  | .iter j _ => LiveRegs q j (s.view (ctaAgent q))
  | .done => True

#axiomsClean iterCount_pos
#print_trust_assumptions iterCount_pos
#axiomsClean itemOf_lt_iff
#print_trust_assumptions itemOf_lt_iff
#axiomsClean itemOf_bound
#print_trust_assumptions itemOf_bound
#axiomsClean itemOf_div_lt
#print_trust_assumptions itemOf_div_lt
#axiomsClean castList
#print_trust_assumptions castList
#axiomsClean allBindings_length
#print_trust_assumptions allBindings_length
#axiomsClean allBindings_drop_lt
#print_trust_assumptions allBindings_drop_lt
#axiomsClean allBindings_drop_done
#print_trust_assumptions allBindings_drop_done

end VeriTile.Bench.T01.Symbolic
