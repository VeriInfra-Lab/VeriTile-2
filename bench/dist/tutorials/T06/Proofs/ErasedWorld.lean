import bench.dist.tutorials.T06.Proofs.FourJudgment

namespace VeriTile.Bench.T06.ErasedWorld
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.T05.BF16 WorldBarrier
open private idle events from bench.dist.tutorials.T06.Proofs.WorldRun
open private putRun finishedPut Reachable taken clear parked appendRun from bench.dist.tutorials.T06.Proofs.BarrierSweep

/-- The K12-to-reader suffix after deleting the world call. Each issuing CTA
retains its K12 cut at PC 0 and runs its own quoted final CTA at PC 1.
The barrier proxies have empty plans. This also drops the B3(b) current-stream
release on the proxy at PC 6 and acquire on the issuer at PC 1. An empty proxy
plan has no prior occurrence for this pair to order. On each rank, K12 and the
final reader use the same PID-0 CTA, adding program order within that CTA. -/
def erased (tma : Bool) (w : CellWrites) : Launch Nat :=
  let old := WorldBarrier.launch Bool.true w
  {old with program := fun a =>
    if h : a.rankOf < 4 ∧ a = issuer a.rankOf then
      ⟨fun pc => if pc = 1 then FinalFour.segment tma ⟨a.rankOf,h.1⟩ else (old.program a).segment pc,
       fun pc m => if pc = 0 then (old.program a).next pc m else .finish⟩
    else ⟨fun _ => idle a, fun _ _ => .finish⟩}

private theorem group {tma w s a xs f vs} (run : FireGroup (WorldBarrier.launch Bool.true w) a s xs f vs) :
    FireGroup (erased tma w) a s xs f vs := by
  induction run with
  | nil => exact .nil _
  | cons access free ordered fire _ ih =>
    apply FireGroup.cons (l := erased tma w) access free ordered _ ih
    cases fire <;> constructor <;> assumption

private theorem engine {tma w s f n} (one : step (WorldBarrier.launch Bool.true w) s (.delivery n) f) :
    step (erased tma w) s (.delivery n) f := by
  cases one with
  | deliver pending bound counter ordered disjoint access free =>
    exact .deliver pending bound counter ordered disjoint access free

private theorem copyPut (tma : Bool) (w : CellWrites) (init : DistState) (s : Config Nat) (r : Fin 4)
    (reachable : Reachable w init s) (empty : s.pending = []) (pc : s.pc (issuer r) = some (.ready 0)) :
    Run (erased tma w) s [.agent (issuer r), .agent (issuer r), .delivery (s.history.length+1)]
      (finishedPut w s r) := by
  have prefixRun := putRun w init s r reachable empty pc
  have h : (issuer r).rankOf < 4 ∧ issuer r = issuer (issuer r).rankOf := ⟨r.isLt,rfl⟩
  cases prefixRun with | cons first tail =>
    cases first with
    | fire waiting => simp [pc] at waiting
    | @segment _ k seg m wherePC code owner access ran =>
      have hk : k = 0 := by simpa [pc] using wherePC.symm
      subst k
      have initialStep := step.segment (l := erased tma w) wherePC
        (show seg = ((erased tma w).program (issuer r)).segment 0 by simp only [erased,dif_pos h, Nat.zero_ne_one,if_false]; exact code)
        owner access ran
      apply Run.cons (by simpa only [erased,dif_pos h,if_pos rfl] using initialStep)
      cases tail with | cons second tail =>
        cases second with
        | segment wherePC' =>
          simp [WorldBarrier.launch,events,issuer,Agent.rankOf,Next.cursor] at wherePC'
        | fire wherePC' owned fired =>
          apply Run.cons (.fire wherePC' owned (group fired))
          cases tail with | cons delivered tail =>
            cases tail
            exact .cons (engine delivered) (.nil _)

private def cuts (w : CellWrites) (init : DistState) (r : Fin 4) :=
  finishedPut w (finishedPut w ((WorldBarrier.launch Bool.true w).initial init) (peer r)) r

def choices (r : Fin 4) : Schedule :=
  [.agent (issuer (peer r)), .agent (issuer (peer r)), .delivery 1,
   .agent (issuer r), .agent (issuer r), .delivery 4, .agent (FinalFour.actor (peer r))]

def history (r : Fin 4) : History :=
  let put (q : Fin 4) (ticket : Nat) : History :=
    [.segment (issuer q) ∅ ∅, .issued (issuer q) ⟨issuer q, .initiate (transfer q), .noValue⟩,
     .delivered (issuer q) (transfer q) ticket]
  put (peer r) 1 ++ put r 4 ++ [FinalFour.occurrence (peer r)]

-- Occurrences 5 and 6 race in this history for any launch. `read_after_delivery` proves reachability.
private theorem race (l : Launch Nat) (r : Fin 4) : DataRace l (history r) := by
  let p := dstOf r
  have unord : ¬ HB l (history r) p 5 6 := by
    intro hb
    cases hb with
    | tail first last =>
      have := HB.lt first
      have := HB.lt (Relation.TransGen.single last)
      omega
    | single edge =>
      obtain ⟨x,y,hx,hy,_,po | round | delivery | sync | counting | m6 | quiet⟩ := edge
      all_goals change some (.delivered (issuer r) (transfer r) 4) = some x at hx
      all_goals change some (FinalFour.occurrence (peer r)) = some y at hy
      all_goals cases hx; cases hy
      · simp [Occurrence.program?] at po
      · obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,dst,_⟩ := round
        simp [history,FinalFour.occurrence,Occurrence.event?] at dst
      · obtain ⟨_,_,_,bad⟩ := delivery; cases bad
      · obtain ⟨_,_,_,_,_,bad,_⟩ := sync; cases bad
      · obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,dst,_⟩ := counting
        simp [history,FinalFour.occurrence,Occurrence.event?] at dst
      -- M6 (#1091): the arrival would sit strictly between the delivery (ticket 4, at 5) and 6.
      · obtain ⟨_,_,_,k,_,_,del,sk,arr,round⟩ := m6
        obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,_,kj,_⟩ := round
        have at5 : (history r)[5]? = some (.delivered (issuer r) (transfer r) 4) := rfl
        rw [at5] at del; cases del
        obtain rfl : k = 5 := by omega
        rw [at5] at arr; simp [Occurrence.event?] at arr
      · obtain ⟨_,_,_,_,_,_,_,_,_,_,_,iq,qj,_⟩ := quiet.counted
        omega
  refine ⟨5,6,_,_,p,.store,.load,.plain,.plain,by decide,rfl,rfl,?_,?_,Or.inl rfl,id,unord⟩
  · change (AccessKind.store, p, Mode.plain) ∈ (Event.complete (transfer r)).accesses
    fin_cases r <;> decide
  · fin_cases r <;> simp [p,dstOf,FinalFour.occurrence,FinalFour.reads,FinalFour.slot,Occurrence.access,peer]

/-- In the four-rank K12-to-reader suffix with line 398 erased, the receiving rank
first finishes its own outbound K12. The selected peer then delivers into that
rank just before its source reader executes. The two accesses race even if
the reader computes the expected BF16 value. The earlier native K11 stages
are outside this launch. -/
theorem read_after_delivery (tma : Bool) (w : CellWrites) (init : DistState) (r : Fin 4)
    (v : Word) (input : FinalFour.payload tma (peer r) (cuts w init r).mem = some v) :
    ∃ f, Run (erased tma w) ((erased tma w).initial init) (choices r) f ∧
      f.history = history r ∧ DataRace (erased tma w) f.history ∧
      f.mem.cell (FinalFour.output (peer r)) = bf16Payload v := by
  let old := WorldBarrier.launch Bool.true w
  let start := old.initial init
  let q := peer r
  let one := finishedPut w start q
  let two := cuts w init r
  have diff : issuer r ≠ issuer q := by fin_cases r <;> decide
  have here : Reachable w init start := ⟨[], .nil _⟩
  have pc0 : start.pc (issuer q) = some (.ready 0) := by fin_cases r <;> rfl'
  have first := putRun w init start q here rfl pc0
  have after1 := taken here first
  have pc1 : one.pc (issuer r) = some (.ready 0) := by
    simp only [one,finishedPut,Function.update_of_ne diff]; fin_cases r <;> rfl'
  have second := putRun w init one r after1 rfl pc1
  have after2 := taken after1 second
  have step1 := copyPut tma w init start q here rfl pc0
  have step2 := copyPut tma w init one r after1 rfl pc1
  have pos : two.pc (FinalFour.actor q) = some (.ready 1) := by
    change (Function.update (Function.update start.pc (issuer q) _) (issuer r) _) (issuer q) = _
    simp [Ne.symm diff]
  have read := FinalFour.step_at (l := erased tma w) (s := two) q pos
    (by simp [erased,FinalFour.actor,issuer,Agent.rankOf,q.isLt])
    (by simp [erased,FinalFour.actor,issuer,Agent.rankOf,q.isLt])
    (fun p _ => clear after2 rfl p) input
  refine ⟨_, appendRun (appendRun step1 step2) (.cons read (.nil _)),rfl,?_,?_⟩
  · exact race _ r
  · exact DistState.cell_putCell _ _ _

/-- Checked entry for either quoted reader. A malformed input cannot produce a certificate. -/
def check (tma : Bool) (w : CellWrites) (init : DistState) (r : Fin 4) :
    Option {v : Word // ∃ f, Run (erased tma w) ((erased tma w).initial init) (choices r) f ∧
      f.history = history r ∧ DataRace (erased tma w) f.history ∧
      f.mem.cell (FinalFour.output (peer r)) = bf16Payload v} :=
  match h : FinalFour.payload tma (peer r) (cuts w init r).mem with
  | none => none
  | some v => some ⟨v, read_after_delivery tma w init r v h⟩

/-- Under the fresh-marker and reader-input contract, every schedule of the
closed `FourStream.launch` excludes this same physical history. Its world-barrier
proxies implement the unsigned §5.9 lowering. The exclusion neither assumes nor
discharges `Call.RunAdmitted`. The erased race needs neither the lowering nor admission. -/
theorem intact_excludes {tma : Bool} {w : CellWrites} {init : DistState} {v : Fin 4 → Word}
    (fresh : ∀ q, (init.cell (FourStream.marker q)).readAs .nat = some 0)
    (values : ∀ q, FinalFour.afterDelivery tma q init = some (v q)) (r : Fin 4) :
    let l := FourStream.launch tma w
    ¬ ∃ cs f, Run l (l.initial init) cs f ∧ f.history = history r := by
  dsimp only
  rintro ⟨cs,f,run,hist⟩
  exact FourStream.four_drf fresh values cs f run (hist.symm ▸ race _ r)

#axiomsClean intact_excludes
#print_trust_assumptions intact_excludes
#axiomsClean read_after_delivery
#print_trust_assumptions read_after_delivery

end VeriTile.Bench.T06.ErasedWorld
