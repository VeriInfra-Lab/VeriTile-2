import VeriTile.Dist.Exec
import VeriTile.Dist.Frontend.SignalRegion

/-! Signal-word checks at the actual S4 scheduling boundary (#897). -/
namespace VeriTile.Dist.Frontend.SignalRegion
open VeriTile.Triton (MemCell)

abbrev Layout := Addr → Option Reading

private def checkCell (r : Reading) (v : MemCell) : Except String Unit := do
  let _ ← r.readCount "signal execution" v

private def checkLimit (r : Reading) (v : Nat) : Except String Unit := do
  unless v < r.limit do throw "signal execution: value outside counting range"

/-- The operation's source family determines which reading may interpret it. -/
private def checkMode (r : Reading) (m : Mode) : Except String Unit :=
  match r, m with
  | .nvshmem _, .shmem _ => .ok ()
  | .nvshmem _, _ | _, .shmem _ => .error "signal execution: mode and registered reading disagree"
  | _, _ => .ok ()

/-- The old value comes from the memory at this fire or delivery. A wrap cannot
be represented by S4's unbounded adding bump. -/
def checkBump (layout : Layout) (s : DistState) (b : Bump) : Except String Unit := do
  let .word p := b.counter | return ()
  let some r := layout p | throw "signal execution: unregistered bump word"
  checkMode r b.mode
  let old ← r.readCount "signal execution" (s.cell p)
  checkLimit r b.amount
  checkLimit r (b.op.apply old b.amount)

/-- Check the observation target and the value actually stored by a payload,
including an update whose result depends on intervening writes. -/
def checkEmission (layout : Layout) (s : DistState) (x : Emission) : Except String Unit := do
  match x.event with
  | .wait (.word p) _ n m =>
    let some r := layout p | throw "signal execution: unregistered wait word"
    checkMode r m
    checkCell r (s.cell p)
    checkLimit r n
  | .bump b => checkBump layout s b
  | .access k p _ =>
    if let some r := layout p then
      checkCell r (s.cell p)
      if let .nvshmem _ := r then
        unless k = .load do throw "signal execution: NVSHMEM signal requires a signal writer"
      match k, x.data with
      | .load, .noValue => pure ()
      | .store, .store v => checkCell r v
      | .update, .update f => checkCell r (f (s.cell p))
      | _, _ => throw "signal execution: incompatible access payload"
  | _ => pure ()

/-- A blocking transfer retains its initiation snapshot. NBI reads its source
at delivery. A destination flag requires a source with the same reading. -/
def checkDelivery (layout : Layout) (s : DistState) (o : Outstanding) (b : Bump) :
    Except String Unit := do
  let t := o.transfer
  let data := o.values.getD (t.src.map s.cell)
  unless t.src.length == t.dst.length && data.length == t.dst.length do
    throw "signal execution: transfer shape mismatch"
  for ((src, dst), value) in (t.src.zip t.dst).zip data do
    if let some r := layout dst then
      if let .nvshmem _ := r then throw "signal execution: transfer overwrites an NVSHMEM signal"
      unless layout src = some r do throw "signal execution: incompatible transfer to flag"
      checkCell r value
  checkBump layout s b

/-- Each entry is checked at its own intermediate memory in one indivisible
group. This supplementary relation uses the actual frozen `Fire` transition. -/
inductive CheckedEvents {P} (layout : Layout) (l : Launch P) (program : Agent) :
    Machine → List Emission → Machine → List (Option MemCell) → Prop
  | nil (s) : CheckedEvents layout l program s [] s []
  | cons {s x mem pending v xs final vs} (admit : checkEmission layout s.mem x = .ok ())
      (fire : Fire l s x mem pending v)
      (rest : CheckedEvents layout l program ⟨mem,s.history ++ [.issued program x],pending⟩
        xs final vs) : CheckedEvents layout l program s (x :: xs) final (v :: vs)

/-- Every registered word is physically tagged as a bounded natural in S4. -/
def CountsValid (layout : Layout) (s : DistState) : Prop :=
  ∀ p r, layout p = some r → ∃ n, r.readCount "signal execution" (s.cell p) = .ok n

/-- Intersect the frozen transition with the registered flag discipline. The
same pre/post states, chosen actor, cursor and group results are used. Opaque
base segments must have disjoint writes; typed writes have explicit emissions. -/
def CheckedStep {P} (layout : Layout) (l : Launch P) (s : Config P)
    (c : Choice) (t : Config P) : Prop :=
  step l s c t ∧ CountsValid layout s.mem ∧ CountsValid layout t.mem ∧
    match c with
    | .agent a =>
      match s.pc a with
      | some (.ready pc) =>
        ∀ p, p ∈ ((l.program a).segment pc).writes s.mem → layout p = none
      | some (.waiting h tail k) =>
        ∃ values, CheckedEvents layout l a s.toMachine (h :: tail) t.toMachine values ∧
          t.pc a = some (.ready (k values))
      | none => False
    | .delivery ticket =>
      ∀ o ∈ s.pending, ∀ b, o.start = ticket → o.transfer.completion = some b →
        t.history = s.history ++ [.delivered o.owner o.transfer o.start] →
        checkDelivery layout s.mem o b = .ok ()

theorem CheckedStep.step {P layout} {l : Launch P} {s c t}
    (h : CheckedStep layout l s c t) : step l s c t := h.1

theorem CheckedStep.counts {P layout} {l : Launch P} {s c t}
    (h : CheckedStep layout l s c t) : CountsValid layout t.mem := h.2.2.1

/-- Schedules admitted by the signed word interpretation retain the genuine S4
scheduler choices. Even an empty run starts from valid registered words. -/
inductive CheckedRun {P} (layout : Layout) (l : Launch P) : Config P → Schedule → Config P → Prop
  | nil (s) (valid : CountsValid layout s.mem) : CheckedRun layout l s [] s
  | cons {s t u c cs} (first : CheckedStep layout l s c t)
      (rest : CheckedRun layout l t cs u) : CheckedRun layout l s (c :: cs) u

theorem CheckedRun.run {P layout} {l : Launch P} {s cs t}
    (h : CheckedRun layout l s cs t) : Run l s cs t := by
  induction h with
  | nil s _ => exact .nil s
  | cons first _ ih => exact .cons first.step ih

end VeriTile.Dist.Frontend.SignalRegion
