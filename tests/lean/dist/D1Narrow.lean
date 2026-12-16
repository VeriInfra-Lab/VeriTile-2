import bench.dist.moe.all_to_all_single_2d.Proofs.GridAdmission
import bench.dist.moe.all_to_all_single_2d.Proofs.CopyGrid
import bench.dist.moe.all_to_all_single_2d.Proofs.Staging
import tests.lean.dist.FetchAddObservation
import VeriTile.Dist.Explore.Exhaustive

/-! #1472. A single checked execution of the compiled two-rank sender table
with one active CTA per rank. The receive segment is the abstract copyAllSeg.
No all-schedules, race-freedom or cross-call claim. -/

namespace VeriTile.Tests.D1Narrow
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Explore
open VeriTile.Bench.MoeAllToAllSingle2D
open VeriTile.Bench.MoeAllToAllSingle2D.Layout
open VeriTile.Bench.MoeAllToAllSingle2D.SingleCall
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open Sender (two)
open scoped VeriTile.Bench.MoeAllToAllSingle2D.CopyGrid

set_option maxHeartbeats 1600000
set_option maxRecDepth 12000

private noncomputable abbrev model := Grid.launch two 1 putCellWrites

private def actors : List Agent :=
  (List.finRange two.W).flatMap fun r =>
    [midProxyOf r, copyAgentOf r, trailProxyOf r] ++
      (List.finRange two.W).map (sendAgentOf r)

private def slots (d : Fin two.W) (f : Fin two.W → Nat → Nat → Addr) : List Addr :=
  (List.finRange two.W).flatMap fun s =>
    (List.range (two.count s d)).flatMap fun i =>
      (List.range two.H).map (f s i)

private theorem slots_iff (d : Fin two.W) (f : Fin two.W → Nat → Nat → Addr) (p : Addr) :
    p ∈ slots d f ↔ ∃ s : Fin two.W, ∃ i < two.count s d, ∃ j < two.H, p = f s i j := by
  simp [slots, eq_comm]

private def footprint (a : Agent) (pc : PC) (_ : DistState) : List Addr :=
  match roleOf two.W a, pc with
  | some (.copy d), .copyAll =>
    slots d (fun s i j => recvAddr d ((s.val * two.M + i) * two.H + j)) ++
    slots d (fun s i j => regAddr d "output" ((two.recvOffset d s + i) * two.H + j))
  | _, _ => []

private noncomputable def explorer : Explorable model where
  agents := actors
  starts := by
    intro a h
    rcases roleOf_cases (W := two.W) a with ⟨s,d,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | hn
    · exact List.mem_flatMap.mpr ⟨s, List.mem_finRange s, List.mem_append_right _
        (List.mem_map.mpr ⟨d,List.mem_finRange d,rfl⟩)⟩
    · exact List.mem_flatMap.mpr ⟨r, List.mem_finRange r, by simp⟩
    · exact List.mem_flatMap.mpr ⟨r, List.mem_finRange r, by simp⟩
    · exact List.mem_flatMap.mpr ⟨r, List.mem_finRange r, by simp⟩
    · simp only [model, Grid.launch, Grid.withRoutes, Grid.start, hn,
        launch_start_none_of_role two putCellWrites hn] at h
      cases h
  footprint := footprint
  footprint_iff := by
    intro a pc σ p
    simp only [model, Grid.launch, Grid.withRoutes, Grid.program, footprint]
    rcases roleOf_cases (W := two.W) a with ⟨s,d,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | hn
    · simp only [roleOf_send]
      unfold Grid.sender
      split <;> cases pc <;> simp [dummyProgram, proxyProgram, idleSeg]
    · cases pc <;> simp [roleOf_mid, proxyProgram, idleSeg]
    · cases pc <;> simp [roleOf_copy, launch_program_copy, copyProgram, idleSeg,
        Params.copyAllSeg, slots_iff, Params.copyAllReads, Params.copyAllWrites]
    · cases pc <;> simp [roleOf_trail, proxyProgram, idleSeg]
    · cases pc <;> simp [hn, launch_program_dummy_of_role two putCellWrites hn,
        dummyProgram, idleSeg]

/-- Select a named actor or the most recently issued outstanding put. -/
private def tick {P} {l : Launch P} (x : Explorable l) (c : Choice) (s : Config P) : Option (Config P) :=
  match c with
  | .agent a => x.move s a
  | .delivery i =>
    match s.pending with
    | [] => none
    | o :: rest => if o.start = i then deliverC l s [] o rest else none

private theorem tick_sound {P} {l : Launch P} (x : Explorable l)
    {c : Choice} {s t : Config P} (h : tick x c s = some t) : step l s c t := by
  cases c with
  | agent a => exact x.move_sound h
  | delivery i =>
    simp only [tick] at h
    split at h
    · contradiction
    · rename_i o rest hp
      split at h
      · rename_i hi
        subst i
        exact deliverC_sound (pre := []) (post := rest) hp h
      · contradiction

private def replay {P} {l : Launch P} (x : Explorable l) : Schedule → Config P → Option (Config P)
  | [], s => some s
  | c :: rest, s => (tick x c s).bind (replay x rest)

private theorem replay_sound {P} {l : Launch P} (x : Explorable l)
    {s f : Config P} (w : x.Within s) {cs : Schedule}
    (h : replay x cs s = some f) : Run l s cs f ∧ x.Within f := by
  induction cs generalizing s with
  | nil =>
    simp only [replay] at h
    cases h
    exact ⟨.nil _, w⟩
  | cons c cs ih =>
    simp only [replay, Option.bind_eq_some_iff] at h
    obtain ⟨t, m, rest⟩ := h
    have mv := tick_sound x m
    obtain ⟨run, fin⟩ := ih (x.within_step w mv) rest
    exact ⟨.cons mv run, fin⟩

open HostBarrier (sendAgent midProxy copyAgent trailProxy)

private def times (a : Agent) (n : Nat) : Schedule := List.replicate n (.agent a)

/-- Two puts are pending together. Deliver the second first. -/
private def issue (r ticket : Nat) : Schedule :=
  times (sendAgent r 0) 4 ++ [.delivery (ticket + 2), .delivery ticket, .agent (sendAgent r 0)]

def beforeCopy : Schedule :=
  issue 0 1 ++ issue 1 8 ++
  times (midProxy 0) 6 ++ times (midProxy 1) 6 ++
  times (midProxy 0) 5 ++ times (midProxy 1) 5

def schedule : Schedule :=
  beforeCopy ++
  times (copyAgent 0) 3 ++ times (copyAgent 1) 3 ++
  times (trailProxy 0) 6 ++ times (trailProxy 1) 6 ++
  times (trailProxy 0) 3 ++ times (trailProxy 1) 3


private abbrev zero : Fin two.W := ⟨0, by decide⟩
private abbrev one : Fin two.W := ⟨1, by decide⟩

/-- Leave every payload and unrelated cell arbitrary. The private markers
are zeroed before the single call. -/
def cleared (m : DistState) : DistState :=
  (m.putCell (HostBarrier.midMarker 0) (.of .nat 0)).putCell (HostBarrier.midMarker 1) (.of .nat 0)

noncomputable abbrev initial (m : DistState) := Staging.ready two (cleared m)

private theorem success (m : DistState) :
    (replay explorer schedule (model.initial (initial m))).isSome = true := by
  copy_kernel_rfl

private noncomputable def result (m : DistState) :=
  (replay explorer schedule (model.initial (initial m))).get (success m)

private def putRoute (s d : Fin two.W) (m : DistState) : DistState :=
  (List.range (two.count s d * two.H)).foldl
    (fun acc k => acc.putCell (two.recvCell s d k) (m.cell (two.sendCell s d k))) m

private def snapshot (init : DistState) : DistState :=
  let delivered := putRoute one zero (putRoute one one (putRoute zero zero (putRoute zero one init)))
  (delivered.putCell (HostBarrier.midMarker 0) (.of .nat 1)).putCell
    (HostBarrier.midMarker 1) (.of .nat 1)

private noncomputable def after (init : DistState) : DistState :=
  two.copyAllState one "output" (two.copyAllState zero "output" (snapshot init))

private theorem memory (m : DistState) : (result m).mem = after (initial m) := by
  copy_kernel_rfl

private theorem after_frame (m : DistState) (q : Addr)
    (recv : ∀ s d : Fin two.W, ∀ k < two.count s d * two.H, q ≠ two.recvCell s d k)
    (out : ∀ d s : Fin two.W, ∀ i < two.count s d, ∀ j < two.H,
      q ≠ outAddr d ((two.recvOffset d s + i) * two.H + j))
    (markers : ∀ r : Fin two.W, q ≠ HostBarrier.midMarker r.val) :
    (after m).cell q = m.cell q := by
  have copied (d : Fin two.W) (σ : DistState) :
      (two.copyAllState d "output" σ).cell q = σ.cell q :=
    two.copyAllState_cell_frame (by decide) d plainRegion_output σ (by
      rintro ⟨s,i,hi,j,hj,eq⟩
      exact out d s i hi j hj eq)
  have put (s d : Fin two.W) (σ : DistState) : (putRoute s d σ).cell q = σ.cell q :=
    writes_frame putCellWrites q (two.recvCell s d) (fun k => σ.cell (two.sendCell s d k))
      (List.range _) σ (fun k hk => recv s d k (List.mem_range.mp hk))
  unfold after snapshot
  dsimp only
  rw [copied, copied, DistState.cell_putCell_ne _ (markers one),
    DistState.cell_putCell_ne _ (markers zero), put, put, put, put]

private theorem after_post (m : DistState) (f : Config PC) (hm : f.mem = after m) :
    Post two m f := by
  have cells (s d : Fin two.W) (i : Nat) (hi : i < two.count s d) (j : Fin two.H) :
      f.mem.cell (outAddr d ((two.recvOffset d s + i) * two.H + j.val)) =
        m.cell (sendAddr s ((two.sendOffset s d + i) * two.H + j.val)) ∧
      f.mem.cell (recvAddr d ((s.val * two.M + i) * two.H + j.val)) =
        m.cell (sendAddr s ((two.sendOffset s d + i) * two.H + j.val)) := by
    rw [hm]
    have cap : i < 2 := by
      simp only [two] at hi
      split at hi <;> omega
    interval_cases i <;> fin_cases d <;> fin_cases s <;> fin_cases j <;>
      first | exact False.elim ((by decide : ¬ (1 < 1)) hi) | constructor <;> copy_kernel_rfl
  refine ⟨?_, ?_, fun s d i h j => (cells s d i h j).1, fun s d i h j => (cells s d i h j).2, ?_⟩
  · intro s d i h j
    exact congrArg (fun v : MemCell => (v.readAs .bf16).join.getD 0) (cells s d i h j).1
  · intro s d i h j
    exact congrArg (fun v : MemCell => (v.readAs .bf16).join.getD 0) (cells s d i h j).2
  · rw [hm]
    exact after_frame m

private theorem finished (m : DistState) : explorer.done (result m) = true := by
  copy_kernel_rfl

/-- The two shared issuer counters, both pairs of GE 2 waits on each
barrier proxy, and the acquire consumed by each copy CTA. -/
def fired (l : Launch PC) (f : Config PC) : Prop :=
  let waits := [Event.wait (.delivered (sendAgent 0 0)) .ge 2 (.shmem .acquire),
                Event.wait (.delivered (sendAgent 1 0)) .ge 2 (.shmem .acquire)]
  ∀ r : Fin two.W,
    f.count? l.initialCount (.delivered (sendAgent r 0)) = some 2 ∧
    (VeriTile.Dist.HostBarrier.agentEvents (midProxy r) f.history).take 2 = waits ∧
    (VeriTile.Dist.HostBarrier.agentEvents (trailProxy r) f.history).take 2 = waits ∧
    VeriTile.Dist.HostBarrier.agentEvents (copyAgent r) f.history =
      [(HostBarrier.midBook r.val).acquire]

private theorem observed (m : DistState) : fired model (result m) := by
  intro r
  fin_cases r <;> exact ⟨by copy_kernel_rfl, by copy_kernel_rfl, by copy_kernel_rfl, by copy_kernel_rfl⟩

/-- The compiled sender launch completes on this schedule. The signed
postcondition covers the slotted buffer, compact output and frame. The two
S7 statements also hold against the original inputs before staging. -/
theorem narrow_run (m : DistState) :
    let l := Sender.launch two 1 putCellWrites Sender.ready_shared
    ∃ f, Run l (l.initial (initial m)) schedule f ∧ Complete f ∧ fired l f ∧
      Post two (initial m) f ∧
      AllToAllV two.compactLayout (tensor (H := two.H) (cleared m) "input_tensor") (tensor f.mem "output") ∧
      AllToAllV two.slottedLayout (tensor (H := two.H) (cleared m) "input_tensor") (tensor f.mem "recv_buf") := by
  rw [Sender.launch_shared]
  have h : replay explorer schedule (model.initial (initial m)) = some (result m) :=
    (Option.some_get (success m)).symm
  obtain ⟨r,w⟩ := replay_sound explorer (explorer.within_initial _) h
  have post := after_post (initial m) _ (memory m)
  exact ⟨result m, r, (explorer.done_iff w).mp (finished m), observed m, post,
    Staging.post two (cleared m) _ post⟩

private theorem blocked {P} {l : Launch P} (x : Explorable l)
    {s : Config P} {a : Agent} (w : x.Within s) (h : x.move s a = none) :
    ∀ t, ¬ step l s (.agent a) t := by
  intro t st
  rcases List.mem_append.mp (x.moves_complete w st) with ha | hd
  · obtain ⟨b, -, hb⟩ := List.mem_filterMap.mp ha
    obtain ⟨u, mv, eq⟩ := Option.map_eq_some_iff.mp hb
    cases eq
    rw [h] at mv
    contradiction
  · obtain ⟨d, -, hd⟩ := List.mem_filterMap.mp hd
    obtain ⟨u, _, eq⟩ := Option.map_eq_some_iff.mp hd
    cases eq

/-- Mutate the order by trying the first mid-call wait after only the
second put has completed. Both puts were issued, but the wait cannot fire.
Delivering the older put enables the very same continuation. -/
theorem one_delivery_blocks (m : DistState) :
    let l := Sender.launch two 1 putCellWrites Sender.ready_shared
    let a := midProxy 0
    let cs := times (sendAgent 0 0) 4 ++ [.delivery 3, .agent a]
    ∃ s, Run l (l.initial (initial m)) cs s ∧
      s.count? l.initialCount (.delivered (sendAgent 0 0)) = some 1 ∧
      (∀ t, ¬ step l s (.agent a) t) ∧
      ∃ t u, step l s (.delivery 1) t ∧ step l t (.agent a) u ∧
        VeriTile.Dist.HostBarrier.agentEvents a u.history =
          [.wait (.delivered (sendAgent 0 0)) .ge 2 (.shmem .acquire)] := by
  rw [Sender.launch_shared]
  let a := midProxy 0
  let cs := times (sendAgent 0 0) 4 ++ [.delivery 3, .agent a]
  let run := replay explorer cs (model.initial (initial m))
  have hs : run.isSome = true := by copy_kernel_rfl
  let s := run.get hs
  obtain ⟨r,w⟩ := replay_sound explorer (explorer.within_initial _) (cs := cs) (Option.some_get hs).symm
  have ht : (tick explorer (.delivery 1) s).isSome = true := by copy_kernel_rfl
  let t := (tick explorer (.delivery 1) s).get ht
  have hu : (tick explorer (.agent a) t).isSome = true := by copy_kernel_rfl
  let u := (tick explorer (.agent a) t).get hu
  exact ⟨s,r,by copy_kernel_rfl, blocked explorer w (by copy_kernel_rfl), t,u,
    tick_sound explorer (Option.some_get ht).symm, tick_sound explorer (Option.some_get hu).symm,
    by copy_kernel_rfl⟩

/-- The concrete S4 state immediately before the first copy suffices as
input to the compiled two-CTA copy evaluation, in either order per rank.
This connects the snapshots, not interleavings of compiled S4 copy steps. -/
theorem compiled_at_cut (m : DistState) (lead : Fin 2 → Fin 2) :
    let l := Sender.launch two 1 putCellWrites Sender.ready_shared
    let input := tensor (W := 2) (H := 2) (cleared m) "input_tensor"
    ∃ s, Run l (l.initial (initial m)) beforeCopy s ∧
      AllToAllV two.slottedLayout input (tensor s.mem "recv_buf") ∧
      ∃ out : Fin 2 → Nat → MemCell,
        (∀ d : Fin 2, CopyGrid.grid d (lead d) (fun n => s.mem.cell (recvAddr d n))
          (fun n => s.mem.cell (outAddr d n)) = some (out d)) ∧
        AllToAllV two.compactLayout input
          (fun d pos => ((out d (pos.1 * 2 + pos.2.val)).readAs .bf16).join.getD 0) ∧
        ∀ d : Fin 2, ∀ k ≥ 6, out d k = s.mem.cell (outAddr d k) := by
  rw [Sender.launch_shared]
  let run := replay explorer beforeCopy (model.initial (initial m))
  have hs : run.isSome = true := by copy_kernel_rfl
  let s := run.get hs
  have hr := (replay_sound explorer (explorer.within_initial _) (cs := beforeCopy)
    (Option.some_get hs).symm).1
  have hmem : s.mem = snapshot (initial m) := by copy_kernel_rfl
  have slot := (Staging.post two (cleared m) _ (after_post _ _ (memory m))).2
  have recv : tensor (W := 2) (H := 2) (result m).mem "recv_buf" = tensor s.mem "recv_buf" := by
    rw [memory, hmem]
    funext d pos
    have away (r : Fin two.W) (σ : DistState) :
        (two.copyAllState r "output" σ).cell (recvAddr d (pos.1 * 2 + pos.2.val)) =
          σ.cell (recvAddr d (pos.1 * 2 + pos.2.val)) :=
      two.copyAllState_cell_frame (by decide) r plainRegion_output σ (by
        rintro ⟨_,_,_,_,_,e⟩
        have h := congrArg Addr.region e
        simp [recvAddr, regAddr] at h)
    apply congrArg (fun x : MemCell => (x.readAs .bf16).join.getD 0)
    exact (away one _).trans (away zero _)
  let input := tensor (W := 2) (H := 2) (cleared m) "input_tensor"
  have hcut := Eq.mp (congrArg (AllToAllV two.slottedLayout input) recv) slot
  exact ⟨s, hr, hcut, CopyGrid.compact s.mem input lead hcut⟩

/-- Twelve distinct BF16 inputs on the two ranks. Stale send, receive and
output buffers initially contain 77. -/
noncomputable def tagged : DistState :=
  { (DistState.single default) with
    numRanks := 2
    cell := fun q =>
      match q.space, q.region with
      | .global r, { name := "input_tensor" } => .of .bf16 (some ((10 * r + q.offset + 1 : Nat) : ℝ))
      | _, _ => .of .bf16 (some 77) }

theorem tagged_run :
    let l := Sender.launch two 1 putCellWrites Sender.ready_shared
    tagged.cell (sendAddr one 0) = .of .bf16 (some 77) ∧
    (initial tagged).cell (sendAddr one 0) = .of .bf16 (some ((11 : Nat) : ℝ)) ∧
    ∃ f, Run l (l.initial (initial tagged)) schedule f ∧ Complete f ∧ fired l f ∧
      f.mem.cell (recvAddr zero 4) = .of .bf16 (some ((11 : Nat) : ℝ)) ∧
      f.mem.cell (outAddr zero 2) = .of .bf16 (some ((11 : Nat) : ℝ)) ∧
      f.mem.cell (outAddr one 0) = .of .bf16 (some ((3 : Nat) : ℝ)) ∧
      f.mem.cell (outAddr one 5) = .of .bf16 (some ((16 : Nat) : ℝ)) := by
  obtain ⟨f,run,done,waits,post,_⟩ := narrow_run tagged
  have atInput (r : Fin two.W) (off : Nat) (h : off < two.totalSend r * two.H) :
      (initial tagged).cell (sendAddr r off) =
        (cleared tagged).cell (regAddr r "input_tensor" off) :=
    Staging.staged two _ (cleared tagged) r (List.mem_finRange r) h
  refine ⟨rfl, (atInput one 0 (by decide)).trans ?_, f, run, done, waits,
    (post.2.2.2.1 one zero 0 (by decide) zero).trans ((atInput one 0 (by decide)).trans ?_),
    (post.2.2.1 one zero 0 (by decide) zero).trans ((atInput one 0 (by decide)).trans ?_),
    (post.2.2.1 zero one 0 (by decide) zero).trans ((atInput zero 2 (by decide)).trans ?_),
    (post.2.2.1 one one 0 (by decide) one).trans ((atInput one 5 (by decide)).trans ?_)⟩ <;>
    copy_kernel_rfl

/-- On the completed narrow run both §5.9 calls are admitted on the very
history that records the shared-counter GE 2 waits and copy acquires. -/
theorem admitted_run (m : DistState) :
    let l := Sender.launch two 1 putCellWrites Sender.ready_shared
    ∃ f, Run l (l.initial (initial m)) schedule f ∧ Complete f ∧ fired l f ∧
      ∀ r : Fin two.W,
        (HostBarrier.midCall r 0).RunAdmitted (HostBarrier.midTeam two.W 0)
          (Grid.issued two.W 1) HostBarrier.midRound l f.history ∧
        (HostBarrier.trailCall r 0).RunAdmitted (HostBarrier.trailTeam two.W 0)
          (Grid.issued two.W 1) HostBarrier.trailRound l f.history := by
  obtain ⟨f, run, done, waits, _⟩ := narrow_run m
  refine ⟨f, run, done, waits, ?_⟩
  rw [Sender.launch_shared] at run ⊢
  exact Grid.barriers_admitted two 1 putCellWrites _ run

#axiomsClean admitted_run
#print_trust_assumptions admitted_run

#axiomsClean narrow_run
#print_trust_assumptions narrow_run
#axiomsClean one_delivery_blocks
#print_trust_assumptions one_delivery_blocks
#axiomsClean compiled_at_cut
#print_trust_assumptions compiled_at_cut
#axiomsClean tagged_run
#print_trust_assumptions tagged_run

end VeriTile.Tests.D1Narrow
