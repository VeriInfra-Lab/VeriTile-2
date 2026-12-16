import bench.dist.moe.all_to_all_single_2d.Proofs.GridDelivery

/-! D1 (#1472). A sender issues a prefix of its strided plan, even
when the pending transfers are delivered out of order. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Grid
open VeriTile.Dist Layout SingleCall
open VeriTile.Dist.HostBarrier (agentEvents)
open HostBarrier (sendAgent)
open private singleton pre_snoc from bench.dist.moe.all_to_all_single_2d.Proofs.GridAdmission

/-- A singleton plan uses the signed send PC. Longer plans run as
proxies. The empty plan never starts. -/
private def atIssue (ds : List Transfer) (n : Nat) : PC :=
  match ds with
  | [_] => if n = 0 then .send else .done
  | _ => .proxy n

private theorem atIssue_next {s pid : Nat} {ds : List Transfer} {n : Nat}
    {m h t k} (emit : (sender s pid ds).next (atIssue ds n) m = .emitGroup h t k) :
    (ds.map Event.initiate)[n]? = some h.event ∧ ∀ vs, k vs = atIssue ds (n+1) := by
  match ds with
  | [] => cases emit
  | [_] =>
    cases n <;> cases emit
    exact ⟨rfl, fun _ => rfl⟩
  | d :: e :: rest =>
    change (proxyProgram _ ((d :: e :: rest).map Event.initiate)).next (.proxy n) m = _ at emit
    simp only [proxyProgram] at emit
    split at emit
    · rename_i found
      cases emit
      exact ⟨found, fun _ => rfl⟩
    · contradiction

/-- Track only the program events of this sender. The proxy admission
invariant excludes initiations, whereas a sender may have several in flight. -/
private structure Sending (a : Agent) (ds : List Transfer) (f : Config PC) : Prop where
  pre : agentEvents a f.history <+: ds.map Event.initiate
  ready : ∀ pc, f.pc a = some (.ready pc) → pc = atIssue ds (agentEvents a f.history).length
  waiting : ∀ b h t k, f.pc b = some (.waiting h t k) → t = [] ∧ (b = a →
    (ds.map Event.initiate)[(agentEvents a f.history).length]? = some h.event ∧
    ∀ vs, k vs = atIssue ds ((agentEvents a f.history).length + 1))

private theorem Sending.advance {p : Params} {sms : Nat} {w : CellWrites}
    {s pid : Nat} {ds : List Transfer} {f g : Config PC} {c : Choice}
    (prog : (launch p sms w).program (sendAgent s pid) = sender s pid ds)
    (inv : Sending (sendAgent s pid) ds f)
    (move : step (launch p sms w) f c g) : Sending (sendAgent s pid) ds g := by
  cases move with
  | @segment b pc seg mem atPC _ _ _ _ =>
    have ev : agentEvents (sendAgent s pid)
        (f.history ++ [.segment b (seg.reads f.mem) (seg.writes f.mem)]) =
        agentEvents (sendAgent s pid) f.history := by simp [agentEvents]
    refine ⟨by dsimp only; rw [ev]; exact inv.pre, ?_, ?_⟩
    · intro q h
      dsimp only at h ⊢
      rw [ev]
      by_cases eq : sendAgent s pid = b
      · rw [← eq, Function.update_self] at h
        cases hn : ((launch p sms w).program (sendAgent s pid)).next pc f.mem <;>
          simp [hn, Next.cursor] at h
      · rw [Function.update_of_ne eq] at h
        exact inv.ready q h
    · intro d h t k hw
      dsimp only at hw ⊢
      rw [ev]
      by_cases eq : d = b
      · subst d
        rw [Function.update_self] at hw
        cases hn : ((launch p sms w).program b).next pc f.mem with
        | finish => simp [hn, Next.cursor] at hw
        | emitGroup x xs cont =>
          simp only [hn, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hw
          obtain ⟨rfl,rfl,rfl⟩ := hw
          refine ⟨(singleton hn).2, ?_⟩
          rintro rfl
          rw [prog, inv.ready _ atPC] at hn
          exact atIssue_next hn
      · rw [Function.update_of_ne eq] at hw
        exact inv.waiting _ _ _ _ hw
  | @fire b h t k final values atPC _ events =>
    obtain ⟨rfl, next⟩ := inv.waiting _ _ _ _ atPC
    cases events with
    | cons _ _ _ _ rest =>
      cases rest
      have ev : agentEvents (sendAgent s pid) (f.history ++ [.issued b h]) =
          agentEvents (sendAgent s pid) f.history ++
            (if b = sendAgent s pid then [h.event] else []) := by
        by_cases he : b = sendAgent s pid <;> simp [agentEvents, he]
      refine ⟨?_, ?_, ?_⟩
      · dsimp only
        rw [ev]
        split
        · rename_i eq
          exact pre_snoc inv.pre (next eq).1
        · simpa using inv.pre
      · intro q hq
        dsimp only at hq ⊢
        rw [ev]
        by_cases eq : b = sendAgent s pid
        · rw [if_pos eq]
          rw [eq, Function.update_self, Option.some.injEq, Cursor.ready.injEq] at hq
          rw [← hq, (next eq).2, List.length_append, List.length_singleton]
        · rw [Function.update_of_ne (Ne.symm eq)] at hq
          simpa [eq] using inv.ready q hq
      · intro d x xs cont hw
        dsimp only at hw ⊢
        by_cases eq : d = b
        · rw [eq, Function.update_self] at hw
          cases hw
        rw [Function.update_of_ne eq] at hw
        obtain ⟨nil, before⟩ := inv.waiting _ _ _ _ hw
        refine ⟨nil, fun hd => ?_⟩
        rw [ev, if_neg (show b ≠ sendAgent s pid from fun he => eq (hd.trans he.symm)), List.append_nil]
        exact before hd
  | @deliver _ _ o _ _ _ _ _ _ _ _ _ =>
    have ev : agentEvents (sendAgent s pid) (f.history ++ [.delivered o.owner o.transfer o.start]) =
        agentEvents (sendAgent s pid) f.history := by simp [agentEvents]
    refine ⟨?_, ?_, ?_⟩ <;> dsimp only <;> rw [ev]
    · exact inv.pre
    · exact inv.ready
    · exact inv.waiting

/-- Every run preserves the sender's order and multiplicity of initiations.
Distinct destinations need not have distinct transfer descriptors. -/
theorem sender_prefix {p : Params} {sms : Nat} {w : CellWrites} {init : DistState}
    {cs : Schedule} {f : Config PC}
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f) (s pid : Fin p.W) :
    agentEvents (sendAgent s pid) f.history <+: (planned p s sms pid).map Event.initiate := by
  let ds := planned p s sms pid
  have prog : (launch p sms w).program (sendAgent s pid) = sender s pid ds := by
    simp only [launch, withRoutes, program, roleOf_send, routes, ds]
  have startAt : (launch p sms w).start (sendAgent s pid) = first ds := by
    simp only [launch, withRoutes, start, roleOf_send, routes, ds]
  have go : ∀ {u v sched}, Run (launch p sms w) u sched v →
      Sending (sendAgent s pid) ds u → Sending (sendAgent s pid) ds v := by
    intro u v sched r
    induction r with
    | nil => exact id
    | cons step _ ih => exact fun inv => ih (inv.advance prog step)
  refine (go run ⟨by simp [Launch.initial, agentEvents], ?_, ?_⟩).pre
  · intro pc h
    simp only [Launch.initial, startAt, agentEvents, List.filterMap_nil, List.length_nil] at h ⊢
    generalize ds = xs at h ⊢
    match xs with
    | [] => cases h
    | [_] | _ :: _ :: _ => cases h; rfl
  · intro b
    cases hb : (launch p sms w).start b <;> simp [Launch.initial, hb]

#axiomsClean sender_prefix
/--
info: Trust assumptions used by sender_prefix:
  none
-/
#guard_msgs in
#print_trust_assumptions sender_prefix

end VeriTile.Bench.MoeAllToAllSingle2D.Grid
