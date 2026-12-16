import bench.dist.tutorials.T06.Proofs.Symbolic.NoFault

/-! #1811. Extend an arbitrary T06 prefix by scheduling only the still missing
K12 initiations, then delivering the remaining packets. -/
namespace VeriTile.Bench.T06.Symbolic.Grid
open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.T06.WorldBarrier (waitFor arrive)
open VeriTile.Bench.T06.WholeGrid (numReaders proxy idle)
open private agentEvents AgentPos agentEvents_append agentEvents_issued_self agentEvents_segment
  agentEvents_delivered run_append_dist run_step_one from bench.dist.tutorials.T06.Proofs.WholeGrid

noncomputable section
variable {L : Nat}

private def k12Issued (h : History) (r : Fin (2*L)) : Prop :=
  0 < (agentEvents (Symbolic.sender r) h).length

private theorem step_idle_seg {tma rows cols w} {s : Config Nat} {a : Agent} {pc : Nat}
    (atPC : s.pc a = some (.ready pc))
    (hidle : ((launch L tma rows cols w).program a).segment pc = idle a) :
    step (launch L tma rows cols w) s (.agent a)
      { s with
        history := s.history ++ [.segment a ∅ ∅]
        pc := Function.update s.pc a (((launch L tma rows cols w).program a).next pc s.mem).cursor } :=
  @step.segment Nat (launch L tma rows cols w) s a pc (idle a) s.mem atPC hidle.symm rfl
    (fun _ hp => by simp [idle] at hp) rfl

private theorem sender_step_issue {tma rows cols w init cs s}
    (run : Run (launch L tma rows cols w) ((launch L tma rows cols w).initial init) cs s)
    (r : Fin (2*L)) :
    ∃ ys t, Run (launch L tma rows cols w) s ys t ∧
      k12Issued t.history r ∧
      (∀ q : Fin (2*L), k12Issued s.history q → k12Issued t.history q) ∧
      (s.pc (Symbolic.sender r) = some (.ready 0) → t.pc (Symbolic.sender r) = some (.ready 1)) ∧
      (∀ b, b ≠ Symbolic.sender r → t.pc b = s.pc b) ∧
      (∀ c ∈ ys, c = .agent (Symbolic.sender r)) := by
  have hpos := run_agentPos run (Symbolic.sender r)
  by_cases hki : k12Issued s.history r
  · refine ⟨[], s, .nil _, hki, fun _ h => h, ?_, fun _ _ => rfl, fun _ h => by cases h⟩
    intro h0; rw [h0] at hpos; unfold k12Issued at hki; rw [hpos.2] at hki; simp at hki
  · have hlen0 : (agentEvents (Symbolic.sender r) s.history).length = 0 := by unfold k12Issued at hki; omega
    have hhead := sender_script_head tma rows cols r
    have hlen_pos : 0 < (script L tma rows cols (Symbolic.sender r)).length :=
      (List.getElem?_eq_some_iff.mp hhead).1
    have hno_inFlight_src : ∀ {cs' s'} (r' : Run (launch L tma rows cols w) ((launch L tma rows cols w).initial init) cs' s')
        (kind : AccessKind) (p : Addr) (mode : Mode),
        (kind, p, mode) ∈ (Event.initiate (Symbolic.packet r (rows * cols))).accesses →
        ¬ InFlight s'.trace p := by
      intro cs' s' r' kind p mode h
      obtain ⟨rfl, rfl, j, rfl⟩ := (initiate_accesses_iff r (rows * cols) kind p mode).mp h
      exact no_inflight r' (fun _ _ _ eq =>
        (by decide : ("rs_per_node" : RegionName) ≠ "p2p") (congrArg Addr.region eq))
    have hfire_from : ∀ {cs' s' k} (r' : Run (launch L tma rows cols w) ((launch L tma rows cols w).initial init) cs' s'),
        s'.pc (Symbolic.sender r) = some (.waiting ⟨Symbolic.sender r, .initiate (Symbolic.packet r (rows * cols)), .noValue⟩ [] k) →
        ∃ t, step (launch L tma rows cols w) s' (.agent (Symbolic.sender r)) t ∧
          k12Issued t.history r ∧
          (∀ q : Fin (2*L), k12Issued s'.history q → k12Issued t.history q) ∧
          t.pc (Symbolic.sender r) = some (.ready (k [none])) ∧
          (∀ b, b ≠ Symbolic.sender r → t.pc b = s'.pc b) := by
      intro cs' s' k r' hwait
      refine ⟨_, @step.fire Nat (launch L tma rows cols w) s' (Symbolic.sender r)
        ⟨Symbolic.sender r, .initiate (Symbolic.packet r (rows * cols)), .noValue⟩ [] k _ [none] hwait
        (fun y hy => by rw [List.mem_singleton] at hy; subst hy; exact Tests.FetchAddObservation.own _)
        (.cons (fun kind p mode h => by
            obtain ⟨rfl, rfl, j, rfl⟩ := (initiate_accesses_iff r (rows * cols) kind p mode).mp h
            exact ⟨trivial, Or.inl rfl⟩)
          (hno_inFlight_src r')
          (by rintro (⟨_, _, _, _, _, _, _, _, _, _, _, hc, _⟩ | ⟨⟨_, _, hc⟩, _⟩) <;> cases hc)
          (Symbolic.snapshot _ _ r (rows * cols)) (.nil _)), ?_, ?_, by simp [Function.update_self], ?_⟩
      · unfold k12Issued; rw [agentEvents_append, agentEvents_issued_self]; simp
      · intro q hq; unfold k12Issued at hq ⊢; rw [agentEvents_append]; simp; omega
      · intro b hb; exact Function.update_of_ne hb _ _
    cases hpc : s.pc (Symbolic.sender r) with
    | none =>
      rw [hpc] at hpos; rw [hpos] at hlen0; omega
    | some cur =>
      rw [hpc] at hpos
      cases cur with
      | ready pc =>
        have hpc0 : pc = 0 := by
          have htake := congrArg List.length hpos.2
          rw [hlen0, List.length_take_of_le hpos.1] at htake
          exact htake.symm
        subst hpc0
        have hidle : ((launch L tma rows cols w).program (Symbolic.sender r)).segment 0 = idle (Symbolic.sender r) := by
          simp only [launch, Symbolic.sender, r.isLt, ↓reduceDIte]
          rw [if_neg (by intro h; have := h.2; change 0 = (script L tma rows cols (Symbolic.sender r)).length at this; omega)]
        have hs1 := step_idle_seg hpc hidle
        have hpc1 : ({ s with
            history := s.history ++ [.segment (Symbolic.sender r) ∅ ∅]
            pc := Function.update s.pc (Symbolic.sender r)
              (((launch L tma rows cols w).program (Symbolic.sender r)).next 0 s.mem).cursor } : Config Nat).pc (Symbolic.sender r) =
            some (.waiting ⟨Symbolic.sender r, .initiate (Symbolic.packet r (rows * cols)), .noValue⟩ [] (fun _ => 1)) := by
          simp [Function.update_self, launch, hhead, Next.cursor]
        obtain ⟨t, hs2, hki', hkeep', ht_pc1, hpc_other⟩ :=
          hfire_from (run_append_dist run (run_step_one hs1)) hpc1
        refine ⟨[.agent (Symbolic.sender r), .agent (Symbolic.sender r)], t,
          .cons hs1 (.cons hs2 (.nil _)), hki', fun q hq => hkeep' q (by simpa [k12Issued, agentEvents_append, agentEvents_segment] using hq),
          fun _ => ht_pc1,
          fun b hb => (hpc_other b hb).trans (Function.update_of_ne hb _ _), fun c hc => by simp at hc; exact hc⟩
      | waiting x xs k =>
        obtain ⟨pc, e, he_at, rfl, rfl, _, hseen⟩ := hpos
        have hpc0 : pc = 0 := by
          have hlt_pc := (List.getElem?_eq_some_iff.mp he_at).1
          have htake := congrArg List.length hseen
          rw [hlen0, List.length_take_of_le (Nat.le_of_lt hlt_pc)] at htake
          exact htake.symm
        subst hpc0
        have he_eq : e = .initiate (Symbolic.packet r (rows * cols)) := by
          rw [hhead] at he_at; exact (Option.some.inj he_at).symm
        subst he_eq
        obtain ⟨t, hs1, hki', hkeep', _, hpc_other⟩ := hfire_from run hpc
        exact ⟨[.agent (Symbolic.sender r)], t, .cons hs1 (.nil _), hki', hkeep',
          (fun h0 => by cases h0), hpc_other,
          fun c hc => by simp at hc; exact hc⟩

private theorem drain_pending_run {tma rows cols w init cs s}
    (run : Run (launch L tma rows cols w) ((launch L tma rows cols w).initial init) cs s) :
    ∃ ys t, Run (launch L tma rows cols w) s ys t ∧ t.pending = [] ∧
      t.pc = s.pc ∧ (∀ a, agentEvents a t.history = agentEvents a s.history) ∧
      (∀ c ∈ ys, ∃ tk, c = .delivery tk) := by
  suffices go : ∀ n cs s, Run (launch L tma rows cols w) ((launch L tma rows cols w).initial init) cs s →
      s.pending.length = n →
      ∃ ys t, Run (launch L tma rows cols w) s ys t ∧ t.pending = [] ∧
        t.pc = s.pc ∧ (∀ a, agentEvents a t.history = agentEvents a s.history) ∧
        (∀ c ∈ ys, ∃ tk, c = .delivery tk) from
    go s.pending.length cs s run rfl
  intro n
  induction n with
  | zero =>
    intro cs s _ hlen
    exact ⟨[], s, .nil _, List.eq_nil_of_length_eq_zero hlen, rfl, fun _ => rfl, fun _ h => by cases h⟩
  | succ n ih =>
    intro cs s r_cur hlen
    have inv := inputs_of_run r_cur
    cases hp : s.pending with
    | nil => rw [hp] at hlen; simp at hlen
    | cons o rest =>
      obtain ⟨r, ho_r⟩ := inv.pending o (by rw [hp]; simp)
      have htr : o.transfer = Symbolic.packet r (rows * cols) := by rw [ho_r]; rfl
      have hown_o : o.owner = Symbolic.sender r := by rw [ho_r]; rfl
      have hrest_ne : ∀ o' ∈ rest, ∃ q : Fin (2*L), q ≠ r ∧ o' = Symbolic.outstanding q (rows * cols) o'.start init := by
        intro o' ho'
        obtain ⟨q, ho_q⟩ := inv.pending o' (by rw [hp]; exact .tail _ ho')
        refine ⟨q, ?_, ho_q⟩
        intro hqr; subst hqr
        have hbal := packet_bound r_cur q
        have hm : o'.transfer ∈ pendingFor (Symbolic.sender q) rest :=
          List.mem_filterMap.mpr ⟨o', ho', by
            have hown : o'.owner = Symbolic.sender q := by rw [ho_q]; rfl
            simp [hown]⟩
        have hpos := List.length_pos_of_mem hm
        have he : pendingFor (Symbolic.sender q) s.pending =
            o.transfer :: pendingFor (Symbolic.sender q) rest := by
          rw [hp]
          simp [pendingFor, hown_o]
        rw [he, List.length_cons] at hbal
        omega
      have hnoFence : ∀ prior ∈ ([] ++ rest), ¬ FencedBefore s.toMachine prior o := by
        intro prior _ ⟨_, _, ⟨caller, idx, mode, _, _, _, _, hf⟩, _⟩
        obtain ⟨x, hx, hxe⟩ := Option.bind_eq_some_iff.mp hf
        cases x with
        | segment => simp [Occurrence.event?] at hxe
        | delivered => simp [Occurrence.event?] at hxe
        | issued a e =>
          have ev : e.event ∈ agentEvents a s.history :=
            List.mem_filterMap.mpr ⟨_, List.mem_of_getElem? hx, by simp⟩
          have mem := (agentEvents_prefix r_cur a).subset ev
          have act : isActive L tma rows cols a = Bool.true := by
            cases ha : isActive L tma rows cols a
            · rw [script_inactive tma rows cols a ha] at mem; contradiction
            · rfl
          simp only [Occurrence.event?, Option.some.injEq] at hxe
          have he : e.event = .fence (.shmem mode) := (Prod.mk.inj hxe).2
          rw [he] at mem
          rcases active_cases act with ⟨q, rfl⟩ | ⟨q, pid, hpos, hlt, rfl⟩ | ⟨q, rfl⟩
          · by_cases hn : 0 < numReaders tma rows cols
            · rw [script_sender_pos tma rows cols hn q] at mem
              simp [book, CurrentStreamOrder.Bookkeeping.acquire] at mem
            · rw [script_sender_zero tma rows cols (by omega) q, List.mem_singleton] at mem; cases mem
          · rw [script_reader_pos tma rows cols q hpos hlt, List.mem_singleton] at mem
            simp [book, CurrentStreamOrder.Bookkeeping.acquire] at mem
          · rw [script_proxy] at mem
            simp [ranks, waitFor, arrive, waitAll, book, CurrentStreamOrder.Bookkeeping.release] at mem
      have hstep : ∃ u, step (launch L tma rows cols w) s (.delivery o.start) u ∧
          u.pending = rest ∧ u.pc = s.pc ∧
          u.history = s.history ++ [.delivered o.owner o.transfer o.start] :=
        ⟨_, @step.deliver Nat (launch L tma rows cols w) s [] rest o (Symbolic.finished r)
          (Counter.value (launch L tma rows cols w).initialCount s.trace (.delivered (Symbolic.sender r)))
          hp (by rw [htr, packet_completion]) (fun _ => rfl) hnoFence
          (fun _ h => by simp [Symbolic.finished] at h)
          (fun kind p mode h => by
            rw [htr] at h; rw [hown_o]
            obtain ⟨rfl, rfl, j, rfl⟩ := (complete_accesses_iff r (rows * cols) kind p mode).mp h
            exact ⟨trivial, Or.inr rfl⟩)
          (fun kind p mode h o' ho' => by
            rw [htr] at h
            obtain ⟨rfl, rfl, j, rfl⟩ := (complete_accesses_iff r (rows * cols) kind p mode).mp h
            obtain ⟨q, hqr, ho_q⟩ := hrest_ne o' ho'
            have htr' : o'.transfer = Symbolic.packet q (rows * cols) := by rw [ho_q]; rfl
            rw [htr', packet_dst]
            intro hmem
            obtain ⟨k, hk, heq⟩ := List.mem_map.mp hmem
            exact dest_disjoint (i := ⟨k, List.mem_range.mp hk⟩) (j := j) hqr heq),
         rfl, rfl, rfl⟩
      obtain ⟨u, hsu, hup, hupc, huhist⟩ := hstep
      have hulen : u.pending.length = n := by rw [hup]; rw [hp] at hlen; simp at hlen; exact hlen
      obtain ⟨ys, t, hrun_u, ht_pend, ht_pc, ht_ev, ht_ch⟩ :=
        ih (cs ++ [.delivery o.start]) u (run_append_dist r_cur (run_step_one hsu)) hulen
      refine ⟨.delivery o.start :: ys, t, .cons hsu hrun_u, ht_pend, ht_pc.trans hupc, fun a => ?_, fun c hc => ?_⟩
      · rw [ht_ev a, huhist, agentEvents_append, agentEvents_delivered, List.append_nil]
      · rcases List.mem_cons.mp hc with rfl | hc
        · exact ⟨o.start, rfl⟩
        · exact ht_ch c hc

private theorem issue_list {tma rows cols w init} (rs : List (Fin (2*L))) :
    ∀ {cs s}, Run (launch L tma rows cols w) ((launch L tma rows cols w).initial init) cs s →
      ∃ ys t, Run (launch L tma rows cols w) s ys t ∧
        (∀ q : Fin (2*L), k12Issued s.history q → k12Issued t.history q) ∧
        ∀ q ∈ rs, k12Issued t.history q := by
  induction rs with
  | nil =>
    intro cs s _
    exact ⟨[], s, .nil _, fun _ h => h, fun _ h => by cases h⟩
  | cons r rs ih =>
    intro cs s run
    obtain ⟨xs, u, one, hit, keep, _⟩ := sender_step_issue run r
    obtain ⟨ys, v, two, keep', all⟩ := ih (run_append_dist run one)
    refine ⟨xs ++ ys, v, run_append_dist one two, fun q h => keep' q (keep q h), ?_⟩
    intro q h
    rcases List.mem_cons.mp h with h | h
    · subst q; exact keep' r hit
    · exact all q h

/-- Every sender's actual initiate and exact singleton delivery can be reached
from any prefix, without assumptions about initial contents or fairness. -/
theorem issue_drain_exact {tma rows cols w init cs s}
    (run : Run (launch L tma rows cols w) ((launch L tma rows cols w).initial init) cs s) :
    ∃ ys t, Run (launch L tma rows cols w) s ys t ∧ t.pending = [] ∧
      ∀ r : Fin (2*L), (∃ i : Nat, t.history[i]? =
        some (.issued (Symbolic.sender r)
          ⟨Symbolic.sender r, .initiate (Symbolic.packet r (rows * cols)), .noValue⟩)) ∧
        deliveries (Symbolic.sender r) t.history = [Symbolic.packet r (rows * cols)] := by
  obtain ⟨xs, u, one, _, all⟩ := issue_list (List.finRange _) run
  obtain ⟨ys, v, drain, empty, _, evs, _⟩ := drain_pending_run (run_append_dist run one)
  have rfinal := run_append_dist (run_append_dist run one) drain
  refine ⟨xs ++ ys, v, run_append_dist one drain, empty, ?_⟩
  intro r
  have issued := all r (List.mem_finRange r)
  unfold k12Issued at issued
  rw [← evs (Symbolic.sender r)] at issued
  obtain ⟨rest, pre⟩ := agentEvents_prefix rfinal (Symbolic.sender r)
  have hd := sender_script_head tma rows cols r
  rw [← pre, List.getElem?_append_left issued] at hd
  constructor
  · obtain ⟨idx, _, stepAt⟩ := locate _ _ (issued_shape rfinal (Symbolic.sender r))
    exact ⟨idx 0, stepAt 0 _ hd⟩
  · have hmem : Symbolic.packet r (rows * cols) ∈
        (agentEvents (Symbolic.sender r) v.history).filterMap started :=
      List.mem_filterMap.mpr ⟨_, List.mem_of_getElem? hd, rfl⟩
    have eq := balance rfinal (Symbolic.sender r)
    rw [empty] at eq
    have mem : Symbolic.packet r (rows * cols) ∈ deliveries (Symbolic.sender r) v.history :=
      by simpa [pendingFor] using (eq.mem_iff.mpr hmem)
    have bound := packet_bound rfinal r
    cases h : deliveries (Symbolic.sender r) v.history with
    | nil => rw [h] at mem; contradiction
    | cons d ds =>
      rw [h, List.length_cons] at bound
      have ht : ds = [] := List.eq_nil_of_length_eq_zero (by omega)
      rw [h, ht, List.mem_singleton] at mem
      rw [ht, mem]

/-- A first progress stage before completing the proxies and readers. -/
theorem issue_drain {tma rows cols w init cs s}
    (run : Run (launch L tma rows cols w) ((launch L tma rows cols w).initial init) cs s) :
    ∃ ys t, Run (launch L tma rows cols w) s ys t ∧ t.pending = [] ∧
      ∀ r : Fin (2*L), (deliveries (Symbolic.sender r) t.history).length = 1 := by
  obtain ⟨ys, t, ext, empty, all⟩ := issue_drain_exact run
  exact ⟨ys, t, ext, empty, fun r => by rw [(all r).2]; rfl⟩

#axiomsClean step_idle_seg
/--
info: Trust assumptions used by step_idle_seg:
  none
-/
#guard_msgs in
#print_trust_assumptions step_idle_seg
#axiomsClean sender_step_issue
/--
info: Trust assumptions used by sender_step_issue:
  none
-/
#guard_msgs in
#print_trust_assumptions sender_step_issue
#axiomsClean drain_pending_run
/--
info: Trust assumptions used by drain_pending_run:
  none
-/
#guard_msgs in
#print_trust_assumptions drain_pending_run
#axiomsClean issue_list
/--
info: Trust assumptions used by issue_list:
  none
-/
#guard_msgs in
#print_trust_assumptions issue_list
#axiomsClean issue_drain_exact
/--
info: Trust assumptions used by issue_drain_exact:
  none
-/
#guard_msgs in
#print_trust_assumptions issue_drain_exact
#axiomsClean issue_drain
/--
info: Trust assumptions used by issue_drain:
  none
-/
#guard_msgs in
#print_trust_assumptions issue_drain

end
end VeriTile.Bench.T06.Symbolic.Grid
