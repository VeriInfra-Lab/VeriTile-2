import bench.tilelang.deepep_v1.GeneratedK23Rest

/-!
# K23 CTA 0 — charge the integer premise only at the column read (#2597)

The round 32 invariant in GeneratedK23Launch asks for integer sums before the
stores and after the rewrite. The event alone cannot identify DD:87 because
the patched 74 and DD:107 arrivals are identical (`k23Arr_even`). Here the
walk carries a guard indexed by the remaining suffix. Only the segment
that arrives at DD:87 may use it. The run proof discharges it with the
DD:70 store order and a frame valid up to this thread's own rewrite.

Unsigned. The general prefix theorems require isolation of
the DD:70 counter, the two noninterference facts for the other CTAs, and input facts.
The two-rank witness at the end constructs a generated run through the DD:70 return.
It leaves the later DD:74 return and rewrite cursor, completion and final output open.
-/

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap

/-- Cells whose stores DD:70 forces before the reader gets to the column. -/
def K23Forced (N E r tx : Nat) (σ m : DistState) : Prop :=
  (tx < E / N → r < 128 → ∀ j < N, m.cell (pebAddr N E r tx j) = k23SV N E σ (pebAddr N E r tx j)) ∧
  (tx = r → ∀ j < N, m.cell (prbAddr N r tx j) = k23SV N E σ (prbAddr N r tx j))

/-- Purely a property of inputs. Other column cells may still be mixed. -/
def K23PostMix (N E A : Nat) (σ : DistState) : Prop :=
  ∀ r tx m, r < N → tx < 128 → K23ColPre N E r tx σ m → K23Forced N E r tx σ m →
    K23SumsInt N E A r tx m

theorem postMix_of_mixIn {N E A : Nat} {σ : DistState}
    (h : ∀ r tx, r < N → tx < 128 → K23MixIn N E A r tx (k23SV N E σ) σ) :
    K23PostMix N E A σ :=
  fun r tx m hr htx hc _ => h r tx hr htx m hc

/-- Input-only numerical sufficient condition. The expert scratch needs
an initial bound only on ranks beyond the 128 DD:68 writers. The rank
scratch needs one only away from the diagonal. The proof does not need
a second sum over a rewritten column, so the bound is linear in N. -/
def K23PostRange (N E A B : Nat) (σ : DistState) : Prop :=
  (∀ r tx q, r < N → tx < 128 → K23Col N E r tx q →
    (tx ≠ r ∧ (∃ j < N, q = prbAddr N r tx j) ∨
      128 ≤ r ∧ (∃ j < N, q = pebAddr N E r tx j)) →
    ∃ v, (σ.cell q).readAs .int = some v ∧ -(B : Int) ≤ nw v ∧ nw v ≤ B) ∧
  (∀ q, ¬ NotNT q → ∃ v, (σ.cell q).readAs .int = some v ∧ -(B : Int) ≤ nw v ∧ nw v ≤ B) ∧
  0 < A ∧ N * B + A < 2^31

theorem K23PostRange.of_range {N E A B : Nat} {σ : DistState} (h : K23Range N E A B σ) :
    K23PostRange N E A B σ := by
  refine ⟨fun r tx q hr ht hc _ => h.1 r tx q hr ht hc, h.2.1, h.2.2.1, ?_⟩
  have hn : N ≤ N * N := by
    cases N with
    | zero => simp
    | succ n => exact Nat.le_mul_of_pos_left _ (Nat.succ_pos _)
  have hb := Nat.mul_le_mul_right B hn
  exact lt_of_le_of_lt (Nat.add_le_add_right hb A) h.2.2.2

theorem K23PostRange.tokens {N E A B : Nat} {σI : DistState} (hR : K23PostRange N E A B σI) {r tx : Nat}
    (hr : r < N) : K23NTIn N E r tx σI := by
  have hB : (B : Int) < 2^31 := by
    have h := hR.2.2.2
    have : B ≤ N * B := Nat.le_mul_of_pos_left B (by omega)
    exact_mod_cast (show B < 2^31 by omega)
  have nt : ∀ (n : String) (o : Nat), n = "num_tokens_per_rank" ∨ n = "num_tokens_per_expert" →
      ¬ NotNT ⟨.global r, ⟨n⟩, o⟩ := fun n o h => by
    rintro (h' | h'); exact h' r rfl; rcases h with rfl | rfl <;> simp [k23NT] at h'
  refine ⟨fun _ => ?_, fun v _ _ => ?_⟩
  · obtain ⟨z, hz, -⟩ := hR.2.1 _ (nt _ tx (.inl rfl)); exact ⟨z, hz⟩
  · obtain ⟨z, hz, h0, -⟩ := hR.2.1 _ (nt _ (tx * (E / N) + v) (.inr rfl))
    exact ⟨z, hz, by show -2^31 < nw z; linarith⟩

/-- The DD:70 guarantees remove the initial contents of forced cells
from the sum proof. The final rounding argument follows k23MixV_of_range. -/
theorem K23PostRange.mix {N E A B : Nat} {σI : DistState} (hR : K23PostRange N E A B σI) :
    K23PostMix N E A σI := by
  intro r tx m hr htx hC hf
  have hA := hR.2.2.1
  have hb0 : (0 : Int) ≤ B := by positivity
  have hBig : (N : Int) * B + A < 2^31 := by exact_mod_cast hR.2.2.2
  have hA' : (0 : Int) < A := by exact_mod_cast hA
  have hB : (B : Int) < 2^31 := by
    have h := hR.2.2.2
    have : B ≤ N * B := Nat.le_mul_of_pos_left B (by omega)
    exact_mod_cast (show B < 2^31 by omega)
  have bound : ∀ q, K23Col N E r tx q →
      ∃ v, (m.cell q).readAs .int = some v ∧ -(B : Int) ≤ nw v ∧ nw v ≤ B := by
    intro q hq
    by_cases stored : m.cell q = k23SV N E σI q
    · obtain ⟨v, hv, h0, h1⟩ := hR.2.1 _ (k23Src_nt hq)
      refine ⟨nw v, by simp [stored, k23SV, hv], ?_⟩
      rw [nw_of (by omega) (by omega)]
      exact ⟨h0, h1⟩
    rw [(hC q hq).resolve_right stored]
    apply hR.1 r tx q hr htx hq
    rcases hq with ⟨-, j, hj, rfl⟩ | ⟨ht, j, hj, rfl⟩
    · exact .inl ⟨fun he => stored (hf.2 he j hj), j, hj, rfl⟩
    · exact .inr ⟨Nat.le_of_not_gt (fun h => stored (hf.1 ht h j hj)), j, hj, rfl⟩
  have hprb := fun (ht : tx < N) j (hj : j < N) => bound _ (.inl ⟨ht, j, hj, rfl⟩)
  have hpeb := fun (ht : tx < E / N) j (hj : j < N) => bound _ (.inr ⟨ht, j, hj, rfl⟩)
  refine ⟨fun hlt => ?_, fun hlt => ?_⟩
  · choose! v hv hb using hprb hlt
    refine ⟨v, hv, fun k hk => ?_⟩
    obtain ⟨a0, a1⟩ := psum_bound (b := (B : Int)) (fun j hj => hb j hj) k hk
    have : (k : Int) * B ≤ N * B := mul_le_mul_of_nonneg_right (by exact_mod_cast hk) hb0
    constructor <;> linarith
  · choose! w hw hb using hpeb hlt
    have hs := psum_bound (b := (B : Int)) (fun j hj => hb j hj)
    obtain ⟨s0, s1⟩ := hs N le_rfl
    refine ⟨w, hw, fun k hk => ?_, hA, ?_, ?_⟩
    · obtain ⟨a0, a1⟩ := hs k hk
      have : (k : Int) * B ≤ N * B := mul_le_mul_of_nonneg_right (by exact_mod_cast hk) hb0
      constructor <;> nlinarith
    · nlinarith
    · rw [Int.fdiv_eq_ediv_of_nonneg _ (le_of_lt hA')]
      have e := Int.emod_add_mul_ediv (psum (fun j => nw (w j)) N + A - 1) A
      have h0 := Int.emod_nonneg (psum (fun j => nw (w j)) N + A - 1) (ne_of_gt hA')
      have h1 := Int.add_one_le_of_lt (Int.emod_lt_of_pos (psum (fun j => nw (w j)) N + A - 1) hA')
      constructor <;> nlinarith

/-- There is one trailing marker in addition to the visible events. -/
def K23At87 (N E A r tx : Nat) (w : Trace) (m : DistState) : Prop :=
  w.length = (k23Seg87 r tx ++ k23Seg99 N r tx).length + 1 → K23SumsInt N E A r tx m

/-! ## Suffix-guarded walks

Adapted from UWalkQ and LinkInvQ. A waiting agent already chose its
continuation, so the extra guard is used only when processing a ready PC. -/

inductive MixWalk {P : Type} (l : Launch P) (a : Agent) (G : DistState → Prop) (Q : Trace → P → Prop) (R : Trace → DistState → Prop) :
    P → Trace → Prop
  | nil (pc : P) : MixWalk l a G Q R pc []
  | emit {pc : P} {y : Agent × Event} {tr : Trace} (hq : Q (y :: tr) pc) (hni : ∀ t, y.2 ≠ .initiate t)
      (h : ∀ σ, G σ → R (y :: tr) σ → ∃ e k, (l.program a).next pc σ = .emitGroup e [] k ∧ e.actor = a ∧
        (e.actor, e.event) = y)
      (tail : ∀ σ e k vs, G σ → R (y :: tr) σ → (l.program a).next pc σ = .emitGroup e [] k → MixWalk l a G Q R (k vs) tr) :
      MixWalk l a G Q R pc (y :: tr)
  | stop {pc : P} {tr : Trace} (hq : Q tr pc) (hf : ∀ σ, G σ → (l.program a).next pc σ = .finish) :
      MixWalk l a G Q R pc tr

theorem MixWalk.head {P : Type} {l : Launch P} {a : Agent} {G : DistState → Prop} {Q : Trace → P → Prop} {R : Trace → DistState → Prop}
    {pc : P} {y : Agent × Event} {tr : Trace} (w : MixWalk l a G Q R pc (y :: tr)) : Q (y :: tr) pc := by
  cases w with
  | emit hq => exact hq
  | stop hq => exact hq

theorem MixWalk.cons {P : Type} {l : Launch P} {a : Agent} {G : DistState → Prop}
    {Q : Trace → P → Prop} {R : Trace → DistState → Prop}
    {pc : P} {y : Agent × Event} {tr : Trace} (hq : Q (y :: tr) pc) (hni : ∀ t, y.2 ≠ .initiate t)
      (h : ∀ σ, G σ → ∃ e k, (l.program a).next pc σ = .emitGroup e [] k ∧ e.actor = a ∧
        (e.actor, e.event) = y)
      (tail : ∀ σ e k vs, G σ → (l.program a).next pc σ = .emitGroup e [] k → MixWalk l a G Q R (k vs) tr) :
      MixWalk l a G Q R pc (y :: tr) :=
  .emit hq hni (fun σ hg _ => h σ hg) (fun σ e k vs hg _ => tail σ e k vs hg)

theorem MixWalk.ofQ {P : Type} {l : Launch P} {a : Agent} {G : DistState → Prop}
    {Q : Trace → P → Prop} {R : Trace → DistState → Prop} {pc : P} {tr : Trace}
    (w : UWalkQ l a G Q pc tr) : MixWalk l a G Q R pc tr := by
  induction w with
  | nil pc => exact .nil pc
  | cons hq hni h _ ih => exact .cons hq hni h ih
  | stop hq hf => exact .stop hq hf

def MixLink {P : Type} (l : Launch P) (a : Agent) (G : DistState → Prop) (Q : Trace → P → Prop) (R : Trace → DistState → Prop) (tr : Trace)
    (c : Config P) : Prop :=
  (∀ b, c.pc b ≠ none → (l.start b).isSome) ∧
  (l.start a = none → c.pc a = none ∧ ownOf a c.trace = [] ∧ ∀ o ∈ c.pending, o.owner ≠ a) ∧
  (tr <+: ownOf a c.trace ∨
    ∃ done y rest, tr = done ++ y :: rest ∧ ownOf a c.trace = done ∧ (∀ o ∈ c.pending, o.owner ≠ a) ∧
      ((∃ pc, c.pc a = some (.ready pc) ∧ MixWalk l a G Q R pc (y :: rest)) ∨
       (∃ h k, c.pc a = some (.waiting h [] k) ∧ h.actor = a ∧ (h.actor, h.event) = y ∧
          (∀ t, y.2 ≠ .initiate t) ∧ ∀ vs, MixWalk l a G Q R (k vs) rest) ∨ c.pc a = none))

theorem MixLink.step {P : Type} {l : Launch P} {a : Agent} {G : DistState → Prop} {Q : Trace → P → Prop} {R : Trace → DistState → Prop} {tr : Trace}
    (hthr : ∀ b, (l.start b).isSome → ∃ c g t, b = .thread c g t)
    {s u : Config P} {ch : Choice} (inv : MixLink l a G Q R tr s) (hG : G s.mem)
    (hR : ∀ pc y rest, s.pc a = some (.ready pc) → tr = ownOf a s.trace ++ y :: rest → R (y :: rest) s.mem)
    (move : step l s ch u) :
    MixLink l a G Q R tr u := by
  obtain ⟨st, none_, main⟩ := inv
  cases move with
  | @segment b pc seg mem atPC _ _ _ _ =>
    have htr : ∀ (m : DistState) (o : Occurrence), o.event? = none →
        Machine.trace ⟨m, s.history ++ [o], s.pending⟩ = s.trace := fun m o ho => by
      simp [Machine.trace, List.filterMap_append, ho]
    refine ⟨fun b' hb' => ?_, fun hn => ?_, ?_⟩
    · by_cases e : b' = b
      · subst e; exact st b' (by rw [atPC]; simp)
      · simp only [Function.update_of_ne e] at hb'; exact st b' hb'
    · obtain ⟨h1, h2, h3⟩ := none_ hn
      have hb : b ≠ a := by rintro rfl; rw [h1] at atPC; cases atPC
      exact ⟨by simp only [Function.update_of_ne (Ne.symm hb)]; exact h1, by rw [htr _ _ rfl]; exact h2, h3⟩
    · show tr <+: ownOf a (Machine.trace _) ∨ _
      rw [htr _ _ rfl]
      rcases main with hp | ⟨done, y, rest, e1, e2, e3, hc⟩
      · exact .inl hp
      refine .inr ⟨done, y, rest, e1, e2, e3, ?_⟩
      by_cases e : b = a
      · subst e
        rcases hc with ⟨pc', h1, w⟩ | ⟨h, k, h1, -⟩ | h1 <;> rw [h1] at atPC <;> cases atPC
        cases w with
        | stop _ hf => exact .inr (.inr (by simp [hf s.mem hG, Next.cursor]))
        | emit _ hni hw tl =>
          have hr := hR _ y rest h1 (by rw [e2]; exact e1)
          obtain ⟨e', k, hn, ha, hy⟩ := hw s.mem hG hr
          refine .inr (.inl ⟨e', k, ?_, ha, hy, hni, fun vs => tl s.mem e' k vs hG hr hn⟩)
          simp [hn, Next.cursor]
      · simp only [Function.update_of_ne (Ne.symm e)]; exact hc
  | @fire b h t k final values atPC owned events =>
    obtain ⟨hh, hp⟩ := FireGroup.k23Shape events
    obtain ⟨c, g, t', rfl⟩ := hthr b (st b (by rw [atPC]; simp))
    have hact : ∀ x ∈ h :: t, x.actor = .thread c g t' := fun x hx => by
      have := owned x hx; simpa [Agent.within] using this
    have htr : Machine.trace final = s.trace ++ (h :: t).map (fun x => (x.actor, x.event)) := by
      rw [Machine.trace, hh, List.filterMap_append]
      simp [Machine.trace, Occurrence.event?, List.filterMap_map]
    have hu : ∀ x : Config P, x = { final with pc := Function.update s.pc (.thread c g t') (some (.ready (k values))) } →
        x.trace = final.trace := fun x hx => by subst hx; rfl
    refine ⟨fun b' hb' => ?_, fun hn => ?_, ?_⟩
    · by_cases e : b' = .thread c g t'
      · subst e; exact st _ (by rw [atPC]; simp)
      · simp only [Function.update_of_ne e] at hb'; exact st b' hb'
    · obtain ⟨h1, h2, h3⟩ := none_ hn
      have hb : Agent.thread c g t' ≠ a := by rintro rfl; rw [h1] at atPC; cases atPC
      refine ⟨by simp only [Function.update_of_ne (Ne.symm hb)]; exact h1, ?_, fun o ho => ?_⟩
      · rw [hu _ rfl, htr, ownOf_append, h2]
        simp only [ownOf, List.nil_append, List.filter_eq_nil_iff]
        intro y hy
        obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
        simp [hact x hx, hb]
      · rcases hp o ho with ho | ⟨x, hx, e, -⟩
        · exact h3 o ho
        · rw [← e, hact x hx]; exact hb
    · show tr <+: ownOf a (Machine.trace final) ∨ _
      rw [htr, ownOf_append]
      rcases main with hpre | ⟨done, y, rest, e1, e2, e3, hc⟩
      · exact .inl (hpre.trans (List.prefix_append _ _))
      by_cases e : Agent.thread c g t' = a
      · subst e
        rcases hc with ⟨pc', h1, -⟩ | ⟨h', k', h1, ha, hy, e4, hk⟩ | h1 <;> rw [h1] at atPC <;> cases atPC
        have hnew : ownOf (.thread c g t') ([h].map fun x => (x.actor, x.event)) = [y] := by
          simp [ownOf, ha, ← hy]
        rw [hnew, e2]
        cases rest with
        | nil => exact .inl (by rw [e1])
        | cons y' rest' =>
          have hw := hk values
          refine .inr ⟨done ++ [y], y', rest', by rw [e1]; simp, rfl, fun o ho => ?_, ?_⟩
          · rcases hp o ho with ho | ⟨x, hx, e, tt, he⟩
            · exact e3 o ho
            · simp only [List.mem_singleton] at hx; subst hx
              exact absurd (by rw [← hy]; exact he) (e4 tt)
          · exact .inl ⟨_, by simp, hw⟩
      · have hnew : ownOf a ((h :: t).map fun x => (x.actor, x.event)) = [] := by
          simp only [ownOf, List.filter_eq_nil_iff]
          intro y hy
          obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
          simp [hact x hx, e]
        rw [hnew, List.append_nil]
        refine .inr ⟨done, y, rest, e1, e2, fun o ho => ?_, ?_⟩
        · rcases hp o ho with ho | ⟨x, hx, e', -⟩
          · exact e3 o ho
          · rw [← e', hact x hx]; exact e
        · simp only [Function.update_of_ne (Ne.symm e)]; exact hc
  | @deliver pre post o b old outstanding _ _ _ _ _ _ =>
    have ho : o ∈ s.pending := by rw [outstanding]; simp
    have hsub : ∀ o' ∈ pre ++ post, o' ∈ s.pending := fun o' h' => by
      rw [outstanding]; simp only [List.mem_append, List.mem_cons] at h' ⊢; tauto
    have htr : ∀ m : DistState, Machine.trace ⟨m, s.history ++ [.delivered o.owner o.transfer o.start],
        pre ++ post⟩ = s.trace ++ [(o.owner, .complete o.transfer)] := fun m => by
      simp [Machine.trace, Occurrence.event?, List.filterMap_append]
    refine ⟨st, fun hn => ?_, ?_⟩
    · obtain ⟨h1, h2, h3⟩ := none_ hn
      refine ⟨h1, ?_, fun o' h' => h3 o' (hsub o' h')⟩
      show ownOf a (Machine.trace _) = []
      rw [htr, ownOf_append, h2]; simp [ownOf, h3 o ho]
    · show tr <+: ownOf a (Machine.trace _) ∨ _
      rw [htr, ownOf_append]
      rcases main with hpre | ⟨done, y, rest, e1, e2, e3, hc⟩
      · exact .inl (hpre.trans (List.prefix_append _ _))
      · refine .inr ⟨done, y, rest, e1, ?_, fun o' h' => e3 o' (hsub o' h'), hc⟩
        rw [e2]; simp [ownOf, e3 o ho]

theorem MixLink.init {P : Type} {l : Launch P} {a : Agent} {G : DistState → Prop} {Q : Trace → P → Prop} {R : Trace → DistState → Prop}
    {tr : Trace} (σ : DistState) (hwalk : ∀ pc, l.start a = some pc → MixWalk l a G Q R pc tr) :
    MixLink l a G Q R tr (l.initial σ) := by
  have h0 : (l.initial σ).trace = [] := rfl
  refine ⟨fun b hb => ?_, fun hn => ⟨by simp [Launch.initial, hn], by rw [h0]; rfl, by simp [Launch.initial]⟩, ?_⟩
  · cases hs : l.start b <;> simp_all [Launch.initial]
  · cases tr with
    | nil => exact .inl (List.nil_prefix)
    | cons y rest =>
      cases hs : l.start a with
      | none => exact .inr ⟨[], y, rest, rfl, by rw [h0]; rfl, by simp [Launch.initial],
          .inr (.inr (by simp [Launch.initial, hs]))⟩
      | some pc =>
        exact .inr ⟨[], y, rest, rfl, by rw [h0]; rfl, by simp [Launch.initial],
            .inl ⟨pc, by simp [Launch.initial, hs], hwalk pc hs⟩⟩

theorem mixLink_ready {P : Type} {l : Launch P} {a : Agent} {G : DistState → Prop} {Q : Trace → P → Prop} {R : Trace → DistState → Prop}
    {L : Trace} {y₀ y₁ : Agent × Event} (hne : y₀ ≠ y₁) {c : Config P} {pc : P}
    (h0 : MixLink l a G Q R (L ++ [y₀]) c) (h1 : MixLink l a G Q R (L ++ [y₁]) c)
    (hpc : c.pc a = some (.ready pc)) :
    ∃ y₂ done y rest, L ++ [y₂] = done ++ y :: rest ∧ ownOf a c.trace = done ∧ MixWalk l a G Q R pc (y :: rest) := by
  rcases h0.2.2 with hp0 | ⟨done, y, rest, e1, e2, -, hc⟩
  · rcases h1.2.2 with hp1 | ⟨done, y, rest, e1, e2, -, hc⟩
    · exfalso
      have e := (List.prefix_of_prefix_length_le hp0 hp1 (by simp)).eq_of_length (by simp)
      exact hne (by simpa using e)
    · rcases hc with ⟨pc', h, w⟩ | ⟨h', k, h, -⟩ | h <;> rw [hpc] at h <;> cases h
      exact ⟨_, done, y, rest, e1, e2, w⟩
  · rcases hc with ⟨pc', h, w⟩ | ⟨h', k, h, -⟩ | h <;> rw [hpc] at h <;> cases h
    exact ⟨_, done, y, rest, e1, e2, w⟩

/-! ## Instantiate the guarded walk through the patched sync and reuse
the unguarded DD:99 tail. The pre-DD:87 cursor calculations follow
the corresponding QV lemmas in GeneratedK23Launch. -/

theorem MixWalk.stopPV {l : Dist.Launch (Except String Cursor)} {N E A r tx : Nat} {σI : DistState}
    {G : DistState → Prop} {R : Trace → DistState → Prop} {tr : Trace} {pc : Except String Cursor} (hq : K23PosQ l N E A r tx tr pc)
    (hf : ∀ σ, G σ → (l.program (genAgent r 0 tx)).next pc σ = .finish) :
    MixWalk l (genAgent r 0 tx) G (K23PV l N E A r tx σI G) R pc tr :=
  .stop ⟨hq, k23DataV_stop hf⟩ hf

theorem genK23_uwalk_itersGQM (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState) {σI : DistState}
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] {G : DistState → Prop}
    (hGC : ∀ σ, G σ → K23CellsInt N E r tx σ) (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hE : E < 2^31)
    (σ σ' σ'' : DistState) (z66 : Int) {R : List Statement} {tl : Trace}
    (hR : noColStore (Statement.subsL (R.takeWhile fun s => !Cursor.site [] s)) = Bool.true)
    (hk : ∀ vl wl σl, vl < E / N → -2^31 < wl → wl < 2^31 →
      MixWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PV (genK23Launch plan env σ₀ N E C A T) N E A r tx σI G) (K23At87 N E A r tx)
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σl) vl [rb68 wl] [] R)) tl) :
    ∀ (vs : List Nat) (v : Nat) (w : Int) (σa : DistState), v < E / N → -2^31 < w → w < 2^31 →
      (∀ v' ∈ vs, v' < E / N) →
      MixWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PV (genK23Launch plan env σ₀ N E C A T) N E A r tx σI G) (K23At87 N E A r tx)
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σa) v [rb68 w] vs R))
        (vs.map (st68Tr N E r tx) ++ tl)
  | [], v, w, σa, hv, hw0, hw1, _ => hk v w σa hv hw0 hw1
  | v' :: vs, v, w, σa, hv, hw0, hw1, hvs => by
    have hv' : v' < E / N := hvs v' (List.mem_cons_self ..)
    refine .cons ⟨by k23q, fun q hq _ σ₁ hG hZ e k hn => by
      obtain ⟨z, hz, hwz⟩ := (hGC _ hG hlt).2 v' hv'
      rw [genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hz hwz] at hn
      cases hn; simp [st68Tr, Event.writeCells] at hq; subst hq; exact ⟨by rw [k23SV_peb hZ hv' hz], _, rfl⟩⟩
      (fun _ h => by cases h) (fun σ₁ hG => ?_) (fun σ₁ e k _ hG hn => ?_)
    · obtain ⟨z, hz, hw⟩ := (hGC _ hG hlt).2 v' hv'
      exact ⟨_, _, genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hz hw, rfl, rfl⟩
    · obtain ⟨z, hz, hw⟩ := (hGC _ hG hlt).2 v' hv'
      rw [genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hz hw] at hn
      cases hn
      exact genK23_uwalk_itersGQM plan env σ₀ hGC hr htx hlt hE σ σ' σ'' z66 hR hk vs v' _ σ₁ hv' hw (Int32.toInt_lt _)
        (fun x hx => hvs x (List.mem_cons_of_mem _ hx))

theorem genK23_uwalk_lt_tlGQM (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState) {σI : DistState}
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] {G : DistState → Prop}
    (hGC : ∀ σ, G σ → K23CellsInt N E r tx σ) (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hlt : tx < N)
    (hNE : N ≤ E) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (tl : Trace) (hk : ∀ σ σ' σ₂ σ₃ σ₄ x, MixWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx)
      G (K23PV (genK23Launch plan env σ₀ N E C A T) N E A r tx σI G) (K23At87 N E A r tx) (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄)) tl) :
    MixWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PV (genK23Launch plan env σ₀ N E C A T) N E A r tx σI G) (K23At87 N E A r tx) (.ok p)
      (k23Own N r tx (k23Mid N E r tx) ++ tl) := by
  have hE : E < 2^31 := hS.2.2.1
  have hk0 : 0 < E / N := Nat.div_pos hNE hS.1
  have e : k23Own N r tx (k23Mid N E r tx) ++ tl =
      (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0) ::
      (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1) ::
      (genAgent r 0 tx, .access .store ⟨.global tx, ⟨"per_rank_buffer"⟩, r * N + tx⟩ .plain) ::
      st68Tr N E r tx 0 :: ((List.range (E / N)).tail.map (st68Tr N E r tx) ++
        ((genAgent r 0 tx, BlocksCut.wordRelease (view r "barrier_signal" [N]).base 1 r tx) ::
         (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 2) ::
         (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3) :: tl)) := by
    rw [k23Own, k23Mid, if_pos hlt, range_cons hk0]
    simp
  rw [e]
  have hc := fun σ σ' => genK23_cta0_chain k23ScalarPin plan env σ₀ hS hr htx hs σ σ' σ'
  refine .cons ⟨by k23q, by k23dv⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, (hc σ σ).1, rfl, rfl⟩)
    (fun σ e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ).1)
  refine .cons ⟨by k23q, by k23dv⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σ' _ => ⟨_, _, (hc σ σ').2.1, rfl, rfl⟩)
    (fun σ' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ').2.1)
  refine .cons ⟨by k23q, fun q hq _ σ'' hG hZ e k hn => by
      obtain ⟨z, hz⟩ := (hGC _ hG hlt).1
      rw [genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' hz] at hn
      cases hn; simp [Event.writeCells] at hq; subst hq; exact ⟨by rw [k23SV_prb hZ hlt hz], _, rfl⟩⟩
    (fun _ h => by cases h) (fun σ'' hG => ?_) (fun σ'' e k _ hG hn => ?_)
  · obtain ⟨z, hz⟩ := (hGC _ hG hlt).1
    exact ⟨_, _, genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' hz, rfl, rfl⟩
  obtain ⟨z66, hz66⟩ := (hGC _ hG hlt).1
  cases hn.symm.trans (genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' hz66)
  have h0 : ∀ σ₁ : DistState, G σ₁ → ∃ z,
      (σ₁.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N)⟩).readAs .int = some z ∧
        -2^31 < (Int32.ofInt z).toInt := fun σ₁ hG => by
    obtain ⟨z, hz, hw⟩ := (hGC _ hG hlt).2 0 hk0
    exact ⟨z, by simpa using hz, hw⟩
  refine .cons ⟨by k23q, fun q hq _ σ₁ hG hZ e k hn => by
      obtain ⟨z, hz, hwz⟩ := h0 σ₁ hG
      rw [genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
        (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ hz hwz] at hn
      cases hn; simp [Event.writeCells] at hq; subst hq
      exact ⟨by rw [k23SV_peb (v := 0) hZ hk0 (by simpa using hz)], _, rfl⟩⟩
    (fun _ h => by cases h) (fun σ₁ hG => ?_) (fun σ₁ e k _ hG hn => ?_)
  · obtain ⟨z, hz, hw⟩ := h0 σ₁ hG
    exact ⟨_, _, genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
      (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ hz hw, rfl, rfl⟩
  obtain ⟨z, hz, hw⟩ := h0 σ₁ hG
  rw [genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
      (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ hz hw] at hn
  cases hn
  refine genK23_uwalk_itersGQM plan env σ₀ hGC hr htx hlt hE σ σ' σ'' z66 (by exact rfl) (fun vl wl σl hvl hwl0 hwl1 => ?_)
    (List.range (E / N)).tail 0 _ σ₁ hk0 hw (Int32.toInt_lt _)
    (fun x hx => List.mem_range.1 (List.mem_of_mem_tail hx))
  have h5 := fun σr => genK23_dd68_last_lt plan env σ₀ (C := C) (A := A) (T := T) hr htx hlt hE σ σ' σ'' σl σr
    hvl hwl0 hwl1 (z66 := z66)
  refine .cons ⟨by k23q, by k23dv⟩ (fun _ h => by simp [BlocksCut.wordRelease] at h) (fun σr _ => ⟨_, _, h5 σr, rfl, rfl⟩)
    (fun σr e k _ _ hn => ?_)
  cases hn.symm.trans (h5 σr)
  have h6 := fun σa => genK23_dd70_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σl σa
    (.integer (Int32.ofInt z66).toInt) (bx0 Bool.true).tail.tail.tail
  refine .cons ⟨by k23q, by k23dv⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σa _ => ⟨_, _, h6 σa, rfl, rfl⟩)
    (fun σa e k _ _ hn => ?_)
  cases hn.symm.trans (h6 σa)
  have h7 := fun σb => genK23_dd70_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σl σa σb
    (.integer (Int32.ofInt z66).toInt)
  exact .cons ⟨by k23q, by k23dv⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σb _ => ⟨_, _, h7 σb, rfl, rfl⟩)
    (fun σb e k _ _ hn => by cases hn.symm.trans (h7 σb); exact hk σ σ' σl σa σb _)

theorem genK23_uwalk_geGQM (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState) {σI : DistState}
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] {G : DistState → Prop} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hge : N ≤ tx)
    {p : Cursor} (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (tl : Trace) (hk : ∀ σ σ' σ'' σ₄ σ₅ σ₆, MixWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PV (genK23Launch plan env σ₀ N E C A T) N E A r tx σI G) (K23At87 N E A r tx)
      (.ok ((Cursor.start ((q74ge N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
        σ' σ'' σ₄ σ₅).frame σ₆) ((bx0 Bool.true).drop 6) []).barrierNext sync 1)) tl) :
    MixWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PV (genK23Launch plan env σ₀ N E C A T) N E A r tx σI G) (K23At87 N E A r tx) (.ok p)
      (k23Own2 N E r tx ++ tl) := by
  rw [k23Own2, k23Sync, k23Mid, if_neg (by omega), if_neg (by omega)]
  have hc := fun σ σ' σ'' => genK23_cta0_dd70_ge plan env σ₀ hS hr htx hge hs σ σ' σ''
  refine .cons ⟨by k23q, by k23dv⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, (hc σ σ σ).1, rfl, rfl⟩)
    (fun σ e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ σ).1)
  refine .cons ⟨by k23q, by k23dv⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σ' _ => ⟨_, _, (hc σ σ' σ').2.1, rfl, rfl⟩)
    (fun σ' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ' σ').2.1)
  refine .cons ⟨by k23q, by k23dv⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σ'' _ => ⟨_, _, (hc σ σ' σ'').2.2, rfl, rfl⟩)
    (fun σ'' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ' σ'').2.2)
  have h4 := fun σb => genK23_dd70_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σb
  refine .cons ⟨by k23q, by k23dv⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σ₄ _ => ⟨_, _, h4 σ₄, rfl, rfl⟩)
    (fun σ₄ e k _ _ hn => ?_)
  cases hn.symm.trans (h4 σ₄)
  have h5 := fun σ₅ => genK23_sync74_arrive_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hge σ σ' σ'' σ₄ σ₅
  refine .cons ⟨by k23q, by k23dv⟩ (fun _ h => by simp [SyncCut.half] at h) (fun σ₅ _ => ⟨_, _, h5 σ₅, rfl, rfl⟩)
    (fun σ₅ e k _ _ hn => ?_)
  cases hn.symm.trans (h5 σ₅)
  have h6 := fun σ₆ => genK23_sync74_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σ₄ σ₅ σ₆
  exact .cons ⟨by k23q, by k23dv⟩ (fun _ h => by simp [SyncCut.half] at h) (fun σ₆ _ => ⟨_, _, h6 σ₆, rfl, rfl⟩)
    (fun σ₆ e k _ _ hn => by cases hn.symm.trans (h6 σ₆); exact hk σ σ' σ'' σ₄ σ₅ σ₆)

theorem genK23_uwalk87GQM (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState) {σI : DistState}
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] (hr : r < N) (htx : tx < 128) (hN : N < 2^31) {G : DistState → Prop}
    (p : Cursor) (htodo : p.todo = (bx0 Bool.true).drop 6) (hsig : p.signals = []) (hpend : p.pending = none)
    (hterm : p.terminal = none) (hL : SegNames N E A r tx p.names) (hi : p.fixed.contains `i = Bool.false)
    (hph : p.names.lookup SyncCut.phaseName = some (.integer 2)) {tl : Trace}
    (hk : MixWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PV (genK23Launch plan env σ₀ N E C A T) N E A r tx σI G) (K23At87 N E A r tx) (.ok (q88 N E C T r tx p)) tl)
    (htl : tl.length = (k23Seg99 N r tx).length + 1 := by simp) :
    MixWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PV (genK23Launch plan env σ₀ N E C A T) N E A r tx σI G) (K23At87 N E A r tx) (.ok p) (k23Seg87 r tx ++ tl) := by
  have h1 := fun σ hσ => genK23_sync87_arrive plan env σ₀ (C := C) (T := T) hr htx hN p htodo hsig hpend hterm
    hL hi hph σ hσ
  have len : (k23Seg87 r tx ++ tl).length = (k23Seg87 r tx ++ k23Seg99 N r tx).length + 1 := by
    simp only [List.length_append]; omega
  refine .emit ⟨k23PosQ_arr (by show tl.length + 1 + 1 = (k23Seg99 N r tx).length + 1 + 1 + 1; omega) ⟨htodo, hsig, hpend, hterm, hL, hi, hph⟩, by k23dv⟩ (fun _ h => by simp [SyncCut.half] at h) (fun σ _ hσ => ⟨_, _, h1 σ (hσ len), rfl, rfl⟩)
    (fun σ e k vs _ hσ hn => ?_)
  cases hn.symm.trans (h1 σ (hσ len))
  have h2 := fun σ' => genK23_sync87_return plan env σ₀ (C := C) (A := A) (T := T) hr htx p hL σ'
  exact .cons ⟨by k23q, by k23dv⟩ (fun _ h => by simp [SyncCut.half] at h) (fun σ' _ => ⟨_, _, h2 σ', rfl, rfl⟩)
    (fun σ' e k vs _ hn => by cases hn.symm.trans (h2 σ'); exact hk)

theorem genK23_uwalk71_lt5QM (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState) {σI : DistState}
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hN : N < 2^31) (hP : K23Plan plan N C)
    {G : DistState → Prop}
    (σ σ' σ₂ σ₃ σ₄ : DistState) (x : Expr.Scalar) (z0 : Agent × Event) :
    MixWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PV (genK23Launch plan env σ₀ N E C A T) N E A r tx σI G) (K23At87 N E A r tx)
      (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄))
      (k23Sync3 N r tx ++ (k23Seg87 r tx ++ (k23Seg99 N r tx ++ [z0]))) := by
  rw [k23Sync3, if_pos hlt]
  have h1 := fun σ₅ => genK23_ld72_next plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σ₂ σ₃ σ₄ σ₅ x
  refine .cons ⟨by k23q, by k23dv⟩ (fun _ h => by simp [ld72Ev] at h) (fun σ₅ _ => ⟨_, _, h1 σ₅, rfl, rfl⟩) (fun σ₅ e k vs _ hn => ?_)
  cases hn.symm.trans (h1 σ₅)
  rcases k72_spec (q72 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅) vs
    with ⟨e, he⟩ | ⟨i, h0, h1', he⟩
  · rw [he]; exact MixWalk.stopPV (by k23q) fun σ₆ _ => genK23_next_error plan env σ₀ hr htx e σ₆
  · rw [he]
    have h2 := fun σ₆ => genK23_sync74_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₆ x h0 h1'
    refine .cons ⟨by k23q, by k23dv⟩ (fun _ h => by simp [SyncCut.half] at h) (fun σ₆ _ => ⟨_, _, h2 σ₆, rfl, rfl⟩)
      (fun σ₆ e k vs _ hn => ?_)
    cases hn.symm.trans (h2 σ₆)
    have h3 := fun σ₇ => genK23_sync74_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₇ x
    exact .cons ⟨by k23q, by k23dv⟩ (fun _ h => by simp [SyncCut.half] at h) (fun σ₇ _ => ⟨_, _, h3 σ₇, rfl, rfl⟩)
      (fun σ₇ e k vs _ hn => by
        cases hn.symm.trans (h3 σ₇)
        have hs := segNames_lt plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇
        exact genK23_uwalk87GQM plan env σ₀ hr htx hN
          (p74lt N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇) rfl rfl rfl rfl hs.1 hs.2 rfl
          (MixWalk.ofQ (genK23_uwalk99QV plan env σ₀ hr htx hP _ rfl rfl rfl rfl
            (names91_q88 (names91_lt plan σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇)) rfl [z0])))

theorem genK23_uwalk5QM (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState) {σI : DistState}
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hr : r < N) (htx : tx < 128)
    (hNE : N ≤ E) (pc : Except String Cursor)
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some pc) (z0 : Agent × Event) :
    MixWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23CellsInt N E r tx) (K23PV (genK23Launch plan env σ₀ N E C A T) N E A r tx σI (K23CellsInt N E r tx)) (K23At87 N E A r tx) pc
      (k23Own5 N E r tx ++ [z0]) := by
  have hN : N < 2^31 := by have := hS.2.1; omega
  cases pc with
  | error e => exact MixWalk.stopPV (by k23q) fun σ _ => genK23_next_error plan env σ₀ hr htx e σ
  | ok p =>
    by_cases hlt : tx < N
    · simp only [k23Own5, k23Own4, k23Own3, List.append_assoc]
      exact genK23_uwalk_lt_tlGQM plan env σ₀ (fun _ h => h) hS hr htx hlt hNE hs _
        (fun σ σ' σ₂ σ₃ σ₄ x => genK23_uwalk71_lt5QM plan env σ₀ hr htx hlt hN hP σ σ' σ₂ σ₃ σ₄ x z0)
    · simp only [k23Own5, k23Own4, k23Own3_ge (show N ≤ tx by omega), List.append_assoc]
      exact genK23_uwalk_geGQM plan env σ₀ hS hr htx (by omega) hs _ (fun σ σ' σ'' σ₄ σ₅ σ₆ =>
        genK23_uwalk87GQM plan env σ₀ hr htx hN
          (p74ge N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ'' σ₄ σ₅ σ₆) rfl rfl rfl rfl
          (segNames_ge plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ'' σ₄ σ₅ σ₆).1
          (segNames_ge plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ'' σ₄ σ₅ σ₆).2 rfl
          (MixWalk.ofQ (genK23_uwalk99QV plan env σ₀ hr htx hP _ rfl rfl rfl rfl
            (names91_q88 (names91_ge plan σ σ' σ'' σ₄ σ₅ σ₆)) rfl [z0])))

/-! ## The pre-rewrite frame is sufficient -/

def K23Before (N E : Nat) (σ : DistState) (c : Config (Except String Cursor)) : Prop :=
  ∀ r tx q, r < N → tx < 128 → K23Col N E r tx q →
    K23Pre87 N E r tx c.trace (c.pc (genAgent r 0 tx)) →
      K23Ok0 N E σ q (c.mem.cell q) ∧
      ((∃ b m, (b, Event.access .store q m) ∈ c.trace) → c.mem.cell q = k23SV N E σ q)

def K23MixRun (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState) (N E C A T : Nat)
    (σI : DistState) (c : Config (Except String Cursor)) : Prop :=
  K23Before N E σI c ∧
  (∀ r tx, r < N → tx < 128 → ∀ i < 2,
    MixLink (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23CellsInt N E r tx)
      (K23PV (genK23Launch plan env σ₀ N E C A T) N E A r tx σI (K23CellsInt N E r tx)) (K23At87 N E A r tx)
      (k23Own5 N E r tx ++ [k23Z r tx i]) c) ∧
  ∀ r tx h t k, r < N → tx < 128 → c.pc (genAgent r 0 tx) = some (.waiting h t k) →
    ∀ x ∈ h :: t, ∀ q ∈ x.event.writeCells, ¬ NotCol q →
      x.data = .store (k23SV N E σI q) ∧ ∃ m, x.event = .access .store q m

/-- Isolation needed from the rest of the launch. Other CTAs need not
satisfy roster discipline here. Only bumps to this rendezvous matter. -/
def K23Only0 (tr : Trace) : Prop :=
  ∀ x ∈ tr, ∀ b, x.2.bump? = some b → b.counter = BlocksCut.counter 0 → cta0Agent x.1 = Bool.true

theorem K23Only0.of_prefix {tr tr' : Trace} (h : K23Only0 tr') (p : tr <+: tr') : K23Only0 tr :=
  fun x hx => h x (by obtain ⟨s, rfl⟩ := p; exact List.mem_append_left _ hx)

/-- In the standard environment, the former whole-trace discipline premise
implies rendezvous isolation. -/
theorem K23Only0.of_disc (plan : Ops.FillPlan) (e : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} {tr : Trace}
    (d : RosterDiscipline (genK23Launch plan (k23EnvG N e) σ₀ N E C A T) tr) :
    K23Only0 tr := by
  intro x hx b hb hc
  obtain ⟨p, s, he⟩ := List.append_of_mem hx
  have barrier : (BlocksCut.counter 0).IsBarrier := by simp [BlocksCut.counter, Counter.IsBarrier]
  obtain ⟨ms, -, ro, -, -, hm, -⟩ := (d p x s he _ barrier).1 b hb hc
  change some (k23L0G N) = some ms at ro
  cases ro
  obtain ⟨r, tx, _, _, he⟩ := k23L0G_mem hm
  rw [he]; rfl

theorem K23Only0.count (init : Counter → Nat) {tr : Trace} (h : K23Only0 tr) :
    Counter.value init (tr.filter fun y => cta0Agent y.1) (BlocksCut.counter 0) =
      Counter.value init tr (BlocksCut.counter 0) := by
  unfold Counter.value
  generalize init (BlocksCut.counter 0) = n
  induction tr generalizing n with
  | nil => rfl
  | cons x tr ih =>
    have htail : K23Only0 tr := fun y hy => h y (List.mem_cons_of_mem _ hy)
    rw [List.filter_cons]
    split
    · rw [List.foldl_cons, List.foldl_cons]
      exact ih htail _
    · rename_i hno
      rw [List.foldl_cons, ih htail]
      cases he : x.2.bump? with
      | none => rfl
      | some b =>
        have hne : b.counter ≠ BlocksCut.counter 0 := fun hc => hno (h x (by simp) b he hc)
        simp only [if_neg hne]

/-- Projecting to CTA 0 preserves successful waits on this counter. -/
theorem K23Only0.held {P : Type} {l : Launch P} {f : Config P}
    (h : K23Only0 f.trace)
    (wait : ∀ pre a cmp n m post, f.trace = pre ++ (a, .wait (BlocksCut.counter 0) cmp n m) :: post →
      cmp.holds (Counter.value l.initialCount pre (BlocksCut.counter 0)) n) :
    ∀ pre a cmp n m post, (f.trace.filter fun y => cta0Agent y.1) =
      pre ++ (a, .wait (BlocksCut.counter 0) cmp n m) :: post →
      cmp.holds (Counter.value l.initialCount pre (BlocksCut.counter 0)) n := by
  intro pre a cmp n m post he
  obtain ⟨p, s', ep, hp, hs⟩ := List.filter_eq_append_iff.1 he
  obtain ⟨q, t, eq, hq, -, -⟩ := List.filter_eq_cons_iff.1 hs
  have et : f.trace = (p ++ q) ++ (a, .wait (BlocksCut.counter 0) cmp n m) :: t := by
    rw [ep, eq, List.append_assoc]
  have hfiltered : (p ++ q).filter (fun y => cta0Agent y.1) = pre := by
    rw [List.filter_append, hp, List.filter_eq_nil_iff.2 hq, List.append_nil]
  have hpq : p ++ q <+: f.trace := by rw [et]; exact List.prefix_append _ _
  rw [← hfiltered, (h.of_prefix hpq).count]
  exact wait _ _ _ _ _ _ et

theorem MixLink.comparable {P : Type} {l : Launch P} {a : Agent}
    {G : DistState → Prop} {Q : Trace → P → Prop} {R : Trace → DistState → Prop}
    {tr : Trace} {c : Config P} (h : MixLink l a G Q R tr c) :
    ownOf a c.trace <+: tr ∨ tr <+: ownOf a c.trace := by
  rcases h.2.2 with hp | ⟨done, y, rest, he, ho, -⟩
  · exact .inr hp
  · rw [ho, he]; exact .inl (List.prefix_append _ _)

def K23OwnBound (N E : Nat) (tr : Trace) : Prop :=
  ∀ r tx, r < N → tx < 128 → ownOf (genAgent r 0 tx) tr <+: k23Own5 N E r tx

/-- Extract every CTA 0 thread's trace bound without an unguarded walk. -/
theorem K23MixRun.bound {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ₀ : DistState}
    {N E C A T : Nat} {σ : DistState} {c : Config (Except String Cursor)}
    (j : K23MixRun plan env σ₀ N E C A T σ c) : K23OwnBound N E c.trace :=
  fun r tx hr htx => prefix_of_ext (by simp [k23Z, ld72Ev])
    (j.2.1 r tx hr htx 0 (by norm_num)).comparable (j.2.1 r tx hr htx 1 (by norm_num)).comparable

theorem genK23_roster_of_bound (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T))
    {σ : DistState} {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (own : K23OwnBound N E f.trace) :
    RosterDiscipline (genK23Launch plan env σ₀ N E C A T) (f.trace.filter fun y => cta0Agent y.1) := by
  apply RosterDiscipline.of_actors
  intro a
  have hff : (f.trace.filter fun y => cta0Agent y.1).filter (fun y => decide (y.1 = a)) =
      if cta0Agent a then ownOf a f.trace else [] := by
    rw [List.filter_filter]
    split
    · exact List.filter_congr (fun y _ => by by_cases e : y.1 = a <;> simp_all)
    · exact List.filter_eq_nil_iff.2 (fun y _ => by by_cases e : y.1 = a <;> simp_all)
  rw [hff]
  cases hs : (genK23Launch plan env σ₀ N E C A T).start a with
  | none =>
    have := (Run.k23_ownWalk (G := fun _ => True) (tr := []) (genK23_threads plan env σ₀ N E C A T)
      (fun pc h => by rw [hs] at h; cases h) (fun _ _ _ => trivial) run).2 hs
    split
    · rw [this]; exact RosterDiscipline.of_quiet (by simp)
    · exact RosterDiscipline.of_quiet (by simp)
  | some pc =>
    obtain ⟨r, bx, tx, hr, -, htx, rfl⟩ := genK23_start_some hs
    cases bx with
    | zero =>
      have e : cta0Agent (genAgent r 0 tx) = Bool.true := rfl
      rw [if_pos e]
      exact (k23Own5_disc hr htx hro).of_prefix
        (own r tx hr htx)
    | succ b =>
      have e : cta0Agent (genAgent r (b + 1) tx) = Bool.false := rfl
      rw [if_neg (by simp [e])]
      exact RosterDiscipline.of_quiet (by simp)

/-- DD:70 order from the current bound and counter isolation alone. -/
theorem genK23_order70_of_bound (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T))
    {σ : DistState} {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (only0 : K23Only0 f.trace) (own : K23OwnBound N E f.trace)
    {r tx : Nat} (hr : r < N) {pre post : Trace}
    (tr : f.trace = pre ++ (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3) :: post) :
    ∀ j t, j < N → t < 128 → ∀ y ∈ k23Mid N E j t, y ∈ pre := by
  have hd := genK23_roster_of_bound plan env σ₀ hro run own
  have hp : K23OwnBound N E (f.trace.filter fun y => cta0Agent y.1) := by
    intro j t hj ht
    have he : ownOf (genAgent j 0 t) (f.trace.filter fun y => cta0Agent y.1) =
        ownOf (genAgent j 0 t) f.trace := by
      rw [ownOf, List.filter_filter]
      apply List.filter_congr
      intro x _
      by_cases hx : x.1 = genAgent j 0 t
      · simp only [hx]; rfl
      · simp [hx]
    rw [he]; exact own j t hj ht
  have hf : (f.trace.filter fun y => cta0Agent y.1) = (pre.filter fun y => cta0Agent y.1) ++
      (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3) :: (post.filter fun y => cta0Agent y.1) := by
    rw [tr, List.filter_append, List.filter_cons_of_pos (by rfl)]
  have hm := k23_order70 hro hd (K23Only0.held (l := genK23Launch plan env σ₀ N E C A T) (f := f) only0
    (fun _ _ _ _ _ _ e => Run.waits_held run e (by intro p h; simp [BlocksCut.counter] at h))) hp hr hf
  exact fun j t hj ht y hy => (List.mem_filter.1 (hm j t hj ht y hy)).1

/-- Derive the stored cells without a post-rewrite range premise. -/
theorem genK23_forced (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat}
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hB : K23Before N E σ f)
    (hiso : K23Only0 f.trace) (own : K23OwnBound N E f.trace)
    {r tx : Nat} (hr : r < N) {pre post : Trace}
    (tr : f.trace = pre ++ (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3) :: post)
    {r' tx' : Nat} (hr' : r' < N) (htx' : tx' < 128)
    (hpre : K23Pre87 N E r' tx' f.trace (f.pc (genAgent r' 0 tx'))) :
    K23Forced N E r' tx' σ f.mem := by
  have hmid := genK23_order70_of_bound plan env σ₀ hro run hiso own hr tr
  have inTr : ∀ y, y ∈ pre → y ∈ f.trace := fun y hy => by rw [tr]; exact List.mem_append_left _ hy
  have hF : K23StF N E σ f := fun a b q ha hb hc hs hp => (hB a b q ha hb hc hp).2 hs
  refine ⟨fun hlt h128 j hj => ?_, fun e j hj => ?_⟩
  · refine hF r' tx' _ hr' htx' (.inr ⟨hlt, j, hj, rfl⟩)
      ⟨genAgent j 0 r', .plain, inTr _ (hmid j r' hj h128 _ ?_)⟩ hpre
    rw [k23Mid, if_pos (by omega)]
    exact List.mem_cons_of_mem _ (List.mem_append_left _ (List.mem_map.2 ⟨tx', List.mem_range.2 hlt, rfl⟩))
  · rw [e] at hpre htx' ⊢
    refine hF r' r' _ hr' htx' (.inl ⟨hr', j, hj, rfl⟩)
      ⟨genAgent j 0 r', .plain, inTr _ (hmid j r' hj htx' _ ?_)⟩ hpre
    rw [k23Mid, if_pos hr']
    exact List.mem_cons_self ..

/-- At the designated suffix, the earlier DD:70 return is in the actual
trace. Counter isolation gives the stores, and the frame preserves them. -/
theorem genK23_guard (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat}
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hmix : K23PostMix N E A σ)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hiso : K23Only0 f.trace) (own : K23OwnBound N E f.trace)
    (hB : K23Before N E σ f)
    {r tx : Nat} (hr : r < N) (htx : tx < 128)
    {z : Agent × Event} {pc : Except String Cursor} {rest : Trace}
    (atPC : f.pc (genAgent r 0 tx) = some (.ready pc))
    (ed : k23Own5 N E r tx ++ [z] = ownOf (genAgent r 0 tx) f.trace ++ rest) :
    K23At87 N E A r tx rest f.mem := by
  intro len
  have hl := congrArg List.length ed
  have hown : (ownOf (genAgent r 0 tx) f.trace).length = (k23Own3 N E r tx).length := by
    simp only [k23Own5, k23Own4, List.length_append, List.length_cons, List.length_nil] at hl len
    omega
  have hp : K23Pre87 N E r tx f.trace (f.pc (genAgent r 0 tx)) :=
    .inr ⟨hown, fun h t k e => by rw [atPC] at e; cases e⟩
  have heq : ownOf (genAgent r 0 tx) f.trace = k23Own3 N E r tx := by
    have h1 : ownOf (genAgent r 0 tx) f.trace <+: k23Own5 N E r tx ++ [z] := ⟨rest, ed.symm⟩
    have h2 : k23Own3 N E r tx <+: k23Own5 N E r tx ++ [z] :=
      ⟨k23Seg87 r tx ++ (k23Seg99 N r tx ++ [z]), by simp only [k23Own5, k23Own4, List.append_assoc]⟩
    exact (List.prefix_of_prefix_length_le h1 h2 hown.le).eq_of_length hown
  have h70 : (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3) ∈ ownOf (genAgent r 0 tx) f.trace := by
    rw [heq]; simp [k23Own3, k23Own]
  obtain ⟨pre, post, tr⟩ := List.append_of_mem (List.mem_filter.1 h70).1
  exact hmix r tx f.mem hr htx (fun q hq => (hB r tx q hr htx hq hp).1)
    (genK23_forced plan env σ₀ hro run hB hiso own hr tr hr htx hp)

theorem k23CellsInt_of_tokens {N E : Nat} {σI m : DistState}
    (hin : ∀ r tx, r < N → tx < 128 → K23NTIn N E r tx σI) (hT : K23NTEq σI m)
    {r tx : Nat} (hr : r < N) (htx : tx < 128) :
    K23CellsInt N E r tx m := by
  have hn : ∀ (n : String) (o : Nat), n = "num_tokens_per_rank" ∨ n = "num_tokens_per_expert" →
      m.cell ⟨.global r, ⟨n⟩, o⟩ = σI.cell ⟨.global r, ⟨n⟩, o⟩ := fun n o h =>
    hT _ (by rintro (h' | h'); exact h' r rfl; rcases h with rfl | rfl <;> simp [k23NT] at h')
  intro hlt
  refine ⟨?_, fun v hv => ?_⟩
  · obtain ⟨z, hz⟩ := (hin r tx hr htx).1 hlt
    exact ⟨z, by rw [hn _ _ (.inl rfl)]; exact hz⟩
  · obtain ⟨z, hz, hw⟩ := (hin r tx hr htx).2 v hv hlt
    exact ⟨z, by rw [hn _ _ (.inr rfl)]; exact hz, hw⟩

theorem genK23_mix_step (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) {σ : DistState}
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T))
    (hmix : K23PostMix N E A σ)
    (hin : ∀ r tx, r < N → tx < 128 → K23NTIn N E r tx σ)
    (hrest : K23RestCol (genK23Launch plan env σ₀ N E C A T))
    (hrestG : K23RestColG (genK23Launch plan env σ₀ N E C A T))
    {xs : Schedule} {s t : Config (Except String Cursor)} {ch : Choice}
    (r0 : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s)
    (st : step (genK23Launch plan env σ₀ N E C A T) s ch t)
    (hiso : K23Only0 s.trace)
    (hJ : K23MixRun plan env σ₀ N E C A T σ s) : K23MixRun plan env σ₀ N E C A T σ t := by
  have hN : N < int32Limit := by have := hS.2.1; unfold int32Limit; omega
  have bound := hJ.bound
  obtain ⟨hIs, hL, hD⟩ := hJ
  have hNT : K23NTEq σ s.mem := fun q hq => genK23_nt_frameS plan env σ₀ hN r0 hq
  have hG : ∀ r tx, r < N → tx < 128 → K23CellsInt N E r tx s.mem :=
    fun r tx hr htx => k23CellsInt_of_tokens hin hNT hr htx
  have hguard := @genK23_guard plan env σ₀ N E C A T hro σ hmix xs s r0 hiso bound hIs
  have hR := run_reach r0
  refine ⟨?_, fun r tx hr htx i hi =>
    (hL r tx hr htx i hi).step (genK23_threads plan env σ₀ N E C A T) (hG r tx hr htx)
      (fun _ _ _ hat he => hguard hr htx hat he) st, ?_⟩
  · intro r tx q hr htx hc hp
    obtain ⟨hok, hstored⟩ := hIs r tx q hr htx hc (k23Pre87_back plan env σ₀ hN r0 st hp)
    cases st with
    | @segment a pc seg mem atPC code owner access success =>
      subst code
      have htr : ∀ (m : DistState) (o : Occurrence), o.event? = none →
          Machine.trace ⟨m, s.history ++ [o], s.pending⟩ = s.trace := fun m o ho => by
        simp [Machine.trace, List.filterMap_append, ho]
      by_cases hq : q ∈ (((genK23Launch plan env σ₀ N E C A T).program a).segment pc).writes s.mem
      · have hreach := hR.1 a _ atPC
        obtain ⟨pc0, hs⟩ := pcReach_started hreach
        obtain ⟨r', bx, tx', hr', hbx, htx', rfl⟩ := genK23_start_some hs
        cases pc with
        | error e =>
          rw [genK23_program plan env σ₀ hr' hbx htx'] at hq
          simp [Unroll.program] at hq
        | ok p =>
          have hb : bx = 0 := by
            by_contra hb
            exact k23Col_not_notCol hc (hrest r' bx tx' (.ok p) (by omega) hreach s.mem q hq)
          subst hb
          obtain ⟨e1, e2, -, -, -⟩ := genK23_ready_colOwnerZ plan env σ₀ hN hr' hbx htx' hreach (.inl rfl) s.mem hq hc
          subst e1 e2
          obtain ⟨y₂, done, y, rest, ed, eo, w⟩ := mixLink_ready (by simp [k23Z, ld72Ev])
            (hL r' tx' hr' htx' 0 (by norm_num)) (hL r' tx' hr' htx' 1 (by norm_num)) atPC
          rcases w.head.1 hreach with hno | ⟨hlen, p', e, harr⟩
          · exact absurd (hno s.mem q hq) (k23Col_not_notCol hc)
          cases e
          have hown : (ownOf (genAgent r' 0 tx') s.trace).length = (k23Own3 N E r' tx').length := by
            have hl := congrArg List.length ed
            have h87 : (k23Seg87 r' tx').length = 2 := rfl
            rw [eo]
            simp only [k23Own5, k23Own4, List.length_append, List.length_cons, List.length_nil, h87] at hl hlen ⊢
            omega
          obtain ⟨h1, h2, h3, h4, h5, h6, h7⟩ := harr
          have hn := genK23_sync87_arrive plan env σ₀ (C := C) (T := T) hr' htx' (by have := hS.2.1; omega)
            p h1 h2 h3 h4 h5 h6 h7 s.mem (hguard hr' htx' (z := y₂) (rest := y :: rest) atPC (by rw [eo]; exact ed) hlen)
          exfalso
          change K23Pre87 N E r' tx' (Machine.trace ⟨mem, _, s.pending⟩) _ at hp
          rw [htr _ _ rfl] at hp
          rcases hp with hl | ⟨-, h⟩
          · omega
          · refine h ⟨genAgent r' 0 tx', SyncCut.half ⟨r', [0]⟩ 128 2, .noValue⟩ [] (fun _ => .ok (q87 N E C T r' tx' p)) ?_ rfl
            show Function.update s.pc (genAgent r' 0 tx') _ (genAgent r' 0 tx') = _
            rw [Function.update_self, hn]; rfl
      · have e := (genK23_footReach_all plan env σ₀ N E C A T _ _ (hR.1 _ _ atPC)).frame _ _ success q hq
        refine ⟨by change K23Ok0 N E σ q (mem.cell q); rw [e]; exact hok, fun hst => ?_⟩
        change ∃ b m, (b, Event.access .store q m) ∈ Machine.trace ⟨mem, _, s.pending⟩ at hst
        rw [htr _ _ rfl] at hst
        change mem.cell q = _
        rw [e]
        exact hstored hst
    | @fire b h tl k final values atPC owned events =>
      obtain ⟨pc0, hs⟩ := pcReach_started (hR.1 _ _ atPC)
      obtain ⟨r', bx, tx', hr', hbx, htx', rfl⟩ := genK23_start_some hs
      have hdat : ∀ x ∈ h :: tl, q ∈ x.event.writeCells →
          (∃ m, x.event = .access .store q m) ∧ x.data = .store (k23SV N E σ q) := fun x hx hw => by
        by_cases hb : bx = 0
        · subst hb
          obtain ⟨d1, d2⟩ := hD r' tx' h tl k hr' htx' atPC x hx q hw (k23Col_not_notCol hc)
          exact ⟨d2, d1⟩
        · exact absurd (hrestG r' bx tx' h tl k (by omega) (hR.1 _ _ atPC) x hx q hw) (k23Col_not_notCol hc)
      by_cases hw : ∃ x ∈ h :: tl, q ∈ x.event.writeCells
      · have he := k23_fireGroup_colW (sv := k23SV N E σ) events hdat hw
        exact ⟨.inr he, fun _ => he⟩
      · push Not at hw
        refine ⟨by change K23Ok0 N E σ q (final.mem.cell q); rw [events.cell_frame hw]; exact hok, fun hst => ?_⟩
        change final.mem.cell q = _
        rw [events.cell_frame hw]
        apply hstored
        obtain ⟨b', m, hm⟩ := hst
        obtain ⟨hh, -⟩ := FireGroup.k23Shape events
        have htr : Machine.trace final = s.trace ++ (h :: tl).map (fun x => (x.actor, x.event)) := by
          rw [Machine.trace, hh, List.filterMap_append]
          simp [Machine.trace, Occurrence.event?, List.filterMap_map]
        change (b', _) ∈ Machine.trace final at hm
        rw [htr] at hm
        rcases List.mem_append.1 hm with hm | hm
        · exact ⟨b', m, hm⟩
        · obtain ⟨x, hx, ex⟩ := List.mem_map.1 hm
          exact absurd (by rw [(Prod.mk.inj ex).2]; simp [Event.writeCells]) (hw x hx)
    | deliver outstanding =>
      rw [genK23_pending_nil plan env σ₀ (genK23_grpNT plan env σ₀ hN) r0] at outstanding; simp at outstanding
  · cases st with
    | @segment a pc seg mem atPC code owner access success =>
      intro r tx h' t' k hr htx hpc
      by_cases ea : genAgent r 0 tx = a
      · subst ea
        change Function.update s.pc (genAgent r 0 tx) _ (genAgent r 0 tx) = _ at hpc
        rw [Function.update_self] at hpc
        obtain ⟨y₂, done, y, rest, ed, eo, w⟩ := mixLink_ready (by simp [k23Z, ld72Ev]) (hL r tx hr htx 0 (by norm_num))
          (hL r tx hr htx 1 (by norm_num)) atPC
        cases w with
        | emit hq _ hh _ =>
          obtain ⟨e, k0, hn, -, hy⟩ := hh s.mem (hG r tx hr htx) (hguard hr htx (z := y₂) (rest := y :: rest) atPC (by rw [eo]; exact ed))
          rw [hn] at hpc
          cases hpc
          intro x hx q hw hc
          rcases List.mem_singleton.1 hx with rfl
          exact hq.2 q (by rw [← hy]; exact hw) hc s.mem (hG r tx hr htx) hNT _ _ hn
        | stop _ hf =>
          rw [hf s.mem (hG r tx hr htx)] at hpc; cases hpc
      · change Function.update s.pc a _ (genAgent r 0 tx) = _ at hpc
        rw [Function.update_of_ne ea] at hpc
        exact hD r tx h' t' k hr htx hpc
    | @fire b h tl k final values atPC owned events =>
      intro r tx h' t' k' hr htx hpc
      by_cases ea : genAgent r 0 tx = b
      · subst ea
        change Function.update s.pc (genAgent r 0 tx) _ (genAgent r 0 tx) = _ at hpc
        rw [Function.update_self] at hpc; cases hpc
      · change Function.update s.pc b _ (genAgent r 0 tx) = _ at hpc
        rw [Function.update_of_ne ea] at hpc
        exact hD r tx h' t' k' hr htx hpc
    | deliver outstanding =>
      rw [genK23_pending_nil plan env σ₀ (genK23_grpNT plan env σ₀ hN) r0] at outstanding; simp at outstanding

/-- Every run with an isolated rendezvous carries the pre-rewrite frame and both guarded links.
No requirement on the value of a rewritten column is carried in the invariant. -/
theorem genK23_mixRun (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T))
    {σ : DistState} (hmix : K23PostMix N E A σ) (hin : ∀ r tx, r < N → tx < 128 → K23NTIn N E r tx σ)
    (hrest : K23RestCol (genK23Launch plan env σ₀ N E C A T))
    (hrestG : K23RestColG (genK23Launch plan env σ₀ N E C A T)) :
    ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      K23Only0 c.trace →
      K23MixRun plan env σ₀ N E C A T σ c := by
  haveI : Fact (N < int32Limit) := ⟨by have := hS.2.1; unfold int32Limit; omega⟩
  have H : ∀ {s ys f}, Run (genK23Launch plan env σ₀ N E C A T) s ys f → ∀ xs,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s →
      K23MixRun plan env σ₀ N E C A T σ s →
      K23Only0 f.trace →
      K23MixRun plan env σ₀ N E C A T σ f := by
    intro s ys f run
    induction run with
    | nil => exact fun _ _ h _ => h
    | @cons s t f ch cs st tail ih =>
      intro xs r0 h0 hiso
      have pf : s.trace <+: f.trace := by
        obtain ⟨ext, he⟩ := (Run.cons st tail).history_ext
        unfold Machine.trace
        rw [he, List.filterMap_append]
        exact List.prefix_append _ _
      exact ih (xs ++ [_]) (k23Run_snoc r0 st)
        (genK23_mix_step plan env σ₀ hS hro hmix hin hrest hrestG r0 st (hiso.of_prefix pf) h0) hiso
  intro sched c run
  refine H run [] (.nil _) ⟨fun r tx q _ _ _ _ => ⟨.inl rfl, ?_⟩, fun r tx hr htx i _ =>
    MixLink.init σ (fun pc hs => genK23_uwalk5QM plan env σ₀ hS hP hr htx hNE pc hs _), ?_⟩
  · rintro ⟨b, m, hm⟩
    change (_, _) ∈ ([] : Trace) at hm
    cases hm
  · intro r tx h t k _ _ hpc
    simp [Launch.initial] at hpc

/-- The DD:70 frame of `genK23_order70_postStoreG` and the integer sums it
supports for any CTA 0 reader still before its own rewrite. The linear range
bound suffices. Whole-trace roster discipline implies the counter premise
via `K23Only0.of_disc`. See `MixWitness.k23_dd70_fires` for the generated
two-rank prefix, including the return. -/
theorem genK23_postStore_mix (plan : Ops.FillPlan) (e : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    {σ : DistState} (hR : K23PostRange N E A B σ)
    (hrest : K23RestCol (genK23Launch plan (k23EnvG N e) σ₀ N E C A T))
    (hrestG : K23RestColG (genK23Launch plan (k23EnvG N e) σ₀ N E C A T))
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan (k23EnvG N e) σ₀ N E C A T)
      ((genK23Launch plan (k23EnvG N e) σ₀ N E C A T).initial σ) sched f)
    (hiso : K23Only0 f.trace)
    {r tx : Nat} (hr : r < N) {pre post : Trace}
    (tr : f.trace = pre ++ (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3) :: post)
    {r' tx' : Nat} (hr' : r' < N) (htx' : tx' < 128)
    (hpre : K23Pre87 N E r' tx' f.trace (f.pc (genAgent r' 0 tx'))) :
    K23Forced N E r' tx' σ f.mem ∧ K23SumsInt N E A r' tx' f.mem := by
  have hro := k23_rosterG_sat plan e σ₀ N E C A T
  have hj := genK23_mixRun plan _ σ₀ hS hP hNE hro hR.mix (fun _ _ h _ => hR.tokens h)
    hrest hrestG _ _ run hiso
  have hf := genK23_forced plan _ σ₀ hro run hj.1 hiso hj.bound hr tr hr' htx' hpre
  exact ⟨hf, hR.mix r' tx' f.mem hr' htx' (fun q hq => (hj.1 r' tx' q hr' htx' hq hpre).1) hf⟩

/-- The same unrolled walk supplies both the next event and the local
effect. Emitting an event rules out failure of the local segment. -/
theorem k23_segment_runs {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} {p : Cursor} {σ : DistState}
    (h : (Unroll.program ctx layout lib).next (.ok p) σ ≠ .finish) :
    ∃ m, ((Unroll.program ctx layout lib).segment (.ok p)).run σ = some m := by
  change ((Unroll.walk ctx layout p lib).run (p.frame σ) >>= fun fr =>
    Unroll.cutIn ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish ≠ .finish at h
  change ∃ m, (Prod.fst <$> (Unroll.walk ctx layout p lib).run (p.frame σ)).toOption.map
    (·.memory) = some m
  cases hw : (Unroll.walk ctx layout p lib).run (p.frame σ) with
  | error err => rw [hw] at h; exact (h rfl).elim
  | ok fr => exact ⟨fr.1.memory, rfl⟩

theorem genK23_rewrite_runs (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hN : N < 2^31)
    {σ : DistState} {p : Cursor} (harr : K23ArrHyp N E A r tx p)
    (hsum : K23SumsInt N E A r tx σ) :
    ∃ m, (((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).segment (.ok p)).run σ = some m := by
  obtain ⟨h1, h2, h3, h4, h5, h6, h7⟩ := harr
  have hn := genK23_sync87_arrive plan env σ₀ (C := C) (T := T) hr htx hN p
    h1 h2 h3 h4 h5 h6 h7 σ hsum
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx] at hn ⊢
  apply k23_segment_runs
  rw [hn]
  intro he; cases he

/-- Applying the invariant at a real ready segment which writes a column:
DD:70 order and the input contract certify readable inputs. DD:75 computes the inclusive prefixes
of its input. The rank column is only forced on the diagonal. We prove segment
success at this PC. We do not prove that the PC is reached. -/
theorem genK23_mix_rewrite (plan : Ops.FillPlan) (e : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    {σ : DistState} (hmix : K23PostMix N E A σ)
    (hin : ∀ r tx, r < N → tx < 128 → K23NTIn N E r tx σ)
    (hrest : K23RestCol (genK23Launch plan (k23EnvG N e) σ₀ N E C A T))
    (hrestG : K23RestColG (genK23Launch plan (k23EnvG N e) σ₀ N E C A T))
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan (k23EnvG N e) σ₀ N E C A T)
      ((genK23Launch plan (k23EnvG N e) σ₀ N E C A T).initial σ) sched f)
    (hiso : K23Only0 f.trace)
    {r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N)
    {p : Cursor} (hpc : f.pc (genAgent r 0 tx) = some (.ready (.ok p)))
    {q : Addr} (hc : K23Col N E r tx q)
    (hw : q ∈ (((genK23Launch plan (k23EnvG N e) σ₀ N E C A T).program (genAgent r 0 tx)).segment (.ok p)).writes f.mem) :
    K23SumsInt N E A r tx f.mem ∧ ∃ (m : DistState) (z : Nat → Int),
      (((genK23Launch plan (k23EnvG N e) σ₀ N E C A T).program (genAgent r 0 tx)).segment (.ok p)).run f.mem = some m ∧
      (∀ j < N, (f.mem.cell (prbAddr N r tx j)).readAs .int = some (z j)) ∧
      (∀ k ≤ N, In32 (psum (fun j => nw (z j)) k)) ∧ Inv73 N r tx z m (N - 1) := by
  have hro := k23_rosterG_sat plan e σ₀ N E C A T
  have hj := genK23_mixRun plan _ σ₀ hS hP hNE hro hmix hin hrest hrestG _ _ run hiso
  obtain ⟨y₂, done, y, rest, ed, eo, w⟩ := mixLink_ready (by simp [k23Z, ld72Ev])
    (hj.2.1 r tx hr htx 0 (by norm_num)) (hj.2.1 r tx hr htx 1 (by norm_num)) hpc
  rcases w.head.1 ((run_reach run).1 _ _ hpc) with hno | ⟨hlen, p', he, harr⟩
  · exact absurd (hno f.mem q hw) (k23Col_not_notCol hc)
  cases he
  have hsum := genK23_guard plan _ σ₀ hro hmix run hiso hj.bound hj.1 hr htx
    (z := y₂) (rest := y :: rest) hpc (by rw [eo]; exact ed) hlen
  obtain ⟨z, hz, hsums⟩ := hsum.1 hlt
  have hN : N < 2^31 := by have := hS.2.1; omega
  obtain ⟨m, hs⟩ := genK23_rewrite_runs plan (k23EnvG N e) σ₀ (C := C) (T := T) hr htx hN harr hsum
  exact ⟨hsum, m, z, hs, hz, hsums, genK23_seg75_val plan (k23EnvG N e) σ₀ hr htx hlt hN harr hz hsums hsum hs⟩

/-! ## Strictness checks on a nonzero two-rank input -/

/-- Ordinary integer ones, with a mismatched dtype in the expert scratch.
DD:68 must overwrite the scratch before DD:80 uses it. -/
noncomputable def k23OldExpert : DistState :=
  { oneMem with cell := fun q =>
    if q.region = ⟨"per_expert_buffer"⟩ then .real 0 else oneMem.cell q }

theorem k23_oldExpert_range : K23PostRange 2 2 1 1 k23OldExpert := by
  have hb : ∀ q : Addr, q.region ≠ ⟨"per_expert_buffer"⟩ →
      ∃ v, (k23OldExpert.cell q).readAs .int = some v ∧ -(1 : Int) ≤ nw v ∧ nw v ≤ 1 := by
    intro q hq
    refine ⟨1, by simp [k23OldExpert, hq, oneMem], by decide, by decide⟩
  refine ⟨fun r tx q hr _ _ hu => hb q ?_, fun q hq => hb q ?_, by decide, by decide⟩
  · rcases hu with ⟨-, j, -, rfl⟩ | ⟨h, -⟩
    · simp [prbAddr]
    · omega
  · exact fun he => hq (.inr (by simp [k23NT, he]))

/-- This input satisfies both new input premises. Even the unchanged
input mix alone refutes the old universal premise. -/
theorem k23_strict_postMix :
    (∀ r tx, r < 2 → tx < 128 → K23NTIn 2 2 r tx k23OldExpert) ∧
    K23PostMix 2 2 1 k23OldExpert ∧
    ¬ K23MixIn 2 2 1 0 0 (k23SV 2 2 k23OldExpert) k23OldExpert := by
  refine ⟨fun _ _ hr _ => k23_oldExpert_range.tokens hr, k23_oldExpert_range.mix, ?_⟩
  · intro h
    obtain ⟨w, hw, -⟩ := (h k23OldExpert (fun _ _ => .inl rfl)).2 (by decide)
    have he := hw 0 (by decide)
    change none = some (w 0) at he
    cases he

/-- The new condition is inhabited on the exact post-store column of ones. -/
theorem k23_expert_overwritten :
    K23ColPre 2 2 0 0 k23OldExpert oneMem ∧ K23Forced 2 2 0 0 k23OldExpert oneMem := by
  refine ⟨fun q hq => ?_, fun _ _ j _ => ?_, fun _ j _ => ?_⟩
  · rcases hq with ⟨-, j, -, rfl⟩ | ⟨-, j, -, rfl⟩
    · exact .inl rfl
    · exact .inr (k23N2_oneRange.2 (pebAddr 2 2 0 0 j)).symm
  · exact (k23N2_oneRange.2 (pebAddr 2 2 0 0 j)).symm
  · exact (k23N2_oneRange.2 (prbAddr 2 0 0 j)).symm

/-- An actual unrolled segment, starting at the patched 74 return cursor.
The two input rows each hold 1. The rewritten second element must be 2.
This checks the segment directly, without postulating a schedule. -/
theorem k23_two_rank_segment (e : Dist.Launch Unit) :
    let p := p74lt 2 2 1 1 1 0 0 (genLib k23N2Plan 2 2 1 1 0 0 0)
      oneMem oneMem oneMem oneMem (.integer 1) oneMem oneMem oneMem
    ∃ m, (((genK23Launch k23N2Plan (k23EnvG 2 e) oneMem 2 2 1 1 1).program (genAgent 0 0 0)).segment
        (.ok p)).run oneMem = some m ∧
      ∃ v, (m.cell (prbAddr 2 0 0 1)).readAs .int = some v ∧ nw v = 2 ∧ nw v ≠ 1 := by
  intro p
  obtain ⟨hc, hf⟩ := k23_expert_overwritten
  have hsum := k23_strict_postMix.2.1 0 0 oneMem (by decide) (by decide) hc hf
  have ha : K23ArrHyp 2 2 1 0 0 p := by
    have hg := segNames_lt k23N2Plan (N := 2) (E := 2) (C := 1) (A := 1) (T := 1) (r := 0) (tx := 0)
      oneMem oneMem oneMem oneMem (.integer 1) oneMem oneMem oneMem
    exact ⟨rfl, rfl, rfl, rfl, hg.1, hg.2, rfl⟩
  obtain ⟨m, hm⟩ := genK23_rewrite_runs k23N2Plan (k23EnvG 2 e) oneMem (C := 1) (T := 1)
    (by decide) (by decide) (by decide) ha hsum
  obtain ⟨z, hz, hs⟩ := hsum.1 (by decide)
  have h0 := hz 0 (by decide)
  have h1 := hz 1 (by decide)
  simp [oneMem] at h0 h1
  obtain ⟨v, hv, he⟩ := genK23_seg75_val k23N2Plan (k23EnvG 2 e) oneMem (by decide) (by decide)
    (by decide) (by decide) ha hz hs hsum hm 1 (by decide)
  have htwo : nw v = 2 := by rw [he, if_pos (by decide), psum, psum, psum, ← h0, ← h1]; decide
  exact ⟨m, hm, v, hv, htwo, by omega⟩

/-- An all-int example distinguishing the two sum requirements. Here DD:75
can sum the original column (1e9, 1e9), but a *second* prefix sum over
the resulting (1e9, 2e9) would overflow. -/
def k23Large : DistState := {oneMem with cell := fun _ => .of .int (1000000000 : Int)}

theorem k23_large_range : K23PostRange 2 2 1 1000000000 k23Large := by
  have h : ∀ q : Addr, ∃ v, (k23Large.cell q).readAs .int = some v ∧
      -(1000000000 : Int) ≤ nw v ∧ nw v ≤ 1000000000 :=
    fun _ => ⟨1000000000, rfl, by decide, by decide⟩
  exact ⟨fun _ _ q _ _ _ _ => h q, fun q _ => h q, by decide, by decide⟩

/-- The formerly required post-rewrite sum fails at the memory left by
a real segment. This local segment test does not establish reachability. -/
theorem k23_second_sum_refused (e : Dist.Launch Unit) :
    let p := p74lt 2 2 1 1 1 0 1 (genLib k23N2Plan 2 2 1 1 0 0 1)
      k23Large k23Large k23Large k23Large (.integer 1) k23Large k23Large k23Large
    ∃ m, (((genK23Launch k23N2Plan (k23EnvG 2 e) k23Large 2 2 1 1 1).program (genAgent 0 0 1)).segment
        (.ok p)).run k23Large = some m ∧
      K23ColPost 2 2 0 1 k23Large m ∧ ¬ K23SumsInt 2 2 1 0 1 m := by
  intro p
  have hsum := k23_large_range.mix 0 1 k23Large (by decide) (by decide)
    (fun _ _ => .inl rfl) ⟨fun h => by omega, fun h => by omega⟩
  have ha : K23ArrHyp 2 2 1 0 1 p := by
    have hg := segNames_lt k23N2Plan (N := 2) (E := 2) (C := 1) (A := 1) (T := 1) (r := 0) (tx := 1)
      k23Large k23Large k23Large k23Large (.integer 1) k23Large k23Large k23Large
    exact ⟨rfl, rfl, rfl, rfl, hg.1, hg.2, rfl⟩
  obtain ⟨m, hm⟩ := genK23_rewrite_runs k23N2Plan (k23EnvG 2 e) k23Large (C := 1) (T := 1)
    (by decide) (by decide) (by decide) ha hsum
  have hs : ∀ k ≤ 2, In32 (psum (fun _ => nw 1000000000) k) := by
    intro k hk; unfold In32; interval_cases k <;> decide
  have hv := genK23_seg75_val k23N2Plan (k23EnvG 2 e) k23Large (z := fun _ => 1000000000)
    (by decide) (by decide) (by decide) (by decide) ha (fun _ _ => rfl) hs hsum hm
  refine ⟨m, hm, ⟨by decide, ?_, fun _ => 1000000000, ?_, hs, ?_⟩, ?_⟩
  · intro q hq hn
    rcases hq with ⟨-, j, hj, he⟩ | ⟨h, -⟩
    · exact (hn j hj he).elim
    · omega
  · exact fun j _ => ⟨_, .inl rfl, rfl⟩
  · intro j hj
    obtain ⟨v, hread, he⟩ := hv j hj
    exact .inr ⟨v, hread, by rw [he, if_pos (by omega)]⟩
  · intro h
    obtain ⟨w, hw, hb⟩ := h.1 (by decide)
    have heq : ∀ j < 2, nw (w j) = psum (fun _ => nw 1000000000) (j + 1) := by
      intro j hj
      obtain ⟨v, hr, he⟩ := hv j hj
      rw [Option.some.inj ((hw j hj).symm.trans hr), he, if_pos (by omega)]
    have bad := (hb 2 le_rfl).2
    rw [psum, psum, psum, heq 0 (by decide), heq 1 (by decide)] at bad
    exact absurd bad (by decide)

theorem k23_large_not_mixV (e : Dist.Launch Unit) : ¬ K23MixV 2 2 1 k23Large := by
  intro hv
  obtain ⟨m, -, hc, hn⟩ := k23_second_sum_refused e
  exact hn (hv 0 1 m (by decide) (by decide) (.inr hc))

/-- Negative control. Off-diagonal rank scratch is not protected by the
diagonal store guarantee. The new premise still rejects a bad dtype there. -/
theorem k23_off_diagonal_refused :
    let m := { oneMem with cell := fun q =>
      if q.region = ⟨"per_rank_buffer"⟩ then .real 0 else oneMem.cell q }
    ¬ K23PostMix 2 2 1 m := by
  intro m h
  have hf : K23Forced 2 2 1 0 m m := by
    refine ⟨fun _ _ j _ => ?_, fun he => by cases he⟩
    exact (k23N2_oneRange.2 (pebAddr 2 2 1 0 j)).symm
  obtain ⟨z, hz, -⟩ := (h 1 0 m (by decide) (by decide) (fun _ _ => .inl rfl) hf).1 (by decide)
  have he := hz 0 (by decide)
  change none = some (z 0) at he
  cases he

/-- Negative control for the filtered-order argument. A foreign CTA
contributing a single extra arrival breaks the premise. -/
theorem k23_foreign_arrival_refused :
    ¬ K23Only0 [(genAgent 0 1 0, BlocksCut.half Bool.false 0 256 0)] := by
  intro h
  have he := h _ (List.mem_cons_self ..) ⟨BlocksCut.counter 0, .add, 1, .plain⟩ rfl rfl
  cases he

#axiomsClean postMix_of_mixIn
#axiomsClean K23PostRange.of_range
#axiomsClean K23PostRange.mix
#axiomsClean K23PostRange.tokens
#axiomsClean K23Only0.of_disc
#axiomsClean genK23_forced
#axiomsClean genK23_mixRun
#axiomsClean genK23_postStore_mix
#axiomsClean genK23_mix_rewrite
#axiomsClean k23_strict_postMix
#axiomsClean k23_two_rank_segment
#axiomsClean k23_second_sum_refused
#axiomsClean k23_large_not_mixV
#axiomsClean k23_off_diagonal_refused
#axiomsClean k23_foreign_arrival_refused

#print axioms genK23_mixRun
#print axioms genK23_postStore_mix
#print axioms genK23_mix_rewrite
#print axioms k23_strict_postMix
#print axioms k23_two_rank_segment
#print axioms k23_large_not_mixV

/-! ## Concrete two-rank run through the second rendezvous

The launch and the execution use the same two-rank memory. A release
on a word needs a readable natural counter even when no one reads its
return value. The first fixture starts integer cells at one. The second
starts the two destination regions at zero and checks their new values. -/

namespace MixWitness

def input : DistState :=
  { oneMem with
    numRanks := 2
    cell := fun q =>
      if q.region = ⟨"barrier_signal"⟩ then .of .nat 0
      else if q.region = ⟨"is_token_in_rank"⟩ then .of .bool Bool.true
      else .of .int 1 }

def heap (e : Dist.Launch Unit) : Dist.Launch Unit :=
  {e with symm := fun n => decide (n ∈ (⟨"barrier_signal"⟩ :: k23ColRegions))}

noncomputable abbrev env (e : Dist.Launch Unit) := k23EnvG 2 (heap e)
noncomputable abbrev launch (e : Dist.Launch Unit) :=
  genK23Launch k23N2Plan (env e) input 2 2 1 1 1

abbrev State := Config (Except String Cursor)
abbrev A (r t : Nat) := genAgent r 0 t

private theorem hN : (2 : Nat) < int32Limit := by norm_num [int32Limit]
private theorem sizes : K23Sizes 2 2 1 1 1 := by norm_num [K23Sizes]

/- The body contains one lane-dependent branch, the shuffle election in
the channel loop. The convergence walk can therefore be checked on two
representatives. In particular checking only linear thread zero and then
applying the ordinary thread-independence lemma would not work. -/
section
open WarpShuffle
open private walkFuel_indep_of_ok walkSFuel_loop_indep m_bind_indep from VeriTile.TileLang.Scale.WarpShuffle

private def SameS (t u : Nat) (s : Statement) : Prop :=
  ∀ fuel cx st r, walkSFuel fuel 0 [128,1,1] t cx s st = .ok r →
    walkSFuel fuel 0 [128,1,1] u cx s st = .ok r

private def SameL (t u : Nat) (ss : List Statement) : Prop :=
  ∀ fuel cx st r, walkLFuel fuel 0 [128,1,1] t cx ss st = .ok r →
    walkLFuel fuel 0 [128,1,1] u cx ss st = .ok r

private theorem constS {t u s} (h : threadIndepS s = Bool.true) : SameS t u s :=
  fun f c st r => (walkFuel_indep_of_ok f).1 s c st r h

private theorem constL {t u ss} (h : threadIndepL ss = Bool.true) : SameL t u ss :=
  fun f c st r => (walkFuel_indep_of_ok f).2 ss c st r h

private theorem cons {t u s ss} (a : SameS t u s) (b : SameL t u ss) : SameL t u (s :: ss) := by
  rintro (_ | f) c st r h
  · exact h
  dsimp only [walkLFuel] at h ⊢
  exact m_bind_indep (a f c st) (fun _ j => b f c j r) h

private theorem pref {t u xs ys} (h : threadIndepL xs = Bool.true) (g : SameL t u ys) :
    SameL t u (xs ++ ys) := by
  induction xs with
  | nil => exact g
  | cons x xs ih =>
    simp only [threadIndepL, Bool.and_eq_true] at h
    exact cons (constS h.1) (ih h.2)

private theorem branch {t u c y n} (hc : decided 0 [128,1,1] t c = decided 0 [128,1,1] u c)
    (hy : SameL t u y) (hn : SameL t u n) : SameS t u (.branch c y n) := by
  rintro (_ | f) cx st r h
  · exact h
  dsimp only [walkSFuel] at h ⊢
  refine m_bind_indep (fun _ h0 => h0) (fun _ _ h1 => ?_) h
  refine m_bind_indep (fun _ h0 => h0) (fun _ _ h2 => ?_) h1
  refine m_bind_indep (fun _ h0 => h0) (fun _ _ h3 => ?_) h2
  refine m_bind_indep (hy f _ _) (fun _ _ h4 => ?_) h3
  refine m_bind_indep (fun _ h0 => h0) (fun _ _ h5 => ?_) h4
  refine m_bind_indep (fun _ h0 => h0) (fun _ _ h6 => ?_) h5
  refine m_bind_indep (hn f _ _) (fun _ _ h7 => ?_) h6
  refine m_bind_indep (fun _ h0 => h0) (fun _ _ h8 => ?_) h7
  rw [hc] at h8
  exact h8

private theorem serial {t u bs it args body} (hb : SameL t u body) :
    SameS t u (.loop bs it args body) := by
  rintro (_ | f) cx st r h
  · exact h
  exact walkSFuel_loop_indep (hb f) h

private theorem bodyWalk {t u : Nat} (he : WarpOps.elected 32 0 t = WarpOps.elected 32 0 u) :
    SameL t u (genBodyP 2 2 1 1 1) := by
  have eq : decided 0 [128,1,1] t elect32 = decided 0 [128,1,1] u elect32 := by
    unfold decided elect32
    rw [WarpOps.lowerV, WarpOps.lowerV]
    simp [WarpOps.electExtent?, he, bind, Except.bind, pure, Except.pure]
  unfold genBodyP k23CodeP bxRestP chanLoopP
  apply pref (by decide +kernel)
  refine cons (constS (by decide +kernel)) (cons (constS (by decide +kernel)) (cons ?_ (constL rfl)))
  refine branch rfl (constL (by decide +kernel)) (cons (constS rfl) (cons (serial ?_) (constL (by decide +kernel))))
  exact cons (constS rfl) (cons (constS rfl) (cons (constS rfl) (cons (constS rfl)
    (cons (constS rfl) (cons (constS rfl) (cons (constS rfl)
      (cons (branch eq (constL rfl) (constL rfl)) (constL rfl))))))))

private def okResult : Except String (Nat × List Value) → Bool
  | .ok (1, []) => Bool.true
  | _ => Bool.false

private theorem okResult_eq {x} (h : okResult x = Bool.true) : x = .ok (1, []) := by
  unfold okResult at h
  split at h
  · rfl
  · contradiction

private def okAt (t : Nat) := okResult (WarpShuffle.check 0 [128,1,1] t (genBodyP 2 2 1 1 1))

set_option maxRecDepth 8192 in
set_option maxHeartbeats 4000000 in
private theorem classes : [0,1].all okAt = Bool.true := by decide +kernel

private theorem checkOk (u : Nat) :
    WarpShuffle.check 0 [128,1,1] u (genBodyP 2 2 1 1 1) = .ok (1, []) := by
  obtain ⟨t, ht, he⟩ : ∃ t ∈ [0,1], WarpOps.elected 32 0 t = WarpOps.elected 32 0 u := by
    cases WarpOps.elected 32 0 u
    · exact ⟨1, by simp, rfl⟩
    · exact ⟨0, by simp, rfl⟩
  have hok := List.all_eq_true.mp classes t ht
  have h := okResult_eq hok
  simp only [WarpShuffle.check, walkL, StateT.run, bind, Except.bind] at h ⊢
  cases hw : walkLFuel (listDepth (genBodyP 2 2 1 1 1)) 0 [128,1,1] t (some []) (genBodyP 2 2 1 1 1) {} with
  | error err => simp [hw] at h
  | ok p =>
    rw [hw] at h
    rw [bodyWalk he _ _ _ p hw]
    exact h

end

private theorem valid {r t : Nat} (hr : r < 2) (ht : t < 128) :
    (genArgs 2 2 1 1 r 0 t).valid = Bool.true := by
  simp [ScaleArgs.valid, genArgs, Expr.inBounds, hr, ht, int32Limit, tensors, view, ScaleArgs.isRegionEntry, k23Allocs]
  all_goals first | rfl | decide +kernel

open private lowerBody lowerStmt lowerPlace from VeriTile.TileLang.Scale.ThreadLaunch in
open private checkedNat from VeriTile.TileLang.Scale.Args in
private theorem lowered {r t : Nat} (hr : r < 2) (ht : t < 128) :
    lowerBody (genArgs 2 2 1 1 r 0 t) ([occ0] ++ (facts 2 2 1 1 1 ++ [tid, lanes, k23BrWE])) =
    .ok (occ0 :: (factsL 2 2 1 1 1 r ++ tidL t :: lanes :: [k23BrWE])) := by
  have hr32 : r < int32Limit := by unfold int32Limit; omega
  have h32 : t < int32Limit := by unfold int32Limit; omega
  have hb := lower_k23BrW (genArgs 2 2 1 1 r 0 t)
  have ho := lower_occ0 (genArgs 2 2 1 1 r 0 t)
  simp only [genArgs] at hb ho
  simp [facts, factoryFacts, p1Prime, SyncCut.declareThreads, MemCut.declareRanks,
    MemCut.declareDeepEP, BlocksCut.declare, List.cons_append, List.nil_append, tid, lanes,
    lowerBody, lowerStmt, lowerPlace, lowerScaleQueries, lowerScaleQueriesValues,
    isScaleScalarQuery, evalQueryNat, checkedNat, genArgs, hr, hr32, h32, ht,
    bind, Except.bind, pure, Except.pure, hb, ho]
  all_goals rfl

/- Both runs use the same program, counters and token counts. The second
starts both output regions at zero, so preserving them cannot satisfy the post. -/
private structure Setup where
  base : Dist.Launch Unit
  clear : Bool

private def Setup.mem (e : Setup) : DistState :=
  { input with
    cell := fun q =>
      if q.region = ⟨"barrier_signal"⟩ then .of .nat 0
      else if q.region = ⟨"is_token_in_rank"⟩ then .of .bool Bool.true
      else if e.clear = Bool.true ∧
          (q.region = ⟨"per_rank_buffer"⟩ ∨ q.region = ⟨"per_expert_buffer"⟩) then .of .int 0
      else .of .int 1 }

private noncomputable abbrev Setup.runL (e : Setup) :=
  genK23Launch k23N2Plan (env e.base) e.mem 2 2 1 1 1

private theorem start (e : Setup) {r t : Nat} (hr : r < 2) (ht : t < 128) :
    ∃ p, e.runL.start (A r t) = some (.ok p) := by
  rw [genK23_start_sym k23N2Plan (env e.base) e.mem hr (by decide : 0 < 2+1) ht]
  obtain ⟨fr, hf⟩ : ∃ fr, (genArgs 2 2 1 1 r 0 t).toExecFrame e.mem none = .ok fr := by
    unfold ScaleArgs.toExecFrame
    rw [valid hr ht]
    exact ⟨_, rfl⟩
  have he : fr.names.lookup Expr.electLaneName = none := by
    rw [toExecFrame_eq hf]; rfl
  have hth : (genArgs 2 2 1 1 r 0 t).threads = [128, 1, 1] := rfl
  unfold ShuffleElect.generatedStartAt WarpShuffle.generatedStart
  rw [ThreadReturn.elim_of_not_hasReturn _ [] (genBodyP_noReturn _ _ _ _ _), List.append_nil]
  simp only [rewrite_genBody, k23P_hasElect, bind, Except.bind]
  simp only [ScaleArgs.initialCursor, hf, he, hth, genArgs_lin, checkOk t, occStart_eq, lowered hr ht,
    bind, Except.bind, pure, Except.pure, Cursor.start, Nat.one_ne_zero, List.isEmpty, if_true, if_false, elect_todo]
  exact ⟨_, rfl⟩

/-- Up to the second return, the non-initial segments have neither an indexed
assignment nor a tile operation in their local code. The two `T.st`s are
event cuts. The old whole-suffix store-name bound would count the
`T.barrier_blocks` operand as a possible local write. -/
private def harmless : Statement → Bool
  | .assign (.index ..) _ | .update (.index ..) _ _ => Bool.false
  | .invoke c _ => c == `T.st
  | _ => Bool.true

private def Clean (e : Setup) (r t : Nat) (p : Cursor) : Prop :=
  e.runL.start (A r t) = some (.ok p) ∨ (Statement.subsL p.code).all harmless = Bool.true

private theorem noGlobal {e : Setup} {r t : Nat} (hr : r < 2) (ht : t < 128)
    {p : Cursor} (reach : PCReach e.runL (A r t) (.ready (.ok p)))
    (h : (Statement.subsL p.code).all harmless = Bool.true) (σ : DistState) :
    ∀ q ∈ ((e.runL.program (A r t)).segment (.ok p)).writes σ, ∀ a, q.space ≠ .global a := by
  rw [genK23_program k23N2Plan (env e.base) e.mem hr (by decide : 0 < 2+1) ht]
  intro q hq
  have hc := genK23_reach_colOK k23N2Plan (env e.base) e.mem hN hr (by decide : 0 < 2+1) ht reach p rfl
  have test := List.all_eq_true.1 h
  rcases program_segment_cellsW (P := []) (ctx := (genArgs 2 2 1 1 r 0 t).worker)
      (lib := genLib k23N2Plan 2 2 1 1 r 0 t) _ p (by simp) hc (by simp [NoPinBind]) σ q hq with
      hl | ⟨n, cs, hs, _⟩ | ⟨c, args, hm, f, k, -, hk, σ', hw⟩
  · exact hl
  · rcases hs with ⟨v, hv⟩ | ⟨o, v, hv⟩ <;> cases test _ hv
  · have he : c = `T.st := eq_of_beq (test _ hm)
    subst c
    obtain ⟨mode, call, ok, -⟩ := threadLib_call_writes hk σ' hw
    cases mode <;> cases ok

/-- The only memory effect of a CTA 0 start segment is its private
warp occurrence counter. In particular no barrier word is lost. -/
private theorem startMem {e : Setup} {r t : Nat} (hr : r < 2) (ht : t < 128)
    {p : Cursor} (hs : e.runL.start (A r t) = some (.ok p))
    {σ m : DistState} (ok : ((e.runL.program (A r t)).segment (.ok p)).run σ = some m) :
    m = occW r t σ := by
  let ctx := (genArgs 2 2 1 1 r 0 t).worker
  let lib := genLib k23N2Plan 2 2 1 1 r 0 t
  let layout := (genArgs 2 2 1 1 r 0 t).signalRegion
  let init : Expr.Frame := ⟨σ, wxs r 0 t ++ names0 2 2 1 1 r, (wxs r 0 t).map Prod.fst ++ fixed0 2 2 1 1 r, none⟩
  let xs := (occ0 :: factsL 2 2 1 1 1 r) ++ [tidL t]
  have run := genK23_facts_run (ctx := ctx) (lib := lib) sizes hr ht σ none
  rw [stmtsFx_run_append] at run
  obtain ⟨h₀, h0, hl⟩ := Expr.bind_ok run
  have lookup : h₀.names.lookup `tx = some (.integer (t : Int)) := by
    rw [stmtsFx_run_append] at h0
    obtain ⟨g, -, hg⟩ := Expr.bind_ok h0
    change (Expr.step g (tidL t) >>= fun f => Except.ok f) = .ok h₀ at hg
    obtain ⟨f, hf, h⟩ := Expr.bind_ok hg
    cases h
    exact step_int_lookup hf
  have hrun : (stmtsFx ctx (xs ++ [lanes]) lib).run init = .ok (factFrame 2 2 1 1 1 r t σ none) := by
    rw [stmtsFx_run_append, h0]
    show ((stmtFx ctx lanes lib).run h₀ >>= fun f => Except.ok f) = _
    rw [pin_lanes k23ScalarPin ctx lib lookup (by omega), hl]
    rfl
  obtain ⟨fr, hf, rfl⟩ := genK23_start_eq k23N2Plan (env e.base) e.mem hN hr (by decide : 0 < 2+1) ht hs
  have eq := toExecFrame_eq hf
  subst eq
  rw [genK23_program k23N2Plan (env e.base) e.mem hr (by decide : 0 < 2+1) ht,
    (program_eq_hides _ _ _ (start_hidesW 2 2 1 1 1 r t _)).1] at ok
  let g := wFrame r 0 t ⟨e.mem, (genArgs 2 2 1 1 r 0 t).binders.zip
    ((genArgs 2 2 1 1 r 0 t).cta.pid.map fun i => Expr.Scalar.integer (Int.ofNat i)) ++
      (genArgs 2 2 1 1 r 0 t).tensors, (genArgs 2 2 1 1 r 0 t).tensors.map Prod.fst ++
        (genArgs 2 2 1 1 r 0 t).binders, none⟩
  change ((Prod.fst <$> (Nested.walk ctx layout (Cursor.start g
      (xs ++ lanes :: [k23BrOf (bxRestW t)]) []) lib).run init).toOption.map (·.memory)) = some m at ok
  rw [walk_start_dd61 (factsL_tid_plainW 2 2 1 1 1 r t) lanes_plain hrun rfl] at ok
  generalize ht' : Nested.check ctx layout (Cursor.start g
    (((occ0 :: factsL 2 2 1 1 1 r) ++ [tidL t]) ++ lanes :: [k23BrOf (bxRestW t)]) [])
      (bx0 Bool.true) (factFrame 2 2 1 1 1 r t σ none) = ans at ok
  cases ans <;> cases ok
  rfl

private def Safe (e : Setup) (r t : Nat) (p : Cursor) : Prop :=
  Expr.Home e.runL.symm (genArgs 2 2 1 1 r 0 t).worker.agent p.names

private def SafePC (e : Setup) (r t : Nat) : VeriTile.Dist.Cursor (Except String Cursor) → Prop
  | .ready pc => ∀ p, pc = .ok p → Safe e r t p
  | .waiting _ _ k => ∀ vs p, k vs = .ok p → Safe e r t p

private theorem safeNext {e : Setup} {r t : Nat} (hr : r < 2) (ht : t < 128)
    {p : Cursor} (σ : DistState) (hi : Safe e r t p)
    (hpc : PCReach e.runL (A r t) (.ready (.ok p))) :
    Cursor.Conts (Safe e r t) ((Unroll.program (genArgs 2 2 1 1 r 0 t).worker
      (genArgs 2 2 1 1 r 0 t).signalRegion (genLib k23N2Plan 2 2 1 1 r 0 t)).next (.ok p) σ) := by
  let a := genArgs 2 2 1 1 r 0 t
  show Cursor.Conts _ (((Unroll.walk _ _ p _).run (p.frame σ) >>= fun fr =>
      Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
  cases hw : (Unroll.walk a.worker a.signalRegion p (genLib k23N2Plan 2 2 1 1 r 0 t)).run (p.frame σ) with
  | error err => trivial
  | ok fr =>
    have hh := Unroll.walk_home (symm := e.runL.symm) (ctx := a.worker)
      (lib := genLib k23N2Plan 2 2 1 1 r 0 t) (threadLibraryAt_contractsHome _ _ _ _ _ k23N2Plan)
      (thread_allocsScoped _ _ _) a.signalRegion p
    have hm := FxHome.keeps hh (p.frame σ) fr.1 hi (by simp [Walk.fx, hw])
    show Cursor.Conts _ ((Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
    cases hc : Unroll.cutIn a.worker a.signalRegion (Nested.resume p fr.2) fr.1 with
    | error err => trivial
    | ok n =>
      have hc' := Unroll.cutIn_names
        (genK23_siteNames k23N2Plan (env e.base) e.mem hN r 0 t hr (by decide) ht p σ fr hpc hw) hc
      cases n with
      | finish => trivial
      | emitGroup h tail k => exact fun vs q hq => (hc' vs q hq).home hm

private theorem safeReach {e : Setup} {r t : Nat} (hr : r < 2) (ht : t < 128)
    {c : VeriTile.Dist.Cursor (Except String Cursor)} (h : PCReach e.runL (A r t) c) :
    SafePC e r t c := by
  induction h with
  | start h =>
    intro p hp
    subst hp
    obtain ⟨fr, hf, rfl⟩ := genK23_start_eq k23N2Plan (env e.base) e.mem hN hr (by decide : 0 < 2+1) ht h
    exact genK23_start_home _ hf
  | @next pc σ c hpc hc ih =>
    rw [genK23_program k23N2Plan (env e.base) e.mem hr (by decide : 0 < 2+1) ht] at hc
    cases pc with
    | error err => cases hc
    | ok p =>
      have hg := safeNext hr ht σ (ih p rfl) hpc
      revert hc hg
      generalize (Unroll.program (genArgs 2 2 1 1 r 0 t).worker (genArgs 2 2 1 1 r 0 t).signalRegion
        (genLib k23N2Plan 2 2 1 1 r 0 t)).next (.ok p) σ = n
      intro hc hg
      cases n with
      | finish => cases hc
      | emitGroup h tail k => cases hc; exact hg
  | fire _ _ ih => exact fun p hp => ih _ _ hp

private def Words (m : DistState) (len : Nat) : Prop :=
  ∀ r i, ∃ n ≤ len, (m.cell ⟨.global r, ⟨"barrier_signal"⟩, i⟩).readAs .nat = some n

private structure Live (e : Setup) (x : State) : Prop where
  run : ∃ s, Run e.runL (e.runL.initial e.mem) s x
  words : Words x.mem x.trace.length
  free : ∀ y ∈ x.trace, ∀ tr, y.2 ≠ .initiate tr
  only : K23Only0 x.trace

private theorem Live.freeCell {e x} (h : Live e x) (p : Addr) : ¬ InFlight x.trace p := by
  rintro ⟨tr, htr, -⟩
  have h0 : x.trace.countP (fun y => decide (y.2 = .initiate tr)) = 0 := by
    rw [List.countP_eq_zero]
    intro y hy
    simp [h.free y hy tr]
  simp [Transfer.pending, h0] at htr

private theorem Live.nt {e x} (h : Live e x) {q : Addr} (hq : ¬ NotNT q) :
    (x.mem.cell q).readAs .int = some (1 : Int) := by
  obtain ⟨s, hs⟩ := h.run
  rw [genK23_nt_frame k23N2Plan (env e.base) e.mem (genK23_segNT _ _ _ hN)
    (genK23_grpNT _ _ _ hN) hs hq]
  have h1 : q.region ≠ ⟨"barrier_signal"⟩ := fun he => hq (.inr (by rw [he]; decide))
  have h2 : q.region ≠ ⟨"is_token_in_rank"⟩ := fun he => hq (.inr (by rw [he]; decide))
  have h3 : q.region ≠ ⟨"per_rank_buffer"⟩ := fun he => hq (.inr (by rw [he]; decide))
  have h4 : q.region ≠ ⟨"per_expert_buffer"⟩ := fun he => hq (.inr (by rw [he]; decide))
  simp [Setup.mem, h1, h2, h3, h4]

private def Ready (x : State) (r t : Nat) (p : Cursor) : Prop :=
  x.pc (A r t) = some (.ready (.ok p))

private theorem Live.waiting {e x} {r t : Nat} (hr : r < 2) (ht : t < 128) (h : Live e x)
    {p : Cursor} (pc : Ready x r t p) (clean : Clean e r t p) {z : Emission} {k}
    (hn : (e.runL.program (A r t)).next (.ok p) x.mem = .emitGroup z [] k) :
    ∃ y, Live e y ∧ y.trace = x.trace ∧ (∀ a, a ≠ A r t → y.pc a = x.pc a) ∧
      y.pc (A r t) = some (.waiting z [] k) := by
  obtain ⟨s, hs⟩ := h.run
  have reach := (run_reach hs).1 _ _ pc
  have hp := safeReach hr ht reach p rfl
  have pr := genK23_program k23N2Plan (env e.base) e.mem (E := 2) (C := 1) (A := 1) (T := 1)
    hr (by decide : 0 < 2+1) ht
  let a := genArgs 2 2 1 1 r 0 t
  have hv : a.worker.agent = A r t := worker_agent _ _ _ _ _ _ _
  have hrun : ∃ m, ((e.runL.program (A r t)).segment (.ok p)).run x.mem = some m := by
    rw [pr] at hn ⊢
    exact k23_segment_runs (by rw [hn]; intro bad; cases bad)
  obtain ⟨m, ok⟩ := hrun
  have hm : Words m x.trace.length := by
    intro rank i
    rcases clean with hs' | hl
    · rw [startMem hr ht hs' ok, occW, DistState.cell_putCell_ne _ (by simp)]
      exact h.words rank i
    · rw [(genK23_footReach_all k23N2Plan (env e.base) e.mem 2 2 1 1 1 _ _ reach).frame _ _ ok _
        (fun hw => noGlobal hr ht reach hl _ _ hw rank rfl)]
      exact h.words rank i
  have st := step.segment (l := e.runL) (s := x) (a := A r t) (pc := .ok p) pc rfl
    (by rw [pr]; exact hv) (by
      intro q hq
      rw [pr] at hq
      refine ⟨?_, h.freeCell q⟩
      rw [← hv]
      exact Unroll.program_segment_home (ctx := a.worker) (lib := genLib k23N2Plan 2 2 1 1 r 0 t)
        (threadLibraryAt_contractsHome _ _ _ _ _ k23N2Plan) (thread_allocsScoped _ _ _) _ _ hp x.mem q hq) ok
  refine ⟨_, ⟨⟨_, k23Run_snoc hs st⟩, by simpa [Machine.trace, Occurrence.event?] using hm, ?_, ?_⟩, ?_, ?_, ?_⟩
  · simpa [Machine.trace, Occurrence.event?] using h.free
  · simpa [Machine.trace, Occurrence.event?] using h.only
  · simp [Machine.trace, Occurrence.event?]
  · exact fun _ hne => Function.update_of_ne hne _ _
  · simp only [Function.update_self, hn, Next.cursor]

private def Can (e : Setup) (s : State) (z : Emission) : Prop :=
  z.event.AccessibleBy e.runL.symm z.actor ∧ ∀ x : State, Live e x → x.trace = s.trace →
    ∃ m v, Fire e.runL x.toMachine z m x.pending v ∧ Words m (s.trace.length + 1)

private def Frame (x y : State) (r t : Nat) : Prop :=
  ∀ a, a ≠ A r t → y.pc a = x.pc a

private theorem Frame.trans {x y z r t} (h : Frame x y r t) (g : Frame y z r t) :
    Frame x z r t := fun a ha => (g a ha).trans (h a ha)

private theorem advance {e x} {r t : Nat} (hr : r < 2) (ht : t < 128) (h : Live e x)
    {p : Cursor} (pc : Ready x r t p) (clean : Clean e r t p) {z : Emission} {p' : Cursor}
    (hn : (e.runL.program (A r t)).next (.ok p) x.mem = .emitGroup z [] (fun _ => .ok p'))
    (ha : z.actor = A r t) (can : Can e x z) :
    ∃ y, Live e y ∧ Frame x y r t ∧ y.trace = x.trace ++ [(A r t, z.event)] ∧
      y.pc (A r t) = some (.ready (.ok p')) := by
  obtain ⟨w, hw, tr, fr, hc⟩ := Live.waiting hr ht h pc clean hn
  obtain ⟨s, hs⟩ := hw.run
  obtain ⟨m, v, fire, words⟩ := can.2 w hw tr
  have hg := genK23_grpNT k23N2Plan (env e.base) e.mem (E := 2) (C := 1) (A := 1) (T := 1) hN
  have hp := genK23_pending_nil k23N2Plan (env e.base) e.mem hg hs
  have st := step.fire (l := e.runL) (s := w) hc
    (by intro y hy; simp at hy; subst y; rw [ha]; simp [A, genAgent, Agent.within])
    (.cons can.1 (fun _ q _ _ => hw.freeCell q) (by simp [PendingFence, PendingArrival, hp]) fire (.nil _))
  have ht' : (w.history ++ [Occurrence.issued (A r t) z]).filterMap Occurrence.event? =
      x.trace ++ [(A r t, z.event)] := by
    rw [List.filterMap_append, ← tr]
    simp [Machine.trace, Occurrence.event?, ha]
  refine ⟨_, ⟨⟨_, k23Run_snoc hs st⟩, ?_, ?_, ?_⟩, ?_, ht', Function.update_self ..⟩
  · rw [Machine.trace, ht', List.length_append]; exact words
  · intro y hy
    rw [Machine.trace, ht', List.mem_append] at hy
    rcases hy with hy | hy
    · exact h.free y hy
    · simp at hy; subst y
      exact (hg _ _ _ _ ((run_reach hs).1 _ _ hc) z (List.mem_cons_self ..)).2
  · intro y hy
    rw [Machine.trace, ht', List.mem_append] at hy
    rcases hy with hy | hy
    · exact h.only y hy
    · simp at hy; subst y; exact fun _ _ _ => rfl
  · exact fun a hne => (Function.update_of_ne hne _ _).trans (fr a hne)

private theorem Words.succ {m : DistState} {len : Nat} (h : Words m len) : Words m (len + 1) := by
  intro r i
  obtain ⟨n, le, he⟩ := h r i
  exact ⟨n, Nat.le.step le, he⟩

private theorem canArrive {e : Setup} {x : State} {r t : Nat} (mode : Dist.Mode) :
    Can e x ⟨A r t, .bump ⟨BlocksCut.counter 0, .add, 1, mode⟩, .noValue⟩ := by
  refine ⟨fun k p m h => by simp [Event.accesses, Bump.accesses, BlocksCut.counter] at h, ?_⟩
  intro y hy tr
  rw [← tr]
  exact ⟨_, none, .bump _ _ _ (fun _ => rfl), hy.words.succ⟩

private noncomputable abbrev count (e : Setup) (x : State) :=
  Counter.value e.runL.initialCount x.trace (BlocksCut.counter 0)

private theorem canReturn {e : Setup} {x : State} {r t n : Nat} (h : n ≤ count e x) :
    Can e x ⟨A r t, .wait (BlocksCut.counter 0) .ge n .plain, .noValue⟩ := by
  refine ⟨fun k p m h => by simp [Event.accesses, BlocksCut.counter] at h, ?_⟩
  intro y hy tr
  have h' : n ≤ count e y := by unfold count; rw [tr]; exact h
  rw [← tr]
  exact ⟨_, none, .wait _ _ _ _ _ _ rfl h', hy.words.succ⟩

private theorem canStore {e : Setup} {x : State} {r t i : Nat} {v : VeriTile.Triton.MemCell}
    {name : VeriTile.Triton.RegionName} (col : name ∈ k23ColRegions) :
    Can e x ⟨A r t, .access .store ⟨.global t, name, i⟩ .plain, .store v⟩ := by
  constructor
  · intro k p m h
    simp [Event.accesses] at h
    obtain ⟨-, rfl, -⟩ := h
    exact ⟨trivial, Or.inr (decide_eq_true (List.mem_cons_of_mem _ col))⟩
  intro y hy tr
  refine ⟨_, none, .store _ _ _ _, ?_⟩
  intro a j
  have ne : (⟨.global a, ⟨"barrier_signal"⟩, j⟩ : Addr) ≠ ⟨.global t, name, i⟩ := by
    intro he
    rw [← show (⟨"barrier_signal"⟩ : VeriTile.Triton.RegionName) = name from congrArg Addr.region he] at col
    exact (by decide : (⟨"barrier_signal"⟩ : VeriTile.Triton.RegionName) ∉ k23ColRegions) col
  rw [CellWrites.read_other _ _ _ _ _ ne, ← tr]
  exact hy.words.succ a j

private theorem canRelease {e : Setup} {x : State} {r t : Nat} :
    Can e x (rel70Ev 2 r t) := by
  constructor
  · intro k p m h
    simp [rel70Ev, BlocksCut.wordRelease, Event.accesses, Bump.accesses] at h
    obtain ⟨-, rfl, -⟩ := h
    exact ⟨trivial, Or.inr rfl⟩
  intro y hy tr
  let p := BlocksCut.wordOn (view r "barrier_signal" [2]).base 1 r t
  obtain ⟨n, le, hn⟩ := hy.words t p.offset
  refine ⟨e.runL.cells.put y.mem p (.of .nat (n+1)), some (.of .nat n), ?_, ?_⟩
  · exact Fire.bump (l := e.runL) (s := y.toMachine) (A r t)
      ⟨.word p, .add, 1, .atomic .sys .release⟩ n (fun _ => hn)
  intro a i
  rw [← tr]
  by_cases he : (⟨.global a, ⟨"barrier_signal"⟩, i⟩ : Addr) = p
  · rw [he, CellWrites.read_same]
    exact ⟨n+1, Nat.succ_le_succ le, rfl⟩
  · rw [CellWrites.read_other _ _ _ _ _ he]
    exact hy.words.succ a i

private abbrev F (r t : Nat) (σ : DistState) := factFrame 2 2 1 1 1 r t σ none

private def After61 (x : State) (r t : Nat) : Prop :=
  ∃ σ, Ready x r t (q61 (F r t σ))

private def After70 (x : State) (r t : Nat) : Prop :=
  ∃ σ σ' σ₂, (t < 2 ∧ ∃ σ₃, Ready x r t (q70lt (F r t σ) σ' σ₂ σ₃ (.integer 1))) ∨
    (2 ≤ t ∧ Ready x r t (q70ge (F r t σ) σ' σ₂))

private def Delta (e : Setup) (x y : State) (r t : Nat) : Prop :=
  Frame x y r t ∧ count e y = count e x + 1 ∧
  (ownOf (A r t) y.trace).length = (ownOf (A r t) x.trace).length + 1 ∧
  ∀ a, a ≠ A r t → ownOf a y.trace = ownOf a x.trace

private theorem after61 {e x} {r t : Nat} (hr : r < 2) (ht : t < 128) (h : Live e x)
    (pc : x.pc (A r t) = (e.runL.initial e.mem).pc (A r t)) :
    ∃ y, Live e y ∧ Delta e x y r t ∧ After61 y r t := by
  obtain ⟨p, hp⟩ := start e hr ht
  have hpc : Ready x r t p := by rw [Ready, pc, Launch.initial]; simp only [hp, Option.map_some]
  have hn := (genK23_cta0_chain k23ScalarPin k23N2Plan (env e.base) e.mem sizes hr ht hp x.mem x.mem x.mem).1
  obtain ⟨y, hy, fr, tr, next⟩ := advance hr ht h hpc (.inl hp) hn rfl (canArrive .plain)
  refine ⟨y, hy, ⟨fr, ?_, ?_, ?_⟩, x.mem, next⟩
  · unfold count; rw [tr, Counter.value, List.foldl_append]; rfl
  · simp [ownOf, tr]
  · intro a ha
    simp [ownOf, tr, Ne.symm ha]

private theorem dd65 {e x} {r t : Nat} (hr : r < 2) (ht : t < 128) (h : Live e x)
    {σ : DistState} (pc : Ready x r t (q61 (F r t σ))) (cnt : 256 ≤ count e x) :
    ∃ y, Live e y ∧ Frame x y r t ∧ y.trace = x.trace ++ [(A r t, BlocksCut.half Bool.false 0 256 1)] ∧
      Ready y r t (q65 (F r t σ) x.mem) := by
  obtain ⟨p, hp⟩ := start e hr ht
  have hn := (genK23_cta0_chain k23ScalarPin k23N2Plan (env e.base) e.mem sizes hr ht hp σ x.mem x.mem).2.1
  exact advance hr ht h pc (.inr rfl) hn rfl (canReturn cnt)

private theorem stores {e x} {r t : Nat} (hr : r < 2) (ht : t < 128) (lt : t < 2)
    (h : Live e x) {σ σ' : DistState} (pc : Ready x r t (q65 (F r t σ) σ')) :
    ∃ y, Live e y ∧ Frame x y r t ∧
      y.trace = x.trace ++ k23Mid 2 2 r t ++ [(A r t, BlocksCut.half Bool.true 0 256 2)] ∧
      After70 y r t := by
  have h3 := genK23_dd66_next k23N2Plan (env e.base) e.mem (E := 2) (C := 1) (A := 1) (T := 1)
    hr ht lt σ σ' x.mem (h.nt (not_notNT_rank r t))
  obtain ⟨a, ha, fa, ta, pa⟩ := advance hr ht h pc (.inr rfl) h3 rfl (canStore (by decide))
  have h4 := genK23_cta0_dd67_st k23N2Plan (env e.base) e.mem (E := 2) (C := 1) (A := 1) (T := 1)
    (z66 := 1) hr ht lt (by decide) (by decide) (q65 (F r t σ) σ') rfl σ σ' x.mem a.mem
      (ha.nt (not_notNT_expert r _)) (by decide)
  obtain ⟨b, hb, fb, tb, pb⟩ := advance hr ht ha pa (.inr rfl) h4 rfl (canStore (by decide))
  have h5 := genK23_dd68_last_lt k23N2Plan (env e.base) e.mem (E := 2) (C := 1) (A := 1) (T := 1)
    (z66 := 1) (w := 1) (v := 0) hr ht lt (by decide) σ σ' x.mem a.mem b.mem (by decide) (by decide) (by decide)
  obtain ⟨c, hc, fc, tc, pc'⟩ := advance hr ht hb pb (.inr rfl) h5 rfl canRelease
  have h6 := genK23_dd70_arrive_lt k23N2Plan (env e.base) e.mem (E := 2) (C := 1) (A := 1) (T := 1)
    hr ht lt σ σ' a.mem c.mem (.integer 1) (bx0 Bool.true).tail.tail.tail
  obtain ⟨y, hy, fy, ty, py⟩ := advance hr ht hc pc' (.inr rfl) h6 rfl (canArrive (.atomic .sys .release))
  refine ⟨y, hy, ((fa.trans fb).trans fc).trans fy, ?_, σ, σ', a.mem, .inl ⟨lt, c.mem, py⟩⟩
  rw [ty, tc, tb, ta, k23Mid, if_pos lt]
  simp only [List.append_assoc, List.cons_append, List.nil_append]
  rfl

private theorem after70 {e x} {r t : Nat} (hr : r < 2) (ht : t < 128) (h : Live e x)
    (ha : After61 x r t) (cnt : 256 ≤ count e x) :
    ∃ y, Live e y ∧ Frame x y r t ∧ count e y = count e x + 1 ∧
      (ownOf (A r t) y.trace).length = (ownOf (A r t) x.trace).length + (if t < 2 then 5 else 2) ∧
      (∀ a, a ≠ A r t → ownOf a y.trace = ownOf a x.trace) ∧ After70 y r t := by
  obtain ⟨σ, pc⟩ := ha
  obtain ⟨a, ha, fa, ta, pa⟩ := dd65 hr ht h pc cnt
  by_cases lt : t < 2
  · obtain ⟨y, hy, fy, ty, py⟩ := stores hr ht lt ha pa
    refine ⟨y, hy, fa.trans fy, ?_, ?_, ?_, py⟩
    · unfold count
      rw [ty, ta, k23Mid, if_pos lt, Counter.value]
      simp only [List.foldl_append]
      rfl
    · simp [ty, ta, ownOf, k23Mid, lt, show List.range (2/2) = [0] from rfl, st68Tr, A]
    · intro a ha
      have ne : genAgent r 0 t ≠ a := Ne.symm ha
      simp [ty, ta, ownOf, k23Mid, lt, show List.range (2/2) = [0] from rfl, st68Tr, A, ne]
  · obtain ⟨p, hp⟩ := start e hr ht
    have h3 := (genK23_cta0_dd70_ge k23N2Plan (env e.base) e.mem sizes hr ht (by omega) hp σ x.mem a.mem).2.2
    obtain ⟨y, hy, fy, ty, py⟩ := advance hr ht ha pa (.inr rfl) h3 rfl (canArrive (.atomic .sys .release))
    refine ⟨y, hy, fa.trans fy, ?_, ?_, ?_, σ, x.mem, a.mem, .inr ⟨by omega, py⟩⟩
    · unfold count; rw [ty, ta, Counter.value, List.foldl_append, List.foldl_append]; rfl
    · simp [ty, ta, ownOf, lt]
    · intro a hne; simp [ty, ta, ownOf, Ne.symm hne]

private abbrev tid (i : Nat) := A (i / 128) (i % 128)

private theorem tid_ne {i j : Nat} (hne : i ≠ j) : tid i ≠ tid j := by
  intro h
  obtain ⟨e, -, f⟩ := genAgent_inj h
  exact hne (by omega)

private def First (e : Setup) (x : State) (n : Nat) : Prop :=
  count e x = n ∧ (∀ i < 256, (ownOf (tid i) x.trace).length = if i < n then 1 else 0) ∧
  (∀ i < n, After61 x (i / 128) (i % 128)) ∧
  ∀ i ≥ n, i < 256 → x.pc (tid i) = (e.runL.initial e.mem).pc (tid i)

private theorem arrivals (e : Setup) (n : Nat) (hn : n ≤ 256) :
    ∃ x, Live e x ∧ First e x n := by
  induction n with
  | zero =>
    refine ⟨e.runL.initial e.mem, ⟨⟨[], .nil _⟩, ?_, ?_, ?_⟩, rfl, ?_,
      fun i hi => by omega, fun _ _ _ => rfl⟩
    · exact fun _ _ => ⟨0, le_rfl, rfl⟩
    · intro y hy; cases hy
    · intro y hy; cases hy
    · intro i _; rw [if_neg (by omega)]; rfl
  | succ n ih =>
    obtain ⟨x, hx, cx, ox, pre, post⟩ := ih (by omega)
    obtain ⟨y, hy, ⟨fr, cy, oy, fy⟩, py⟩ := after61 (r := n / 128) (t := n % 128)
      (by omega) (by omega) hx (post n le_rfl hn)
    refine ⟨y, hy, cy.trans (by omega), ?_, ?_, ?_⟩
    · intro i hi
      by_cases he : i = n
      · subst i; rw [oy, ox n hn]; simp
      · rw [fy _ (tid_ne he), ox i hi]; split_ifs <;> omega
    · intro i hi
      by_cases he : i = n
      · subst i; exact py
      · obtain ⟨σ, h⟩ := pre i (by omega)
        exact ⟨σ, (fr _ (tid_ne he)).trans h⟩
    · intro i hi hlt
      exact (fr _ (tid_ne (by omega : i ≠ n))).trans (post i (by omega) hlt)

private def Second (e : Setup) (x : State) (n : Nat) : Prop :=
  count e x = 256 + n ∧
  (∀ i < 256, (ownOf (tid i) x.trace).length = if i < n then (if i % 128 < 2 then 6 else 3) else 1) ∧
  (∀ i < n, After70 x (i / 128) (i % 128)) ∧
  ∀ i ≥ n, i < 256 → After61 x (i / 128) (i % 128)

private theorem releaseRound (e : Setup) (n : Nat) (hn : n ≤ 256) :
    ∃ x, Live e x ∧ Second e x n := by
  induction n with
  | zero =>
    obtain ⟨x, hx, cx, ox, pre, -⟩ := arrivals e 256 le_rfl
    exact ⟨x, hx, cx, fun i hi => by rw [ox i hi, if_pos hi, if_neg (by omega)],
      fun i hi => by omega, fun i _ => pre i⟩
  | succ n ih =>
    obtain ⟨x, hx, cx, ox, pre, post⟩ := ih (by omega)
    obtain ⟨y, hy, fr, cy, oy, fy, py⟩ := after70 (r := n / 128) (t := n % 128)
      (by omega) (by omega) hx (post n le_rfl hn) (by omega)
    refine ⟨y, hy, cy.trans (by omega), ?_, ?_, ?_⟩
    · intro i hi
      by_cases he : i = n
      · subst i; rw [oy, ox n hn, if_neg (by omega), if_pos (by omega : n < n+1)]; split <;> rfl
      · rw [fy _ (tid_ne he), ox i hi]; split_ifs <;> omega
    · intro i hi
      by_cases he : i = n
      · subst i; exact py
      · obtain ⟨σ, u, v, hp⟩ := pre i (by omega)
        refine ⟨σ, u, v, ?_⟩
        rcases hp with ⟨lt, w, pc⟩ | ⟨ge, pc⟩
        · exact .inl ⟨lt, w, (fr _ (tid_ne he)).trans pc⟩
        · exact .inr ⟨ge, (fr _ (tid_ne he)).trans pc⟩
    · intro i hi hlt
      obtain ⟨σ, h⟩ := post i (by omega) hlt
      exact ⟨σ, (fr _ (tid_ne (by omega : i ≠ n))).trans h⟩

private theorem inputRange (e : Setup) : K23PostRange 2 2 1 1 e.mem := by
  have hb : ∀ q : Addr, q.region ≠ ⟨"barrier_signal"⟩ → q.region ≠ ⟨"is_token_in_rank"⟩ →
      ∃ v, (e.mem.cell q).readAs .int = some v ∧ -(1 : Int) ≤ nw v ∧ nw v ≤ 1 := by
    intro q h1 h2
    simp only [Setup.mem, if_neg h1, if_neg h2]
    split_ifs
    · exact ⟨0, rfl, by decide, by decide⟩
    · exact ⟨1, rfl, by decide, by decide⟩
  refine ⟨fun r tx q _ _ hc _ => ?_, fun q hq => hb q ?_ ?_, by decide, by decide⟩
  · rcases hc with ⟨-, j, -, rfl⟩ | ⟨-, j, -, rfl⟩ <;> exact hb _ (by simp [prbAddr, pebAddr]) (by simp [prbAddr, pebAddr])
  · exact fun he => hq (.inr (by rw [he]; decide))
  · exact fun he => hq (.inr (by rw [he]; decide))

private theorem fires (e : Setup) :
    ∃ (s : Schedule) (x y : State) (t : Schedule),
      Run e.runL (e.runL.initial e.mem) s x ∧
      Counter.value e.runL.initialCount x.trace (BlocksCut.counter 0) = 512 ∧
      Run e.runL (e.runL.initial e.mem) t y ∧
      y.trace = x.trace ++ [(A 0 0, BlocksCut.half Bool.true 0 256 3)] ∧
      K23Only0 y.trace ∧ K23Pre87 2 2 0 0 y.trace (y.pc (A 0 0)) ∧
      K23Forced 2 2 0 0 e.mem y.mem ∧ K23SumsInt 2 2 1 0 0 y.mem := by
  obtain ⟨x, hx, cnt, own, allAt, -⟩ := releaseRound e 256 le_rfl
  obtain ⟨σ, u, v, h⟩ := allAt 0 (by decide)
  rcases h with ⟨-, w, pc⟩ | ⟨bad, -⟩
  · have hn := genK23_dd70_return_lt k23N2Plan (env e.base) e.mem (E := 2) (C := 1) (A := 1) (T := 1)
      (by decide : 0 < 2) (by decide : 0 < 128) σ u v w x.mem (.integer 1)
    obtain ⟨y, hy, -, tr, -⟩ := advance (by decide : 0 < 2) (by decide : 0 < 128) hx pc (.inr rfl) hn rfl
      (canReturn (by rw [cnt]))
    obtain ⟨s, hs⟩ := hx.run
    obtain ⟨t, ht⟩ := hy.run
    have hpre : K23Pre87 2 2 0 0 y.trace (y.pc (A 0 0)) := by
      left
      have ho : (ownOf (A 0 0) x.trace).length = 6 := own 0 (by decide)
      rw [tr, ownOf, List.filter_append, List.length_append]
      unfold ownOf at ho
      rw [ho]
      decide
    refine ⟨s, x, y, t, hs, cnt, ht, tr, hy.only, hpre, ?_⟩
    exact genK23_postStore_mix k23N2Plan (heap e.base) e.mem sizes (k23Plan_sat 2 1 1) le_rfl (inputRange e)
      (genK23_restCol _ _ _ hN) (genK23_restColG _ _ _ hN) ht hy.only
      (r := 0) (tx := 0) (pre := x.trace) (post := []) (by decide) tr (by decide) (by decide) hpre
  · omega

/-- All 256 CTA 0 threads passed DD:61. The four writers completed both
stores and their barrier-word releases. The 256th DD:70 arrival enables
the plain return by rank zero's thread zero. This is a generated prefix
from the launch's actual start. It stops before the patched acquire. -/
theorem k23_dd70_fires (e : Dist.Launch Unit) :
    ∃ (s : Schedule) (x y : State) (t : Schedule),
      Run (launch e) ((launch e).initial input) s x ∧
      Counter.value (launch e).initialCount x.trace (BlocksCut.counter 0) = 512 ∧
      Run (launch e) ((launch e).initial input) t y ∧
      y.trace = x.trace ++ [(A 0 0, BlocksCut.half Bool.true 0 256 3)] ∧
      K23Only0 y.trace ∧ K23Pre87 2 2 0 0 y.trace (y.pc (A 0 0)) ∧
      K23Forced 2 2 0 0 input y.mem ∧ K23SumsInt 2 2 1 0 0 y.mem :=
  fires ⟨e, Bool.false⟩

/-- Removing the last DD:70 arrival leaves the generated counter too low
for the same return. This checks the enabledness side of the signed rule. -/
theorem k23_dd70_early_refused (e : Dist.Launch Unit) :
    ∃ (s : Schedule) (x : State), Run (launch e) ((launch e).initial input) s x ∧
      Counter.value (launch e).initialCount x.trace (BlocksCut.counter 0) = 511 ∧
      ¬ ∃ m pending v, Fire (launch e) x.toMachine (ret70Ev 2 0 0) m pending v := by
  obtain ⟨x, hx, cnt, -⟩ := releaseRound ⟨e, Bool.false⟩ 255 (by decide)
  obtain ⟨s, hs⟩ := hx.run
  refine ⟨s, x, hs, cnt, ?_⟩
  rintro ⟨m, pending, v, fire⟩
  change Fire _ _ ⟨A 0 0, .wait (BlocksCut.counter 0) .ge 512 .plain, .noValue⟩ _ _ _ at fire
  cases fire with
  | wait _ _ _ _ _ old read enabled =>
    change some (count ⟨e, Bool.false⟩ x) = some old at read
    change 512 ≤ old at enabled
    have hold := Option.some.inj read
    omega

#axiomsClean k23_dd70_fires
#axiomsClean k23_dd70_early_refused
#print axioms k23_dd70_fires
#print axioms k23_dd70_early_refused

/-- Physical cells and a one-dimensional grid. The generated launch supplies
its own start, programs, symmetric regions and roster. -/
def physical : Dist.Launch Unit where
  program a := ⟨fun _ => ⟨a, some, fun _ => ∅, fun _ => ∅⟩, fun _ _ => .finish⟩
  start _ := none
  symm _ := Bool.false
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := {
    put := DistState.putCell
    read_same := DistState.cell_putCell
    read_other s _ _ v h := DistState.cell_putCell_ne s h v
    local_frame _ _ _ a := by cases a <;> rfl
    commute s _ _ u v h := DistState.putCell_commute s h u v }

/-- Closed instance of the generating launch. The final event of the
prefix is the second barrier return of rank 0, thread 0 in CTA 0. -/
theorem k23_dd70_fixture :
    ∃ (s : Schedule) (y : State) (pre : Trace),
      Run (launch physical) ((launch physical).initial input) s y ∧
      y.trace = pre ++ [(A 0 0, BlocksCut.half Bool.true 0 256 3)] ∧
      K23Forced 2 2 0 0 input y.mem ∧ K23SumsInt 2 2 1 0 0 y.mem := by
  obtain ⟨_, x, y, t, _, _, ht, tr, _, _, mix⟩ := k23_dd70_fires physical
  exact ⟨t, y, x.trace, ht, tr, mix⟩

#axiomsClean k23_dd70_fixture
#print axioms k23_dd70_fixture

/-- Concrete second input. Only the two destination regions differ from
the all-one integer fixture. -/
def cleared : DistState := Setup.mem ⟨physical, Bool.true⟩

noncomputable abbrev clearedLaunch :=
  genK23Launch k23N2Plan (env physical) cleared 2 2 1 1 1

private theorem one_ne_zero : (VeriTile.Triton.MemCell.of .int 1) ≠ .of .int 0 := by
  intro h
  have hr := congrArg (fun v : VeriTile.Triton.MemCell => v.readAs .int) h
  exact (by decide : (some (1 : Int)) ≠ some 0) hr

/-- The initial scratch values alone cannot witness the forced-store conclusion. -/
theorem k23_dd70_initial_not_forced : ¬ K23Forced 2 2 0 0 cleared cleared := by
  intro h
  exact one_ne_zero (h.2 rfl 0 (by decide)).symm

#axiomsClean k23_dd70_initial_not_forced

/-- The DD:70 prefix changes all four forced cells of the selected column
from zero to one. This concerns the return, before the subsequent rewrite. -/
theorem k23_dd70_changed :
    ∃ (s : Schedule) (y : State) (pre : Trace),
      Run clearedLaunch (clearedLaunch.initial cleared) s y ∧
      y.trace = pre ++ [(A 0 0, BlocksCut.half Bool.true 0 256 3)] ∧
      K23Forced 2 2 0 0 cleared y.mem ∧ K23SumsInt 2 2 1 0 0 y.mem ∧
      ∀ j < 2, ∀ q ∈ [pebAddr 2 2 0 0 j, prbAddr 2 0 0 j],
        cleared.cell q = .of .int 0 ∧ y.mem.cell q = .of .int 1 ∧ y.mem.cell q ≠ cleared.cell q := by
  obtain ⟨_, x, y, t, _, _, ht, tr, _, _, hf, hs⟩ := fires ⟨physical, Bool.true⟩
  refine ⟨t, y, x.trace, ht, tr, hf, hs, ?_⟩
  intro j hj q hq
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hq
  rcases hq with rfl | rfl
  · rw [hf.1 (by decide) (by decide) j hj]
    interval_cases j <;> exact ⟨rfl, rfl, one_ne_zero⟩
  · rw [hf.2 rfl j hj]
    interval_cases j <;> exact ⟨rfl, rfl, one_ne_zero⟩

#axiomsClean k23_dd70_changed
#print axioms k23_dd70_changed

end MixWitness

end VeriTile.Bench.DeepEP.GeneratedK23
