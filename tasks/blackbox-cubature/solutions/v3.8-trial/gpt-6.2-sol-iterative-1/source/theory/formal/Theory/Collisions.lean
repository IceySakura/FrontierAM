import Theory.Net

namespace Cubature

open scoped BigOperators

/-- Equal observed prefix fibres imply the ordered-pair count used by the
one-group Haar computation. The hypothesis concerns occupied fibres only. -/
theorem occupied_prefix_pairs {P C : Type*} [Fintype P] [DecidableEq C]
    (code : P → C) (b : ℕ)
    (h : ∀ i : P, (Finset.univ.filter (fun j => code j = code i)).card = b) :
    (∑ i : P, ∑ j : P, if code j = code i then (1 : ℝ) else 0) =
      (Fintype.card P : ℝ) * (b : ℝ) := by
  classical
  have one (i : P) :
      (∑ j : P, if code j = code i then (1 : ℝ) else 0) = (b : ℝ) := by
    rw [← Finset.sum_filter]
    simp [h i]
  simp_rw [one]
  simp

/-- Exact three-coordinate gain from the eight prefix collision counts.
`a₀`, `b₀`, `c₀` test common prefixes at the Haar levels; `a₁`, `b₁`,
`c₁` test the same prefixes with one extra bit. The index type here
represents the ordered pairs, including the diagonal. -/
theorem three_haar_gain_from_collisions {I : Type*} [Fintype I]
    (m l : ℕ) (n : ℝ) (hn : n ≠ 0)
    (a₀ a₁ b₀ b₁ c₀ c₁ : I → ℝ)
    (h000 : (∑ i, a₀ i*b₀ i*c₀ i) / n = prefixPairs m l)
    (h100 : (∑ i, a₁ i*b₀ i*c₀ i) / n = prefixPairs m (l+1))
    (h010 : (∑ i, a₀ i*b₁ i*c₀ i) / n = prefixPairs m (l+1))
    (h001 : (∑ i, a₀ i*b₀ i*c₁ i) / n = prefixPairs m (l+1))
    (h110 : (∑ i, a₁ i*b₁ i*c₀ i) / n = prefixPairs m (l+2))
    (h101 : (∑ i, a₁ i*b₀ i*c₁ i) / n = prefixPairs m (l+2))
    (h011 : (∑ i, a₀ i*b₁ i*c₁ i) / n = prefixPairs m (l+2))
    (h111 : (∑ i, a₁ i*b₁ i*c₁ i) / n = prefixPairs m (l+3)) :
    (∑ i, (2*a₁ i-a₀ i)*(2*b₁ i-b₀ i)*(2*c₁ i-c₀ i)) / n =
      localGain m 3 l := by
  have h (i : I) :
      (2*a₁ i-a₀ i)*(2*b₁ i-b₀ i)*(2*c₁ i-c₀ i) =
        8*(a₁ i*b₁ i*c₁ i)-4*(a₁ i*b₁ i*c₀ i)-4*(a₁ i*b₀ i*c₁ i)-
        4*(a₀ i*b₁ i*c₁ i)+2*(a₁ i*b₀ i*c₀ i)+2*(a₀ i*b₁ i*c₀ i)+
        2*(a₀ i*b₀ i*c₁ i)-(a₀ i*b₀ i*c₀ i) := by ring
  simp only [h,Finset.sum_sub_distrib,Finset.sum_add_distrib,← Finset.mul_sum,
    sub_div,add_div,mul_div_assoc,h000,h001,h010,h011,h100,h101,h110,h111,localGain]
  ring

end Cubature
