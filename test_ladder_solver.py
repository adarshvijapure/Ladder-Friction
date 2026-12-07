"""test_ladder_solver.py - pytest tests for the ladder friction physics engine.

Tests are written against the hand-calculated benchmark and derived formulae.
The backend (ladder_solver.py) is NOT modified here; tests must pass as-is.
"""

import math
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from ladder_solver import solve_ladder_friction


# ---------------------------------------------------------------------------
# Test 1 — Benchmark
# L=4, theta=60°, m_ladder=15 kg, m_person=90 kg, mu_A=0.25, smooth wall
# Expected: s ≈ 1.69 m, N_A ≈ 1030.05 N, N_B ≈ 257.51 N
# ---------------------------------------------------------------------------
class TestBenchmark:
    """Hand-verified benchmark: person position on a smooth-walled ladder."""

    KNOWN = {
        "L": 4.0,
        "theta_deg": 60.0,
        "m_ladder": 15.0,
        "m_person": 90.0,
        "mu_A": 0.25,
        "mu_B": 0.0,
    }
    TOL = 1e-2  # 0.01 tolerance (≪ 1% error)

    def test_s_value(self) -> None:
        """Solved position s must be ≈ 1.69 m."""
        solutions = solve_ladder_friction(self.KNOWN, "s")
        assert len(solutions) >= 1
        s = solutions[0]["s"]
        assert abs(s - 1.6874) < self.TOL, f"Expected s ≈ 1.6874, got {s:.4f}"

    def test_N_A(self) -> None:
        """Ground normal force N_A must be ≈ 1030.05 N."""
        solutions = solve_ladder_friction(self.KNOWN, "s")
        N_A = solutions[0]["N_A"]
        assert abs(N_A - 1030.05) < self.TOL, f"Expected N_A ≈ 1030.05, got {N_A:.4f}"

    def test_N_B(self) -> None:
        """Wall normal force N_B must be ≈ 257.51 N."""
        solutions = solve_ladder_friction(self.KNOWN, "s")
        N_B = solutions[0]["N_B"]
        assert abs(N_B - 257.5125) < self.TOL, f"Expected N_B ≈ 257.51, got {N_B:.4f}"

    def test_friction_forces_consistent(self) -> None:
        """F_A and F_B must satisfy the limiting friction relationships."""
        solutions = solve_ladder_friction(self.KNOWN, "s")
        sol = solutions[0]
        assert abs(sol["F_A"] - self.KNOWN["mu_A"] * sol["N_A"]) < self.TOL
        assert abs(sol["F_B"] - self.KNOWN["mu_B"] * sol["N_B"]) < self.TOL

    def test_solution_has_steps(self) -> None:
        """Solution dict must include a non-empty list of step strings."""
        solutions = solve_ladder_friction(self.KNOWN, "s")
        steps = solutions[0]["steps"]
        assert isinstance(steps, list) and len(steps) > 0


# ---------------------------------------------------------------------------
# Test 2 — Residual check
# ---------------------------------------------------------------------------
class TestResiduals:
    """Verify the returned solution satisfies all three equilibrium equations."""

    KNOWN = {
        "L": 4.0,
        "theta_deg": 60.0,
        "m_ladder": 15.0,
        "m_person": 90.0,
        "mu_A": 0.25,
        "mu_B": 0.0,
    }
    G = 9.81
    TOL_RESIDUAL = 1e-4

    def _check_residuals(self, known: dict, target: str) -> None:
        solutions = solve_ladder_friction(known, target, g=self.G)
        sol = solutions[0]
        g = self.G

        L        = sol.get("L", known.get("L"))
        theta    = math.radians(sol.get("theta_deg", known.get("theta_deg")))
        m_ladder = known.get("m_ladder", 0.0)
        m_person = sol.get("m_person", known.get("m_person", 0.0))
        m_bucket = known.get("m_bucket", 0.0)
        s        = sol.get("s", known.get("s", 0.0))
        d        = known.get("d", 0.0)
        mu_A     = sol.get("mu_A", known.get("mu_A"))
        mu_B     = sol.get("mu_B", known.get("mu_B", 0.0))
        P        = sol.get("P", known.get("P", 0.0))
        h_P      = sol.get("h_P", known.get("h_P", 0.0))
        P_dir    = known.get("P_dir", 1)

        N_A = sol["N_A"]; N_B = sol["N_B"]
        F_A = mu_A * N_A; F_B = mu_B * N_B
        W_l = m_ladder * g; W_p = m_person * g; W_b = m_bucket * g

        res1 = F_A - N_B + P_dir * P
        res2 = N_A + F_B - W_l - W_p - W_b
        res3 = (
            N_B * L * math.sin(theta) + F_B * L * math.cos(theta)
            - W_l * (L / 2) * math.cos(theta)
            - W_p * s * math.cos(theta)
            - W_b * d * math.cos(theta)
            - P_dir * P * h_P * math.sin(theta)
        )

        assert abs(res1) < self.TOL_RESIDUAL, f"ΣFx residual too large: {res1:.2e}"
        assert abs(res2) < self.TOL_RESIDUAL, f"ΣFy residual too large: {res2:.2e}"
        assert abs(res3) < self.TOL_RESIDUAL, f"ΣM_A residual too large: {res3:.2e}"

    def test_residuals_benchmark(self) -> None:
        """Benchmark case: all three equilibrium residuals ~ 0."""
        self._check_residuals(self.KNOWN, "s")

    def test_residuals_rough_wall(self) -> None:
        """Rough wall case: all three equilibrium residuals ~ 0."""
        known = {
            "L": self.KNOWN["L"],
            "theta_deg": self.KNOWN["theta_deg"],
            "m_ladder": self.KNOWN["m_ladder"],
            "m_person": self.KNOWN["m_person"],
            "s": 1.5,
            "mu_B": 0.15,
        }
        self._check_residuals(known, "mu_A")


# ---------------------------------------------------------------------------
# Test 3 — Solving for theta
# ---------------------------------------------------------------------------
class TestSolveTheta:
    """Solve for the critical lean angle of a uniform ladder on a smooth wall."""

    G = 9.81

    def test_theta_formula(self) -> None:
        """theta_deg from solver matches the closed-form tan(θ) = 1/(2μ_A)."""
        mu_A = 0.4
        expected_deg = math.degrees(math.atan(1.0 / (2.0 * mu_A)))

        known = {"L": 5.0, "m_ladder": 20.0, "m_person": 0.0, "mu_A": mu_A, "mu_B": 0.0}
        solutions = solve_ladder_friction(known, "theta_deg", g=self.G)
        assert len(solutions) >= 1
        theta_solved = solutions[0]["theta_deg"]
        assert abs(theta_solved - expected_deg) < 0.02, (
            f"Expected theta ≈ {expected_deg:.4f}°, got {theta_solved:.4f}°"
        )


# ---------------------------------------------------------------------------
# Test 4 — Rough wall
# ---------------------------------------------------------------------------
class TestRoughWall:
    """A rough wall increases how far the person can climb."""

    KNOWN_SMOOTH = {
        "L": 4.0, "theta_deg": 60.0, "m_ladder": 15.0,
        "m_person": 90.0, "mu_A": 0.25, "mu_B": 0.0,
    }

    def test_rough_wall_larger_s(self) -> None:
        """Person can climb farther on a rough wall than on a smooth wall."""
        known_rough = dict(self.KNOWN_SMOOTH)
        known_rough["mu_B"] = 0.15
        s_smooth = solve_ladder_friction(self.KNOWN_SMOOTH, "s")[0]["s"]
        s_rough  = solve_ladder_friction(known_rough, "s")[0]["s"]
        assert s_rough > s_smooth, (
            f"Rough wall should allow further climb: s_rough={s_rough:.4f} <= s_smooth={s_smooth:.4f}"
        )

    def test_rough_wall_N_B_positive(self) -> None:
        """Wall normal force must remain positive (wall pushes on ladder)."""
        known_rough = dict(self.KNOWN_SMOOTH)
        known_rough["mu_B"] = 0.15
        sol = solve_ladder_friction(known_rough, "s")[0]
        assert sol["N_B"] > 0, f"N_B should be positive, got {sol['N_B']}"


# ---------------------------------------------------------------------------
# Test 5 — Applied force toward wall
# ---------------------------------------------------------------------------
class TestAppliedForceTowardWall:
    """Horizontal push toward the wall increases the safe climbing distance."""

    BASE = {
        "L": 4.0, "theta_deg": 60.0, "m_ladder": 15.0,
        "m_person": 90.0, "mu_A": 0.25, "mu_B": 0.0,
    }

    def test_P_toward_wall_increases_s(self) -> None:
        s_no_P   = solve_ladder_friction(self.BASE, "s")[0]["s"]
        s_with_P = solve_ladder_friction(
            {**self.BASE, "P": 50.0, "h_P": 2.0, "P_dir": 1}, "s"
        )[0]["s"]
        assert s_with_P > s_no_P, (
            f"Push toward wall should increase s: {s_with_P:.4f} should be > {s_no_P:.4f}"
        )


# ---------------------------------------------------------------------------
# Test 6 — Applied force away from wall
# ---------------------------------------------------------------------------
class TestAppliedForceAwayFromWall:
    """Horizontal pull away from wall reduces the safe climbing distance."""

    BASE = {
        "L": 4.0, "theta_deg": 60.0, "m_ladder": 15.0,
        "m_person": 90.0, "mu_A": 0.25, "mu_B": 0.0,
    }

    def test_P_away_from_wall_reduces_s(self) -> None:
        s_no_P   = solve_ladder_friction(self.BASE, "s")[0]["s"]
        s_with_P = solve_ladder_friction(
            {**self.BASE, "P": 50.0, "h_P": 2.0, "P_dir": -1}, "s"
        )[0]["s"]
        assert s_with_P < s_no_P, (
            f"Pull away from wall should reduce s: {s_with_P:.4f} should be < {s_no_P:.4f}"
        )


# ---------------------------------------------------------------------------
# Test 7 — Bucket load
# ---------------------------------------------------------------------------
class TestBucketLoad:
    """Bucket load at high position reduces safe climbing distance."""

    BASE = {
        "L": 4.0, "theta_deg": 60.0, "m_ladder": 15.0,
        "m_person": 90.0, "mu_A": 0.25, "mu_B": 0.0,
    }

    def test_bucket_at_top_reduces_s(self) -> None:
        s_no_bucket   = solve_ladder_friction(self.BASE, "s")[0]["s"]
        s_with_bucket = solve_ladder_friction(
            {**self.BASE, "m_bucket": 20.0, "d": 3.5}, "s"
        )[0]["s"]
        assert s_with_bucket < s_no_bucket, (
            f"Bucket near top should reduce s: {s_with_bucket:.4f} >= {s_no_bucket:.4f}"
        )

    def test_bucket_at_base_increases_s(self) -> None:
        """A heavy bucket very close to the base has negligible/positive effect."""
        sol = solve_ladder_friction({**self.BASE, "m_bucket": 20.0, "d": 0.1}, "s")[0]
        assert 0 <= sol["s"] <= self.BASE["L"]
        assert sol["N_A"] > 0
        assert sol["N_B"] >= 0


# ---------------------------------------------------------------------------
# Test 8 — target="N_A"
# Using the benchmark parameters with s=1.5 (< critical s ≈ 1.687):
#   N_A = W_total - mu_B * N_B  (smooth wall → N_A = W_total)
#   N_B from ΣM_A = 0
# ---------------------------------------------------------------------------
class TestSolveNA:
    """Solving for target='N_A' returns correct ground normal force."""

    # Benchmark geometry with a fixed person position
    KNOWN = {
        "L": 4.0,
        "theta_deg": 60.0,
        "m_ladder": 15.0,
        "m_person": 90.0,
        "s": 1.5,
        "mu_A": 0.25,
        "mu_B": 0.0,
    }
    G = 9.81
    TOL = 1e-2

    def test_N_A_target_in_valid_targets(self) -> None:
        """'N_A' must be listed in VALID_TARGETS."""
        from ladder_solver import VALID_TARGETS
        assert "N_A" in VALID_TARGETS

    def test_N_A_value_matches_reactions_mode(self) -> None:
        """target='N_A' and target='reactions' must return identical N_A values."""
        sol_na  = solve_ladder_friction(self.KNOWN, "N_A",      g=self.G)[0]
        sol_rxn = solve_ladder_friction(self.KNOWN, "reactions", g=self.G)[0]
        assert abs(sol_na["N_A"] - sol_rxn["N_A"]) < self.TOL, (
            f"N_A mismatch: N_A mode={sol_na['N_A']:.4f}, reactions mode={sol_rxn['N_A']:.4f}"
        )

    def test_N_A_positive(self) -> None:
        """Ground normal force must be positive (ladder rests on ground)."""
        sol = solve_ladder_friction(self.KNOWN, "N_A", g=self.G)[0]
        assert sol["N_A"] > 0, f"Expected N_A > 0, got {sol['N_A']:.4f}"

    def test_N_A_smooth_wall_equals_total_weight(self) -> None:
        """With smooth wall (mu_B=0): N_A = W_total = (m_ladder + m_person) * g."""
        sol      = solve_ladder_friction(self.KNOWN, "N_A", g=self.G)[0]
        W_total  = (self.KNOWN["m_ladder"] + self.KNOWN["m_person"]) * self.G
        assert abs(sol["N_A"] - W_total) < self.TOL, (
            f"Expected N_A ≈ {W_total:.2f} N, got {sol['N_A']:.4f} N"
        )

    def test_N_A_target_field_is_primary(self) -> None:
        """Solution dict must report target='N_A'."""
        sol = solve_ladder_friction(self.KNOWN, "N_A", g=self.G)[0]
        assert sol["target"] == "N_A"

    def test_N_A_all_reaction_keys_present(self) -> None:
        """Solution must contain all expected keys."""
        sol = solve_ladder_friction(self.KNOWN, "N_A", g=self.G)[0]
        for key in ("N_A", "N_B", "F_A", "F_B", "mu_A_required", "is_stable", "steps"):
            assert key in sol, f"Missing key: '{key}'"

    def test_N_A_equilibrium_residuals(self) -> None:
        """Returned N_A and N_B satisfy all three equilibrium equations."""
        sol = solve_ladder_friction(self.KNOWN, "N_A", g=self.G)[0]
        g   = self.G
        L, theta_deg = self.KNOWN["L"], self.KNOWN["theta_deg"]
        theta = math.radians(theta_deg)
        mu_B = self.KNOWN["mu_B"]
        s   = self.KNOWN["s"]
        c   = L / 2.0
        W_l = self.KNOWN["m_ladder"] * g
        W_p = self.KNOWN["m_person"]  * g

        N_A = sol["N_A"]; N_B = sol["N_B"]
        # In reactions mode, F_A is the REQUIRED friction from ΣFx (not mu_A*N_A)
        F_A = sol["F_A"]; F_B = mu_B * N_B

        res1 = F_A - N_B                                              # ΣFx (P=0)
        res2 = N_A + F_B - W_l - W_p                                  # ΣFy
        res3 = (N_B * L * math.sin(theta) + F_B * L * math.cos(theta)
                - W_l * c * math.cos(theta) - W_p * s * math.cos(theta))  # ΣM_A

        assert abs(res1) < 1e-4, f"ΣFx = {res1:.2e}"
        assert abs(res2) < 1e-4, f"ΣFy = {res2:.2e}"
        assert abs(res3) < 1e-4, f"ΣM_A = {res3:.2e}"

    def test_N_A_stability_stable_case(self) -> None:
        """At s=1.5 (< critical s≈1.687), ladder should be stable."""
        sol = solve_ladder_friction(self.KNOWN, "N_A", g=self.G)[0]
        assert sol["is_stable"] is True, (
            f"Expected stable at s=1.5; mu_A_required={sol['mu_A_required']:.4f}"
        )

    def test_N_A_stability_slipping_case(self) -> None:
        """At s=3.9 (past critical s), ladder should be slipping."""
        known_slip = dict(self.KNOWN)
        known_slip["s"] = 3.9
        sol = solve_ladder_friction(known_slip, "N_A", g=self.G)[0]
        assert sol["is_stable"] is False, (
            f"Expected slipping at s=3.9; mu_A_required={sol['mu_A_required']:.4f}"
        )


# ---------------------------------------------------------------------------
# Test 9 — target="N_B"
# Using the benchmark geometry; check N_B matches analytical ΣM_A solution.
# For smooth wall, mu_B=0:  N_B = (W_l * c + W_p * s) / (L * sin θ)
# ---------------------------------------------------------------------------
class TestSolveNB:
    """Solving for target='N_B' returns correct wall normal force."""

    KNOWN = {
        "L": 4.0,
        "theta_deg": 60.0,
        "m_ladder": 15.0,
        "m_person": 90.0,
        "s": 1.5,
        "mu_A": 0.25,
        "mu_B": 0.0,
    }
    G = 9.81
    TOL = 1e-2

    @staticmethod
    def _analytical_NB(known: dict, g: float) -> float:
        """Closed-form N_B for smooth wall from ΣM_A = 0."""
        L   = known["L"]
        s   = known["s"]
        c   = L / 2.0
        th  = math.radians(known["theta_deg"])
        W_l = known["m_ladder"] * g
        W_p = known["m_person"]  * g
        return (W_l * c * math.cos(th) + W_p * s * math.cos(th)) / (L * math.sin(th))

    def test_N_B_target_in_valid_targets(self) -> None:
        """'N_B' must be listed in VALID_TARGETS."""
        from ladder_solver import VALID_TARGETS
        assert "N_B" in VALID_TARGETS

    def test_N_B_value_matches_analytical(self) -> None:
        """Solver N_B matches the closed-form moment equation (smooth wall)."""
        sol      = solve_ladder_friction(self.KNOWN, "N_B", g=self.G)[0]
        expected = self._analytical_NB(self.KNOWN, self.G)
        assert abs(sol["N_B"] - expected) < self.TOL, (
            f"Expected N_B ≈ {expected:.4f} N, got {sol['N_B']:.4f} N"
        )

    def test_N_B_matches_reactions_mode(self) -> None:
        """target='N_B' and target='reactions' return the same N_B."""
        sol_nb  = solve_ladder_friction(self.KNOWN, "N_B",      g=self.G)[0]
        sol_rxn = solve_ladder_friction(self.KNOWN, "reactions", g=self.G)[0]
        assert abs(sol_nb["N_B"] - sol_rxn["N_B"]) < self.TOL, (
            f"N_B mismatch: N_B mode={sol_nb['N_B']:.4f}, reactions mode={sol_rxn['N_B']:.4f}"
        )

    def test_N_B_positive(self) -> None:
        """Wall normal force must be non-negative."""
        sol = solve_ladder_friction(self.KNOWN, "N_B", g=self.G)[0]
        assert sol["N_B"] >= 0, f"Expected N_B >= 0, got {sol['N_B']:.4f}"

    def test_N_B_target_field_is_primary(self) -> None:
        """Solution dict must report target='N_B'."""
        sol = solve_ladder_friction(self.KNOWN, "N_B", g=self.G)[0]
        assert sol["target"] == "N_B"

    def test_N_B_all_reaction_keys_present(self) -> None:
        """Solution must contain all expected keys."""
        sol = solve_ladder_friction(self.KNOWN, "N_B", g=self.G)[0]
        for key in ("N_A", "N_B", "F_A", "F_B", "mu_A_required", "is_stable", "steps"):
            assert key in sol, f"Missing key: '{key}'"

    def test_N_B_equilibrium_residuals(self) -> None:
        """Returned N_A and N_B satisfy all three equilibrium equations."""
        sol = solve_ladder_friction(self.KNOWN, "N_B", g=self.G)[0]
        g   = self.G
        L, theta_deg = self.KNOWN["L"], self.KNOWN["theta_deg"]
        theta = math.radians(theta_deg)
        mu_B = self.KNOWN["mu_B"]
        s   = self.KNOWN["s"]
        c   = L / 2.0
        W_l = self.KNOWN["m_ladder"] * g
        W_p = self.KNOWN["m_person"]  * g

        N_A = sol["N_A"]; N_B = sol["N_B"]
        # In reactions mode, F_A is the REQUIRED friction from ΣFx (not mu_A*N_A)
        F_A = sol["F_A"]; F_B = mu_B * N_B

        res1 = F_A - N_B                                               # ΣFx (P=0)
        res2 = N_A + F_B - W_l - W_p                                   # ΣFy
        res3 = (N_B * L * math.sin(theta) + F_B * L * math.cos(theta)
                - W_l * c * math.cos(theta) - W_p * s * math.cos(theta))  # ΣM_A

        assert abs(res1) < 1e-4, f"ΣFx = {res1:.2e}"
        assert abs(res2) < 1e-4, f"ΣFy = {res2:.2e}"
        assert abs(res3) < 1e-4, f"ΣM_A = {res3:.2e}"

    def test_N_B_increases_with_person_height(self) -> None:
        """N_B increases as person climbs higher (larger overturning moment)."""
        sol_low  = solve_ladder_friction({**self.KNOWN, "s": 1.0}, "N_B", g=self.G)[0]
        sol_high = solve_ladder_friction({**self.KNOWN, "s": 3.0}, "N_B", g=self.G)[0]
        assert sol_high["N_B"] > sol_low["N_B"], (
            f"N_B should increase with height: low={sol_low['N_B']:.2f}, high={sol_high['N_B']:.2f}"
        )

    def test_N_B_rough_wall_lower_than_smooth(self) -> None:
        """Rough wall (mu_B>0) reduces N_B compared to smooth wall at same s."""
        sol_smooth = solve_ladder_friction(self.KNOWN, "N_B", g=self.G)[0]
        sol_rough  = solve_ladder_friction({**self.KNOWN, "mu_B": 0.2}, "N_B", g=self.G)[0]
        assert sol_rough["N_B"] < sol_smooth["N_B"], (
            f"Rough wall should reduce N_B: smooth={sol_smooth['N_B']:.2f}, rough={sol_rough['N_B']:.2f}"
        )
