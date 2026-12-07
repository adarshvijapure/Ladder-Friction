"""run_tests.py — full manual test runner (no pytest needed)."""
import math, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ladder_solver import solve_ladder_friction, VALID_TARGETS

G   = 9.81
TOL = 1e-2
KNOWN = {"L": 4.0, "theta_deg": 60.0, "m_ladder": 15.0, "m_person": 90.0, "mu_A": 0.25, "mu_B": 0.0}

# ── T1 Benchmark ──────────────────────────────────────────────────────────────
sol = solve_ladder_friction(KNOWN, "s")[0]
assert abs(sol["s"]   - 1.6874)   < TOL
assert abs(sol["N_A"] - 1030.05)  < TOL
assert abs(sol["N_B"] - 257.5125) < TOL
assert abs(sol["F_A"] - 0.25 * sol["N_A"]) < TOL
assert isinstance(sol["steps"], list) and len(sol["steps"]) > 0
print("T1 benchmark: PASS")

# ── T2 Residuals ──────────────────────────────────────────────────────────────
def residuals(known, target):
    s2 = solve_ladder_friction(known, target, g=G)[0]
    L  = s2.get("L", known.get("L"))
    th = math.radians(s2.get("theta_deg", known.get("theta_deg")))
    mL = known.get("m_ladder",0); mP = s2.get("m_person", known.get("m_person",0))
    mB = known.get("m_bucket",0); sv = s2.get("s", known.get("s",0))
    d  = known.get("d",0)
    muA = s2.get("mu_A", known.get("mu_A")); muB = s2.get("mu_B", known.get("mu_B",0))
    P2  = s2.get("P", known.get("P",0));     hP  = s2.get("h_P", known.get("h_P",0))
    Pd  = known.get("P_dir",1)
    NA = s2["N_A"]; NB = s2["N_B"]
    FA = muA*NA; FB = muB*NB
    WL = mL*G; WP = mP*G; WBB = mB*G
    r1 = FA - NB + Pd*P2
    r2 = NA + FB - WL - WP - WBB
    r3 = NB*L*math.sin(th)+FB*L*math.cos(th)-WL*(L/2)*math.cos(th)-WP*sv*math.cos(th)-WBB*d*math.cos(th)-Pd*P2*hP*math.sin(th)
    assert abs(r1)<1e-4, f"SFx={r1:.2e}"; assert abs(r2)<1e-4, f"SFy={r2:.2e}"; assert abs(r3)<1e-4, f"SM={r3:.2e}"

residuals(KNOWN, "s")
print("T2a residuals benchmark: PASS")
rough = {k:v for k,v in KNOWN.items() if k != "mu_A"}
rough["mu_B"] = 0.15; rough["s"] = 1.5
residuals(rough, "mu_A")
print("T2b residuals rough wall: PASS")

# ── T3 Theta ──────────────────────────────────────────────────────────────────
muA3 = 0.4; exp3 = math.degrees(math.atan(1/(2*muA3)))
sol3 = solve_ladder_friction({"L":5,"m_ladder":20,"m_person":0,"mu_A":muA3,"mu_B":0},"theta_deg")[0]
assert abs(sol3["theta_deg"] - exp3) < 0.02
print("T3 theta formula: PASS")

# ── T4 Rough wall ─────────────────────────────────────────────────────────────
ss = solve_ladder_friction(KNOWN,"s")[0]["s"]
sr = solve_ladder_friction({**KNOWN,"mu_B":0.15},"s")[0]
assert sr["s"] > ss and sr["N_B"] > 0
print("T4 rough wall: PASS")

# ── T5/T6 Applied force ───────────────────────────────────────────────────────
s0 = solve_ladder_friction(KNOWN,"s")[0]["s"]
assert solve_ladder_friction({**KNOWN,"P":50,"h_P":2,"P_dir":1},"s")[0]["s"] > s0
assert solve_ladder_friction({**KNOWN,"P":50,"h_P":2,"P_dir":-1},"s")[0]["s"] < s0
print("T5/T6 applied force: PASS")

# ── T7 Bucket ─────────────────────────────────────────────────────────────────
sn = solve_ladder_friction(KNOWN,"s")[0]["s"]
assert solve_ladder_friction({**KNOWN,"m_bucket":20,"d":3.5},"s")[0]["s"] < sn
sol7 = solve_ladder_friction({**KNOWN,"m_bucket":20,"d":0.1},"s")[0]
assert 0 <= sol7["s"] <= KNOWN["L"] and sol7["N_A"] > 0
print("T7 bucket: PASS")

# ── T8 N_A target ────────────────────────────────────────────────────────────
assert "N_A" in VALID_TARGETS
kna = {**KNOWN, "s": 1.5}
sna  = solve_ladder_friction(kna, "N_A", g=G)[0]
srxn = solve_ladder_friction(kna, "reactions", g=G)[0]
assert abs(sna["N_A"] - srxn["N_A"]) < TOL, f"N_A mismatch"
assert sna["N_A"] > 0
W_tot = (KNOWN["m_ladder"] + KNOWN["m_person"]) * G
assert abs(sna["N_A"] - W_tot) < TOL, f"N_A != W_total: {sna['N_A']:.2f} vs {W_tot:.2f}"
assert sna["target"] == "N_A"
assert sna["is_stable"] is True
assert solve_ladder_friction({**kna,"s":3.9},"N_A",g=G)[0]["is_stable"] is False
for k in ("N_A","N_B","F_A","F_B","mu_A_required","is_stable","steps"):
    assert k in sna, f"missing key {k}"
# equilibrium residuals (reactions mode: F_A is required friction, not mu_A*N_A)
th = math.radians(KNOWN["theta_deg"]); L4 = 4.0; c4 = 2.0
s4 = 1.5
WL4 = KNOWN["m_ladder"]*G; WP4 = KNOWN["m_person"]*G
NA4 = sna["N_A"]; NB4 = sna["N_B"]; FA4 = sna["F_A"]
# SFx: F_A_required - N_B = 0 (smooth wall, P=0)
assert abs(FA4 - NB4) < 1e-4, f"SFx fail: FA={FA4:.2f} NB={NB4:.2f}"
# SFy: N_A - W_total = 0 (smooth wall)
assert abs(NA4 - WL4 - WP4) < 1e-4, f"SFy fail: NA={NA4:.2f}"
# SM_A: NB*L*sin(th) - WL*c*cos(th) - WP*s*cos(th) = 0
assert abs(NB4*L4*math.sin(th) - WL4*c4*math.cos(th) - WP4*s4*math.cos(th)) < 1e-4, "SM fail"
print("T8 target=N_A: PASS")

# ── T9 N_B target ────────────────────────────────────────────────────────────
assert "N_B" in VALID_TARGETS
knb = {**KNOWN, "s": 1.5}
snb  = solve_ladder_friction(knb, "N_B", g=G)[0]
srx2 = solve_ladder_friction(knb, "reactions", g=G)[0]
assert abs(snb["N_B"] - srx2["N_B"]) < TOL
assert snb["N_B"] >= 0
assert snb["target"] == "N_B"
# analytical N_B for smooth wall: (W_l*c + W_p*s)*cos(th) / (L*sin(th))
th2  = math.radians(60.0)
exp_NB = (KNOWN["m_ladder"]*G*2.0*math.cos(th2) + KNOWN["m_person"]*G*1.5*math.cos(th2)) / (4.0*math.sin(th2))
assert abs(snb["N_B"] - exp_NB) < TOL, f"N_B analytical mismatch: {snb['N_B']:.4f} vs {exp_NB:.4f}"
# N_B increases with s
assert solve_ladder_friction({**knb,"s":3.0},"N_B",g=G)[0]["N_B"] > solve_ladder_friction({**knb,"s":1.0},"N_B",g=G)[0]["N_B"]
# rough wall reduces N_B
assert solve_ladder_friction({**knb,"mu_B":0.2},"N_B",g=G)[0]["N_B"] < snb["N_B"]
print("T9 target=N_B: PASS")

print()
print("=" * 55)
print("ALL TESTS PASSED (T1-T9, including N_A and N_B targets)")
print("=" * 55)
