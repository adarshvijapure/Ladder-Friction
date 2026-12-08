"""ladder_solver.py - Pure-Python physics engine for ladder friction.

Conventions & Equilibrium:
- Origin A at ladder base (0, 0). Wall on the right at x = L*cos(theta).
- B is top of ladder at (L*cos(theta), L*sin(theta)).
- Forces:
    N_A: Ground normal force, acts +y (upwards).
    F_A = mu_A * N_A: Ground friction force, acts +x (toward wall, limiting friction).
    N_B: Wall normal force, acts -x (pushing left away from wall).
    F_B = mu_B * N_B: Wall friction force, acts +y (upwards, limiting friction).
    W_ladder = m_ladder * g: Ladder weight at c_ladder (default L/2).
    W_person = m_person * g: Person weight at distance s along ladder.
    W_bucket = m_bucket * g: Bucket weight at distance d along ladder.
    P: Optional horizontal force at distance h_P along ladder.
       P_dir = +1 (toward wall, +x) or -1 (away from wall, -x).
- Equilibrium Equations (F_A = mu_A*N_A, F_B = mu_B*N_B substituted):
    Sum F_x = 0:  mu_A*N_A - N_B + P_dir*P = 0
    Sum F_y = 0:  N_A + mu_B*N_B - W_ladder - W_person - W_bucket = 0
    Sum M_A = 0 (CCW positive about A):
        N_B * L * sin(theta) + mu_B*N_B * L * cos(theta)
        - W_ladder * c_ladder * cos(theta)
        - W_person * s * cos(theta)
        - W_bucket * d * cos(theta)
        - P_dir * P * h_P * sin(theta) = 0
- Always 3 unknowns solved simultaneously:
    Normal mode  (target in core set): [target, N_A, N_B]
    N_A / N_B mode                  : [N_A, N_B, third_var]
"""

from __future__ import annotations
import math
from typing import Any, Dict, List, Optional
import sympy as sp

# ---------------------------------------------------------------------------
# Public constants
# ---------------------------------------------------------------------------

# Core targets (the third unknown when N_A or N_B is selected)
CORE_TARGETS: list[str] = ["s", "theta_deg", "mu_A", "mu_B", "P", "h_P", "m_person", "L"]

# Full set accepted by solve_ladder_friction()
VALID_TARGETS: set[str] = set(CORE_TARGETS) | {"N_A", "N_B", "reactions"}

# Targets where N_A / N_B are the headline unknowns and a third var is needed
_NORMAL_TARGETS: set[str] = {"N_A", "N_B"}

# Legacy alias kept so older imports still work
_REACTION_LIKE_TARGETS: set[str] = {"reactions", "N_A", "N_B"}

# Units for display (used by app.py)
TARGET_UNITS: dict[str, str] = {
    "s": "m",
    "theta_deg": "°",
    "mu_A": "",
    "mu_B": "",
    "P": "N",
    "h_P": "m",
    "m_person": "kg",
    "L": "m",
    "N_A": "N",
    "N_B": "N",
}


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def _validate_inputs(
    known: Dict[str, Any],
    target: str,
    third_var: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate inputs and return a sanitised dictionary with defaults.

    Parameters
    ----------
    known     : user-supplied parameter dict (None values = unknowns)
    target    : primary unknown to report as headline result
    third_var : for target='N_A'/'N_B', the third unknown solved alongside N_A, N_B
    """
    if target not in VALID_TARGETS:
        raise ValueError(
            f"Invalid target '{target}'. Allowed: {sorted(VALID_TARGETS)}"
        )

    # For N_A/N_B mode the three unknowns are N_A, N_B, third_var.
    # If third_var is already in known (all params given), we fall through to
    # _solve_reactions_legacy — signal that with effective_unknown = None.
    if target in _NORMAL_TARGETS:
        if third_var is None:
            # Auto-pick a third var that is NOT already a concrete known value
            for _candidate in CORE_TARGETS:
                if _candidate not in known or known[_candidate] is None:
                    third_var = _candidate
                    break
            else:
                # All candidates are known → all-known reactions path
                third_var = None
        elif third_var not in CORE_TARGETS:
            raise ValueError(
                f"third_var='{third_var}' is not a valid core target. "
                f"Choose from: {CORE_TARGETS}"
            )
        # If the chosen third_var is already given, treat as all-known mode
        if third_var is not None and third_var in known and known[third_var] is not None:
            third_var = None   # fall through to reactions-like path
        effective_unknown = third_var  # None → all-known reactions path
    elif target == "reactions":
        effective_unknown = None      # reactions mode: all params known
    else:
        # Normal mode: target is not given
        if target in known and known[target] is not None:
            raise ValueError(
                f"Target variable '{target}' cannot be given as a known value. "
                "Remove it or set it to None."
            )
        effective_unknown = target

    clean: Dict[str, Any] = {}

    # Optional parameters with defaults
    defaults = {
        "m_person": 0.0,
        "s":        0.0,
        "m_bucket": 0.0,
        "d":        0.0,
        "c_ladder": None,   # resolved to L/2 once L is known
        "mu_B":     0.0,
        "P":        0.0,
        "h_P":      0.0,
        "P_dir":    1,
    }
    for k, default_val in defaults.items():
        if k == effective_unknown:
            # This is the unknown — do not populate from known
            continue
        val = known.get(k, default_val)
        clean[k] = default_val if val is None else val

    # Non-optional core parameters
    core_keys = ["L", "m_ladder", "mu_A", "theta_deg"]
    missing = []
    for k in core_keys:
        if k == effective_unknown:
            continue
        if k not in known or known[k] is None:
            missing.append(k)
        else:
            clean[k] = known[k]

    if missing:
        raise ValueError(
            f"Missing required parameter(s): {missing}. "
            f"The unknowns are: {target}"
            + (f" + {third_var}" if third_var else "")
            + " + N_A + N_B."
        )

    # Resolve c_ladder default
    if clean.get("c_ladder") is None and "L" in clean:
        clean["c_ladder"] = clean["L"] / 2.0

    # --- Physical positivity checks (non-unknown inputs) ---
    if "L" in clean and clean["L"] <= 0:
        raise ValueError(f"Ladder length L must be strictly positive (got {clean['L']}).")
    if "m_ladder" in clean and clean["m_ladder"] < 0:
        raise ValueError(f"Ladder mass m_ladder cannot be negative (got {clean['m_ladder']}).")
    if "mu_A" in clean and clean["mu_A"] < 0:
        raise ValueError(f"Friction coefficient mu_A cannot be negative (got {clean['mu_A']}).")
    if "mu_B" in clean and clean["mu_B"] < 0:
        raise ValueError(f"Friction coefficient mu_B cannot be negative (got {clean['mu_B']}).")
    if "m_person" in clean and clean["m_person"] < 0:
        raise ValueError(f"Person mass m_person cannot be negative (got {clean['m_person']}).")
    if "m_bucket" in clean and clean["m_bucket"] < 0:
        raise ValueError(f"Bucket mass m_bucket cannot be negative (got {clean['m_bucket']}).")
    if "P" in clean and clean["P"] < 0:
        raise ValueError(f"Force magnitude P cannot be negative (got {clean['P']}). Use P_dir.")
    if "theta_deg" in clean:
        th = clean["theta_deg"]
        if th <= 0 or th >= 90:
            raise ValueError(
                f"Ladder angle theta_deg must be in (0, 90)° (got {th})."
            )

    p_dir = clean.get("P_dir", 1)
    if p_dir not in (1, -1, 1.0, -1.0):
        raise ValueError(f"P_dir must be +1 or -1, got {p_dir}.")
    clean["P_dir"] = int(p_dir)

    # Target-specific solvable conditions
    if effective_unknown == "s" and clean.get("m_person", 0) <= 0:
        raise ValueError("Cannot solve for 's' because person mass m_person is 0 kg.")
    if effective_unknown == "h_P" and clean.get("P", 0) == 0:
        raise ValueError("Cannot solve for 'h_P' because applied horizontal force P is 0 N.")

    # Location bounds for known positions
    if "L" in clean:
        L_v = clean["L"]
        for pos_key in ("s", "d", "h_P", "c_ladder"):
            if pos_key in clean and clean[pos_key] is not None and pos_key != effective_unknown:
                v = clean[pos_key]
                if v < 0 or v > L_v + 1e-6:
                    raise ValueError(
                        f"Position '{pos_key}' ({v}) is outside ladder bounds [0, L={L_v}]."
                    )

    return clean


# ---------------------------------------------------------------------------
# Step-string generation
# ---------------------------------------------------------------------------

def _generate_step_strings(
    sol_dict: Dict[str, Any],
    params: Dict[str, Any],
    primary_target: str,
    third_var: Optional[str],
    g: float,
) -> List[str]:
    """Human-readable derivation steps."""
    L         = params["L"]
    theta_deg = params["theta_deg"]
    theta_rad = math.radians(theta_deg)
    m_ladder  = params["m_ladder"]
    m_person  = params.get("m_person", 0.0)
    m_bucket  = params.get("m_bucket", 0.0)
    s         = params.get("s", 0.0)
    d         = params.get("d", 0.0)
    c_ladder  = params.get("c_ladder") or L / 2.0
    mu_A      = params["mu_A"]
    mu_B      = params.get("mu_B", 0.0)
    P         = params.get("P", 0.0)
    h_P       = params.get("h_P", 0.0)
    P_dir     = params.get("P_dir", 1)

    N_A = sol_dict["N_A"]
    N_B = sol_dict["N_B"]
    F_A = sol_dict["F_A"]
    F_B = sol_dict["F_B"]

    # What is the extra unknown?
    if primary_target in _NORMAL_TARGETS:
        extra = third_var
        extra_val = sol_dict.get(extra, params.get(extra, 0.0))
    else:
        extra = primary_target
        extra_val = sol_dict.get(extra, 0.0)

    W_l     = m_ladder * g
    W_p     = m_person * g
    W_b     = m_bucket * g
    W_total = W_l + W_p + W_b

    sinT = math.sin(theta_rad)
    cosT = math.cos(theta_rad)

    unknowns_str = (
        f"N_A, N_B, {extra}" if primary_target in _NORMAL_TARGETS
        else f"{primary_target}, N_A, N_B"
    )

    steps = []
    steps.append(
        f"Unknowns solved: {unknowns_str}\n"
        f"1. Gravitational Weights (g = {g:.2f} m/s²):\n"
        f"   W_ladder = {m_ladder:.2f}×{g:.2f} = {W_l:.2f} N  at c_ladder={c_ladder:.2f} m\n"
        f"   W_person = {m_person:.2f}×{g:.2f} = {W_p:.2f} N  at s={s:.3f} m\n"
        f"   W_bucket = {m_bucket:.2f}×{g:.2f} = {W_b:.2f} N  at d={d:.3f} m\n"
        f"   W_total  = {W_total:.2f} N"
    )

    p_dir_desc = "toward wall (+x)" if P_dir > 0 else "away from wall (−x)"
    steps.append(
        f"2. ΣFx = 0:  μ_A·N_A − N_B + P_dir·P = 0\n"
        f"   {mu_A:.4f}·N_A − N_B + ({P_dir:+d}×{P:.2f}) = 0\n"
        f"   (P = {P:.2f} N {p_dir_desc})"
    )
    steps.append(
        f"3. ΣFy = 0:  N_A + μ_B·N_B − W_total = 0\n"
        f"   N_A + {mu_B:.4f}·N_B − {W_total:.2f} = 0"
    )
    steps.append(
        f"4. ΣM_A = 0 (CCW+):\n"
        f"   N_B·L·sin θ + μ_B·N_B·L·cos θ\n"
        f"   − W_lad·c·cos θ − W_p·s·cos θ − W_b·d·cos θ\n"
        f"   − P_dir·P·h_P·sin θ = 0\n"
        f"   θ={theta_deg:.2f}°  sin={sinT:.4f}  cos={cosT:.4f}\n"
        f"   N_B·{L:.2f}·{sinT:.4f} + {mu_B:.4f}·N_B·{L:.2f}·{cosT:.4f}\n"
        f"   − {W_l:.2f}·{c_ladder:.2f}·{cosT:.4f} − {W_p:.2f}·{s:.3f}·{cosT:.4f}\n"
        f"   − {W_b:.2f}·{d:.3f}·{cosT:.4f} − {P_dir:+d}·{P:.2f}·{h_P:.3f}·{sinT:.4f} = 0"
    )
    extra_unit = TARGET_UNITS.get(extra or "", "")
    extra_unit_str = f" {extra_unit}" if extra_unit else ""
    steps.append(
        f"5. Solution:\n"
        f"   N_A = {N_A:.4f} N\n"
        f"   N_B = {N_B:.4f} N\n"
        f"   F_A = μ_A·N_A = {mu_A:.4f}×{N_A:.4f} = {F_A:.4f} N\n"
        f"   F_B = μ_B·N_B = {mu_B:.4f}×{N_B:.4f} = {F_B:.4f} N\n"
        f"   {extra} = {extra_val:.4f}{extra_unit_str}"
    )
    return steps


# ---------------------------------------------------------------------------
# Legacy reactions-only path (target='reactions', all params known)
# ---------------------------------------------------------------------------

def _solve_reactions_legacy(clean_params: Dict[str, Any], g: float) -> List[dict]:
    """Solve for all reactions given all geometry/loads (target='reactions')."""
    L        = clean_params["L"]
    theta_r  = math.radians(clean_params["theta_deg"])
    mu_A     = clean_params["mu_A"]
    mu_B     = clean_params.get("mu_B", 0.0)
    m_ladder = clean_params["m_ladder"]
    m_person = clean_params.get("m_person", 0.0)
    m_bucket = clean_params.get("m_bucket", 0.0)
    s        = clean_params.get("s", 0.0)
    d        = clean_params.get("d", 0.0)
    c_ladder = clean_params.get("c_ladder") or L / 2.0
    P        = clean_params.get("P", 0.0)
    h_P      = clean_params.get("h_P", 0.0)
    P_dir    = clean_params.get("P_dir", 1)

    cosT = math.cos(theta_r)
    sinT = math.sin(theta_r)

    W_l     = m_ladder * g
    W_p     = m_person * g
    W_b     = m_bucket * g
    W_total = W_l + W_p + W_b

    moment_coeff = L * sinT + mu_B * L * cosT
    if abs(moment_coeff) < 1e-12:
        raise ValueError(
            "Cannot solve: moment coefficient is zero "
            "(degenerate geometry — ladder is horizontal or vertical)."
        )
    moment_load = (
        W_l * c_ladder * cosT
        + W_p * s * cosT
        + W_b * d * cosT
        + P_dir * P * h_P * sinT
    )
    N_B = moment_load / moment_coeff
    N_A = W_total - mu_B * N_B

    if N_A < -1e-6:
        raise ValueError(
            f"Negative ground normal force N_A = {N_A:.2f} N — "
            "ladder lifts off the ground."
        )
    if N_B < -1e-6:
        raise ValueError(
            f"Negative wall normal force N_B = {N_B:.2f} N — "
            "ladder pulls away from wall."
        )
    N_A = max(N_A, 0.0)
    N_B = max(N_B, 0.0)

    F_A_required = N_B - P_dir * P
    F_A_limiting = mu_A * N_A
    F_B          = mu_B * N_B
    mu_A_req     = F_A_required / N_A if N_A > 1e-9 else float("inf")
    is_stable    = mu_A_req <= mu_A + 1e-9

    steps = [
        f"1. W_total = {W_total:.2f} N",
        f"2. ΣM_A → N_B = {moment_load:.4f}/{moment_coeff:.4f} = {N_B:.4f} N",
        f"3. ΣFy  → N_A = {W_total:.2f} − {mu_B:.4f}×{N_B:.4f} = {N_A:.4f} N",
        f"4. ΣFx  → F_A_req = {F_A_required:.4f} N  |  F_A_lim = {F_A_limiting:.4f} N",
        f"5. μ_A_req = {mu_A_req:.4f}  μ_A_avail = {mu_A:.4f}  "
        f"→ {'STABLE' if is_stable else 'SLIPPING'}",
    ]

    return [{
        "reactions":     "computed",
        "N_A":           float(N_A),
        "N_B":           float(N_B),
        "F_A":           float(F_A_required),
        "F_B":           float(F_B),
        "F_A_limiting":  float(F_A_limiting),
        "mu_A_required": float(mu_A_req),
        "is_stable":     bool(is_stable),
        "target":        "reactions",
        "third_var":     None,
        "steps":         steps,
    }]


# ---------------------------------------------------------------------------
# Main solver
# ---------------------------------------------------------------------------

def solve_ladder_friction(
    known: dict,
    target: str,
    g: float = 9.81,
    third_var: Optional[str] = None,
) -> list[dict]:
    """Solve the 2D ladder friction problem at impending slip.

    Parameters
    ----------
    known      : dict of known parameters (None → unknown / to be solved)
    target     : primary variable to solve for and highlight as headline
    g          : gravity (m/s²)
    third_var  : only used when target='N_A' or 'N_B'; the extra variable
                 solved alongside N_A and N_B (default: 's')

    Returns
    -------
    List of solution dicts.  Each dict always contains:
        N_A, N_B, F_A, F_B, target, third_var, steps
    plus the solved value keyed by its name.

    Raises
    ------
    ValueError for invalid inputs or no physically admissible solution.
    """
    # ── Route 1: target='reactions' — all params known, analytical path ──────
    if target == "reactions":
        clean = _validate_inputs(known, target, third_var=None)
        return _solve_reactions_legacy(clean, g)

    # ── Route 2: target='N_A' or 'N_B' ───────────────────────────────────────
    if target in _NORMAL_TARGETS:
        # Determine effective third_var: auto-pick if None, check if already given
        tv = third_var
        if tv is None:
            # Auto-pick first CORE_TARGET whose value is not provided in known.
            # Exclude optional defaults that the solver fills in automatically
            # (P, h_P, mu_B, m_person, m_bucket) since they default to 0 and
            # are not physically meaningful unknowns when not explicitly missing.
            _physically_meaningful = ["s", "theta_deg", "mu_A", "mu_B", "m_person", "L"]
            for _c in _physically_meaningful:
                if _c not in known or known[_c] is None:
                    tv = _c
                    break
        # If tv is still None OR the caller provided its value → all-known mode
        all_known_mode = (
            tv is None
            or (tv in known and known.get(tv) is not None)
        )
        if all_known_mode:
            clean2 = _validate_inputs(known, "reactions", third_var=None)
            sols = _solve_reactions_legacy(clean2, g)
            for s_ in sols:
                s_["target"]    = target
                s_["third_var"] = None
            return sols
        # Genuine third unknown → fall through to SymPy path with tv
        third_var = tv

    # ── Route 3: SymPy path (normal modes + N_A/N_B with genuine third var) ──
    clean = _validate_inputs(known, target, third_var=third_var)

    # Determine the three symbols to solve for
    if target in _NORMAL_TARGETS:
        # third_var is the extra unknown
        tv = third_var if third_var is not None else "s"
        sym3_name = tv          # the third symbol name
        sym3_key  = "theta_rad" if tv == "theta_deg" else tv
    else:
        sym3_name = target
        sym3_key  = "theta_rad" if target == "theta_deg" else target

    N_A_sym = sp.Symbol("N_A",   real=True)
    N_B_sym = sp.Symbol("N_B",   real=True)
    sym3    = sp.Symbol(sym3_key, real=True)

    # Build var_map: known numeric values + symbols for unknowns
    var_map: Dict[str, Any] = {}
    for k, v in clean.items():
        if k == "theta_deg":
            var_map["theta"] = math.radians(v)
        else:
            var_map[k] = v

    # Place the third symbol
    if sym3_name == "theta_deg":
        var_map["theta"] = sym3
    else:
        var_map[sym3_name] = sym3

    # Resolve c_ladder (may be None if L is unknown)
    if var_map.get("c_ladder") is None:
        var_map["c_ladder"] = var_map["L"] / 2

    # Alias
    L        = var_map["L"]
    theta    = var_map.get("theta", math.radians(clean.get("theta_deg", 60)))
    m_ladder = var_map["m_ladder"]
    m_person = var_map["m_person"]
    m_bucket = var_map["m_bucket"]
    s        = var_map["s"]
    d        = var_map["d"]
    c_ladder = var_map["c_ladder"]
    mu_A     = var_map["mu_A"]
    mu_B     = var_map["mu_B"]
    P        = var_map["P"]
    h_P      = var_map["h_P"]
    P_dir    = var_map["P_dir"]

    # Friction forces (limiting, substituted into equilibrium)
    F_A_expr = mu_A * N_A_sym
    F_B_expr = mu_B * N_B_sym
    W_lad    = m_ladder * g
    W_per    = m_person * g
    W_bkt    = m_bucket * g

    # Three equilibrium equations
    eq1 = F_A_expr - N_B_sym + P_dir * P                            # ΣFx = 0
    eq2 = N_A_sym + F_B_expr - W_lad - W_per - W_bkt               # ΣFy = 0
    eq3 = (                                                           # ΣM_A = 0
        N_B_sym  * L * sp.sin(theta)
        + F_B_expr * L * sp.cos(theta)
        - W_lad  * c_ladder * sp.cos(theta)
        - W_per  * s        * sp.cos(theta)
        - W_bkt  * d        * sp.cos(theta)
        - P_dir  * P * h_P  * sp.sin(theta)
    )

    raw_sols = sp.solve([eq1, eq2, eq3], [sym3, N_A_sym, N_B_sym], dict=True)

    if not raw_sols:
        raise ValueError(
            f"No mathematical solution found for target='{target}'"
            + (f", third_var='{sym3_name}'" if target in _NORMAL_TARGETS else "")
            + " with the given parameters."
        )

    valid: List[dict] = []
    rejected: List[str] = []
    seen = set()

    for raw in raw_sols:
        if sym3 not in raw or N_A_sym not in raw or N_B_sym not in raw:
            continue

        try:
            v3  = complex(raw[sym3].evalf())
            vNA = complex(raw[N_A_sym].evalf())
            vNB = complex(raw[N_B_sym].evalf())
        except Exception:
            continue

        # Drop complex roots
        if abs(v3.imag) > 1e-7 or abs(vNA.imag) > 1e-7 or abs(vNB.imag) > 1e-7:
            rejected.append("Complex/imaginary root dropped")
            continue

        r3  = float(v3.real)
        rNA = float(vNA.real)
        rNB = float(vNB.real)

        if abs(rNA) < 1e-7: rNA = 0.0
        if abs(rNB) < 1e-7: rNB = 0.0

        # Physical checks on normals
        if rNA < -1e-6:
            rejected.append(f"N_A = {rNA:.2f} N < 0 (ladder lifts off ground)")
            continue
        if rNB < -1e-6:
            rejected.append(f"N_B = {rNB:.2f} N < 0 (ladder pulls away from wall)")
            continue

        # Convert theta if needed
        if sym3_name == "theta_deg":
            r3_deg = math.degrees(r3)
            r3_deg = (r3_deg + 180) % 360 - 180
            if r3_deg <= 1e-5 or r3_deg >= 90.0 - 1e-5:
                rejected.append(f"theta = {r3_deg:.2f}° outside (0°,90°)")
                continue
            final3 = r3_deg
        else:
            final3 = r3

        # Admissibility checks for the third unknown
        admissible = True
        reason = ""
        L_known = clean.get("L")

        if sym3_name == "s" and L_known is not None:
            if final3 < -1e-5 or final3 > L_known + 1e-5:
                admissible = False
                reason = f"s = {final3:.3f} m outside [0, L={L_known:.3f} m]"
        elif sym3_name == "h_P" and L_known is not None:
            if final3 < -1e-5 or final3 > L_known + 1e-5:
                admissible = False
                reason = f"h_P = {final3:.3f} m outside [0, L={L_known:.3f} m]"
        elif sym3_name in ("mu_A", "mu_B") and final3 < -1e-6:
            admissible = False
            reason = f"{sym3_name} = {final3:.4f} < 0"
        elif sym3_name == "m_person" and final3 < -1e-6:
            admissible = False
            reason = f"m_person = {final3:.2f} kg < 0"
        elif sym3_name == "L":
            max_pos = max(clean.get("s", 0.0), clean.get("d", 0.0), clean.get("h_P", 0.0))
            if final3 <= 0:
                admissible = False
                reason = f"L = {final3:.2f} m must be positive"
            elif final3 < max_pos - 1e-5:
                admissible = False
                reason = f"L = {final3:.2f} m shorter than load position ({max_pos:.2f} m)"
        elif sym3_name == "P" and final3 < -1e-6:
            admissible = False
            reason = f"P = {final3:.2f} N < 0"

        if not admissible:
            rejected.append(reason)
            continue

        # Dedup
        sig = (round(final3, 5), round(rNA, 5), round(rNB, 5))
        if sig in seen:
            continue
        seen.add(sig)

        # Friction forces (limiting)
        mu_A_v = final3 if sym3_name == "mu_A" else clean["mu_A"]
        mu_B_v = final3 if sym3_name == "mu_B" else clean.get("mu_B", 0.0)
        F_A_v  = float(mu_A_v * rNA)
        F_B_v  = float(mu_B_v * rNB)

        # Build eval_params for step generation
        eval_params = dict(clean)
        eval_params[sym3_name] = final3
        if eval_params.get("c_ladder") is None:
            eval_params["c_ladder"] = eval_params["L"] / 2.0
        # Also set theta_deg from solved value if it was the third var
        if sym3_name == "theta_deg":
            eval_params["theta_deg"] = final3

        sol_dict: Dict[str, Any] = {
            sym3_name: float(final3),   # third unknown value (also headline if target is core)
            "N_A":     float(rNA),
            "N_B":     float(rNB),
            "F_A":     float(F_A_v),
            "F_B":     float(F_B_v),
            "target":  target,
            "third_var": sym3_name if target in _NORMAL_TARGETS else None,
        }

        # For N_A/N_B modes (SymPy path with genuine third unknown),
        # also compute stability metrics so app.py and legacy tests work.
        if target in _NORMAL_TARGETS:
            F_A_lim = float(mu_A_v * rNA)
            mu_A_req = F_A_lim / rNA if rNA > 1e-9 else float("inf")
            # F_A from ΣFx: mu_A*N_A == N_B - P_dir*P (at impending slip)
            # so F_A_v already IS the limiting friction; check against N_B term
            mu_A_req_actual = F_A_v / rNA if rNA > 1e-9 else float("inf")
            is_stable = (mu_A_req_actual <= mu_A_v + 1e-9)
            sol_dict["F_A_limiting"]  = F_A_lim
            sol_dict["mu_A_required"] = float(mu_A_req_actual)
            sol_dict["is_stable"]     = bool(is_stable)

        sol_dict["steps"] = _generate_step_strings(
            sol_dict, eval_params, target, sym3_name if target in _NORMAL_TARGETS else None, g
        )
        valid.append(sol_dict)

    if not valid:
        reasons_text = "; ".join(rejected) if rejected else "equations yield no valid real roots"
        raise ValueError(
            f"No physically admissible solution for target='{target}'"
            + (f", third_var='{sym3_name}'" if target in _NORMAL_TARGETS else "")
            + f". Rejected: {reasons_text}"
        )

    return valid
