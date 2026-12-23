"""app.py - Streamlit frontend for the Ladder Friction Solver.

Calls ladder_solver.solve_ladder_friction(); contains NO physics logic.
Layout: sidebar (preset + target) | left col (inputs) | right col (diagram).
"""

import base64
import json
import math
from pathlib import Path
import sys
import os

import streamlit as st
import streamlit.components.v1 as components
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from ladder_solver import (
    solve_ladder_friction,
    VALID_TARGETS,
    CORE_TARGETS,
    TARGET_UNITS,
    _NORMAL_TARGETS,
    _REACTION_LIKE_TARGETS,
)
from presets import PRESETS, PRESET_NAMES

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Ladder Friction Solver",
    page_icon="🪜",
    layout="wide",
)
st.title("🪜 Ladder Friction Solver")
st.caption("First-Year Engineering Mechanics · 2D Equilibrium at Impending Slip")

# ---------------------------------------------------------------------------
# Single source of truth: display labels (used by sidebar + results)
# ---------------------------------------------------------------------------
TARGET_LABELS: dict[str, str] = {
    "s":         "s — Person position along ladder (m)",
    "theta_deg": "θ — Ladder angle with horizontal (°)",
    "mu_A":      "μ_A — Ground friction coefficient",
    "mu_B":      "μ_B — Wall friction coefficient",
    "P":         "P — Applied horizontal force (N)",
    "h_P":       "h_P — Force application point along ladder (m)",
    "m_person":  "m_person — Person mass (kg)",
    "L":         "L — Ladder length (m)",
    "reactions": "Reactions — N_A, N_B + Stability (all given)",
    "N_A":       "N_A — Normal reaction at A (floor)",
    "N_B":       "N_B — Normal reaction at B (wall)",
}

# Short names for the "unknowns box"
TARGET_SHORT: dict[str, str] = {
    "s": "s", "theta_deg": "θ", "mu_A": "μ_A", "mu_B": "μ_B",
    "P": "P", "h_P": "h_P", "m_person": "m_person", "L": "L",
    "N_A": "N_A", "N_B": "N_B", "reactions": "reactions",
}

# Ordered dropdown list: core vars (sorted), then N_A, N_B, reactions
_DROPDOWN_ORDER: list[str] = CORE_TARGETS + ["N_A", "N_B", "reactions"]

# ---------------------------------------------------------------------------
# Sidebar — preset & target
# ---------------------------------------------------------------------------
st.sidebar.header("Problem Setup")
st.sidebar.caption("Build: FBD v3")

selected_preset_name: str = st.sidebar.selectbox(
    "Preset Problem",
    options=PRESET_NAMES,
    index=0,
    key="preset_select",
)

preset_data  = PRESETS[selected_preset_name]
preset_known = preset_data["known"]

if preset_data.get("notes"):
    st.sidebar.info(preset_data["notes"])

preset_target = preset_data["target"]
_default_idx  = _DROPDOWN_ORDER.index(preset_target) if preset_target in _DROPDOWN_ORDER else 0

target: str = st.sidebar.selectbox(
    "Solve For",
    options=_DROPDOWN_ORDER,
    index=_default_idx,
    format_func=lambda t: TARGET_LABELS.get(t, t),
    key="target_select",
)

# When target is N_A or N_B, the user picks a third unknown
_is_normal_target = target in _NORMAL_TARGETS

if _is_normal_target:
    _third_default = preset_data.get("third_var", "s")
    if _third_default not in CORE_TARGETS:
        _third_default = "s"
    _third_idx = CORE_TARGETS.index(_third_default)
    third_var: str = st.sidebar.selectbox(
        "Third unknown (solved alongside N_A, N_B)",
        options=CORE_TARGETS,
        index=_third_idx,
        format_func=lambda t: TARGET_LABELS.get(t, t),
        key="third_var_select",
    )
else:
    third_var = None   # type: ignore[assignment]

st.sidebar.markdown("---")
st.sidebar.markdown("**Gravity**")
g_val: float = st.sidebar.number_input(
    "g (m/s²)", value=9.81, min_value=1.0, max_value=20.0, step=0.01, key="g_input"
)

# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------
def preset_val(key: str, fallback: float) -> float:
    v = preset_known.get(key)
    return fallback if v is None else float(v)


def _is_disabled(field_key: str) -> bool:
    """True when this field is being solved for."""
    if _is_normal_target:
        return field_key == third_var
    return field_key == target


# ---------------------------------------------------------------------------
# Left column: inputs
# ---------------------------------------------------------------------------
tab_creators, tab_sim = st.tabs(["Creators & Project Info", "Ladder Friction Simulator"])


# ---------------------------------------------------------------------------
# Creators & Project Info (Skiper6-style kinetic showcase)
# ---------------------------------------------------------------------------
def _make_svg_data_uri(label: str, accent: str = "#F93737") -> str:
    """Return a crisp dark-themed inline SVG data URI with bold initials/icon."""
    font_size = 24 if len(label) <= 3 else (17 if len(label) <= 5 else 13)
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="144" height="144" viewBox="0 0 144 144">'
        f'<rect width="144" height="144" rx="20" fill="#161616"/>'
        f'<rect x="3" y="3" width="138" height="138" rx="18" fill="none" stroke="{accent}" stroke-opacity="0.45" stroke-width="2"/>'
        f'<text x="50%" y="54%" dominant-baseline="middle" text-anchor="middle" '
        f'fill="#F5F5F5" font-family="Arial Black, Impact, sans-serif" font-weight="900" '
        f'font-size="{font_size}" letter-spacing="1">{label}</text>'
        f'</svg>'
    )
    b64 = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{b64}"


def _load_asset_data_uri(stem: str, fallback_label: str) -> str:
    """Load assets/<stem>.(jpg|jpeg|png|webp) as a base64 data URI, or return SVG fallback."""
    assets_dir = Path(__file__).parent / "assets"
    for ext, mime in (
        (".jpg", "image/jpeg"),
        (".jpeg", "image/jpeg"),
        (".png", "image/png"),
        (".webp", "image/webp"),
    ):
        candidate = assets_dir / f"{stem}{ext}"
        if candidate.is_file():
            encoded = base64.b64encode(candidate.read_bytes()).decode("ascii")
            return f"data:{mime};base64,{encoded}"
    return _make_svg_data_uri(fallback_label)


def _render_creators_showcase() -> None:
    items = [
        {
            "id": "college",
            "title": "AISSMS COE",
            "thumb": _load_asset_data_uri("college_logo", "AISSMS"),
            "badge": "INSTITUTION",
            "meta": [
                ("Department", "Dept. of Engineering Sciences & Humanities"),
                ("Academic Year", "AY 2026-27 Sem-I"),
                ("Subject", "Engineering Mechanics"),
            ],
            "detail": "AISSMS College of Engineering, Pune — First-Year Engineering Mechanics Project",
        },
        {
            "id": "adarsh",
            "title": "ADARSH VIJAPURE",
            "thumb": _load_asset_data_uri("adarsh", "AV"),
            "is_photo": True,
            "badge": "CREATOR 01",
            "meta": [("Roll No", "26PAI003"), ("Role", "Lead Developer")],
            "detail": "Symbolic Equilibrium Solver (SymPy), Streamlit Architecture & Cloud Deployment",
        },
        {
            "id": "aaryan",
            "title": "AARYAN DHONDE",
            "thumb": _load_asset_data_uri("aaryan", "AD"),
            "badge": "CREATOR 02",
            "meta": [("Roll No", "26AI002"), ("Role", "UI/UX & Verification")],
            "detail": "Interactive UI/UX Design, HTML/CSS Showcase & Numerical Verification",
        },
        {
            "id": "adwait",
            "title": "ADWAIT SATKAR",
            "thumb": _load_asset_data_uri("adwait", "AS"),
            "badge": "CREATOR 03",
            "meta": [("Roll No", "26AI006"), ("Role", "FBD & Testing")],
            "detail": "Free Body Diagram Visualization (Matplotlib), Problem Presets & Testing",
        },
        {
            "id": "guide",
            "title": "MRS. M. A. D'CRUZ",
            "thumb": _make_svg_data_uri("GUIDE"),
            "badge": "FACULTY GUIDE",
            "meta": [("Guided By", "Mrs. M. A. D'Cruz"), ("Department", "Engineering Sciences & Humanities")],
            "detail": "Faculty Mentor & Project Guide — Dept. of Engineering Sciences & Humanities, AISSMS COE",
        },
        {
            "id": "references",
            "title": "REFERENCES USED",
            "thumb": _make_svg_data_uri("REF"),
            "badge": "TECH STACK",
            "meta": [
                ("Theme & UI Reference", "Skiper UI (https://skiper-ui.com/)"),
                ("Theme Page Coding", "Gemini Hydrogen"),
                ("Debugging & Error Solving", "Claude Sonnet 5.5"),
            ],
            "detail": (
                "Theme & UI Reference: Skiper UI (https://skiper-ui.com/) · "
                "Theme Page Coding: Gemini Hydrogen · "
                "Debugging & Error Solving: Claude Sonnet 5.5 · "
                "Core Stack: HTML5, CSS3, Vanilla JavaScript, Python, Streamlit, SymPy, and Matplotlib"
            ),
        },
        {
            "id": "sources",
            "title": "SOURCES",
            "thumb": _make_svg_data_uri("SRC"),
            "badge": "CURRICULUM & DOCS",
            "meta": [
                ("Textbooks", "Beer & Johnston · R. C. Hibbeler"),
                ("Repository", "adarshvijapure/Ladder-Friction"),
                ("Docs", "SymPy & Streamlit"),
            ],
            "detail": (
                "Vector Mechanics for Engineers: Statics — Beer & Johnston (Ferdinand P. Beer and E. Russell Johnston Jr.); "
                "Engineering Mechanics: Statics — R. C. Hibbeler; "
                "AISSMS COE First Year Engineering Mechanics Curriculum Numericals; "
                "SymPy & Streamlit Official Documentation; "
                "GitHub Repository: adarshvijapure/Ladder-Friction"
            ),
        },
        {
            "id": "readme",
            "title": "READ ME",
            "thumb": _make_svg_data_uri("README"),
            "badge": "HOW TO USE",
            "meta": [("Run Locally", "streamlit run app.py"), ("Tab", "Ladder Friction Simulator")],
            "detail": "Steps to Open & Use: (1) Click the 'Ladder Friction Simulator' tab at the top. (2) Select a preset numerical or enter custom ladder angle, lengths, masses, and friction coefficients. (3) Click Solve to inspect equilibrium reactions and the Free Body Diagram. (4) To run locally: clone the repo, install requirements.txt, and run streamlit run app.py.",
        },
    ]
    items_json = json.dumps(items)

    html_code = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=Anton&family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 100%;
    height: 100%;
    background: #0E0E0E;
    color: #F5F5F5;
    font-family: 'Inter', system-ui, -apple-system, sans-serif;
    overflow: hidden;
  }}
  .showcase {{
    position: relative;
    width: 100%;
    height: 760px;
    background: #0E0E0E;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: space-between;
    padding: 34px 24px 30px;
    border-radius: 14px;
    overflow: hidden;
    user-select: none;
  }}
  /* Custom Red Cursor Follower */
  .cursor-follower {{
    position: fixed;
    top: 0;
    left: 0;
    width: 74px;
    height: 74px;
    border-radius: 50%;
    background: #F93737;
    color: #FFFFFF;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 28px;
    font-weight: 700;
    pointer-events: none;
    z-index: 9999;
    opacity: 0;
    transform: translate3d(-100px, -100px, 0) scale(0.6);
    transition: opacity 0.2s ease, transform 0.2s ease;
    box-shadow: 0 10px 30px rgba(249, 55, 55, 0.35);
  }}
  .cursor-follower.visible {{
    opacity: 1;
    transform: translate3d(var(--cx, -100px), var(--cy, -100px), 0) scale(1);
  }}
  @media (hover: none) and (pointer: coarse) {{
    .cursor-follower {{ display: none !important; }}
  }}

  /* Top Horizontal Thumbnail Strip */
  .thumb-strip {{
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 12px;
    width: 100%;
    max-width: 760px;
    overflow-x: auto;
    padding: 12px 8px;
    scrollbar-width: none;
  }}
  .thumb-strip::-webkit-scrollbar {{ display: none; }}
  .thumb-card {{
    flex: 0 0 72px;
    width: 72px;
    height: 72px;
    border-radius: 10px;
    overflow: hidden;
    border: 2px solid #2A2A2A;
    background-color: #161616;
    cursor: pointer;
    transition: transform 0.28s cubic-bezier(0.22, 1, 0.36, 1),
                opacity 0.28s ease,
                border-color 0.28s ease;
  }}
  .thumb-card.is-logo {{
    background-color: #FFFFFF;
    padding: 4px;
  }}
  .thumb-card img {{
    width: 100%;
    height: 100%;
    object-fit: contain;
    object-position: center;
    display: block;
  }}
  .thumb-card.is-photo img {{
    width: 100%;
    height: 100%;
    object-fit: cover;
    object-position: center top;
    display: block;
  }}
  .thumb-strip.has-active .thumb-card {{
    opacity: 0.45;
  }}
  .thumb-strip.has-active .thumb-card.active {{
    opacity: 1;
    transform: scale(1.18);
    border-color: #F93737;
    z-index: 2;
  }}

  /* Massive Kinetic Headline */
  .headline-wrap {{
    width: 100%;
    display: flex;
    align-items: center;
    justify-content: center;
    min-height: 150px;
    text-align: center;
    overflow: hidden;
    padding: 4px 12px;
  }}
  .headline {{
    font-family: 'Anton', 'Impact', 'Arial Black', sans-serif;
    font-size: clamp(3rem, 9.5vw, 8rem);
    line-height: 0.95;
    letter-spacing: 0.02em;
    text-transform: uppercase;
    color: #F5F5F5;
    display: inline-flex;
    flex-wrap: wrap;
    justify-content: center;
  }}
  .headline.is-active {{
    color: #F93737;
  }}
  .char-slot {{
    display: inline-block;
    overflow: hidden;
    vertical-align: top;
  }}
  .char-inner {{
    display: inline-block;
    transform: translateY(105%);
    opacity: 0;
    animation: charRollIn 0.38s cubic-bezier(0.22, 1, 0.36, 1) forwards;
  }}
  @keyframes charRollIn {{
    0% {{ transform: translateY(105%); opacity: 0; }}
    100% {{ transform: translateY(0%); opacity: 1; }}
  }}

  /* Dynamic Detail Panel */
  .detail-panel {{
    width: 100%;
    max-width: 820px;
    background: #161616;
    border: 1px solid #2A2A2A;
    border-radius: 14px;
    padding: 20px 24px;
    display: flex;
    align-items: center;
    gap: 20px;
    min-height: 148px;
    transition: border-color 0.25s ease;
  }}
  .detail-panel.active {{
    border-color: rgba(249, 55, 55, 0.55);
  }}
  .detail-avatar {{
    flex: 0 0 84px;
    width: 84px;
    height: 84px;
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid #2A2A2A;
    background-color: #161616;
  }}
  .detail-avatar.is-logo {{
    background-color: #FFFFFF;
    padding: 8px;
  }}
  .detail-avatar img {{
    width: 100%;
    height: 100%;
    object-fit: contain;
    object-position: center;
    display: block;
  }}
  .detail-avatar.is-photo img {{
    width: 100%;
    height: 100%;
    object-fit: cover;
    object-position: center top;
    display: block;
  }}
  .detail-body {{
    flex: 1;
    min-width: 0;
  }}
  .detail-badge {{
    display: inline-block;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #F93737;
    margin-bottom: 6px;
  }}
  .detail-title {{
    font-size: 18px;
    font-weight: 700;
    color: #F5F5F5;
    margin-bottom: 8px;
  }}
  .detail-meta {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px 16px;
    margin-bottom: 8px;
    font-size: 13px;
    color: #BDBDBD;
  }}
  .detail-meta strong {{
    color: #F5F5F5;
    font-weight: 600;
  }}
  .detail-desc {{
    font-size: 13.5px;
    line-height: 1.5;
    color: #A3A3A3;
  }}
  @media (max-width: 640px) {{
    .thumb-strip {{ justify-content: flex-start; }}
    .detail-panel {{ flex-direction: column; align-items: flex-start; }}
    .detail-avatar {{ width: 64px; height: 64px; flex-basis: 64px; }}
  }}
</style>
</head>
<body>
  <div class="showcase" id="showcase">
    <div class="cursor-follower" id="cursorFollower">↗</div>

    <div class="thumb-strip" id="thumbStrip"></div>

    <div class="headline-wrap">
      <div class="headline" id="headline"></div>
    </div>

    <div class="detail-panel" id="detailPanel">
      <div class="detail-avatar" id="detailAvatar"></div>
      <div class="detail-body">
        <div class="detail-badge" id="detailBadge">AISSMS COE • ENGINEERING MECHANICS</div>
        <div class="detail-title" id="detailTitle">Ladder Friction — Interactive 2D Equilibrium Solver</div>
        <div class="detail-meta" id="detailMeta">
          <span><strong>AY:</strong> 2026-27 Sem-I</span>
          <span><strong>Team:</strong> Adarsh · Aaryan · Adwait</span>
          <span><strong>Guide:</strong> Mrs. M. A. D'Cruz</span>
        </div>
        <div class="detail-desc" id="detailDesc">
          Hover or tap any card above to explore the creators, institution, references, sources, and quick-start guide — or switch to the "Ladder Friction Simulator" tab to solve problems.
        </div>
      </div>
    </div>
  </div>

  <script>
    const ITEMS = {items_json};
    const DEFAULT_TITLE = "LADDER FRICTION";

    const showcase = document.getElementById("showcase");
    const thumbStrip = document.getElementById("thumbStrip");
    const headlineEl = document.getElementById("headline");
    const detailPanel = document.getElementById("detailPanel");
    const detailAvatar = document.getElementById("detailAvatar");
    const detailBadge = document.getElementById("detailBadge");
    const detailTitle = document.getElementById("detailTitle");
    const detailMeta = document.getElementById("detailMeta");
    const detailDesc = document.getElementById("detailDesc");
    const cursorEl = document.getElementById("cursorFollower");

    let activeIndex = -1;

    function renderHeadline(text, isActive) {{
      headlineEl.classList.toggle("is-active", isActive);
      headlineEl.innerHTML = "";
      Array.from(text).forEach((ch, idx) => {{
        const slot = document.createElement("span");
        slot.className = "char-slot";
        const inner = document.createElement("span");
        inner.className = "char-inner";
        inner.style.animationDelay = `${{idx * 25}}ms`;
        inner.textContent = ch === " " ? "\u00A0" : ch;
        slot.appendChild(inner);
        headlineEl.appendChild(slot);
      }});
    }}

    function renderDefaultDetail() {{
      detailPanel.classList.remove("active");
      detailAvatar.classList.add("is-logo");
      detailAvatar.classList.remove("is-photo");
      detailAvatar.innerHTML = `<img src="${{ITEMS[0].thumb}}" alt="AISSMS COE" />`;
      detailBadge.textContent = "AISSMS COE • ENGINEERING MECHANICS";
      detailTitle.textContent = "Ladder Friction — Interactive 2D Equilibrium Solver";
      detailMeta.innerHTML = `<span><strong>AY:</strong> 2026-27 Sem-I</span><span><strong>Team:</strong> Adarsh · Aaryan · Adwait</span><span><strong>Guide:</strong> Mrs. M. A. D'Cruz</span>`;
      detailDesc.textContent = "Hover or tap any card above to explore the creators, institution, references, sources, and quick-start guide — or switch to the 'Ladder Friction Simulator' tab to solve problems.";
    }}

    function setActive(index) {{
      if (index === activeIndex) return;
      activeIndex = index;
      const cards = thumbStrip.querySelectorAll(".thumb-card");
      if (index < 0) {{
        thumbStrip.classList.remove("has-active");
        cards.forEach((c) => c.classList.remove("active"));
        renderHeadline(DEFAULT_TITLE, false);
        renderDefaultDetail();
        return;
      }}
      const item = ITEMS[index];
      thumbStrip.classList.add("has-active");
      cards.forEach((c, i) => c.classList.toggle("active", i === index));
      renderHeadline(item.title, true);

      detailPanel.classList.add("active");
      detailAvatar.classList.toggle("is-logo", item.id === "college");
      detailAvatar.classList.toggle("is-photo", Boolean(item.is_photo));
      detailAvatar.innerHTML = `<img src="${{item.thumb}}" alt="${{item.title}}" />`;
      detailBadge.textContent = item.badge;
      detailTitle.textContent = item.title;
      detailMeta.innerHTML = item.meta
        .map(([k, v]) => `<span><strong>${{k}}:</strong> ${{v}}</span>`)
        .join("");
      detailDesc.textContent = item.detail;
    }}

    ITEMS.forEach((item, idx) => {{
      const card = document.createElement("div");
      card.className = "thumb-card" + (item.id === "college" ? " is-logo" : "") + (item.is_photo ? " is-photo" : "");
      card.setAttribute("role", "button");
      card.setAttribute("tabindex", "0");
      card.setAttribute("aria-label", item.title);
      card.innerHTML = `<img src="${{item.thumb}}" alt="${{item.title}}" />`;
      card.addEventListener("mouseenter", () => setActive(idx));
      card.addEventListener("click", () => setActive(activeIndex === idx ? -1 : idx));
      card.addEventListener("keydown", (e) => {{
        if (e.key === "Enter" || e.key === " ") {{
          e.preventDefault();
          setActive(activeIndex === idx ? -1 : idx);
        }}
      }});
      thumbStrip.appendChild(card);
    }});

    thumbStrip.addEventListener("mouseleave", () => setActive(-1));

    // Smooth requestAnimationFrame lerp cursor follower
    let targetX = -100, targetY = -100;
    let curX = -100, curY = -100;
    let cursorVisible = false;

    showcase.addEventListener("pointermove", (e) => {{
      if (e.pointerType === "touch") return;
      targetX = e.clientX - 37;
      targetY = e.clientY - 37;
      if (!cursorVisible) {{
        cursorVisible = true;
        cursorEl.classList.add("visible");
      }}
    }});

    showcase.addEventListener("pointerleave", () => {{
      cursorVisible = false;
      cursorEl.classList.remove("visible");
    }});

    function tick() {{
      curX += (targetX - curX) * 0.18;
      curY += (targetY - curY) * 0.18;
      cursorEl.style.setProperty("--cx", `${{curX.toFixed(1)}}px`);
      cursorEl.style.setProperty("--cy", `${{curY.toFixed(1)}}px`);
      requestAnimationFrame(tick);
    }}
    requestAnimationFrame(tick);

    renderHeadline(DEFAULT_TITLE, false);
    renderDefaultDetail();
  </script>
</body>
</html>"""

    components.html(html_code, height=760, scrolling=False)


with tab_creators:
    _render_creators_showcase()

with tab_sim:
    left_col, right_col = st.columns([1, 1], gap="large")

    with left_col:
        st.subheader("Input Parameters")
        if _is_normal_target:
            st.caption(
                f"Solving for **N_A, N_B, and {TARGET_SHORT.get(third_var, third_var)}**. "
                f"The field for {TARGET_SHORT.get(third_var, third_var)} is disabled."
            )
        elif target == "reactions":
            st.caption("All fields active — solver computes all reactions from your inputs.")
        else:
            st.caption(f"Field for **{TARGET_SHORT.get(target, target)}** is disabled (being solved).")

        # ── Ladder geometry ───────────────────────────────────────────────────────
        st.markdown("**Ladder Geometry**")

        L_val: float = st.number_input(
            "L — Ladder length (m)",
            value=preset_val("L", 5.0),
            min_value=0.1, max_value=30.0, step=0.1,
            disabled=_is_disabled("L"),
            key="L_input",
        )

        theta_preset_raw  = preset_known.get("theta_deg")
        theta_needs_input = (
            theta_preset_raw is None
            and target != "theta_deg"
            and not _is_normal_target
            and target != "reactions"
        )
        theta_default: float = 60.0 if theta_preset_raw is None else float(theta_preset_raw)

        theta_val: float = st.number_input(
            "θ — Ladder angle with horizontal (°)"
            + (" ⚠ Required for this preset" if theta_needs_input else ""),
            value=theta_default,
            min_value=1.0, max_value=89.0, step=0.5,
            disabled=_is_disabled("theta_deg"),
            key="theta_input",
        )

        # ── Masses ────────────────────────────────────────────────────────────────
        st.markdown("**Masses**")

        m_ladder_val: float = st.number_input(
            "m_ladder — Ladder mass (kg)",
            value=preset_val("m_ladder", 20.0),
            min_value=0.0, max_value=500.0, step=0.5,
            key="m_ladder_input",
        )
        m_person_val: float = st.number_input(
            "m_person — Person mass (kg)",
            value=preset_val("m_person", 80.0),
            min_value=0.0, max_value=500.0, step=0.5,
            disabled=_is_disabled("m_person"),
            key="m_person_input",
        )
        m_bucket_val: float = st.number_input(
            "m_bucket — Bucket mass (kg)",
            value=preset_val("m_bucket", 0.0),
            min_value=0.0, max_value=200.0, step=0.5,
            key="m_bucket_input",
        )

        # ── Load positions ────────────────────────────────────────────────────────
        st.markdown("**Load Positions (along ladder from base A)**")

        s_val: float = st.number_input(
            "s — Person position (m)",
            value=preset_val("s", 0.0),
            min_value=0.0, max_value=30.0, step=0.05,
            disabled=_is_disabled("s"),
            key="s_input",
        )
        d_val: float = st.number_input(
            "d — Bucket position (m)",
            value=preset_val("d", 0.0),
            min_value=0.0, max_value=30.0, step=0.05,
            key="d_input",
        )
        c_ladder_val: float = st.number_input(
            "c_ladder — Ladder CG from base (m, default = L/2)",
            value=preset_val("c_ladder", round(L_val / 2.0, 3)),
            min_value=0.0, max_value=30.0, step=0.05,
            key="c_ladder_input",
        )

        # ── Friction ──────────────────────────────────────────────────────────────
        st.markdown("**Friction Coefficients**")

        mu_A_val: float = st.number_input(
            "μ_A — Ground (static)",
            value=preset_val("mu_A", 0.3),
            min_value=0.0, max_value=2.0, step=0.01,
            disabled=_is_disabled("mu_A"),
            key="mu_A_input",
        )
        mu_B_val: float = st.number_input(
            "μ_B — Wall (static, 0 = smooth)",
            value=preset_val("mu_B", 0.0),
            min_value=0.0, max_value=2.0, step=0.01,
            disabled=_is_disabled("mu_B"),
            key="mu_B_input",
        )

        # ── Applied force ─────────────────────────────────────────────────────────
        st.markdown("**Applied Horizontal Force (optional)**")

        P_val: float = st.number_input(
            "P — Force magnitude (N)",
            value=preset_val("P", 0.0),
            min_value=0.0, max_value=10000.0, step=1.0,
            disabled=_is_disabled("P"),
            key="P_input",
        )
        h_P_val: float = st.number_input(
            "h_P — Application point along ladder (m)",
            value=preset_val("h_P", 0.0),
            min_value=0.0, max_value=30.0, step=0.05,
            disabled=_is_disabled("h_P"),
            key="h_P_input",
        )
        P_dir_val: int = st.radio(
            "P direction",
            options=[1, -1],
            format_func=lambda x: "→ Toward wall (+x)" if x == 1 else "← Away from wall (−x)",
            index=0 if preset_val("P_dir", 1) >= 0 else 1,
            horizontal=True,
            key="P_dir_input",
        )

        st.markdown("---")

        theta_ok      = _is_disabled("theta_deg") or _is_normal_target or (1.0 <= theta_val <= 89.0)
        solve_blocked = theta_needs_input and not theta_ok
        if solve_blocked:
            st.warning("⚠ Please enter a valid angle θ (1°–89°) before solving.")

        solve_clicked: bool = st.button(
            "⚡ Solve", type="primary",
            disabled=solve_blocked, use_container_width=True, key="solve_btn",
        )

    # ---------------------------------------------------------------------------
    # Build known dict for solver
    # ---------------------------------------------------------------------------
    # A field set to None tells the solver it is unknown.
    def _known_val(field_key: str, raw_val: float):
        """Return raw_val if the field is known, None if it is being solved for."""
        return None if _is_disabled(field_key) else raw_val


    known_ui: dict = {
        "L":         _known_val("L",         L_val),
        "theta_deg": _known_val("theta_deg", theta_val),
        "m_ladder":  m_ladder_val,
        "m_person":  _known_val("m_person",  m_person_val),
        "s":         _known_val("s",         s_val),
        "m_bucket":  m_bucket_val,
        "d":         d_val,
        "c_ladder":  c_ladder_val,
        "mu_A":      _known_val("mu_A",      mu_A_val),
        "mu_B":      _known_val("mu_B",      mu_B_val),
        "P":         _known_val("P",         P_val),
        "h_P":       _known_val("h_P",       h_P_val),
        "P_dir":     P_dir_val,
    }

    # ---------------------------------------------------------------------------
    # Session state
    # ---------------------------------------------------------------------------
    if "last_solution" not in st.session_state:
        st.session_state["last_solution"] = None

    if solve_clicked:
        try:
            solutions = solve_ladder_friction(
                known_ui, target, g=g_val,
                third_var=third_var if _is_normal_target else None,
            )
            st.session_state["last_solution"] = {
                "sol":            solutions[0],
                "known_snapshot": dict(known_ui),
                "target":         target,
                "third_var":      third_var if _is_normal_target else None,
                "g":              g_val,
            }
            if len(solutions) > 1:
                st.info(f"Multiple solutions found; showing the first of {len(solutions)}.")
        except ValueError as exc:
            st.session_state["last_solution"] = None
            st.error(f"**Physics Error:** {exc}")
        except Exception as exc:
            st.session_state["last_solution"] = None
            st.error(f"**Unexpected Error:** {exc}")

    # ---------------------------------------------------------------------------
    # Results
    # ---------------------------------------------------------------------------
    last = st.session_state.get("last_solution")

    if last is not None:
        sol  = last["sol"]
        tgt  = last["target"]
        tv   = last["third_var"]    # None unless tgt in _NORMAL_TARGETS
        snap = last["known_snapshot"]
        g_s  = last["g"]

        # Resolved display values
        N_A_sol = sol.get("N_A", 0.0)
        N_B_sol = sol.get("N_B", 0.0)
        F_A_sol = sol.get("F_A", 0.0)
        F_B_sol = sol.get("F_B", 0.0)

        # mu values used (may be a solved value)
        if tgt == "mu_A":
            mu_A_used = sol.get("mu_A", 0.0)
        elif tv == "mu_A":
            mu_A_used = sol.get("mu_A", 0.0)
        else:
            mu_A_used = snap.get("mu_A") or 0.0

        if tgt == "mu_B":
            mu_B_used = sol.get("mu_B", 0.0)
        elif tv == "mu_B":
            mu_B_used = sol.get("mu_B", 0.0)
        else:
            mu_B_used = snap.get("mu_B") or 0.0

        # Determine three-unknown names for the box header
        if tgt in _NORMAL_TARGETS:
            unk3_names = [tv, "N_A", "N_B"]
        else:
            unk3_names = [tgt, "N_A", "N_B"]

        st.divider()
        st.subheader("Results")
        st.markdown(
            """
            <style>
            [data-testid="stMetricLabel"],
            [data-testid="stMetricLabel"] p,
            [data-testid="stMetricLabel"] div {
                font-size: 1.1rem !important;
                font-weight: 600 !important;
            }
            .results-subheading {
                font-size: 1.05rem;
                color: #E5E7EB;
                margin: 0 0 0.5rem 0;
            }
            .results-status {
                font-size: 1.02rem;
                color: #E5E7EB;
                margin-top: 0.25rem;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )

        # ── 1. Unknowns box ────────────────────────────────────────────────────────
        unknowns_display = ", ".join(TARGET_SHORT.get(n, n) for n in unk3_names)
        with st.container(border=True):
            st.markdown(
                f'<p class="results-subheading"><strong>Unknowns being solved</strong> '
                f'(3 equations, 3 unknowns): &nbsp;<code>{unknowns_display}</code></p>',
                unsafe_allow_html=True,
            )
            col_u1, col_u2, col_u3 = st.columns(3)

            # Helper: format value + unit
            def _fmt(key: str, val: float) -> str:
                unit = TARGET_UNITS.get(key, "")
                if key == "theta_deg":
                    return f"{val:.4f} °"
                if unit:
                    return f"{val:.4f} {unit}"
                return f"{val:.4f}"

            # First unknown (the headline one for normal modes, or tv for N_A/N_B modes)
            u1_key = tv if tgt in _NORMAL_TARGETS else tgt
            u1_val = sol.get(u1_key, 0.0)
            is_headline_u1 = (tgt == u1_key) or (tgt in _NORMAL_TARGETS and tgt == "N_A")

            with col_u1:
                label1 = ("✦ " if (tgt not in _NORMAL_TARGETS) else "") + TARGET_SHORT.get(u1_key, u1_key)
                st.metric(label1, _fmt(u1_key, u1_val))

            with col_u2:
                label_NA = ("✦ " if tgt == "N_A" else "") + "N_A"
                st.metric(label_NA, f"{N_A_sol:.4f} N")

            with col_u3:
                label_NB = ("✦ " if tgt == "N_B" else "") + "N_B"
                st.metric(label_NB, f"{N_B_sol:.4f} N")

        # ── 2. Friction forces + check ─────────────────────────────────────────────
        with st.container(border=True):
            st.markdown(
                '<p class="results-subheading"><strong>Contact Forces &amp; Friction Check</strong> '
                '(F = μN at impending slip)</p>',
                unsafe_allow_html=True,
            )
            fc1, fc2 = st.columns(2)

            F_A_lim = mu_A_used * N_A_sol
            fa_ok   = F_A_sol <= F_A_lim + 1e-6
            fc1.metric("F_A — Ground friction", f"{F_A_sol:.4f} N")
            fc1.markdown(
                f'<div class="results-status">{"✅" if fa_ok else "❌"} F_A = {F_A_sol:.2f} N '
                f'{"≤" if fa_ok else "&gt;"} μ_A·N_A = {mu_A_used:.4f}×{N_A_sol:.2f} = {F_A_lim:.2f} N</div>',
                unsafe_allow_html=True,
            )

            F_B_lim = mu_B_used * N_B_sol
            fb_ok   = (mu_B_used <= 1e-9) or (F_B_sol <= F_B_lim + 1e-6)
            fc2.metric("F_B — Wall friction", f"{F_B_sol:.4f} N")
            fc2.markdown(
                f'<div class="results-status">{"✅" if fb_ok else "❌"} '
                + (
                    "Smooth wall (μ_B = 0 → F_B = 0 N)"
                    if mu_B_used <= 1e-9
                    else f'F_B = {F_B_sol:.2f} N {"≤" if fb_ok else "&gt;"} '
                         f'μ_B·N_B = {mu_B_used:.4f}×{N_B_sol:.2f} = {F_B_lim:.2f} N'
                )
                + "</div>",
                unsafe_allow_html=True,
            )

        # ── 3. LaTeX equations with numbers substituted ────────────────────────────
        with st.expander("📐 Equilibrium equations (numbers substituted)", expanded=True):
            # Gather parameters for substitution (use snap + solved values)
            def _p(key: str, fallback: float = 0.0) -> float:
                v = sol.get(key) if sol.get(key) is not None else snap.get(key)
                return fallback if v is None else float(v)

            L_p      = _p("L", 5.0)
            th_p     = _p("theta_deg", 60.0)
            mu_A_p   = mu_A_used
            mu_B_p   = mu_B_used
            P_p      = _p("P", 0.0)
            h_P_p    = _p("h_P", 0.0)
            P_dir_p  = int(snap.get("P_dir", 1))
            m_lad_p  = _p("m_ladder", 0.0)
            m_per_p  = _p("m_person", 0.0)
            m_bkt_p  = _p("m_bucket", 0.0)
            s_p      = _p("s", 0.0)
            d_p      = _p("d", 0.0)
            c_lad_p  = _p("c_ladder", L_p / 2.0)
            thr      = math.radians(th_p)
            sinT     = math.sin(thr)
            cosT     = math.cos(thr)
            W_l      = m_lad_p * g_s
            W_p_v    = m_per_p * g_s
            W_b      = m_bkt_p * g_s
            W_tot    = W_l + W_p_v + W_b

            # Format: show unknowns as symbols, known values as numbers
            # For the LaTeX we always substitute all resolved numeric values
            P_term_x = f"{P_dir_p:+d} \\times {P_p:.2f}"

            latex_fx = (
                r"\Sigma F_x = 0: \quad "
                rf"{mu_A_p:.4f} \cdot N_A - N_B {P_term_x} = 0"
            )
            latex_fy = (
                r"\Sigma F_y = 0: \quad "
                rf"N_A + {mu_B_p:.4f} \cdot N_B = {W_tot:.2f} \text{{ N}}"
            )

            # Moment equation — expand known terms
            rhs_moment = (
                W_l * c_lad_p * cosT
                + W_p_v * s_p * cosT
                + W_b   * d_p  * cosT
                + P_dir_p * P_p * h_P_p * sinT
            )
            moment_coeff_NB = L_p * sinT + mu_B_p * L_p * cosT
            latex_ma = (
                r"\Sigma M_A = 0: \quad "
                rf"N_B \cdot ({moment_coeff_NB:.4f}) = {rhs_moment:.4f} \text{{ N·m}}"
            )

            st.latex(latex_fx)
            st.latex(latex_fy)
            st.latex(latex_ma)

        # ── 4. Step-by-step working ────────────────────────────────────────────────
        with st.expander("🔢 Step-by-step working", expanded=False):
            for step in sol.get("steps", []):
                st.text(step)


    # ===========================================================================
    # Free Body Diagram
    # ===========================================================================

    # ── Dark-theme colour palette ─────────────────────────────────────────────────
    DC = {
        "fig_bg":     "#0E1117",
        "ax_bg":      "#161B22",
        "grid":       "#2A313C",
        "text":       "#E6EDF3",
        "spine":      "#30363D",
        "slab_face":  "#1E2633",
        "slab_edge":  "#475569",
        "contact_ln": "#F8FAFC",
        "badge_bg":   "#11161F",
        "ladder":     "#C89D5C",
        "rung":       "#9E7B48",
        "ring":       "#94A3B8",
        "angle":      "#94A3B8",
        "W_lad":      "#A78BFA",
        "W_per":      "#10B981",
        "W_bkt":      "#FACC15",
        "P_col":      "#F43F5E",
        "N_col":      "#38BDF8",
        "F_col":      "#FB923C",
    }


    def _arrow(ax, x0, y0, dx, dy, color, label, offset=(0, 0), badge_edge=None):
        """Draw a FancyArrowPatch with dark rounded pill badge."""
        length = math.hypot(dx, dy)
        if length < 1e-9:
            return
        patch = mpatches.FancyArrowPatch(
            (x0, y0),
            (x0 + dx, y0 + dy),
            arrowstyle="-|>,head_length=0.55,head_width=0.32",
            mutation_scale=16,
            linewidth=2.3,
            color=color,
            shrinkA=0,
            shrinkB=0,
            zorder=10,
        )
        ax.add_patch(patch)

        if label:
            bx = x0 + dx * 0.70 + offset[0]
            by = y0 + dy * 0.70 + offset[1]
            edge_c = badge_edge if badge_edge else color
            ax.text(
                bx, by, label,
                fontsize=7.5, color=color, fontweight="bold",
                ha="center", va="center", zorder=11,
                bbox=dict(
                    boxstyle="round,pad=0.25",
                    facecolor=DC["badge_bg"],
                    edgecolor=edge_c,
                    lw=1.0,
                ),
            )


    def draw_fbd(
        L: float,
        theta_deg: float,
        m_ladder: float,
        m_person: float,
        s: float,
        m_bucket: float,
        d: float,
        P: float,
        h_P: float,
        P_dir: int,
        mu_A: float,
        mu_B: float,
        c_ladder: float | None = None,
        solution: dict | None = None,
        g: float = 9.81,
    ) -> plt.Figure:
        """Return a polished dark-theme Free Body Diagram figure."""

        theta_rad = math.radians(theta_deg)
        cos_t     = math.cos(theta_rad)
        sin_t     = math.sin(theta_rad)
        Bx = L * cos_t
        By = L * sin_t
        _c = c_ladder if c_ladder is not None else L / 2.0

        # ── Figure / axes setup ───────────────────────────────────────────────────
        fig, ax = plt.subplots(figsize=(5.6, 6.6))
        fig.patch.set_facecolor(DC["fig_bg"])
        ax.set_facecolor(DC["ax_bg"])

        # ── Arrow scaling ─────────────────────────────────────────────────────────
        all_forces = [m_ladder * g, m_person * g, m_bucket * g, P]
        if solution:
            all_forces += [solution.get("N_A", 0), solution.get("N_B", 0),
                           solution.get("F_A", 0), solution.get("F_B", 0)]
        ref_N     = max(max(abs(f) for f in all_forces), 1.0)
        max_arrow = L * 0.32
        min_arrow = L * 0.08

        def _alen(f: float) -> float:
            if abs(f) < 1e-6:
                return 0.0
            return max(min_arrow, min((abs(f) / ref_N) * max_arrow, max_arrow))

        # ── Hatched floor & wall slabs ────────────────────────────────────────────
        floor_x0 = -0.50
        floor_w  = Bx + 1.0
        floor_h  = 0.35
        floor_rect = mpatches.Rectangle(
            (floor_x0, -floor_h), floor_w, floor_h,
            facecolor=DC["slab_face"], edgecolor=DC["slab_edge"], hatch="///",
            linewidth=1.0, zorder=1,
        )
        ax.add_patch(floor_rect)
        ax.plot([floor_x0, Bx + 0.35], [0, 0], color=DC["contact_ln"], lw=2.0, zorder=2)

        wall_w  = 0.35
        wall_h  = By + 0.85
        wall_y0 = -floor_h
        wall_rect = mpatches.Rectangle(
            (Bx, wall_y0), wall_w, wall_h,
            facecolor=DC["slab_face"], edgecolor=DC["slab_edge"], hatch=r"\\\\\\",
            linewidth=1.0, zorder=1,
        )
        ax.add_patch(wall_rect)
        ax.plot([Bx, Bx], [0, By + 0.50], color=DC["contact_ln"], lw=2.0, zorder=2)

        # ── 2-Rail ladder beam & 9 rungs ─────────────────────────────────────────
        rail_half = 0.055
        perp_x    = -sin_t
        perp_y    =  cos_t
        for sign in (+1, -1):
            rx0 = sign * rail_half * perp_x
            ry0 = sign * rail_half * perp_y
            ax.plot([rx0, Bx + rx0], [ry0, By + ry0],
                    color=DC["ladder"], lw=3.2, solid_capstyle="round", zorder=3)

        for i in range(1, 10):
            t_frac = i / 10.0
            cx = t_frac * Bx
            cy = t_frac * By
            ax.plot(
                [cx - rail_half * perp_x, cx + rail_half * perp_x],
                [cy - rail_half * perp_y, cy + rail_half * perp_y],
                color=DC["rung"], lw=2.0, solid_capstyle="round", zorder=3,
            )

        # ── Contact badges for A and B ───────────────────────────────────────────
        ax.text(
            -0.15, -0.18, "A",
            fontsize=8.5, color=DC["contact_ln"], fontweight="bold",
            ha="center", va="center", zorder=12,
            bbox=dict(boxstyle="round,pad=0.25", facecolor=DC["badge_bg"], edgecolor=DC["slab_edge"], lw=0.8),
        )
        ax.text(
            Bx + 0.18, By - 0.05, "B",
            fontsize=8.5, color=DC["contact_ln"], fontweight="bold",
            ha="center", va="center", zorder=12,
            bbox=dict(boxstyle="round,pad=0.25", facecolor=DC["badge_bg"], edgecolor=DC["slab_edge"], lw=0.8),
        )

        # ── Circular contact ring at B (roller wheel when mu_B == 0) ─────────────
        ring_r = max(0.065, L * 0.016)
        ring = mpatches.Circle((Bx, By), radius=ring_r, edgecolor=DC["ring"], facecolor=DC["ax_bg"], lw=1.6, zorder=5)
        ax.add_patch(ring)
        if abs(mu_B) < 1e-9:
            ax.plot(Bx, By, "o", color=DC["contact_ln"], ms=3.5, zorder=6)

        # ── Inclination arc at A ──────────────────────────────────────────────────
        arc_r = min(0.52, L * 0.11)
        ax.add_patch(mpatches.Arc(
            (0, 0), 2 * arc_r, 2 * arc_r, angle=0,
            theta1=0, theta2=theta_deg,
            color=DC["angle"], lw=1.4, zorder=4,
        ))
        mid_a = math.radians(theta_deg / 2)
        ax.text(
            arc_r * 0.85 * math.cos(mid_a), arc_r * 0.85 * math.sin(mid_a),
            f"θ={theta_deg:.1f}°",
            fontsize=7.5, color=DC["angle"], fontweight="bold",
            ha="center", va="center", zorder=12,
            bbox=dict(boxstyle="round,pad=0.25", facecolor=DC["badge_bg"], edgecolor=DC["slab_edge"], lw=0.8),
        )

        # ── Ladder weight (straight down from L/2) ────────────────────────────────
        W_lad_N = m_ladder * g
        cg_x, cg_y = _c * cos_t, _c * sin_t
        ax.plot(cg_x, cg_y, "^", color=DC["W_lad"], ms=7, zorder=5)
        len_wl = _alen(W_lad_N)
        if len_wl > 0:
            offset_wl = (0.22, 0) if (m_person > 0 and s < _c) else (-0.22, 0)
            _arrow(ax, cg_x, cg_y, 0, -len_wl, DC["W_lad"],
                   f"W_lad\n{W_lad_N:.0f} N", offset=offset_wl, badge_edge=DC["W_lad"])

        # ── Person weight (green marker + down arrow) ────────────────────────────
        if m_person > 0:
            px, py = s * cos_t, s * sin_t
            ax.plot(px, py, "o", color=DC["W_per"], ms=9, markeredgecolor=DC["ax_bg"], markeredgewidth=1.0, zorder=6)
            len_wp = _alen(m_person * g)
            offset_wp = (-0.22, 0) if s < _c else (0.22, 0)
            _arrow(ax, px, py, 0, -len_wp, DC["W_per"],
                   f"W_p\n{m_person * g:.0f} N", offset=offset_wp, badge_edge=DC["W_per"])

        # ── Bucket weight (down arrow at d) ───────────────────────────────────────
        if m_bucket > 0:
            bx_, by_ = d * cos_t, d * sin_t
            ax.plot(bx_, by_, "s", color=DC["W_bkt"], ms=8, markeredgecolor=DC["ax_bg"], markeredgewidth=1.0, zorder=6)
            len_wb = _alen(m_bucket * g)
            _arrow(ax, bx_, by_, 0, -len_wb, DC["W_bkt"],
                   f"W_bkt\n{m_bucket * g:.0f} N", offset=(-0.25, 0), badge_edge=DC["W_bkt"])

        # ── External force P ──────────────────────────────────────────────────────
        if P > 0:
            hx, hy = h_P * cos_t, h_P * sin_t
            len_P  = _alen(P)
            _arrow(ax, hx, hy, P_dir * len_P, 0, DC["P_col"],
                   f"P\n{P:.0f} N", offset=(0, 0.20), badge_edge=DC["P_col"])

        # ── Solved contact reaction forces ────────────────────────────────────────
        if solution is not None:
            N_A = solution.get("N_A", 0.0)
            N_B = solution.get("N_B", 0.0)
            F_A = solution.get("F_A", 0.0)
            F_B = solution.get("F_B", 0.0)

            # N_A — upward at A
            len_NA = _alen(N_A)
            if len_NA > 0:
                _arrow(ax, 0, 0, 0, len_NA, DC["N_col"],
                       f"N_A\n{N_A:.0f} N", offset=(-0.24, 0), badge_edge=DC["N_col"])

            # F_A — horizontal toward wall along floor
            len_FA = _alen(F_A)
            if len_FA > 0:
                _arrow(ax, 0, 0, len_FA, 0, DC["F_col"],
                       f"F_A\n{F_A:.0f} N", offset=(0, -0.20), badge_edge=DC["F_col"])

            # N_B — horizontal left away from wall
            len_NB = _alen(N_B)
            if len_NB > 0:
                _arrow(ax, Bx, By, -len_NB, 0, DC["N_col"],
                       f"N_B\n{N_B:.0f} N", offset=(0, 0.20), badge_edge=DC["N_col"])

            # F_B — upward along wall
            len_FB = _alen(F_B)
            if len_FB > 0:
                _arrow(ax, Bx, By, 0, len_FB, DC["F_col"],
                       f"F_B\n{F_B:.0f} N", offset=(0.24, 0), badge_edge=DC["F_col"])

        # ── Axes styling & generous padding ───────────────────────────────────────
        pad_x = max(0.70, L * 0.20)
        pad_y = max(0.60, L * 0.18)
        ax.set_xlim(-pad_x, Bx + pad_x)
        ax.set_ylim(-0.50, By + pad_y)
        ax.set_aspect("equal", adjustable="box")

        for spine in ax.spines.values():
            spine.set_edgecolor(DC["spine"])
            spine.set_linewidth(0.8)

        ax.tick_params(colors=DC["text"], labelsize=7.5, length=3)
        ax.xaxis.label.set_color(DC["text"])
        ax.yaxis.label.set_color(DC["text"])
        ax.set_xlabel("x (m)", fontsize=8.5, color=DC["text"])
        ax.set_ylabel("y (m)", fontsize=8.5, color=DC["text"])
        ax.grid(True, linestyle="--", linewidth=0.5, color=DC["grid"], alpha=1.0)
        ax.set_title("Free Body Diagram", fontsize=10.5, color=DC["text"], pad=8)

        # ── Dark legend ───────────────────────────────────────────────────────────
        legend_handles = [
            mpatches.Patch(color=DC["ladder"], label="Ladder beam"),
            mpatches.Patch(color=DC["W_lad"], label=f"W_ladder ({m_ladder:.0f} kg)"),
        ]
        if m_person > 0:
            legend_handles.append(mpatches.Patch(color=DC["W_per"], label=f"W_person ({m_person:.0f} kg)"))
        if m_bucket > 0:
            legend_handles.append(mpatches.Patch(color=DC["W_bkt"], label=f"W_bucket ({m_bucket:.0f} kg)"))
        if P > 0:
            legend_handles.append(mpatches.Patch(color=DC["P_col"], label="Force P"))
        if solution is not None:
            legend_handles.append(mpatches.Patch(color=DC["N_col"], label="N_A / N_B (Normals)"))
            legend_handles.append(mpatches.Patch(color=DC["F_col"], label="F_A / F_B (Friction)"))

        ax.legend(
            handles=legend_handles,
            loc="upper left",
            fontsize=6.8,
            framealpha=0.88,
            facecolor=DC["ax_bg"],
            edgecolor=DC["spine"],
            labelcolor=DC["text"],
        )

        fig.tight_layout(pad=0.55)
        return fig


    # ---------------------------------------------------------------------------
    # Render diagram
    # ---------------------------------------------------------------------------
    with right_col:
        st.subheader("Diagram")

        # Use solved values for parameters that were the unknowns
        def _diag_val(field_key: str, ui_val: float, fallback: float = 0.0) -> float:
            """Return solved value if available and field was unknown, else ui_val."""
            if last is None:
                return ui_val
            sol_ = last["sol"]
            tgt_ = last["target"]
            tv_  = last["third_var"]
            # Was this field solved?
            was_unknown = (field_key == tgt_) or (tv_ is not None and field_key == tv_)
            if was_unknown and field_key in sol_:
                return float(sol_[field_key])
            return ui_val

        diag_theta = _diag_val("theta_deg", theta_val, 60.0)
        diag_s     = _diag_val("s",         s_val,     0.0)
        diag_L     = _diag_val("L",         L_val,     5.0)
        diag_P     = _diag_val("P",         P_val,     0.0)
        diag_h_P   = _diag_val("h_P",       h_P_val,   0.0)
        diag_mu_A  = _diag_val("mu_A",      mu_A_val,  0.3)
        diag_mu_B  = _diag_val("mu_B",      mu_B_val,  0.0)
        diag_mper  = _diag_val("m_person",  m_person_val, 0.0)
        diag_sol   = last["sol"] if last is not None else None

        fig = draw_fbd(
            L         = diag_L,
            theta_deg = diag_theta,
            m_ladder  = m_ladder_val,
            m_person  = diag_mper,
            s         = diag_s,
            m_bucket  = m_bucket_val,
            d         = d_val,
            P         = diag_P,
            h_P       = diag_h_P,
            P_dir     = P_dir_val,
            mu_A      = diag_mu_A,
            mu_B      = diag_mu_B,
            c_ladder  = c_ladder_val,
            solution  = diag_sol,
            g         = g_val,
        )
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
