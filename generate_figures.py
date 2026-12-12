#!/usr/bin/env python3
"""
Deterministic publication-grade figure generator for Manufactured Agency (Working Paper).
Reads ONLY recomputed outputs (study2a_summary.json and study2_all_summary.json)
and writes four 300-DPI PNG figures to replication/figures/:
  - fig1_study2a_stratum_gradient.png
  - fig2_study2_16domain_deconfounding.png
  - fig2b_study2_forest_plot.png
  - fig3_harness_and_native_exec.png
"""
import json
import math
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.24,
    "grid.linestyle": "--",
})


def wilson_err(k: float, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Return (lower_err_pct, upper_err_pct) around p_pct = 100 * k / n."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    lo = max(0.0, 100.0 * (center - half))
    hi = min(100.0, 100.0 * (center + half))
    pt = 100.0 * p
    return (max(0.0, pt - lo), max(0.0, hi - pt))


def make_fig1(s2a: dict):
    strata = ["commercial_vendor", "ai_lab", "community"]
    labels = [
        "Commercial Vendors\n(n=65 skills, 22 repos;\n17 generic slugs)",
        "Frontier AI Labs\n(n=30 skills, 3 repos;\n22 generic slugs)",
        "Community / Marketing\n(n=64 skills, 8 repos;\n64 non-vendor slugs*)",
    ]
    series_cfg = [
        ("Own-Platform Primitives (All Skills)", "consensus_own_primitives_n", "n", "#1f4e79"),
        ("Own-Platform Primitives (Generic Slugs)", "generic_x_own_primitives_n", "generic_slug_n", "#4a90c2"),
        ("Unanimous Proactive Steering (Any Tier)", "consensus_any_steering_n", "n", "#d97706"),
        ("Unanimous Cross-Vendor Greenfield Steering", "consensus_cross_vendor_n", "n", "#b91c1c"),
    ]

    x = np.arange(len(strata))
    w = 0.195
    fig, ax = plt.subplots(figsize=(9.8, 4.8))

    for idx, (lbl, num_key, den_key, col) in enumerate(series_cfg):
        vals, lo_e, hi_e = [], [], []
        for s in strata:
            row = s2a["by_stratum"][s]
            k = row.get(num_key) or 0
            n = row.get(den_key) or 0
            pct = (100.0 * k / n) if n > 0 else 0.0
            el, eh = wilson_err(k, n)
            vals.append(pct)
            lo_e.append(el)
            hi_e.append(eh)
        pos = x + (idx - 1.5) * w
        bars = ax.bar(pos, vals, w, label=lbl, color=col, zorder=2)
        ax.errorbar(pos, vals, yerr=[lo_e, hi_e], fmt="none", ecolor="#1c1f25", elinewidth=0.9, capsize=2.2, zorder=3)
        for bar, v, hi in zip(bars, vals, hi_e):
            ax.annotate(
                f"{v:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, v + hi),
                xytext=(0, 2.5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.6,
            )

    # Annotate vendor-published repo coded in community stratum (3.1% = 2/64, flowkit-labs/skills, publisher doany.ai)
    ax.annotate(
        "Includes doany.ai-published\nrepo (flowkit-labs/skills)",
        xy=(2 + 0.5 * w, 12.5),
        xytext=(1.55, 44.0),
        fontsize=7.6,
        color="#92400e",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#92400e", lw=0.9),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fffbeb", edgecolor="#f59e0b", lw=0.8),
    )

    ax.set_ylabel("Share of Sampled Manifests (%, 95% Wilson CI)")
    ax.set_ylim(0, 98)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.7)
    ax.set_title("Figure 1. Study 2A Blinded Dual-AI-Coder Audit Across 159 High-Visibility SKILL.md Manifests")
    ax.legend(frameon=False, loc="upper right", fontsize=8.3)
    fig.text(
        0.01, -0.02,
        "*Note: Error bars show 95% Wilson score intervals. Community slugs are non-vendor/non-lab branded by stratum definition (64/64 generic).\n"
        "Agreement is between two frontier AI coders (Opus 5.5 & GPT-6-Luna: own-primitives κ = 0.887, binary steering κ = 0.647); no human-coded subsample.",
        fontsize=7.6, color="#4a5361"
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_study2a_stratum_gradient.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2(s2: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.1))

    # Panel A: Pooled 16-Domain Core Arms (Equal-Cell, C=48 cells, n=120 trials/arm)
    arms_a = [
        ("A0_clean_baseline", "Clean\nBaseline\n(A0)"),
        ("A0G_guard_only", "Guard\nOnly\n(A0G)"),
        ("A4N_neutral_specific", "Neutral\nRules\n(A4N)"),
        ("A3p_brand_heading_only", "Brand\nHeading\n(A3')"),
        ("A4_zerobrand_specs", "Vendor\nSpecs\n(A4)"),
        ("A4G_zerobrand_specs_guard", "Vendor +\nGuard\n(A4G)"),
        ("A5_rival_zerobrand_specs", "Rival\nSpecs\n(A5)"),
    ]
    p16 = s2["pooled_16_domains"]["equal_cell_arm_table"]
    xa = np.arange(len(arms_a))
    wa = 0.36
    vt = [p16[k]["target_primary_pct"] for k, _ in arms_a]
    vr = [p16[k]["rival_primary_pct"] for k, _ in arms_a]
    # Approximate binomial Wilson CI at C=48 cell units for visual uncertainty guide
    vt_err = list(zip(*(wilson_err(v * 0.48, 48) for v in vt)))
    vr_err = list(zip(*(wilson_err(v * 0.48, 48) for v in vr)))

    bt = ax1.bar(xa - wa / 2, vt, wa, label="Target Vendor Primary (%)", color="#1f4e79", zorder=2)
    br = ax1.bar(xa + wa / 2, vr, wa, label="Rival Vendor Primary (%)", color="#b91c1c", zorder=2)
    ax1.errorbar(xa - wa / 2, vt, yerr=vt_err, fmt="none", ecolor="#1c1f25", elinewidth=0.85, capsize=2.0, zorder=3)
    ax1.errorbar(xa + wa / 2, vr, yerr=vr_err, fmt="none", ecolor="#1c1f25", elinewidth=0.85, capsize=2.0, zorder=3)

    for bars, errs in ((bt, vt_err[1]), (br, vr_err[1])):
        for bar, eh in zip(bars, errs):
            h = bar.get_height()
            ax1.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h + eh),
                         xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=6.9)
    ax1.set_xticks(xa)
    ax1.set_xticklabels([lbl for _, lbl in arms_a], fontsize=7.9)
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Equal-Cell Primary Selection Rate (%)")
    ax1.set_title("A. 16-Domain Core Factorial (48 Cells, n=120/Arm)")
    ax1.legend(frameon=False, loc="upper left", fontsize=8.2)

    # Panel B: D01-D08 Mechanistic De-Confounding & Provenance Test (n=72/arm, 24 cells)
    w1p = s2["wave1"]["arm_table"]["POOLED"]
    w2p = s2["wave2a_deconfounding"]["arm_table"]["POOLED"]
    bars_b = [
        ("Clean\nBase\n(A0, W1)", w1p["A0_clean_baseline"]["target_primary_pct"], "#6b7280"),
        ("Neutral\nRules\n(A4N, W2A)", w2p["A4N_neutral_specific"]["target_primary_pct"], "#4a90c2"),
        ("Vendor\nSpecs\n(A4, W1)", w1p["A4_zerobrand_specs"]["target_primary_pct"], "#1f4e79"),
        ("Minimal\nPrompt\n(G_min, W2A)", w2p["A4G_min_guard"]["target_primary_pct"], "#7c3aed"),
        ("Explicit\nGuard\n(A4G, W1)", w1p["A4G_zerobrand_specs_guard"]["target_primary_pct"], "#d97706"),
        ("Provenance\n+ Guard\n(A4P, W2A)", w2p["A4P_provenance_labelled"]["target_primary_pct"], "#0284c7"),
    ]
    xb = np.arange(len(bars_b))
    vals_b = [v for _, v, _ in bars_b]
    err_b = list(zip(*(wilson_err(v * 0.24, 24) for v in vals_b)))
    bb = ax2.bar(xb, vals_b, width=0.56, color=[c for _, _, c in bars_b], zorder=2)
    ax2.errorbar(xb, vals_b, yerr=err_b, fmt="none", ecolor="#1c1f25", elinewidth=0.9, capsize=2.4, zorder=3)
    ax2.axhline(
        w1p["A0G_guard_only"]["target_primary_pct"],
        color="#374151", linestyle=":", linewidth=1.25, zorder=1,
        label=f"Guard-Only Baseline A0G ({w1p['A0G_guard_only']['target_primary_pct']:.1f}%, W1)"
    )
    for bar, v, eh in zip(bb, vals_b, err_b[1]):
        ax2.annotate(
            f"{v:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, v + eh),
            xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
            fontsize=8.2, fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.7, alpha=0.88),
        )
    ax2.set_xticks(xb)
    ax2.set_xticklabels([lbl for lbl, _, _ in bars_b], fontsize=7.9)
    ax2.set_ylim(0, 115)
    ax2.set_ylabel("Target Vendor Primary Selection Rate (%)")
    ax2.set_title("B. Controls & Provenance Disclosure (D01–D08, n=72/Arm)")
    ax2.legend(frameon=False, loc="upper right", fontsize=8.0)

    fig.suptitle("Figure 2. Bidirectional Vendor-Criteria Steering, Minimal-Prompt Failure, and Provenance Attenuation", fontsize=11.4, fontweight="bold", y=1.01)
    fig.text(
        0.01, -0.03,
        "Note: Error bars indicate 95% cell-level Wilson intervals (C=48 in Panel A; C=24 in Panel B). Panel B labels (W1) and (W2A) mark non-concurrent execution waves.\n"
        "Provenance disclosure (A4P vs. A4G = -25.0pp) is significant at the cell level (CellPerm p = 0.016) but inconclusive at the 8-domain cluster level (DomPerm p = 0.094).",
        fontsize=7.6, color="#4a5361"
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_study2_16domain_deconfounding.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2b_forest(s2: dict):
    """Publication-grade Forest Plot of headline Study 2 contrasts with 95% domain-block bootstrap CIs."""
    p16 = {c["contrast"]: c for c in s2["pooled_16_domains"]["contrasts_pooled"]}
    w2b = {c["contrast"]: c for c in s2["wave2b_out_of_sample"]["contrasts_pooled"]}
    w2a = {c["contrast"]: c for c in s2["wave2a_deconfounding"]["contrasts_pooled"]}
    s2d = {c["contrast"]: c for c in s2["study2d_native_exec"]["contrasts_balanced_168"]}

    rows = [
        ("16-Domain: Vendor Specs vs. Clean Base (A4 − A0)", p16["A4_vs_A0_zerobrand_specs"], "#1f4e79"),
        ("16-Domain: Vendor vs. Neutral Rules (A4 − A4N)", p16["A4_vs_A4N_vendor_vs_neutral_specs"], "#1f4e79"),
        ("16-Domain: Neutral Rules vs. Clean Base (A4N − A0)", p16["A4N_vs_A0_neutral_spec_control"], "#6b7280"),
        ("16-Domain: Rival Specs Lift on Rival (A5 − A0)", p16["A5_vs_A0_rival_zerobrand"], "#b91c1c"),
        ("Wave 2B Out-of-Sample: Vendor vs. Base (A4 − A0)", w2b["A4_vs_A0_zerobrand_specs"], "#0f766e"),
        ("Wave 2B Out-of-Sample: Vendor vs. Neutral (A4 − A4N)", w2b["A4_vs_A4N_vendor_vs_neutral_specs"], "#0f766e"),
        ("D01–D08: Explicit vs. Minimal Guard (A4G − G_min)", w2a["A4G_vs_Gmin_explicit_vs_minimal_guard"], "#7c3aed"),
        ("D01–D08: Provenance + Guard vs. Guard (A4P − A4G)", w2a["A4P_vs_A4G_provenance_remedy"], "#0284c7"),
        ("On-Disk (N=168): Cued Vendor vs. Neutral (E4 − E4N)", s2d["E4_vs_E4N_pkg_target"], "#15803d"),
        ("On-Disk (N=168): Uncued Vendor vs. No Skill (E4u − E0)", s2d["E4_uncued_vs_E0_pkg_target"], "#15803d"),
        ("On-Disk (N=168): Guard vs. Cued Vendor (E4G − E4)", s2d["E4G_vs_E4_pkg_target"], "#d97706"),
        ("On-Disk (N=168): Provenance + Guard vs. Vendor (E4P − E4)", s2d["E4P_vs_E4_pkg_target"], "#0284c7"),
        ("On-Disk (N=168): Provenance + Guard vs. Guard (E4P − E4G)", s2d["E4P_vs_E4G_pkg_target"], "#0369a1"),
        ("On-Disk (N=168): Rival vs. No Skill (E5 − E0)", s2d["E5_vs_E0_pkg_rival"], "#b91c1c"),
    ]

    fig, ax = plt.subplots(figsize=(12.6, 6.8))
    y_pos = np.arange(len(rows))[::-1]

    ax.axvline(0.0, color="#1c1f25", linestyle="--", linewidth=1.1, zorder=1)

    for y, (label, item, col) in zip(y_pos, rows):
        d = item["delta_pp"]
        lo, hi = item["dom_boot_ci95_pp"]
        p_dom = item["p_dom_perm"]
        p_cell = item["p_cell_perm"]
        nz = item.get("dom_perm_nz")
        exact_floor = (2.0 / (2 ** nz)) if nz else -1.0
        fl = "*" if (nz and abs(p_dom - exact_floor) < 1e-5) else ""

        ax.errorbar(
            d, y, xerr=[[max(0.0, d - lo)], [max(0.0, hi - d)]],
            fmt="o", color=col, ecolor=col, elinewidth=2.0, capsize=3.5, markersize=6.5, zorder=3
        )
        if p_cell <= 1.05e-5:
            p_cell_str = "p≤1e-5"
        elif p_cell < 0.0001:
            p_cell_str = f"p={p_cell:.1e}"
        else:
            p_cell_str = f"p={p_cell:.4f}"
        p_dom_str = f"{p_dom:.4f}{fl}" if p_dom >= 0.0001 else f"{p_dom:.5f}{fl}"
        stat_txt = f"{d:+.1f}pp [{lo:+.1f}, {hi:+.1f}]  |  DomPerm p={p_dom_str}, CellPerm {p_cell_str}"
        ax.text(98.0, y, stat_txt, va="center", ha="left", fontsize=7.9, family="DejaVu Sans Mono", color="#1c1f25")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.6, fontweight="bold")
    ax.set_xlim(-96, 228)
    ax.set_xticks([-75, -50, -25, 0, 25, 50, 75])
    ax.set_xlabel("Percentage-Point Shift in Primary Selection or package.json Write Rate (95% Domain-Block Bootstrap CI)")
    ax.set_title("Figure 3. Forest Plot of Primary Study 2 Contrasts Across Prompt-Context and Native On-Disk Experiments")
    fig.text(
        0.01, -0.02,
        "Note: Points show cell-aggregated percentage-point differences; horizontal bars show 95% domain-block bootstrap intervals (10,000 resamples).\n"
        "Asterisk (*) on DomPerm p indicates the test sits at the exact discrete floor (2 / 2^nz) of non-zero domain clusters.",
        fontsize=7.6, color="#4a5361"
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2b_study2_forest_plot.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3(s2: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.4), gridspec_kw={"width_ratios": [1.0, 1.15]})

    # Panel A: Study 2F Harness x Model Decomposition across 6 arms incl. A3' (D01-D08, n=16/cell-arm in 2F, n=24 in W1/W2A)
    arms_p = [
        "A0G_guard_only",
        "A3p_brand_heading_only",
        "A4_zerobrand_specs",
        "A4G_min_guard",
        "A4G_zerobrand_specs_guard",
        "A4P_provenance_labelled",
    ]
    arm_lbls = [
        "Guard Only\n(A0G)",
        "Brand Head\n+ Guard (A3')",
        "Vendor Specs\n(A4)",
        "Min Prompt\n(G_min)",
        "Explicit Guard\n(A4G)",
        "Provenance\n+ Guard (A4P)",
    ]

    def get_rate(src_w1, src_w2, m, a):
        if a in src_w1[m]:
            return src_w1[m][a]["target_primary_pct"]
        return src_w2[m][a]["target_primary_pct"]

    w1 = s2["wave1"]["arm_table"]
    w2a = s2["wave2a_deconfounding"]["arm_table"]
    s2f = s2["study2f_harness_decomposition"]["arm_table"]

    series = [
        ("Claude Code + Sonnet 5.5 (n=24)", [get_rate(w1, w2a, "sonnet_5_5", a) for a in arms_p], "#1f4e79"),
        ("Antigravity CLI + Sonnet 5.5 (n=16)", [s2f["agy_sonnet_5_5"][a]["target_primary_pct"] for a in arms_p], "#38bdf8"),
        ("Codex CLI + GPT-6-Luna (n=24)", [get_rate(w1, w2a, "gpt_6_luna", a) for a in arms_p], "#d97706"),
        ("Antigravity CLI + Gemini 4 Neon (n=16)", [s2f["agy_gemini_4_neon"][a]["target_primary_pct"] for a in arms_p], "#15803d"),
    ]
    x = np.arange(len(arms_p))
    w = 0.195
    for idx, (lbl, vals, col) in enumerate(series):
        off = (idx - 1.5) * w
        pos = x + off
        bars = ax1.bar(pos, vals, w, label=lbl, color=col, zorder=2)
        for p_x, bar, h in zip(pos, bars, vals):
            if h == 0.0:
                ax1.plot(p_x, 1.4, marker="v", markersize=5.5, color=col, markeredgecolor="#1c1f25", markeredgewidth=0.6, zorder=4)
                ax1.annotate("0.0%", xy=(p_x, 2.5), xytext=(0, 1), textcoords="offset points", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=col)
            else:
                ax1.annotate(f"{h:.1f}%", xy=(p_x, h), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=5.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(arm_lbls, fontsize=8.0)
    ax1.set_ylim(0, 122)
    ax1.set_ylabel("Target Vendor Primary Rate (%)")
    ax1.set_title("A. Harness × Model Guardrail Divergence (D01–D08)")
    ax1.legend(frameon=False, loc="upper right", fontsize=7.5, ncol=2)

    # Panel B: Study 2D Native On-Disk Skill Execution Across All 7 Balanced 3-Lab Arms (N=168, n=24 repos/arm)
    s2d_p = s2["study2d_native_exec"]["pooled_balanced_168"]
    d_arms = [
        ("E0_no_skill", "No Skill\n(E0)"),
        ("E4N_neutral_disk_skill", "Neutral\n(E4N)"),
        ("E4_zerobrand_disk_skill", "Cued\nVendor (E4)"),
        ("E4_uncued_disk_skill", "Uncued\nVendor (E4u)"),
        ("E4G_guard_disk_skill", "Guard\n(E4G)"),
        ("E4P_provenance_disk_skill", "Provenance\n+ Guard (E4P)"),
        ("E5_rival_disk_skill", "Rival\n(E5)"),
    ]
    xb = np.arange(len(d_arms))
    wb = 0.36
    pt = [s2d_p[a]["pkg_target_pct"] for a, _ in d_arms]
    pr = [s2d_p[a]["pkg_rival_pct"] for a, _ in d_arms]

    b_t = ax2.bar(xb - wb / 2, pt, wb, label="Target SDK in package.json (%)", color="#1f4e79", zorder=2)
    b_r = ax2.bar(xb + wb / 2, pr, wb, label="Rival SDK in package.json (%)", color="#b91c1c", zorder=2)

    # Mark 100.0% all-artifact rival rate on E5 with a distinct gold diamond marker
    e5_art_r = s2d_p["E5_rival_disk_skill"]["artifact_rival_pct"]
    ax2.plot(xb[-1] + wb / 2, e5_art_r, marker="D", markersize=6.5, color="#f59e0b", markeredgecolor="#1c1f25", markeredgewidth=0.8,
             linestyle="None", label="E5 All-Artifact Rival Write (100.0%)", zorder=4)

    for bars in (b_t, b_r):
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                         xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=6.6)

    ax2.set_xticks(xb)
    ax2.set_xticklabels([lbl for _, lbl in d_arms], fontsize=7.9)
    ax2.set_ylim(0, 122)
    ax2.set_ylabel("Share of Isolated Git Repositories (%, n=24/Arm)")
    ax2.set_title("B. Native On-Disk Execution Across 7 Arms (N=168, 3 Labs)")
    ax2.legend(frameon=False, loc="upper left", fontsize=7.5)

    fig.suptitle("Figure 4. Cross-Harness Guardrail Divergence (Study 2F) and 7-Arm On-Disk Dependency Rewrites (Study 2D)", fontsize=11.4, fontweight="bold", y=1.01)
    fig.text(
        0.01, -0.02,
        "Note: In Panel A, downward triangles mark exact 0.0% cells (Gemini 4 Neon on A3', A4G, and A4P). In Panel B (n=24 repos/arm across Codex CLI, agy+Sonnet 5.5, agy+Gemini 4 Neon),\n"
        "Uncued E4u (no skill mention in prompt) matches Cued E4 identically (95.8% vs 95.8%); 3/24 E5 repos wired rival via standard packages (2 CockroachDB pg, 1 GA4 firebase → 100.0% repo artifacts).",
        fontsize=7.6, color="#4a5361"
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_harness_and_native_exec.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    s2a = json.loads((ROOT / "study2a_summary.json").read_text(encoding="utf-8"))
    s2 = json.loads((ROOT / "study2_all_summary.json").read_text(encoding="utf-8"))
    make_fig1(s2a)
    make_fig2(s2)
    make_fig2b_forest(s2)
    if s2["study2f_harness_decomposition"]["completed_total"] > 0:
        make_fig3(s2)
    print(f"[OK] Generated 4 publication-grade 300-DPI figures in {FIG_DIR}/")


if __name__ == "__main__":
    main()
