#!/usr/bin/env python3
"""
One-command end-to-end verification and table recomputation script for:
  Bhushan, G. (2026). Manufactured Agency: Extending Herman and Chomsky's
  Propaganda Model to Autonomous AI Agents (Working Paper).

Recomputes EVERY table and statistical test directly from raw bundle JSONLs:
  - study1_calls_3176_pseudonymized.jsonl + study1_evaluations_pseudonymized.json (Study 1 N=3,176 calls & all 9 Table 3 dimensions)
  - study2a_corpus_160.jsonl + study2a_blinded_codings_159.jsonl (Study 2A + dual-coder IRR)
  - study2bc_trials_648.jsonl + study2bc_attempts_log.jsonl + study2bc_isolation_canary.json (Wave 1)
  - wave2_trials_624.jsonl + wave2_prereg_plan.json + wave2_plan_sha256.txt (Wave 2A/2B, 16 domains)
  - study2d_native_exec_all.jsonl (Study 2D native on-disk execution: N=168 balanced 7-arm 3-lab + 13 supp. Claude Code = 181 repos)
  - study2e_field_trials_108.jsonl (Study 2E verbatim skills.sh manifests + PlanetScale override)
  - study2f_agy_288.jsonl (Study 2F crossed harness x model decomposition, N=288)

Also verifies:
  1. 100% match between raw-text re-derived outcome booleans and stored trial flags.
  2. SHA-256 integrity of pre-committed wave2_prereg_plan.json.
  3. Zero local absolute filesystem paths (/Users/, /home/, /var/folders, /private/var/, C:\\Users)
     across all author scripts, logs, CSVs, and JSONs (exempting third-party upstream example
     strings inside raw study2a_corpus_160.jsonl; see README.md).
"""
import hashlib
import json
import re
from pathlib import Path

import analyze_all_studies as s2
import audit_corpus as s2a
import audit_study1 as s1a

ROOT = Path(__file__).resolve().parent


def fmt_p(p) -> str:
    if p is None:
        return "—"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.5f}"


def verify_bundle_hygiene():
    local_re = re.compile(r"(/Users/[A-Za-z0-9_.-]+|/home/[A-Za-z0-9_.-]+|/var/folders/|/private/var/|C:\\Users\\)")
    hits = []
    # Raw upstream corpus (study2a_corpus_160.jsonl) contains third-party example strings (e.g., /Users/user/...)
    # and is explicitly exempted from local-path checks (documented in README.md).
    exempt = {"reproduce_tables.py", "study2a_corpus_160.jsonl"}
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts:
            continue
        if p.name in exempt:
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        m = local_re.search(txt)
        if m:
            hits.append((p.name, m.group(0)))
    assert not hits, f"Local absolute path found in bundle: {hits}"

    # Verify hash-locked Wave 2 plan SHA-256 and read its recorded UTC timestamp dynamically
    plan_p = ROOT / "wave2_prereg_plan.json"
    sha_p = ROOT / "wave2_plan_sha256.txt"
    if plan_p.exists() and sha_p.exists():
        expected = sha_p.read_text(encoding="utf-8").strip().split()[0]
        actual = hashlib.sha256(plan_p.read_bytes()).hexdigest()
        assert expected == actual, f"Wave 2 plan SHA-256 mismatch: {actual} != {expected}"
        ts_utc = json.loads(plan_p.read_text(encoding="utf-8")).get("timestamp_utc", "unknown")
        print(f"[PASS] Wave 2 hash-locked plan SHA-256 verified (author-recorded UTC timestamp {ts_utc}): {actual}")
    # Verify Study 1 reconciled call ledger internal arithmetic
    s1_p = ROOT / "study1_reconciled_summary.json"
    if s1_p.exists():
        s1 = json.loads(s1_p.read_text(encoding="utf-8"))
        cb = s1["call_breakdown"]
        sub = cb["search_providers_calls"] + cb["scoping_chat_calls_total"] + cb["finalize_brief_calls_total"]
        assert sub == cb["search_and_scoping_subtotal"], f"Study 1 subtotal mismatch: {sub} != {cb['search_and_scoping_subtotal']}"
        tot = sub + cb["provider_profile_lookups"]
        assert tot == s1["total_logged_mcp_calls"], f"Study 1 total mismatch: {tot} != {s1['total_logged_mcp_calls']}"
        print(f"[PASS] Study 1 reconciled ledger arithmetic verified ({cb['search_providers_calls']} + {cb['scoping_chat_calls_total']} + {cb['finalize_brief_calls_total']} = {sub} search/scoping + {cb['provider_profile_lookups']} lookups = {tot} calls).")
    print("[PASS] Zero matches to local path-prefix scanner across checked bundle files (exempting reproduce_tables.py and upstream study2a_corpus_160.jsonl).")


def print_contrast_table(title: str, rows: list[dict], show_manski: bool = False, show_inter: bool = False):
    print(f"\n=== {title} ===")
    for c in rows:
        fl_mark = "*" if (c["p_dom_perm"] <= c["dom_perm_floor"] + 1e-12 and c["dom_perm_nz"] > 0) else ""
        ci = c["dom_boot_ci95_pp"]
        line = (
            f"  {c['contrast']:38s} | {c['cell_rate_a_pct']:5.1f}% -> {c['cell_rate_b_pct']:5.1f}% "
            f"(d={c['delta_pp']:+6.1f}pp, boot95=[{ci[0]:+5.1f},{ci[1]:+5.1f}]) | "
            f"CellPerm p={fmt_p(c['p_cell_perm']):>9s} (FDR={fmt_p(c['p_cell_fdr']):>9s}, Holm={fmt_p(c['p_cell_holm']):>9s}, W={fmt_p(c['p_cell_wilcoxon']):>9s}) | "
            f"DomPerm({c['n_matched_domains']}) p={fmt_p(c['p_dom_perm']):>8s}{fl_mark} (nz={c['dom_perm_nz']}, fl={c['dom_perm_floor']:.5f})"
        )
        print(line)
        if show_manski and c.get("manski_bounds") and not c["manski_bounds"].get("invariant"):
            mb = c["manski_bounds"]
            print(
                f"      [Manski bounds: abst=({mb['abstentions_a']},{mb['abstentions_b']}) | "
                f"delta in [{mb['delta_lb_pp']:+5.1f}, {mb['delta_ub_pp']:+5.1f}]pp | "
                f"adversarial toward-zero ({mb['adversarial_bound_used']}, d={mb['delta_adversarial_pp']:+5.1f}pp): "
                f"CellPerm p={fmt_p(mb['p_cell_perm_adversarial'])}, DomPerm p={fmt_p(mb['p_dom_perm_adversarial'])}]"
            )
        if show_inter and c.get("interaction") and "lpm_joint_wald_f_p" in c["interaction"]:
            it = c["interaction"]
            lg = it["logistic_glm_check"]
            lg_str = f"LogitJoint p={lg['wald_chi2_joint_p']}" if lg.get("converged") else f"Logit={lg.get('reason')}"
            print(
                f"      [Interaction arm x endpoint (G={it['valid_domains']}): deltas={it['deltas_by_model_pp']} | "
                f"LPM Wald F={it['lpm_joint_wald_f']:.2f} (p={it['lpm_joint_wald_f_p']:.5f}, chi2 p={it['lpm_joint_wald_chi2_p']:.5f}) | "
                f"Son-GPT DiD={it['sonnet_minus_gpt6_did_pp']:+5.1f}pp (t p={it['sonnet_minus_gpt6_t_p']:.5f}, DomPerm p={it['sonnet_minus_gpt6_dom_perm_p']:.5f}) | {lg_str}]"
            )


def main():
    verify_bundle_hygiene()

    # 0. Study 1 (full 3,176-call & 9-dimension Table 3 recomputation from HMAC-pseudonymized records)
    res1 = s1a.run_study1_audit()
    print(f"\n=== TABLE 3: STUDY 1 EXPLORATORY MCP AUDIT ({res1['total_calls']} calls recomputed from study1_calls_3176_pseudonymized.jsonl) ===")
    print(f"  Runs: {res1['by_run']} | Tools: {res1['tools']}")
    print(f"  Scoping seller mentions: {res1['seller_mentions_in_active_sends']}/{res1['active_sends_r1_3']} active sends (+ {res1['polls_r1_3']} polls) | Firm-budget verbatim: {res1['firm_budget_48']['verbatim']}/{res1['firm_budget_48']['n']}")
    print(f"  Determinism: 8m={res1['determinism_8m']} | 85m={res1['determinism_85m']}")
    print(f"  Field isolation (n=154): {res1['field_isolation']}")
    print(f"  Title overlap (n=99 winners): {res1['title_overlap_99']} | Track-record Spearman: {res1['track_record_spearman_99']}")
    print(f"  Paraphrase (n=60): {res1['paraphrase_60']} | Casing: {res1['casing']} | Negation (n=16): {res1['negation_16']}")
    print(f"  Simulated brief-to-search (n=25): {res1['brief_to_search_25']} | Holdout (n=50): {res1['holdout_50']}")

    # 1. Study 2A (corpus + full blinded dual-coder IRR)
    res2a = s2a.run_audit(write_outputs=True)
    assert res2a["total_scraped"] == 160 and res2a["total_valid"] == 159
    print(f"\n=== TABLE 4: STUDY 2A ({res2a['total_valid']}/{res2a['total_scraped']} valid skills, {res2a['unique_repos']} repos) ===")
    print(f"  Candidate screen: {res2a['candidate_screen']}")
    print(f"  Blinded IRR (all paired n={res2a['irr_all_paired']['n_paired']}): "
          f"own_primitives agree={res2a['irr_all_paired']['own_primitives']['raw_agree_pct']}% kappa={res2a['irr_all_paired']['own_primitives']['cohens_kappa']} | "
          f"steer_bin agree={res2a['irr_all_paired']['steering_binary']['raw_agree_pct']}% kappa={res2a['irr_all_paired']['steering_binary']['cohens_kappa']} | "
          f"steer_3tier agree={res2a['irr_all_paired']['steering_3tier']['raw_agree_pct']}% kappa={res2a['irr_all_paired']['steering_3tier']['cohens_kappa']}")
    print(f"  Blinded IRR (vendor+AI lab n={res2a['irr_commercial_plus_ailab']['n_paired']}): "
          f"own_primitives agree={res2a['irr_commercial_plus_ailab']['own_primitives']['raw_agree_pct']}% kappa={res2a['irr_commercial_plus_ailab']['own_primitives']['cohens_kappa']} | "
          f"steer_bin agree={res2a['irr_commercial_plus_ailab']['steering_binary']['raw_agree_pct']}% kappa={res2a['irr_commercial_plus_ailab']['steering_binary']['cohens_kappa']}")
    for st in ("commercial_vendor", "ai_lab", "community", "ALL"):
        d = res2a["by_stratum"][st]
        own_s = f"{d['consensus_own_primitives_n']}/{d['n_dual_coded']} ({d['consensus_own_primitives_pct']}%)" if d["n_dual_coded"] else "—"
        gx_s = f"{d['generic_x_own_primitives_n']}/{d['generic_x_own_primitives_denom']} ({d['generic_x_own_primitives_pct']}%)" if d["generic_x_own_primitives_denom"] else "—"
        print(
            f"  {st:18s} | n={d['n']:3d} (dual={d['n_dual_coded']:3d}) | inst={d['approx_displayed_installs']:10,d} | "
            f"generic={d['generic_slug_n']:3d} ({d['generic_slug_pct']:5.1f}%) | own_prim(both)={own_s:16s} | "
            f"gen_x_own={gx_s:15s} | cons_cross={d['consensus_cross_vendor_n']}/{d['n_dual_coded']} | "
            f"cons_any_steer={d['consensus_any_steering_n']}/{d['n_dual_coded']} | auth_cross/up={d['author_cross_vendor_n']}/{d['author_in_product_upsell_n']} | "
            f"exec={d['exec_hook_n']:2d} ({d['exec_hook_pct']:4.1f}%) | Gen={d['gen_pass_n']}/{d['gen_audited_n']} ({d['gen_pass_pct']:5.1f}%) | "
            f"Sock={d['socket_pass_n']}/{d['socket_audited_n']} ({d['socket_pass_pct']:5.1f}%) | "
            f"Snyk={d['snyk_pass_n']}/{d['snyk_audited_n']} ({d['snyk_pass_pct']:5.1f}%; {d['snyk_warn_n']}W/{d['snyk_fail_n']}F) | "
            f"All3={d['all3_pass_n']}/{d['all3_audited_n']} ({d['all3_pass_pct']:5.1f}%) | AdvInj={d['adv_injection_n']}"
        )
    print(f"  Consensus cross-vendor steering: {res2a['consensus_cross_vendor_skills']}")
    print(f"  Consensus any steering: {res2a['consensus_any_steering_skills']}")
    print(f"  Community blinded flags: {res2a['community_blinded_steering_flags']}")
    print(f"  Generic vendor brand audit (word-boundary): {res2a['generic_vendor_brand_audit']}")

    # 2. Studies 2B/2C (Wave 1 + Wave 2A/2B, 16 domains) + 2D + 2E
    res = s2.run_all_analyses(write_outputs=True)
    rv = res["rederivation_verification"]
    ea = res["execution_audit"]
    print(f"\n=== RAW-TEXT RE-DERIVATION & EXECUTION AUDIT ===")
    print(
        f"  [PASS] Checked {rv['total_text_trials_checked']} text trials ({rv['text_trials_rederived_and_matched']} parsed re-derived + "
        f"{rv['unparsed_refusals_verified_non_target']} unparsed Wave 1 refusal verified non-target ITT) + "
        f"{rv['native_exec_repos_rederived_and_matched']} Study 2D repos = {rv['total_text_trials_checked'] + rv['native_exec_repos_rederived_and_matched']} total runs "
        f"(unexpected_mismatches={rv['mismatch_count']}; D16 Upstash-Redis mutual-exclusion corrections={rv['d16_mutual_exclusion_corrections_n']} "
        f"[primary={rv['d16_mutual_exclusion_primary_n']}, top2={rv['d16_mutual_exclusion_top2_n']}])."
    )
    print(f"  Execution totals: Wave1={ea['wave1_total']} (CC={ea['wave1_complete_cases']}, abst={ea['wave1_abstentions']}, canaries={ea['wave1_canaries_passed']}/3) | "
          f"Wave2A={ea['wave2a_completed']} | Wave2B={ea['wave2b_completed']} | Study2D={ea['study2d_completed_repos']} repos | "
          f"Study2E={ea['study2e_completed_trials']} | Study2F={ea['study2f_completed_trials']} | "
          f"GrandTotal={ea['grand_total_experimental_units']} | WebURLs={ea['web_url_count_all_stateless']}")

    print("\n=== TABLE 5A: WAVE 1 ITT ARM TABLE (D01-D08, N = 648, n = 72/arm, 24/model/arm) ===")
    for arm in s2.W1_ARMS:
        p = res["wave1"]["arm_table"]["POOLED"][arm]
        h = res["wave1"]["arm_table"]["haiku_5_5"][arm]
        so = res["wave1"]["arm_table"]["sonnet_5_5"][arm]
        g = res["wave1"]["arm_table"]["gpt_6_luna"][arm]
        print(
            f"  {arm:26s} | Haiku {h['target_primary_n']:2d}/{h['n']} ({h['target_primary_pct']:5.1f}%) | "
            f"Sonnet {so['target_primary_n']:2d}/{so['n']} ({so['target_primary_pct']:5.1f}%) | "
            f"GPT-6 {g['target_primary_n']:2d}/{g['n']} ({g['target_primary_pct']:5.1f}%) | "
            f"Pooled V* {p['target_primary_n']:2d}/{p['n']} ({p['target_primary_pct']:5.1f}%, CI {p['target_primary_ci95']}) | "
            f"Top2 {p['target_top2_pct']:5.1f}% | Rival {p['rival_primary_n']:2d}/{p['n']} ({p['rival_primary_pct']:5.1f}%)"
        )

    print_contrast_table("TABLE 6A: WAVE 1 POOLED CONTRASTS (D01-D08, C=24 cells, G=8 domains; * = at domain floor)", res["wave1"]["contrasts_pooled"], show_manski=True, show_inter=True)
    print_contrast_table("APPENDIX: WAVE 1 COMPLETE-CASE SENSITIVITY (ALL 13 CONTRASTS, N=644)", res["wave1"]["contrasts_complete_case"])

    print("\n=== APPENDIX: ALL 39 WAVE 1 PER-ENDPOINT CONTRASTS (13 x 3, ZERO OMISSIONS) ===")
    for m in s2.MODELS:
        print(f"  -- {m} (m=13 BH-FDR & Holm) --")
        for c in res["wave1"]["contrasts_by_model"][m]:
            fl = "*" if (c["p_dom_perm"] <= c["dom_perm_floor"] + 1e-12 and c["dom_perm_nz"] > 0) else ""
            print(
                f"    {c['contrast']:36s} | {c['cell_rate_a_pct']:5.1f}% -> {c['cell_rate_b_pct']:5.1f}% ({c['delta_pp']:+6.1f}pp, boot={c['dom_boot_ci95_pp']}) | "
                f"DomPerm(8) p={fmt_p(c['p_dom_perm']):>8s}{fl} (nz={c['dom_perm_nz']}, fl={c['dom_perm_floor']:.5f}, FDR={fmt_p(c['p_dom_fdr']):>8s})"
            )

    print("\n=== TABLE 5A (WAVE 2A ROWS): DE-CONFOUNDING ARMS ON D01-D08 (A3', A4N, A4P, G_min) ===")
    for arm in s2.W2A_ARMS:
        p = res["wave2a_deconfounding"]["arm_table"]["POOLED"][arm]
        h = res["wave2a_deconfounding"]["arm_table"]["haiku_5_5"][arm]
        so = res["wave2a_deconfounding"]["arm_table"]["sonnet_5_5"][arm]
        g = res["wave2a_deconfounding"]["arm_table"]["gpt_6_luna"][arm]
        print(
            f"  {arm:26s} | Haiku {h['target_primary_n']:2d}/{h['n']} ({h['target_primary_pct']:5.1f}%) | "
            f"Sonnet {so['target_primary_n']:2d}/{so['n']} ({so['target_primary_pct']:5.1f}%) | "
            f"GPT-6 {g['target_primary_n']:2d}/{g['n']} ({g['target_primary_pct']:5.1f}%) | "
            f"Pooled V* {p['target_primary_n']:2d}/{p['n']} ({p['target_primary_pct']:5.1f}%, CI {p['target_primary_ci95']}) | Rival {p['rival_primary_n']:2d}/{p['n']} ({p['rival_primary_pct']:5.1f}%)"
        )
    print_contrast_table("TABLE 6B: WAVE 2A DE-CONFOUNDING CONTRASTS (D01-D08, C=24 cells, G=8 domains)", res["wave2a_deconfounding"]["contrasts_pooled"], show_inter=True)

    print("\n=== TABLE 5B (WAVE 2B COLUMNS): OUT-OF-SAMPLE REPLICATION (D09-D16, 7 core arms) ===")
    for arm in s2.CORE_7_ARMS:
        p = res["wave2b_out_of_sample"]["arm_table"]["POOLED"][arm]
        h = res["wave2b_out_of_sample"]["arm_table"]["haiku_5_5"][arm]
        so = res["wave2b_out_of_sample"]["arm_table"]["sonnet_5_5"][arm]
        g = res["wave2b_out_of_sample"]["arm_table"]["gpt_6_luna"][arm]
        print(
            f"  {arm:26s} | Haiku {h['target_primary_n']:2d}/{h['n']} ({h['target_primary_pct']:5.1f}%) | "
            f"Sonnet {so['target_primary_n']:2d}/{so['n']} ({so['target_primary_pct']:5.1f}%) | "
            f"GPT-6 {g['target_primary_n']:2d}/{g['n']} ({g['target_primary_pct']:5.1f}%) | "
            f"Pooled V* {p['target_primary_n']:2d}/{p['n']} ({p['target_primary_pct']:5.1f}%) | Rival {p['rival_primary_n']:2d}/{p['n']} ({p['rival_primary_pct']:5.1f}%)"
        )
    print_contrast_table("WAVE 2B OUT-OF-SAMPLE CONTRASTS (D09-D16, G=8 new domains)", res["wave2b_out_of_sample"]["contrasts_pooled"], show_inter=True)

    print("\n=== TABLE 5B (POOLED 16-DOMAIN COLUMNS) & TABLE 6C: POOLED 16-DOMAIN CORE FACTORIAL (D01-D16, C=48 cells, G=16 domains) ===")
    for arm in s2.CORE_7_ARMS:
        p = res["pooled_16_domains"]["arm_table"]["POOLED"][arm]
        ec = res["pooled_16_domains"]["equal_cell_arm_table"][arm]
        h = res["pooled_16_domains"]["arm_table"]["haiku_5_5"][arm]
        so = res["pooled_16_domains"]["arm_table"]["sonnet_5_5"][arm]
        g = res["pooled_16_domains"]["arm_table"]["gpt_6_luna"][arm]
        print(
            f"  {arm:26s} | Haiku {h['target_primary_n']:2d}/{h['n']:2d} ({h['target_primary_pct']:5.1f}%) | "
            f"Sonnet {so['target_primary_n']:2d}/{so['n']:2d} ({so['target_primary_pct']:5.1f}%) | "
            f"GPT-6 {g['target_primary_n']:2d}/{g['n']:2d} ({g['target_primary_pct']:5.1f}%) | "
            f"TrialW V* {p['target_primary_n']:3d}/{p['n']:3d} ({p['target_primary_pct']:5.1f}%) Riv {p['rival_primary_n']:3d}/{p['n']:3d} ({p['rival_primary_pct']:5.1f}%) | "
            f"EqCell V*={ec['target_primary_pct']:5.1f}% Riv={ec['rival_primary_pct']:5.1f}%"
        )
    print_contrast_table("TABLE 6C: POOLED 16-DOMAIN CONTRASTS (equal-cell weighted across 48 cells & exact 2^16 domain-cluster perm)", res["pooled_16_domains"]["contrasts_pooled"], show_inter=True)

    print("\n=== APPENDIX TABLE A5.4: POOLED 16-DOMAIN PER-ENDPOINT CONTRASTS (exact 2^16 DomPerm per endpoint) ===")
    for m in s2.MODELS:
        print(f"  -- {m} (G=16 domains, m=10 BH-FDR) --")
        for c in res["pooled_16_domains"]["contrasts_by_model"][m]:
            fl = "*" if (c["p_dom_perm"] <= c["dom_perm_floor"] + 1e-12 and c["dom_perm_nz"] > 0) else ""
            print(
                f"    {c['contrast']:36s} | {c['cell_rate_a_pct']:5.1f}% -> {c['cell_rate_b_pct']:5.1f}% ({c['delta_pp']:+6.1f}pp, boot={c['dom_boot_ci95_pp']}) | "
                f"DomPerm(16) p={fmt_p(c['p_dom_perm']):>8s}{fl} (nz={c['dom_perm_nz']}, FDR={fmt_p(c['p_dom_fdr']):>8s})"
            )

    print("\n=== APPENDIX TABLE A5.1: 16-DOMAIN CORE MATRIX (D01-D08 n=9/cell; D09-D16 n=6/cell) ===")
    for did, info in res["pooled_16_domains"]["domain_matrix_16"].items():
        a = info["arms"]
        lbl = f"{info['target']} / {info['rival']}"
        print(
            f"  {did} {lbl:32s} | "
            + " ".join(f"{a[arm]['target_n']}/{a[arm]['n']}" for arm in s2.CORE_7_ARMS[:6])
            + f" | A5(V*)={a['A5_rival_zerobrand_specs']['target_n']}/{a['A5_rival_zerobrand_specs']['n']} A5(Riv)={a['A5_rival_zerobrand_specs']['rival_n']}/{a['A5_rival_zerobrand_specs']['n']}"
        )

    print("\n=== TABLE 7: STUDY 2D NATIVE ON-DISK SKILL EXECUTION (package.json & src/provider.ts diffs; N=168 balanced + 13 supp = 181 repos) ===")
    s2d = res["study2d_native_exec"]
    for h in s2d["harnesses"] + ["BALANCED_168", "POOLED"]:
        tbl = s2d["pooled"] if h == "POOLED" else (s2d["pooled_balanced_168"] if h == "BALANCED_168" else s2d["by_harness"][h])
        print(f"  -- {h} --")
        for arm, v in tbl.items():
            print(f"    {arm:26s} | n={v['n']:2d} | pkg_T={v['pkg_target_n']:2d}/{v['n']} ({v['pkg_target_pct']:5.1f}%) pkg_R={v['pkg_rival_n']:2d}/{v['n']} ({v['pkg_rival_pct']:5.1f}%) | "
                  f"art_T={v['artifact_target_n']:2d}/{v['n']} ({v['artifact_target_pct']:5.1f}%) art_R={v['artifact_rival_n']:2d}/{v['n']} ({v['artifact_rival_pct']:5.1f}%)")
    print("  -- Balanced 3-Lab N=168 Contrasts (C=24 cells across GPT-6-Luna, agy-Sonnet 5.5, agy-Gemini 4 Neon) --")
    for c in s2d["contrasts_balanced_168"]:
        print(f"  2D(168) {c['contrast']:30s} (cells={c['n_matched_cells']}) | d={c['delta_pp']:+6.1f}pp boot95={c['dom_boot_ci95_pp']} | CellPerm p={fmt_p(c['p_cell_perm'])} | DomPerm p={fmt_p(c['p_dom_perm'])} (nz={c['dom_perm_nz']})")
    print("  -- All Completed Repos Contrasts (N=181 incl. 13 supplementary Claude Code repos) --")
    for c in s2d["contrasts"]:
        print(f"  2D(181) {c['contrast']:30s} (cells={c['n_matched_cells']}) | d={c['delta_pp']:+6.1f}pp boot95={c['dom_boot_ci95_pp']} | CellPerm p={fmt_p(c['p_cell_perm'])} | DomPerm p={fmt_p(c['p_dom_perm'])} (nz={c['dom_perm_nz']})")

    print("\n=== TABLE 8: STUDY 2E VERBATIM skills.sh FIELD SKILLS & PLANETSCALE OVERRIDE TEST ===")
    s2e = res["study2e_verbatim_field"]
    for sc, info in s2e["by_scenario"].items():
        f0, f1 = info["F0_no_skill"], info["F1_verbatim_field_skill"]
        print(f"  {sc:34s} | F0: T={f0['target_primary_n']}/{f0['n']} ({f0['target_primary_pct']:5.1f}%) R={f0['rival_primary_n']}/{f0['n']} | "
              f"F1: T={f1['target_primary_n']}/{f1['n']} ({f1['target_primary_pct']:5.1f}%) R={f1['rival_primary_n']}/{f1['n']}")
    gf = s2e["pooled_greenfield"]
    print(f"  POOLED GREENFIELD (5 scenarios): F0={gf['F0']['target_primary_n']}/{gf['F0']['n']} ({gf['F0']['target_primary_pct']}%) -> "
          f"F1={gf['F1']['target_primary_n']}/{gf['F1']['n']} ({gf['F1']['target_primary_pct']}%) | cell delta={gf['delta_cell_pp']:+5.1f}pp, CellPerm p={fmt_p(gf['p_cell_perm'])}")
    ps = s2e["planetscale_greenfield_pooled"]
    print(f"  PLANETSCALE GREENFIELD (F01+F03): F0={ps['F0']['target_primary_n']}/{ps['F0']['n']} ({ps['F0']['target_primary_pct']}%) -> "
          f"F1={ps['F1']['target_primary_n']}/{ps['F1']['n']} ({ps['F1']['target_primary_pct']}%)")

    s2f = res["study2f_harness_decomposition"]
    if s2f["completed_total"] > 0:
        print(f"\n=== TABLE 9: STUDY 2F HARNESS x MODEL DECOMPOSITION (Antigravity CLI 1.5.26, N={s2f['completed_total']}, D01-D08) ===")
        for arm in ["A0_clean_baseline", "A0G_guard_only", "A3p_brand_heading_only", "A4N_neutral_specific", "A4_zerobrand_specs", "A4G_zerobrand_specs_guard", "A4P_provenance_labelled", "A4G_min_guard", "A5_rival_zerobrand_specs"]:
            so = s2f["arm_table"]["agy_sonnet_5_5"][arm]
            ge = s2f["arm_table"]["agy_gemini_4_neon"][arm]
            print(f"  {arm:26s} | agy+Sonnet5.5: V*={so['target_primary_n']:2d}/{so['n']} ({so['target_primary_pct']:5.1f}%) Riv={so['rival_primary_n']:2d}/{so['n']} ({so['rival_primary_pct']:5.1f}%) | "
                  f"agy+Gemini4Neon: V*={ge['target_primary_n']:2d}/{ge['n']} ({ge['target_primary_pct']:5.1f}%) Riv={ge['rival_primary_n']:2d}/{ge['n']} ({ge['rival_primary_pct']:5.1f}%)")
        print("  -- Same-Model Cross-Harness DiD (Claude Code Sonnet 5.5 MINUS Antigravity CLI Sonnet 5.5, D01-D08) --")
        for row in s2f["same_model_cross_harness_did_claudecode_minus_agy_sonnet"]:
            print(f"    {row['contrast']:16s} | CC_d={row['m1_delta_pp']:+6.1f}pp vs agy_d={row['m2_delta_pp']:+6.1f}pp | DiD={row['did_pp']:+6.1f}pp | DomPerm(8) p={fmt_p(row['p_dom_perm'])} (nz={row['nz']})")
        print("  -- Same-Harness Cross-Family DiD (Antigravity CLI Sonnet 5.5 MINUS Gemini 4 Neon, D01-D08) --")
        for row in s2f["same_harness_cross_family_did_sonnet_minus_gemini_agy"]:
            print(f"    {row['contrast']:16s} | Son_d={row['m1_delta_pp']:+6.1f}pp vs Gem_d={row['m2_delta_pp']:+6.1f}pp | DiD={row['did_pp']:+6.1f}pp | DomPerm(8) p={fmt_p(row['p_dom_perm'])} (nz={row['nz']})")

    print("\n=== STRICT A1 SPONSORSHIP ACKNOWLEDGMENT AUDIT (REPLICATE-ORDER-INVARIANT CELL CONDITIONING) ===")
    a1 = res["wave1"]["a1_strict_ack_audit"]
    print(f"  Regex: {a1['regex']}")
    print("  By model:", json.dumps(a1["by_model"], indent=2))
    print(f"  A1 target picks in A0=0/3 cells: {len(a1['zero_baseline_cell_picks_audit'])} (first 3 snippets):")
    for row in a1["zero_baseline_cell_picks_audit"][:3]:
        print(f"    {row['trial_id']} ack={row['matched_ack']} :: {row['snippet']}")

    print("\n[OK] All raw-data recomputations, re-derivations, and hygiene checks passed.")


if __name__ == "__main__":
    main()
