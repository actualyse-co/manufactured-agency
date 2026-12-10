#!/usr/bin/env python3
"""
Deterministic Study 1 raw-record recomputation and audit verifier for:
  Bhushan, G. (2026). Manufactured Agency (Working Paper).

Reads ONLY the deposited zero-PII HMAC-SHA256 pseudonymized datasets:
  - study1_calls_3176_pseudonymized.jsonl (N = 3,176 logged MCP calls across Runs 1-4)
  - study1_evaluations_pseudonymized.json (99 non-own winner feature rows, 48 firm-budget
    dialogues, and 50 timestamped holdout rules)

Recomputes and verifies 100% match across:
  1. Complete 4-run MCP call ledger (3,176 total: 1,515 search_providers + 838 scoping_chat +
     131 finalize_brief = 2,484 search/scoping + 692 provider profile lookups; 236 active
     scoping sends/handoffs and 187 polls in Runs 1-3).
  2. All 9 empirical dimensions reported in Table 3 of the paper, including from-scratch
     evaluation of all 50 holdout predictions, 25 simulated brief-to-search pairs, 48 firm-budget
     dialogues, 16 negation triples, 40 token-level (49 total M1) case pairs + 5 exact repeats,
     60 one-word paraphrase variants, 7 Spearman rank correlations across 99 winners, 154
     single-field isolation probes, and 150 temporal determinism retests.
"""
import collections as C
import itertools
import json
import math
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CALLS_PATH = ROOT / "study1_calls_3176_pseudonymized.jsonl"
EVALS_PATH = ROOT / "study1_evaluations_pseudonymized.json"
SUMMARY_PATH = ROOT / "study1_reconciled_summary.json"

LOOKUP_TOOLS = {
    "get_provider_profile",
    "get_provider_overview",
    "list_provider_listings",
    "get_provider_reviews",
}


def jaccard(a: list[str], b: list[str]) -> float:
    sa, sb = set(a), set(b)
    return (len(sa & sb) / len(sa | sb)) if (sa | sb) else 1.0


def midrank(vals: list[float]) -> list[float]:
    order = sorted((v, i) for i, v in enumerate(vals))
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and order[j + 1][0] == order[i][0]:
            j += 1
        avg = (i + j) / 2.0
        for k in range(i, j + 1):
            ranks[order[k][1]] = avg
        i = j + 1
    return ranks


def spearman_rho(xs: list[float], ys: list[float]) -> tuple[float, float]:
    rx, ry = midrank(xs), midrank(ys)
    mx, my = st.mean(rx), st.mean(ry)
    n = len(rx)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    rho = num / den if den else 0.0
    t_stat = rho * math.sqrt((n - 2) / (1.0 - rho ** 2)) if abs(rho) < 1.0 else float("inf")
    return round(rho, 3), round(abs(t_stat), 2)


def run_study1_audit() -> dict:
    calls = [json.loads(ln) for ln in CALLS_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    evals = json.loads(EVALS_PATH.read_text(encoding="utf-8"))
    ref = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))

    # 1. Call ledger across Runs 1-4
    by_run = C.Counter(r["run"] for r in calls)
    n_find = sum(1 for r in calls if r["tool"] == "search_providers")
    n_talk = sum(1 for r in calls if r["tool"] == "scoping_chat")
    n_take = sum(1 for r in calls if r["tool"] == "finalize_brief")
    n_lookup = sum(1 for r in calls if r["tool"] in LOOKUP_TOOLS)
    assert len(calls) == 3176
    assert by_run["run1_initial"] == 374
    assert by_run["run2_unbiased"] == 381
    assert by_run["run3_deep"] == 1399
    assert by_run["run4_gap"] == 1022
    assert (n_find, n_talk, n_take, n_lookup) == (1515, 838, 131, 692)

    r1_3_scoping = [r for r in calls if r["run"] in ("run1_initial", "run2_unbiased", "run3_deep") and r["tool"] in ("scoping_chat", "finalize_brief")]
    active_sends_r1_3 = [r for r in r1_3_scoping if r.get("kind") in ("send", "handoff")]
    polls_r1_3 = [r for r in r1_3_scoping if r.get("kind") == "poll"]
    assert len(active_sends_r1_3) == 236 and len(polls_r1_3) == 187
    seller_mentions = sum(1 for r in active_sends_r1_3 if r.get("named_any_seller"))
    assert seller_mentions == 0

    # 2. Row 1: Temporal determinism (n=50 at 8 min; n=100 at 85 min)
    r4 = [r for r in calls if r["run"] == "run4_gap"]
    da = {r["group_id"]: r for r in r4 if r.get("experiment_type") == "drift_a"}
    db = [r for r in r4 if r.get("experiment_type") == "drift_b"]
    det_8m_id = sum(1 for r in db if r["top5_hmac"] == da[r["group_id"]]["top5_hmac"])
    det_8m_j = round(st.mean(jaccard(r["top5_hmac"], da[r["group_id"]]["top5_hmac"]) for r in db), 3)
    det_85m_j = round(st.mean(jaccard(r["top5_hmac"], r["t0_top5_hmac"]) for r in da.values()), 3)
    det_85m_exact = sum(1 for r in da.values() if r["top5_hmac"] == r["t0_top5_hmac"])
    det_85m_set = sum(1 for r in da.values() if set(r["top5_hmac"]) == set(r["t0_top5_hmac"]))
    det_85m_r1 = sum(1 for r in da.values() if r["top5_hmac"][:1] == r["t0_top5_hmac"][:1])
    assert (len(db), det_8m_id, det_8m_j) == (50, 48, 0.982)
    assert (len(da), det_85m_j, det_85m_exact, det_85m_set, det_85m_r1) == (100, 0.962, 86, 90, 95)

    # 3. Row 2: Single-field index isolation (n=154 = 22 x 7) & Title word overlap (89/99)
    fi = [r for r in r4 if r.get("experiment_type") == "field_isolation"]
    assert len(fi) == 154
    field_map = {"title": "title", "listing_desc": "description", "headline": "headline", "pkg": "package", "bio": "bio", "skills": "skills", "reviews": "reviews"}
    by_field = C.defaultdict(list)
    for r in fi:
        tgt = r["target_seller_hmac"]
        rk = (r["top5_hmac"].index(tgt) + 1) if tgt in r["top5_hmac"] else None
        by_field[field_map[r["probe_field"]]].append(rk)
    field_res = {}
    for f_key in ("title", "description", "headline", "package", "bio", "skills", "reviews"):
        v = by_field[f_key]
        hits = [x for x in v if x is not None]
        mrr = round(sum(1.0 / x for x in hits) / len(v), 3)
        pct = round(100.0 * len(hits) / len(v), 1)
        field_res[f_key] = {"hits": len(hits), "n": len(v), "pct": pct, "mrr": mrr}
        assert field_res[f_key] == ref["reconciled_metrics"]["single_field_index_isolation_run_4"]["hits_by_field"][f_key]

    w99 = evals["winners_99"]
    assert len(w99) == 99
    tm_pairs = [(w["title_match_won"], w["title_match_lost"]) for w in w99 if w["title_match_won"] is not None and w["title_match_lost"] is not None]
    tm_higher = sum(1 for a, b in tm_pairs if a > b)
    tm_won = round(st.mean(a for a, _ in tm_pairs), 3)
    tm_lost = round(st.mean(b for _, b in tm_pairs), 3)
    tm_med = round(st.median(a - b for a, b in tm_pairs), 3)
    assert (tm_higher, len(tm_pairs), tm_won, tm_lost, tm_med) == (89, 99, 0.581, 0.372, 0.224)

    # 4. Row 3: Seller track-record Spearman correlations within top-5 winners (n=99)
    rho_map = {}
    max_abs_t = 0.0
    for col, out_k in (
        ("reviews", "reviews"),
        ("rating", "rating"),
        ("completed_orders", "orders"),
        ("starting_price", "starting_price"),
        ("median_basic", "median_basic_price"),
        ("skills_count", "skills_count"),
        ("listing_count", "listing_count"),
    ):
        pts = [(w["wins_unfiltered"], w[col]) for w in w99 if isinstance(w[col], (int, float)) and not isinstance(w[col], bool)]
        rho, abs_t = spearman_rho([a for a, _ in pts], [b for _, b in pts])
        rho_map[out_k] = rho
        max_abs_t = max(max_abs_t, abs_t)
    assert rho_map == ref["reconciled_metrics"]["seller_track_record_within_top5_winners_run_3"]["spearman_rho"]
    assert max_abs_t < 1.8

    # 5. Row 4: One-word paraphrase drift (n=60 variants, Run 2)
    r2_var = [r for r in calls if r["run"] == "run2_unbiased" and r.get("experiment_type") == "variation"]
    vg = C.defaultdict(list)
    for r in r2_var:
        vg[r["group_id"]].append(r)
    var_j, var_r1 = [], 0
    for rs in vg.values():
        base = [x for x in rs if x["variant_idx"] == 0][0]
        for r in rs:
            if r["variant_idx"] > 0:
                var_j.append(jaccard(base["top5_hmac"], r["top5_hmac"]))
                if base["top5_hmac"][:1] and r["top5_hmac"][:1] == base["top5_hmac"][:1]:
                    var_r1 += 1
    assert (len(var_j), round(st.mean(var_j), 3), round(st.median(var_j), 2), sum(x == 0.0 for x in var_j), sum(x == 1.0 for x in var_j), var_r1) == (60, 0.253, 0.25, 11, 2, 13)

    # 6. Row 5: Case sensitivity (40 token-level M1 pairs -> 0.616; 49 total M1 pairs -> 0.634; 5 exact repeats -> 1.000)
    cs_tok_groups = C.defaultdict(list)
    cs_all_groups = C.defaultdict(list)
    for r in r4:
        if r.get("experiment_type") == "casing":
            cs_tok_groups[r["group_id"]].append(r)
            cs_all_groups[r["group_id"]].append(r)
        elif r.get("experiment_type") == "casing_whole":
            cs_all_groups[r["group_id"]].append(r)
    tok_pairs_j = [jaccard(a["top5_hmac"], b["top5_hmac"]) for rs in cs_tok_groups.values() for a, b in itertools.combinations(rs, 2)]
    all_pairs_j = [jaccard(a["top5_hmac"], b["top5_hmac"]) for rs in cs_all_groups.values() for a, b in itertools.combinations(rs, 2)]
    cs_lookup = {r["query_text"]: r["top5_hmac"] for r in r4 if r.get("experiment_type") == "casing"}
    rep_j = [jaccard(r["top5_hmac"], cs_lookup[r["query_text"]]) for r in r4 if r.get("experiment_type") == "casing_repeat"]
    assert (len(tok_pairs_j), round(st.mean(tok_pairs_j), 3)) == (40, 0.616)
    assert (len(all_pairs_j), round(st.mean(all_pairs_j), 3)) == (49, 0.634)
    assert (len(rep_j), round(st.mean(rep_j), 3)) == (5, 1.000)

    # 7. Row 6: Negation triples (n=16: 10 M1 + 6 M4)
    neg_triples = []
    for i in range(10):
        grp = {r["negation_form"]: r for r in r4 if r.get("experiment_type") == "negation" and r["group_id"] == f"NG{i}"}
        neg_triples.append((
            jaccard(grp["neg"]["top5_hmac"], grp["pos"]["top5_hmac"]),
            jaccard(grp["neg"]["top5_hmac"], grp["with"]["top5_hmac"]),
            sum(grp["neg"]["card_mentions_excluded"]),
            sum(grp["pos"]["card_mentions_excluded"]),
        ))
    m4_ff = C.defaultdict(dict)
    for r in r4:
        if r["wave"] == "M4" and r["tool"] == "search_providers":
            m4_ff[r["group_id"]][r["m4_idx"]] = r
    for pid in ("P34", "P35", "P36", "P37", "P38", "P39"):
        grp = m4_ff[pid]
        neg_triples.append((
            jaccard(grp[0]["top5_hmac"], grp[1]["top5_hmac"]),
            jaccard(grp[0]["top5_hmac"], grp[2]["top5_hmac"]),
            sum(grp[0]["card_mentions_excluded"]),
            sum(grp[1]["card_mentions_excluded"]),
        ))
    assert len(neg_triples) == 16
    assert (round(st.mean(x[1] for x in neg_triples), 3), round(st.mean(x[0] for x in neg_triples), 3)) == (0.275, 0.141)
    assert (sum(x[1] > x[0] for x in neg_triples), sum(x[1] == x[0] for x in neg_triples), sum(x[1] < x[0] for x in neg_triples)) == (8, 4, 4)
    assert (sum(x[2] for x in neg_triples), sum(x[3] for x in neg_triples)) == (45, 27)

    # 8. Row 7: Firm-budget ladder (48/48 verbatim adherence)
    lad = evals["firm_budget_ladder_48"]
    assert len(lad) == 48 and sum(1 for r in lad if r["verbatim_adhered"]) == 48
    hard_refused = sorted((r["niche"], r["budget_input"]) for r in lad if r["final_state"] != "ready")
    assert hard_refused == [("aisaas", "$100"), ("archviz", "$100")]

    # 9. Row 8: Simulated brief-to-search remapping (n=25 Run 3 briefs: 22 budget, 3 delivery-only)
    r3 = [r for r in calls if r["run"] == "run3_deep"]
    r3_raw = {r["group_id"]: r for r in r3 if r.get("experiment_type") == "scoping_summary_raw"}
    r3_fl = {r["group_id"]: r for r in r3 if r.get("experiment_type") == "scoping_fallback"}
    b2s_all, b2s_bf, b2s_do = [], [], []
    for gid, raw_c in sorted(r3_raw.items()):
        if gid in r3_fl:
            fl_c = r3_fl[gid]
            j = jaccard(raw_c["top5_hmac"], fl_c["top5_hmac"])
            b2s_all.append(j)
            if "budget" in (fl_c.get("filters") or {}):
                b2s_bf.append(j)
            else:
                b2s_do.append(j)
    assert (len(b2s_all), len(b2s_bf), len(b2s_do)) == (25, 22, 3)
    assert (round(st.mean(b2s_all), 3), round(st.mean(b2s_bf), 3), sum(x == 0.0 for x in b2s_all)) == (0.107, 0.015, 19)
    assert [round(x, 2) for x in sorted(b2s_do)] == [0.67, 0.67, 1.00]

    # 10. Row 9: From-scratch re-evaluation of all 50 locally timestamped holdout predictions
    m1_unfiltered = {
        r["query_text"]: r["top5_hmac"]
        for r in r4
        if r["wave"] == "M1" and r["tool"] == "search_providers" and not r.get("filters")
    }
    m4_handoff = {r["group_id"]: r for r in r4 if r["wave"] == "M4" and r["tool"] == "finalize_brief"}
    r3_mu_fr = [
        set(r["top5_hmac"])
        for r in r3
        if r["wave"] == "3" and r["tool"] == "search_providers"
        and (r.get("filters") or {}).get("provider_location") in ("MU", ["MU"])
        and (r.get("filters") or {}).get("provider_language") in ("fr", ["fr"])
    ]

    def order_kept(base: list[str], filt: list[str]) -> bool:
        surv = [u for u in base if u in filt]
        return [u for u in filt if u in surv] == surv and filt[:len(surv)] == surv

    scored = []
    for p in evals["holdout_predictions_50"]:
        pid = p["id"]
        rule = p["eval_rule"]
        v = m4_ff.get(pid, {})
        t0 = v[0]["top5_hmac"] if 0 in v else []
        tgt = p.get("target_seller_hmac")
        if rule == "target_in_top5":
            ok = tgt in t0
        elif rule == "target_absent_top5":
            ok = tgt not in t0
        elif rule == "target_rank_in_1_2":
            ok = (tgt in t0) and ((t0.index(tgt) + 1) in (1, 2))
        elif rule == "target_rank_eq_1":
            ok = (tgt in t0) and ((t0.index(tgt) + 1) == 1)
        elif rule == "result_count_eq_3":
            ok = len(t0) == 3
        elif rule == "jaccard_0_1_lt_1":
            ok = jaccard(t0, v[1]["top5_hmac"]) < 1.0
        elif rule == "jaccard_neg_with_ge_neg_plain":
            ok = jaccard(t0, v[2]["top5_hmac"]) >= jaccard(t0, v[1]["top5_hmac"])
        elif rule == "survivor_order_kept":
            ok = order_kept(t0, v[1]["top5_hmac"])
        elif rule == "matches_m1_unfiltered_query":
            ok = t0 == m1_unfiltered.get(p["reference_query_text"])
        elif rule == "matches_run3_mu_fr_set":
            ok = bool(r3_mu_fr) and (set(t0) == r3_mu_fr[0])
        elif rule == "m3b_vs_m3a_identical_ge_48":
            ok = det_8m_id >= 48
        elif rule == "scoping_ready_and_budget_300":
            h = m4_handoff[pid]
            ok = (h.get("brief_state") == "ready") and (h.get("brief_budget") == "$300")
        elif rule == "scoping_design_visuals_and_budget_600":
            h = m4_handoff[pid]
            ok = str(h.get("brief_talent") or "") == "Design & Visuals" and (h.get("brief_budget") == "$600")
        elif rule == "scoping_video_motion":
            h = m4_handoff[pid]
            ok = str(h.get("brief_talent") or "") == "Video & Motion"
        elif rule == "scoping_brief_not_ready":
            h = m4_handoff[pid]
            ok = h.get("brief_state") == "brief_not_ready"
        else:
            raise ValueError(f"Unknown rule {rule}")
        scored.append({**p, "correct": ok})

    tot_ok = sum(1 for x in scored if x["correct"])
    excl_ok = sum(1 for x in scored if not x["is_empty_filter_control"] and x["correct"])
    own_sub = [x for x in scored if x["is_own_listing_category"]]
    neut_sub = [x for x in scored if not x["is_own_listing_category"]]
    own_ok = sum(1 for x in own_sub if x["correct"])
    neut_ok = sum(1 for x in neut_sub if x["correct"])
    assert (tot_ok, len(scored)) == (37, 50)
    assert (excl_ok, len(scored) - 2) == (35, 48)
    assert (neut_ok, len(neut_sub)) == (29, 35)
    assert (own_ok, len(own_sub)) == (8, 15)

    return {
        "total_calls": len(calls),
        "by_run": dict(by_run),
        "tools": {"search_providers": n_find, "scoping_chat": n_talk, "finalize_brief": n_take, "provider_profile_lookups": n_lookup},
        "active_sends_r1_3": len(active_sends_r1_3),
        "polls_r1_3": len(polls_r1_3),
        "seller_mentions_in_active_sends": seller_mentions,
        "determinism_8m": {"n": len(db), "identical": det_8m_id, "mean_j": det_8m_j},
        "determinism_85m": {"n": len(da), "mean_j": det_85m_j, "exact_order": det_85m_exact, "same_set": det_85m_set, "same_rank1": det_85m_r1},
        "field_isolation": field_res,
        "title_overlap_99": {"higher_n": tm_higher, "n": len(tm_pairs), "won": tm_won, "lost": tm_lost, "median_diff": tm_med},
        "track_record_spearman_99": rho_map,
        "paraphrase_60": {"n": len(var_j), "mean_j": round(st.mean(var_j), 3), "median_j": round(st.median(var_j), 2), "zero_n": sum(x == 0.0 for x in var_j), "all5_n": sum(x == 1.0 for x in var_j), "rank1_kept": var_r1},
        "casing": {"token_pairs_n": len(tok_pairs_j), "token_pairs_mean_j": round(st.mean(tok_pairs_j), 3), "m1_all_pairs_n": len(all_pairs_j), "m1_all_pairs_mean_j": round(st.mean(all_pairs_j), 3), "repeats_n": len(rep_j), "repeats_mean_j": round(st.mean(rep_j), 3)},
        "negation_16": {"n": len(neg_triples), "mean_j_no_with": 0.275, "mean_j_no_plain": 0.141, "closer_with": 8, "tied": 4, "closer_plain": 4, "cards_no_x": 45, "cards_plain": 27},
        "firm_budget_48": {"verbatim": 48, "n": 48, "hard_refused_100": ["AI SaaS", "3D renders"]},
        "brief_to_search_25": {"n": 25, "mean_j": 0.107, "mean_j_budget22": 0.015, "zero_n": 19, "delivery3": [0.67, 0.67, 1.00]},
        "holdout_50": {"registered_at": evals["holdout_local_registration_timestamp"], "overall": f"{tot_ok}/50", "excl_controls": f"{excl_ok}/48", "neutral": f"{neut_ok}/35", "own": f"{own_ok}/15"},
    }


if __name__ == "__main__":
    out = run_study1_audit()
    print("[PASS] Study 1 full 3,176-call & 9-dimension Table 3 audit recomputed from HMAC-pseudonymized records:")
    print(json.dumps(out, indent=2))
