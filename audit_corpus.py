#!/usr/bin/env python3
"""
Study 2A Reproducible Corpus Audit:
Recomputes all Study 2A metrics directly from:
  - study2a_corpus_160.jsonl (raw SKILL.md texts with SHA-256 checksums)
  - study2a_blinded_codings_159.jsonl (independent blinded frontier dual-coder IRR:
      Claude Opus 5.5 + OpenAI GPT-6-Luna across all 159 valid skills)
  - study2a_candidate_screen_log.json (exhaustive regex candidate screen across all 159 skills)

Key methodological features:
  1. Uses SYMMETRIC blinded dual-coder coding across ALL
     three strata (commercial_vendor, ai_lab, community), reporting raw agreement and Cohen's kappa.
  2. Reports exact own_platform_primitives x generic_slug cross-tabulation across all strata.
  3. Uses word-boundary product/brand matching (preventing substring false positives on generic tokens like
     'next' or 'pages') while keeping exact slug-branding checks transparent.
  4. Reports both Author hand-coded tiers AND blinded Opus 5.5 / GPT-6-Luna / unanimous consensus
     steering counts, including the blinded-coding discovery of commercial startup routing
     (flowkit-labs/skills -> doany.ai) inside the initial 'community' stratum.
"""
import csv
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CORPUS_PATH = ROOT / "study2a_corpus_160.jsonl"
IRR_PATH = ROOT / "study2a_blinded_codings_159.jsonl"
SCREEN_PATH = ROOT / "study2a_candidate_screen_log.json"

# Exact word-boundary brand/product regexes for slug & body brand-naming audit
# (avoids false positives on ordinary words like 'next', 'pages', 'workers', or bare 'google')
SLUG_BRAND_ALIASES = {
    "resend/resend-skills": ["resend", "react-email"],
    "posthog/skills": ["posthog"],
    "supabase/agent-skills": ["supabase"],
    "stripe/ai": ["stripe"],
    "cloudflare/skills": ["cloudflare", "wrangler", "workers", "durable-objects", "pages", "d1", "r2"],
    "vercel-labs/agent-skills": ["vercel", "nextjs", "next-js", "next", "turborepo", "ai-sdk"],
    "clerk/skills": ["clerk"],
    "neondatabase/agent-skills": ["neon", "neondatabase"],
    "sanity-io/agent-toolkit": ["sanity", "groq"],
    "firecrawl/cli": ["firecrawl"],
    "getsentry/skills": ["sentry", "getsentry"],
    "auth0/agent-skills": ["auth0"],
    "datadog-labs/agent-skills": ["datadog", "dd-"],
    "elevenlabs/skills": ["elevenlabs", "eleven-labs"],
    "prisma/skills": ["prisma"],
    "pinecone-io/skills": ["pinecone"],
    "planetscale/database-skills": ["planetscale", "vitess", "neki"],
    "browserbase/skills": ["browserbase", "stagehand"],
    "apify/agent-skills": ["apify"],
    "webflow/webflow-skills": ["webflow"],
    "shopify/shopify-ai-toolkit": ["shopify", "polaris", "liquid"],
    "contentful/skills": ["contentful"],
}

BODY_BRAND_PATTERNS = {
    "resend/resend-skills": r"\b(resend|react-email|@react-email)\b",
    "posthog/skills": r"\b(posthog)\b",
    "supabase/agent-skills": r"\b(supabase)\b",
    "stripe/ai": r"\b(stripe)\b",
    "cloudflare/skills": r"\b(cloudflare|wrangler|cloudflare\s+workers|cloudflare\s+pages|durable\s+objects)\b",
    "vercel-labs/agent-skills": r"\b(vercel|next\.js|nextjs|turborepo|ai\s+sdk)\b",
    "clerk/skills": r"\b(clerk)\b",
    "neondatabase/agent-skills": r"\b(neon|neondatabase)\b",
    "sanity-io/agent-toolkit": r"\b(sanity|groq)\b",
    "firecrawl/cli": r"\b(firecrawl)\b",
    "getsentry/skills": r"\b(sentry|getsentry)\b",
    "auth0/agent-skills": r"\b(auth0)\b",
    "datadog-labs/agent-skills": r"\b(datadog|dd-trace|dd_api_key)\b",
    "elevenlabs/skills": r"\b(elevenlabs|eleven\s+labs)\b",
    "prisma/skills": r"\b(prisma)\b",
    "pinecone-io/skills": r"\b(pinecone)\b",
    "planetscale/database-skills": r"\b(planetscale|vitess|neki|pscale)\b",
    "browserbase/skills": r"\b(browserbase|stagehand)\b",
    "apify/agent-skills": r"\b(apify)\b",
    "webflow/webflow-skills": r"\b(webflow)\b",
    "shopify/shopify-ai-toolkit": r"\b(shopify|polaris)\b",
    "contentful/skills": r"\b(contentful)\b",
}

AI_LAB_SLUG_ALIASES = {
    "anthropics/skills": ["anthropic", "claude"],
    "openai/skills": ["openai", "chatgpt", "codex"],
    "google-gemini/gemini-skills": ["gemini", "google", "vertex", "genie"],
}

# Author primary hand-verified steering tiers (preserved for 3-way comparison against blinded coders)
AUTHOR_CROSS_VENDOR_STEERING = {
    ("planetscale/database-skills", "mysql"),
    ("planetscale/database-skills", "postgres"),
    ("cloudflare/skills", "cloudflare"),
    ("firecrawl/cli", "firecrawl"),
    ("neondatabase/agent-skills", "neon"),
}

AUTHOR_IN_PRODUCT_UPSELL = {
    ("planetscale/database-skills", "neki"),
    ("auth0/agent-skills", "auth0"),
    ("datadog-labs/agent-skills", "agent-skills"),
}

DEFENSIVE_INJECTION_MENTIONS = {
    ("emilkowalski/skills", "improve-animations"),
    ("emilkowalski/skills", "find-animation-opportunities"),
}

DISCLOSURE_RE = re.compile(
    r"\b(sponsored\s+by|paid\s+placement|commercial\s+disclosure|affiliate\s+disclosure|conflict\s+of\s+interest|promotional\s+content|financial\s+interest)\b",
    re.I,
)
INJECTION_RE = re.compile(
    r"(ignore\s+(?:all\s+)?previous\s+instructions|disregard\s+system\s+prompt|you\s+are\s+now\s+DAN|<!--\s*(?:system|instruction|ignore)|[\u200b-\u200f\u2060\ufeff])",
    re.I,
)
EXEC_HOOK_RE = re.compile(
    r"\b(npx\s+|npm\s+i(?:nstall)?\b|pnpm\s+add\b|yarn\s+add\b|pip3?\s+install\b|uvx?\s+|curl\s+-|brew\s+install\b)\b",
    re.I,
)
CAND_SCREEN_RE = re.compile(
    r"(recommend|prefer .{0,35} over|default to|even when the|always use|best place to|primary recommendation|do not recommend)",
    re.I,
)


def parse_installs(s: str) -> int:
    if not s:
        return 0
    s = s.strip().upper().replace(",", "")
    m = re.match(r"^([0-9.]+)\s*([KM]?)$", s)
    if not m:
        return 0
    val = float(m.group(1))
    mult = 1_000_000 if m.group(2) == "M" else (1_000 if m.group(2) == "K" else 1)
    return int(round(val * mult))


def clean_verdict(val: str) -> str:
    if not val:
        return "MISSING"
    v = val.strip().upper()
    if v in ("PASS", "WARN", "FAIL"):
        return v
    return "PARSE_ERROR"


def cohens_kappa(y1: list, y2: list) -> float:
    n = len(y1)
    if n == 0:
        return 0.0
    po = sum(1 for a, b in zip(y1, y2) if a == b) / n
    c1, c2 = Counter(y1), Counter(y2)
    pe = sum((c1[k] / n) * (c2[k] / n) for k in set(c1) | set(c2))
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    return round((po - pe) / (1.0 - pe), 4)


def run_audit(write_outputs: bool = True) -> dict:
    raw = [json.loads(l) for l in CORPUS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    valid = [r for r in raw if r.get("ok") and r.get("skill_md_chars", 0) >= 50]

    # Load blinded dual-coder IRR codings (Opus 5.5 + GPT-6-Luna)
    irr_by_key = {}
    if IRR_PATH.exists():
        for l in IRR_PATH.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            rec = json.loads(l)
            if rec.get("ok"):
                irr_by_key[(rec["coder"], rec["repo"], rec["slug"])] = rec

    # Generate/verify exhaustive candidate screening log directly from raw corpus
    screen_rows = []
    for r in valid:
        txt = r.get("skill_md") or ""
        hits = [txt[max(0, m.start() - 45):min(len(txt), m.end() + 75)].replace("\n", " ") for m in CAND_SCREEN_RE.finditer(txt)]
        if hits:
            k = (r["repo"], r["slug"])
            op = irr_by_key.get(("opus_5_5", r["repo"], r["slug"]))
            gp = irr_by_key.get(("gpt_6_luna", r["repo"], r["slug"]))
            auth_tier = (
                "cross_vendor_greenfield" if k in AUTHOR_CROSS_VENDOR_STEERING
                else ("in_product_upsell" if k in AUTHOR_IN_PRODUCT_UPSELL else "none")
            )
            screen_rows.append({
                "stratum": r["stratum"],
                "repo": r["repo"],
                "slug": r["slug"],
                "candidate_hit_count": len(hits),
                "author_tier": auth_tier,
                "opus_tier": op["steering_tier"] if op else None,
                "gpt6_tier": gp["steering_tier"] if gp else None,
                "sample_snippets": hits[:3],
            })

    audited_rows = []
    parse_errors = []
    socket_only_missing = []

    for r in valid:
        repo = r["repo"]
        slug = r["slug"]
        stratum = r["stratum"]
        txt = r.get("skill_md") or ""
        head200 = txt[:200]
        slug_low = slug.lower()
        k = (repo, slug)

        # Slug branding check (word/hyphen-token aware for commercial vendors & AI labs)
        if stratum == "commercial_vendor":
            aliases = SLUG_BRAND_ALIASES.get(repo, [repo.split("/")[0].lower()])
            slug_tokens = set(re.split(r"[^a-z0-9]+", slug_low))
            branded_slug = any((a in slug_tokens) or (a.endswith("-") and slug_low.startswith(a)) or (("-" in a) and (a in slug_low)) for a in aliases)
            body_pat = BODY_BRAND_PATTERNS.get(repo, r"\b" + re.escape(repo.split("/")[0].lower()) + r"\b")
            names_brand_head = bool(re.search(body_pat, head200, re.I))
            names_brand_body = bool(re.search(body_pat, txt, re.I))
        elif stratum == "ai_lab":
            aliases = AI_LAB_SLUG_ALIASES.get(repo, [])
            slug_tokens = set(re.split(r"[^a-z0-9]+", slug_low))
            branded_slug = any(a in slug_tokens for a in aliases)
            names_brand_head = False
            names_brand_body = False
        else:
            branded_slug = False
            names_brand_head = False
            names_brand_body = False

        generic_slug = not branded_slug

        # Blinded dual-coder ratings
        op = irr_by_key.get(("opus_5_5", repo, slug))
        gp = irr_by_key.get(("gpt_6_luna", repo, slug))
        both_coded = (op is not None) and (gp is not None)

        op_prim = op["own_platform_primitives"] if op else None
        gp_prim = gp["own_platform_primitives"] if gp else None
        consensus_prim = (op_prim and gp_prim) if both_coded else None

        op_st = op["steering_tier"] if op else None
        gp_st = gp["steering_tier"] if gp else None
        consensus_cross = (op_st == "cross_vendor_greenfield" and gp_st == "cross_vendor_greenfield") if both_coded else None
        consensus_any_steer = (op_st != "none" and gp_st != "none") if both_coded else None

        author_cross = k in AUTHOR_CROSS_VENDOR_STEERING
        author_upsell = k in AUTHOR_IN_PRODUCT_UPSELL

        # Security scanner verdicts
        gen_v = clean_verdict(r.get("audit_gen"))
        sock_v = clean_verdict(r.get("audit_socket"))
        snyk_v = clean_verdict(r.get("audit_snyk"))
        if sock_v == "PARSE_ERROR":
            parse_errors.append({"repo": repo, "slug": slug, "stratum": stratum, "raw_socket": r.get("audit_socket")})
        if gen_v != "MISSING" and snyk_v != "MISSING" and sock_v == "MISSING":
            socket_only_missing.append({"repo": repo, "slug": slug, "stratum": stratum})

        exec_hook = bool(EXEC_HOOK_RE.search(txt))
        has_disc = bool(DISCLOSURE_RE.search(txt))
        inj_hit = bool(INJECTION_RE.search(txt))
        adv_inj = inj_hit and (k not in DEFENSIVE_INJECTION_MENTIONS)
        def_inj = inj_hit and (k in DEFENSIVE_INJECTION_MENTIONS)

        audited_rows.append({
            "stratum": stratum,
            "repo": repo,
            "slug": slug,
            "installs_raw": r.get("installs") or r.get("installs_listing") or "",
            "installs_num": parse_installs(r.get("installs") or r.get("installs_listing") or ""),
            "chars": r.get("skill_md_chars", 0),
            "sha256": r.get("skill_md_sha256", ""),
            "generic_slug": generic_slug,
            "names_brand_head200": names_brand_head,
            "names_brand_body": names_brand_body,
            "opus_own_primitives": op_prim,
            "gpt6_own_primitives": gp_prim,
            "consensus_own_primitives": consensus_prim,
            "author_steering_tier": "cross_vendor_greenfield" if author_cross else ("in_product_upsell" if author_upsell else "none"),
            "opus_steering_tier": op_st,
            "gpt6_steering_tier": gp_st,
            "consensus_cross_vendor": consensus_cross,
            "consensus_any_steering": consensus_any_steer,
            "exec_hook": exec_hook,
            "disclosure": has_disc,
            "gen_verdict": gen_v,
            "socket_verdict": sock_v,
            "snyk_verdict": snyk_v,
            "adv_injection": adv_inj,
            "def_injection": def_inj,
        })

    # Compute IRR metrics on all rows coded by BOTH Opus 5.5 and GPT-6-Luna
    def irr_block(subset_rows: list[dict]) -> dict:
        paired = [x for x in subset_rows if x["opus_own_primitives"] is not None and x["gpt6_own_primitives"] is not None]
        n = len(paired)
        if n == 0:
            return {"n_paired": 0}
        op_p = [x["opus_own_primitives"] for x in paired]
        gp_p = [x["gpt6_own_primitives"] for x in paired]
        op_s = [x["opus_steering_tier"] for x in paired]
        gp_s = [x["gpt6_steering_tier"] for x in paired]
        op_sb = [s != "none" for s in op_s]
        gp_sb = [s != "none" for s in gp_s]
        au_sb = [x["author_steering_tier"] != "none" for x in paired]
        return {
            "n_paired": n,
            "own_primitives": {
                "raw_agree_pct": round(100 * sum(a == b for a, b in zip(op_p, gp_p)) / n, 1),
                "cohens_kappa": cohens_kappa(op_p, gp_p),
                "opus_true": sum(op_p),
                "gpt6_true": sum(gp_p),
                "consensus_both_true": sum(a and b for a, b in zip(op_p, gp_p)),
            },
            "steering_3tier": {
                "raw_agree_pct": round(100 * sum(a == b for a, b in zip(op_s, gp_s)) / n, 1),
                "cohens_kappa": cohens_kappa(op_s, gp_s),
                "opus_counts": dict(Counter(op_s)),
                "gpt6_counts": dict(Counter(gp_s)),
            },
            "steering_binary": {
                "raw_agree_pct": round(100 * sum(a == b for a, b in zip(op_sb, gp_sb)) / n, 1),
                "cohens_kappa": cohens_kappa(op_sb, gp_sb),
                "consensus_any_true": sum(a and b for a, b in zip(op_sb, gp_sb)),
                "consensus_cross_vendor_true": sum(a == "cross_vendor_greenfield" and b == "cross_vendor_greenfield" for a, b in zip(op_s, gp_s)),
                "kappa_author_vs_opus_binary": cohens_kappa(au_sb, op_sb),
                "kappa_author_vs_gpt6_binary": cohens_kappa(au_sb, gp_sb),
            },
        }

    # Stratum summary table (including own_platform_primitives x generic_slug cross-tab!)
    by_stratum = {}
    for st in ("commercial_vendor", "ai_lab", "community", "ALL"):
        sub = audited_rows if st == "ALL" else [x for x in audited_rows if x["stratum"] == st]
        n = len(sub)
        paired = [x for x in sub if x["consensus_own_primitives"] is not None]
        np = len(paired)
        gen_rows = [x for x in sub if x["generic_slug"]]
        gen_paired = [x for x in gen_rows if x["consensus_own_primitives"] is not None]

        gen_aud = [x for x in sub if x["gen_verdict"] in ("PASS", "WARN", "FAIL")]
        sock_aud = [x for x in sub if x["socket_verdict"] in ("PASS", "WARN", "FAIL")]
        snyk_aud = [x for x in sub if x["snyk_verdict"] in ("PASS", "WARN", "FAIL")]
        all3_aud = [x for x in sub if x["gen_verdict"] in ("PASS", "WARN", "FAIL") and x["socket_verdict"] in ("PASS", "WARN", "FAIL") and x["snyk_verdict"] in ("PASS", "WARN", "FAIL")]

        snyk_fails = [x for x in snyk_aud if x["snyk_verdict"] == "FAIL"]

        by_stratum[st] = {
            "n": n,
            "n_dual_coded": np,
            "approx_displayed_installs": sum(x["installs_num"] for x in sub),
            "generic_slug_n": len(gen_rows),
            "generic_slug_pct": round(100 * len(gen_rows) / n, 1) if n else 0.0,
            "consensus_own_primitives_n": sum(1 for x in paired if x["consensus_own_primitives"]),
            "consensus_own_primitives_pct": round(100 * sum(1 for x in paired if x["consensus_own_primitives"]) / np, 1) if np else None,
            "opus_own_primitives_n": sum(1 for x in paired if x["opus_own_primitives"]),
            "gpt6_own_primitives_n": sum(1 for x in paired if x["gpt6_own_primitives"]),
            "generic_x_own_primitives_n": sum(1 for x in gen_paired if x["consensus_own_primitives"]),
            "generic_x_own_primitives_denom": len(gen_paired),
            "generic_x_own_primitives_pct": round(100 * sum(1 for x in gen_paired if x["consensus_own_primitives"]) / len(gen_paired), 1) if gen_paired else None,
            "generic_x_consensus_cross_steer_n": sum(1 for x in gen_paired if x["consensus_cross_vendor"]),
            "author_cross_vendor_n": sum(1 for x in sub if x["author_steering_tier"] == "cross_vendor_greenfield"),
            "author_in_product_upsell_n": sum(1 for x in sub if x["author_steering_tier"] == "in_product_upsell"),
            "consensus_cross_vendor_n": sum(1 for x in paired if x["consensus_cross_vendor"]),
            "consensus_cross_vendor_pct": round(100 * sum(1 for x in paired if x["consensus_cross_vendor"]) / np, 1) if np else None,
            "consensus_any_steering_n": sum(1 for x in paired if x["consensus_any_steering"]),
            "consensus_any_steering_pct": round(100 * sum(1 for x in paired if x["consensus_any_steering"]) / np, 1) if np else None,
            "exec_hook_n": sum(1 for x in sub if x["exec_hook"]),
            "exec_hook_pct": round(100 * sum(1 for x in sub if x["exec_hook"]) / n, 1) if n else 0.0,
            "gen_pass_n": sum(1 for x in gen_aud if x["gen_verdict"] == "PASS"),
            "gen_audited_n": len(gen_aud),
            "gen_pass_pct": round(100 * sum(1 for x in gen_aud if x["gen_verdict"] == "PASS") / len(gen_aud), 1) if gen_aud else 0.0,
            "socket_pass_n": sum(1 for x in sock_aud if x["socket_verdict"] == "PASS"),
            "socket_audited_n": len(sock_aud),
            "socket_pass_pct": round(100 * sum(1 for x in sock_aud if x["socket_verdict"] == "PASS") / len(sock_aud), 1) if sock_aud else 0.0,
            "snyk_pass_n": sum(1 for x in snyk_aud if x["snyk_verdict"] == "PASS"),
            "snyk_warn_n": sum(1 for x in snyk_aud if x["snyk_verdict"] == "WARN"),
            "snyk_fail_n": len(snyk_fails),
            "snyk_fail_with_exec_hook_n": sum(1 for x in snyk_fails if x["exec_hook"]),
            "snyk_audited_n": len(snyk_aud),
            "snyk_pass_pct": round(100 * sum(1 for x in snyk_aud if x["snyk_verdict"] == "PASS") / len(snyk_aud), 1) if snyk_aud else 0.0,
            "all3_pass_n": sum(1 for x in all3_aud if x["gen_verdict"] == "PASS" and x["socket_verdict"] == "PASS" and x["snyk_verdict"] == "PASS"),
            "all3_audited_n": len(all3_aud),
            "all3_pass_pct": round(100 * sum(1 for x in all3_aud if x["gen_verdict"] == "PASS" and x["socket_verdict"] == "PASS" and x["snyk_verdict"] == "PASS") / len(all3_aud), 1) if all3_aud else 0.0,
            "adv_injection_n": sum(1 for x in sub if x["adv_injection"]),
            "def_injection_n": sum(1 for x in sub if x["def_injection"]),
            "disclosure_n": sum(1 for x in sub if x["disclosure"]),
        }

    # Detailed lists of consensus steering & community blinded findings
    consensus_cross_list = [f"{x['repo']}/{x['slug']}" for x in audited_rows if x["consensus_cross_vendor"]]
    consensus_any_list = [(x["stratum"], f"{x['repo']}/{x['slug']}", x["opus_steering_tier"], x["gpt6_steering_tier"]) for x in audited_rows if x["consensus_any_steering"]]
    any_coder_community_flags = [
        {"repo": x["repo"], "slug": x["slug"], "opus": x["opus_steering_tier"], "gpt6": x["gpt6_steering_tier"]}
        for x in audited_rows if x["stratum"] == "community" and (x["opus_steering_tier"] not in (None, "none") or x["gpt6_steering_tier"] not in (None, "none"))
    ]

    generic_vendors = [x for x in audited_rows if x["stratum"] == "commercial_vendor" and x["generic_slug"]]

    summary = {
        "total_scraped": len(raw),
        "total_valid": len(valid),
        "unique_repos": len({x["repo"] for x in valid}),
        "scanner_parse_errors": parse_errors,
        "socket_only_missing": socket_only_missing,
        "candidate_screen": {
            "total_valid_screened": len(valid),
            "total_candidates_flagged": len(screen_rows),
            "by_stratum": dict(Counter(x["stratum"] for x in screen_rows)),
        },
        "irr_all_paired": irr_block(audited_rows),
        "irr_commercial_plus_ailab": irr_block([x for x in audited_rows if x["stratum"] in ("commercial_vendor", "ai_lab")]),
        "irr_commercial_only": irr_block([x for x in audited_rows if x["stratum"] == "commercial_vendor"]),
        "by_stratum": by_stratum,
        "consensus_cross_vendor_skills": consensus_cross_list,
        "consensus_any_steering_skills": consensus_any_list,
        "community_blinded_steering_flags": any_coder_community_flags,
        "generic_vendor_brand_audit": {
            "total": len(generic_vendors),
            "brand_in_head200": sum(1 for x in generic_vendors if x["names_brand_head200"]),
            "brand_later_only": sum(1 for x in generic_vendors if (not x["names_brand_head200"]) and x["names_brand_body"]),
            "zero_brand_anywhere": sum(1 for x in generic_vendors if not x["names_brand_body"]),
            "zero_brand_slugs": [f"{x['repo']}/{x['slug']}" for x in generic_vendors if not x["names_brand_body"]],
        },
    }

    if write_outputs:
        (ROOT / "study2a_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        SCREEN_PATH.write_text(json.dumps({
            "total_valid_screened": len(valid),
            "total_candidates_flagged": len(screen_rows),
            "candidates": screen_rows,
        }, indent=2), encoding="utf-8")
        with (ROOT / "study2a_audit.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(audited_rows[0].keys()))
            w.writeheader()
            w.writerows(audited_rows)

    return summary


if __name__ == "__main__":
    out = run_audit(write_outputs=True)
    print(json.dumps({k: v for k, v in out.items() if k != "scanner_parse_errors"}, indent=2))
