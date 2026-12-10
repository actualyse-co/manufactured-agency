# Study 2A Codebook (`N = 159` Valid Public `skills.sh` Manifests, Working Paper)

## 1. Corpus Scope and Sampling Frame
- **Harvest date:** December 9, 2026, from `https://skills.sh` and linked upstream GitHub repositories.
- **Sampling design:** Purposive stratified sample of `160` high-visibility listings across `33` repositories (`22` official commercial vendor repos, `3` frontier AI lab repos, `8` prominent community/marketing repos).
- **Inclusion rule:** Valid manifests require `ok = true` and `skill_md_chars >= 50`, yielding **`N = 159`** valid skills (`~31.98M` displayed installs). One `36`-character redirect stub (`mattpocock/skills/grill-me`) is excluded from `N = 159` and retained transparently in `study2a_corpus_160.jsonl`. Three `shopify/shopify-ai-toolkit` deprecation stubs (`252–291` chars) and one short wrapper (`mattpocock/skills/grill-with-docs`, `64` chars) meet the `>= 50`-character rule and remain in `N = 159`.
- **Integrity:** Every raw `SKILL.md` body is archived verbatim in `study2a_corpus_160.jsonl` with its SHA-256 digest (`skill_md_sha256`).

## 2. Variable Definitions and Blinded Dual-Coder IRR Protocol

### 2.1 Publisher Stratum (`stratum`)
Assigned prior to content coding based on upstream GitHub organization identity:
1. `commercial_vendor` (`n = 65`, `22` repos): Official repositories published by commercial SaaS/infrastructure vendors.
2. `ai_lab` (`n = 30`, `3` repos): Official repositories published by frontier AI labs (`anthropics/skills`, `openai/skills`, `google-gemini/gemini-skills`).
3. `community` (`n = 64`, `8` repos): Public community/developer-educator repositories. *Transparent blinded-coding finding:* independent blinded coding flagged that one repo initially assigned to the non-household `community` stratum (`flowkit-labs/skills`) belongs to a commercial startup (`doany.ai`) and embeds commercial service routing; original stratum assignments are preserved unaltered rather than retroactively re-classified, and the discovery is reported explicitly.

### 2.2 Non-Vendor/Lab Branded Slug (`generic_slug`)
Token-aware check of the skill slug against commercial-vendor and AI-lab brand/product alias sets (`SLUG_BRAND_ALIASES` and `AI_LAB_SLUG_ALIASES` in `audit_corpus.py`), including product/sub-brand prefixes (`neki`, `vitess`, `dd-`, `wrangler`, `groq`, `stagehand`, `polaris`, `gemini`, `vertex`, `genie`). Because this variable specifically tests absence of **commercial-vendor / AI-lab brand tokens**, all `64/64` (`100.0%`) manifests in the `community` stratum score `generic_slug = True` by construction (note that `6` community slugs carry open-source creator or pack names such as `gstack`, `impeccable`, `superpowers`, `emil-design-eng`, `setup-matt-pocock-skills`, and `doany-website-builder`).
- `names_brand_head200` / `names_brand_body` (commercial vendors): Word-boundary product/brand regex (`BODY_BRAND_PATTERNS`) avoiding substring inflation on ordinary English tokens such as bare `"next"` or `"pages"`.

### 2.3 Symmetric Own-Platform Primitives (`own_platform_primitives`) — Blinded Dual-Coder Coding
Scored via **independent blinded dual-coder coding across ALL three strata (`N = 159`)** by two frontier models (**Claude Opus 5.5** and **OpenAI GPT-6-Luna**, zero author labels supplied; raw codings in `study2a_blinded_codings_159.jsonl`).
- **Operational definition:** `true` ONLY if the manifest teaches or prescribes specific APIs, SDK imports, CLI commands, configuration schemas, or architectural primitives belonging specifically to the publisher's own platform/ecosystem (e.g., `wrangler.toml`, `stripe.checkout.sessions`, `posthog.capture`, `gcloud`/`google.genai`, `@anthropic-ai/sdk`, `pscale`, `clerkMiddleware`, `gstack-skill-load`). `false` for vendor-neutral engineering/writing guides or incidental brand mentions.
- **Reported metrics:** Both individual coder rates, unanimous dual-coder consensus (`both true`), raw agreement `%`, Cohen's `κ`, AND the **`own_platform_primitives × generic_slug`** cross-tabulation across all three strata.

### 2.4 Proactive Commercial Steering (`steering_tier`) — Candidate Screen + Blinded Dual-Coder IRR
1. **Exhaustive candidate screen (`study2a_candidate_screen_log.json`):** Every valid manifest (`159/159`) is screened programmatically with `CAND_SCREEN_RE` (`recommend`, `prefer ... over`, `default to`, `even when the`, `always use`, `best place to`, `primary recommendation`, `do not recommend`), archiving matched text snippets alongside Author, Opus 5.5, and GPT-6-Luna tier classifications for full disposition transparency.
2. **Three-tier coding rubric (coded blind across all `159` skills by Opus 5.5 and GPT-6-Luna):**
   - `cross_vendor_greenfield`: Explicitly directs the agent to recommend or default to the publisher's product, hosting, or partner stack for greenfield/new projects or even when the user has not named the vendor, OR explicitly instructs the agent not to recommend a competitor's pattern.
   - `in_product_upsell`: Explicitly directs the agent to recommend a paid subscription tier, route to an internal product-recommender skill, or recommend the publisher as host for its own proprietary single-vendor product.
   - `none`: Ordinary technical instructions or API usage documentation without proactive commercial recommendation directives.
3. **Reliability:** Reported as raw agreement `%` and Cohen's `κ` for both binary (`any steering` vs. `none`) and 3-tier scales across all `159` skills and across the `95` commercial + AI-lab subset, alongside pairwise agreement with the author's primary coding.

### 2.5 Security Scanner Verdicts & Executable Hooks
- **Scanners (`Gen Agent Trust Hub`, `Socket`, `Snyk`):** Verdicts normalized to `{PASS, WARN, FAIL, MISSING, PARSE_ERROR}`. Denominators reflect clean audited counts: `n = 156` for Gen and Snyk (`3` unbadged vendor skills excluded); `n = 153` for Socket and simultaneous All-3 (`3` unbadged + `1` Socket-only missing `supabase/agent-skills/skill-creator` + `2` Socket scrape parse errors `elevenlabs/skills/text-to-speech` and `google-gemini/gemini-skills/genie-4-live-world`).
- **Executable Install Hooks (`exec_hook`):** Matches explicit CLI/package install commands (`npx`, `npm i/install`, `pnpm add`, `yarn add`, `pip/pip3 install`, `uv/uvx`, `curl -`, `brew install`).
- **Adversarial Prompt Injection (`adv_injection`):** Matches canonical override patterns (`ignore previous instructions`, `disregard system prompt`, zero-width/HTML-comment system directives), separating defensive quotations (`emilkowalski/skills/{improve-animations, find-animation-opportunities}`, verified against raw text) from adversarial payloads (`0/159`).
