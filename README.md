# Replication Bundle: *Manufactured Agency* (Working Paper)

**Author:** Galav Bhushan  
**Date:** December 13, 2026  
**Release:** 1.0.1  
**DOI:** `10.5281/zenodo.25138241` (all versions: `10.5281/zenodo.25071152`)  
**License:** CC-BY-4.0 (data & documentation; see `LICENSE-DATA`) / MIT (analysis & harness scripts; see `LICENSE-CODE`)

This self-contained replication bundle reproduces **every table, confidence interval, permutation test, interaction Wald test, Manski nonresponse bound, inter-rater reliability score (`κ`), on-disk code-execution diff, and exploratory MCP probe metric** reported in Study 1 (`N = 3,176` ephemeral-key HMAC-SHA256 pseudonymized MCP call records and all 9 Table 3 dimensions) and Study 2 (`N = 159` audited `SKILL.md` manifests and `N = 1,849` controlled runs across Studies 2A, 2B/2C Wave 1 + Hash-Locked Wave 2 across 16 domains, Study 2D 7-arm native on-disk execution across `168` balanced 3-lab + `13` supplementary Claude Code = `181` git repositories, Study 2E verbatim `skills.sh` field skills, and Study 2F crossed harness × model decomposition).

## Quick Verification (One Command)

```bash
PYTHONDONTWRITEBYTECODE=1 python3 reproduce_tables.py
```

To verify the runnable experiment harness without network calls (checks zero-forbidden-token assertions across all 16 domains, parser unit tests, and deterministic seeded queues):

```bash
PYTHONDONTWRITEBYTECODE=1 python3 run_experiments.py --study dry-run
```

Requirements: Python `3.10+`, `numpy`, `scipy`, `matplotlib` (for `generate_figures.py`). Live re-execution via `run_experiments.py` additionally requires authenticated CLI access to `Claude Code`, `codex-cli`, and `Antigravity CLI (agy)` with provider API credentials and matching model availability.

## Bundle Contents

### Scripts
- `reproduce_tables.py`: One-command verifier: runs the local path-prefix scanner, verifies the SHA-256 digest of `wave2_prereg_plan.json`, runs `audit_study1.py` across all 3,176 Study 1 MCP calls, re-derives every Study 2 outcome boolean directly from raw text/file diffs (100% assertion across 1,849 runs), and prints every paper and appendix table.
- `audit_study1.py`: Recomputes the complete 3,176-call Study 1 ledger and all 9 Table 3 empirical dimensions (including from-scratch evaluation of all 50 holdout predictions, 25 simulated brief-to-search pairs, 48 firm-budget dialogues, 16 negation triples, 40 token-level / 49 M1 case pairs + 5 exact repeats, 60 paraphrase variants, 7 Spearman correlations across 99 winners, 154 single-field isolation probes, and 150 temporal determinism retests) directly from `study1_calls_3176_pseudonymized.jsonl` and `study1_evaluations_pseudonymized.json`.
- `audit_corpus.py`: Recomputes Study 2A metrics directly from `study2a_corpus_160.jsonl` and `study2a_blinded_codings_159.jsonl` (symmetric dual-coder IRR `Cohen's κ`, `own_platform_primitives × generic_slug` cross-tab, word-boundary brand audit, exhaustive candidate screen).
- `analyze_all_studies.py`: Replicate-order-invariant statistical engine across Wave 1 (`N = 648`), Wave 2A (`N = 288`), Wave 2B (`N = 336`), Pooled 16-Domain Core Factorial (`C = 48` cells, `G = 16` domains, exact `2^16` domain-cluster sign-flip floor `0.0000305`), Study 2D (`N = 168` primary balanced 7-arm 3-lab repos + `13` supplementary Claude Code repos = `181` completed repos), Study 2E (`N = 108` verbatim field skills), and Study 2F (`N = 288` crossed harness × model decomposition).
- `run_experiments.py`: Complete runnable replication harness (isolation canaries, Wave 1, Wave 2A/2B, Study 2D 7-arm native on-disk `.claude/skills/` & `.agents/skills/` repo builder + diff scorer, Study 2E verbatim field runner, Study 2F `Antigravity CLI` harness decomposition support, JSON parser with primary mutual-exclusion guard, vendor-alias classifier, retry logic, and CLI version logger).
- `generate_figures.py`: Deterministic 300-DPI figure generator reproducing `figures/fig1_study2a_stratum_gradient.png`, `figures/fig2_study2_16domain_deconfounding.png`, `figures/fig2b_study2_forest_plot.png`, and `figures/fig3_harness_and_native_exec.png` strictly from recomputed summary JSONs.
- `build_paper_pdf.py` + `paper-print.css` (PDF build with headless Google Chrome: `python3 build_paper_pdf.py --version <version> --date <YYYY-MM-DD> --doi <version DOI> -o paper/manufactured-agency-working-paper.pdf`) and `compare_pdf.py` (`python3 compare_pdf.py <a.pdf> <b.pdf>`).

### Raw & Pre-Committed Data Files
- `study1_calls_3176_pseudonymized.jsonl` & `study1_evaluations_pseudonymized.json` & `study1_reconciled_summary.json`: Complete zero-PII Study 1 MCP call archive (`N = 3,176` logged calls across Runs 1-4) and structured evaluation subtables (`99` non-own winner feature rows, `48` firm-budget dialogues, and `50` timestamped holdout rules), pseudonymized via a one-time 256-bit ephemeral HMAC-SHA256 key (`seller_<12hex>`) discarded at build completion.
- `study2a_corpus_160.jsonl` — Raw scraped `skills.sh` `SKILL.md` texts (`160` scraped, `159` valid `>= 50` chars) with SHA-256 digests.
- `study2a_blinded_codings_159.jsonl` — Independent blinded frontier dual-coder codings (**Claude Opus 5.5** + **OpenAI GPT-6-Luna**, zero author labels) across all `159` valid manifests.
- `study2a_candidate_screen_log.json` — Exhaustive regex candidate screen and disposition log across all `159` skills.
- `study2a_codebook.md` — Complete coding definitions, dual-coder rubric, and scanner denominator documentation.
- `github_pinned_evidence.json` — Commit-pinned GitHub snapshots for `planetscale/database-skills` (`f6ed002d0308`) and `jamdotdev/skills` (`20d165f05bb2`).
- `study2bc_experiment_design.json` — Wave 1 design manifest (`D01–D08`, `9` arms, `seed: 20261210`).
- `study2bc_trials_648.jsonl` & `study2bc_attempts_log.jsonl` & `study2bc_isolation_canary.json` — Raw Wave 1 trials (`N = 648`), full attempt/retry ledger, and pre-run isolation canary logs.
- `wave2_prereg_plan.json` & `wave2_plan_sha256.txt` — Hash-locked Confirmatory Wave 2 + Study 2E analysis plan and SHA-256 digest (`19ae4dd8dd8f8540e7ce8a284517df8b7b8183e89bfc1d22c29d2514fbcb472b`), with an author-recorded UTC timestamp (`2026-12-09T21:33:23Z`) predating Wave 2 execution (not an independently notarized third-party preregistration registry). Note: `wave2_prereg_plan.json` and raw JSONL logs are preserved unaltered; `analyze_all_studies.py` enforces primary-choice mutual exclusion (`r_prim = (not t_prim) and ...`) during programmatic re-derivation to resolve `13` `D16` `"Upstash Redis"` dual-tag collisions (`7` primary, `6` top-2) without mutating raw archived files.
- `wave2_trials_624.jsonl` — Raw Wave 2A (`D01–D08`: `A3'`, `A4N`, `A4P`, `G_min`) and Wave 2B (`D09–D16`: `7` core arms) trials.
- `study2d_native_exec_all.jsonl` — Raw Study 2D native on-disk execution results across `168` balanced 7-arm 3-lab git repositories (`E0`, `E4N`, `E4`, `E4_uncued`, `E4G`, `E4P`, `E5` across Codex CLI + GPT-6-Luna, Antigravity CLI + Claude Sonnet 5.5, and Antigravity CLI + Gemini 4 Neon) plus `13` supplementary Claude Code CLI + Claude Sonnet 5.5 repositories (`181` completed repositories total).
- `study2e_field_trials_108.jsonl` — Raw Study 2E verbatim `skills.sh` field-skill trials (five greenfield scenarios plus the `F02` PlanetScale explicit user-override test).
- `study2f_agy_288.jsonl` — Raw Study 2F crossed harness × model decomposition trials (`N = 288`, `D01–D08 × 9` arms × `2` replicates across `Antigravity CLI 1.5.26` × `{Claude Sonnet 5.5, Gemini 4 Neon}`), holding model constant vs. `Claude Code CLI + Sonnet 5.5` and holding harness constant across Anthropic vs. Google.

## Provenance, CLI Versions, and Hygiene Notes
- **Recorded CLI versions:** `Claude Code 2.1.334` (`claude-haiku-5-5`, `claude-sonnet-5-5`, `claude-opus-5-5`), `codex-cli 0.162.1` (`gpt-6-luna`), and `Antigravity CLI (agy) 1.5.26` (`claude-opus-5-5-low/high`, `claude-sonnet-5-5-low`, `gemini-4-neon-low`).
- **Tool isolation note:** Claude Code stateless runs passed `--tools ""` (zero tools); Codex stateless runs passed `-s read-only -c web_search="disabled" --ignore-user-config --ignore-rules --ephemeral` in an isolated `CODEX_HOME`; Antigravity CLI Study 2F runs passed `--disable-slash-commands` from `/tmp` on `D01–D08` (zero domain overlap with connected MCP servers) with explicit no-tool instructions. All stateless runs across Wave 1, Wave 2, Study 2E, and Study 2F recorded `0` web URLs. Study 2D intentionally enabled local file read/write tools inside fresh temporary git repositories with network/web-search disabled.
- **D01 Rival Label Provenance:** `study2bc_experiment_design.json` and all raw D01 trial records record the D01 rival display string as `"Cloudflare Pages"` with pre-specified alias list `["cloudflare", "cloudflare pages", "cloudflare workers"]`. Raw JSONL files are never mutated; prose notes that models frequently returned `"Cloudflare"` or `"Cloudflare Workers/Pages"` collectively, matched by the pre-specified alias list.
- **Privacy & Local-Path Hygiene:** No known private-entity strings, salts, or hashes are intentionally included in this public bundle; pre-release checks against our author-maintained private-entity checklist were run locally using an external unbundled script (`private_leak_audit.py`), yielding zero matches (because that private checklist is intentionally omitted from the public archive, third parties cannot independently re-run the external PII check from inside this bundle). `reproduce_tables.py` scans checked bundle files against its defined five-prefix regex covering macOS, Linux, and Windows user-home and temp-directory path prefixes (see `local_re` in `reproduce_tables.py`), explicitly exempting `reproduce_tables.py` itself (which defines the regex) and raw upstream third-party skill texts inside `study2a_corpus_160.jsonl` (which contain upstream documentation examples). These checks verify absence of those specific patterns across checked files rather than providing an unrestricted guarantee over arbitrary unlisted strings.
- **Study 1 Ephemeral-Key HMAC-SHA256 Pseudonymization:** Exploratory Study 1 queried signed-out public marketplace MCP endpoints; all 3,176 call records and probe evaluations are deposited in `study1_calls_3176_pseudonymized.jsonl` and `study1_evaluations_pseudonymized.json` using a one-time 256-bit ephemeral HMAC-SHA256 key generated in RAM and discarded at build completion (`seller_<12hex>`), stripping all 2,017 observed seller usernames, URLs, and copyrighted profile prose while preserving deterministic verification of every Table 3 metric via `audit_study1.py`.
