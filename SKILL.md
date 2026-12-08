---
name: ai-review-usefulness
description: Measure whether AI code review comments are useful alongside human reviewers on merged working pull requests. Use this skill whenever the user asks "is our AI code reviewer worth it", "should we keep or stop our AI reviewer", "measure AI review comment acceptance or useful rate", "PR review metrics", "audit AI review noise or wrong comments", "set up AI review tracking", or wants to sync, score, or inspect pull request review usefulness, even if they do not mention a dashboard or U1/U2/N1/N2 labels.
---

# AI Review Usefulness

Measure how useful each AI code reviewer is alongside human reviewers on merged working pull requests.

## Commands

Support these user requests:

- **Set up**: Run the setup flow below in order.
- **Sync now**: Run incremental sync, label new or changed working-PR comments, and refresh the dashboard. Report counts as described in "Reporting counts".
- **Extend date range**: Fetch only the missing earlier period back to the requested number of days, then refresh the dashboard.
- **Show dashboard / re-render**: Run `render` (or `dashboard`) to rebuild `<work_dir>/.review-metrics/dashboard.html` and CSVs without re-syncing.
- **Show status**: Run `status` and report cached working PRs, excluded maintenance PRs, date coverage, last successful sync, stale cached repos, and any failed run.
- **Edit config / switch repos**: Use `config` subcommands or `remove-repo` instead of hand-editing `config.json`.

## Rules

1. Run all API calls, Git commands, and comment labeling through the Python scripts in `scripts/` from this skill's root folder. Never dump raw API payloads into the assistant context; `discover` exposes only short truncated comment excerpts (<=180 chars) needed for the user to confirm bot accounts.
2. Never write tokens or credentials to disk. Scripts read tokens only from host CLI logins (`gh`, `glab`), the Git credential helper, or environment variables.
3. If a required tool (`git`, `gh`, `glab`, or the chosen LLM CLI) is missing, ask the user for permission to install it and state that it is required for this tool.
4. Score only **working PRs**. Exclude `backport/*` and `cherry-pick/*` branches, dependency and version bumps, lockfile-only diffs, release PRs, branch-sync merges, and revert PRs from KPIs and LLM calls. Keep `release-*` feature base branches, non-maintenance bot PRs, and AI coding agent PRs (`ai_author_accounts`) included.
5. Never show demo data. Missing metrics display as `—`.

## How labeling works

Labeling runs in two stages, in this order.

**Stage 1: rules (no LLM).**
1. Reactions. A positive reaction from the PR author (thumbs up, heart, hooray/tada, rocket) confirms the comment. A thumbs down or confused reaction rejects it (N2).
2. Reply templates. Short author replies such as "ok", "done", "fixed", "will fix", "agree", "good catch", "makes sense", "thanks", or "lgtm" confirm the comment or say it is fixed. Replies such as "false positive", "not a bug", "won't fix", or "by design" reject it. A negation such as "not" or "haven't" stops a "fixed" match.
3. Git. An "Apply suggestion" commit, or a code change within `near_lines` of the comment, marks it fixed.

**Stage 2: LLM (only for leftovers).**
1. Reply check. A thread goes to the LLM only when it has author replies and no reply matched a Stage 1 template.
2. Diff check. A thread goes to the LLM only when Git found no fix, a nearby diff exists in the same file, and no reply matched a Stage 1 template.
3. The LLM answer counts only when its quote is a verbatim part of the reply or the diff. Otherwise the script ignores it.

A rejected comment (negative reaction) goes to no LLM. Each label records its source: `reply_source` is `rules`, `llm`, or `none`; `diff_source` is `llm` or `none`.

## Reporting counts

Sync and estimate counts include AI and human reviewer comments together. Always report them as "comments labeled (AI and human)", never as comments of one AI reviewer. Give the split from `comments_newly_labeled_split` and `comments_total_scored_split` (per repo) or `totals` (all repos): `ai`, `human`, and `ai_by_reviewer`. Example: "571 comments labeled (AI and human): 423 AI, 148 human."

## Config schema (`reviewers.ai_reviewers`)

Each entry in `reviewers.ai_reviewers` MUST be an object (never a plain string):

```json
{
  "key": "ai_reviewer",
  "label": "AI Reviewer",
  "scored_marker": "<!-- review_comment -->",
  "author": "ai-reviewer[bot]",
  "extra_condition": "inline_only",
  "skip_markers": ["<!-- walkthrough_start -->", "Summary of changes"]
}
```

Use the CLI helper instead of editing JSON by hand:

```bash
python3 -m scripts.sync --work-dir "<work_dir>" config add-ai-reviewer --key ai_reviewer --label "AI Reviewer" --author "ai-reviewer[bot]" --extra-condition inline_only
python3 -m scripts.sync --work-dir "<work_dir>" config add-bot "ci-bot[bot]"
python3 -m scripts.sync --work-dir "<work_dir>" config add-ai-author "coding-agent[bot]"
python3 -m scripts.sync --work-dir "<work_dir>" config set metrics.default_days 42
python3 -m scripts.sync --work-dir "<work_dir>" remove-repo --repo "old-org/old-repo"
```

## Setup order

Follow these steps in order (run commands from this skill's root folder):

1. **Detect environment**
   ```bash
   python3 -m scripts.detect_env
   ```
   Show detected AI CLIs, OpenAI-compatible API env vars, Git, and host CLIs.

2. **Choose low-cost LLM engine**
   Ask the user to confirm one low-cost classifier engine:
   - `claude` (`claude -p` with a fast low-cost model): **live-tested**
   - `codex` (`codex exec`): experimental, not yet live-tested
   - `pi` (`pi -p`): experimental, not yet live-tested
   - `opencode` (`opencode run`): experimental, not yet live-tested
   - `gemini` (`gemini -p`): experimental, not yet live-tested
   - `openai_compat` (DeepSeek, OpenRouter, OpenAI, Ollama, or custom OpenAI-compatible endpoint): experimental, not yet live-tested
   - `custom` (any shell command that reads a prompt on stdin and prints JSON): experimental, not yet live-tested
   - `none` (text and Git rules only)

   If the chosen CLI is not installed, ask the user for permission to install it because it is required for this tool. For `--llm-model` in step 4, use the `default_model` returned by `python3 -m scripts.detect_env` for the chosen engine unless the user asks for a different model.

3. **Connect Git host (read-only)**
   Ask which Git host to connect: `github` (**live-tested**) or `gitlab` (experimental, not yet live-tested). Ask for the base URL only for self-hosted instances.
   If the matching host CLI (`gh` or `glab`) is missing, ask the user for permission to install it because it is required for this tool, or confirm Git credential helper access.

4. **Repositories, working folder, and initial range**
   Ask for:
   - **Repositories**: accept full URLs (for example `https://github.com/org/repo`) or `org/repo` slugs.
   - **Working folder**: a concrete local folder outside any Git repository (for example `~/review-metrics-data`). State clearly that this parent folder will hold `.review-metrics/` and `repos/`; do not pass `.review-metrics` itself.
   - **Initial date range**: default to **6 weeks (42 days)** unless the user asks for a different window.

   Initialize config:
   ```bash
   python3 -m scripts.sync --work-dir "<work_dir>" init --host <github|gitlab> --repos "<repo-or-url>" --llm-engine <engine> --llm-model "<model>"
   ```

5. **Initial fetch, discovery, and reviewer confirmation**
   Fetch the initial range rules-only first (chunked and parallel by default):
   ```bash
   python3 -m scripts.sync --work-dir "<work_dir>" sync --days 42 --skip-git --skip-llm
   python3 -m scripts.sync --work-dir "<work_dir>" discover
   ```
   Review the `discover` output with the user:
   - If 0 PRs were fetched, report `latest_merged_at` from the sync output and suggest a wider `--days` range.
   - Show `exclusion_breakdown` and `base_branch_distribution`. If `warnings` flags >30% excluded PRs, pause and confirm filter rules before proceeding.
   - Confirm each detected bot as either an **AI code reviewer** (for example `ai-reviewer[bot]`) or a **plain bot** (for example `ci-bot[bot]`, `github-actions[bot]`). Apply confirmed entries with `config add-ai-reviewer` and `config add-bot`.
   - Ask about `ai_author_accounts`. These are **accounts that open PRs on behalf of an AI coding agent**. Pre-fill candidates from `ready_to_paste_config.ai_author_accounts_candidates`.

6. **Cost estimate and first full run**
   ```bash
   python3 -m scripts.sync --work-dir "<work_dir>" estimate-cost
   ```
   Show `total_scored_comments` with its AI and human split (`total_scored_split`), `already_labeled`, `pending_to_label`, `classified_by_rules`, `pending_llm_comments`, and `est_usd_reference`. The LLM estimate counts only Stage 2 leftovers. If `diff_items_upper_bound` is true, say the diff count is an upper bound because no local clone exists yet. After user approval, run:
   ```bash
   python3 -m scripts.sync --work-dir "<work_dir>" sync --days 42 --chunk-days 7 --parallel 3
   ```

7. **Daily schedule (prefer Claude's built-in scheduler when available)**
   - **Claude Desktop / Cowork scheduled task (preferred when available):**
     Create a daily scheduled task (for example at 08:00 local time) using this self-contained prompt template:
     > Run `cd <skill_root> && python3 -m scripts.sync --work-dir "<work_dir>" sync --incremental --chunk-days 7 --parallel 3` and report the JSON summary (comments labeled (AI and human), with the AI and human split from `totals`), any `last_failed_run` error, and the path to `<work_dir>/.review-metrics/dashboard.html`.

     Tell the user two practical limits of Claude's built-in scheduler. (1) It runs only while the Claude app is open. (2) Scheduled tasks do not inherit a prior session's permission mode. They may pause for command approval unless bash commands for `sync.py` are allowed.
   - **Standalone macOS fallback (`launchd`):**
     ```bash
     python3 -m scripts.schedule --work-dir "<work_dir>" --action install
     ```
   - **Linux fallback:** `schedule.py` prints a `crontab` line to add via `crontab -e`.

## Extending the date range

```bash
python3 -m scripts.sync --work-dir "<work_dir>" extend-range --days <N> --chunk-days 7 --parallel 3
```
Fetches only the missing earlier period and refreshes the dashboard.

## Data left on disk after uninstall

Uninstalling this skill does not delete local files or schedules. To remove them by hand from this skill's root folder:
1. Remove your Claude scheduled task (or on macOS run `python3 -m scripts.schedule --work-dir "<work_dir>" --action remove`; on Linux remove the entry with `crontab -e`).
2. Run `python3 -m scripts.sync --work-dir "<work_dir>" delete-all-data --confirm` (or delete `<work_dir>/.review-metrics/` and `<work_dir>/repos/`).
