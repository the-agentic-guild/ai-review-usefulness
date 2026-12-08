# AI Review Usefulness

Measure how useful AI code review comments are alongside human reviewers on merged working pull requests—locally, with zero third-party Python dependencies.

![AI Review Usefulness Dashboard](docs/assets/dashboard-preview.png)

## Quick Start

Requires Python 3.9+, `git`, and read-only GitHub access (`gh` CLI login, Git credential helper, or `GITHUB_TOKEN`). Live-tested with **GitHub** and **Claude Code** (`claude -p`).

### Option 1: Claude Code Skill (guided setup)

```bash
git clone https://github.com/the-agentic-guild/ai-review-usefulness.git ~/.claude/skills/ai-review-usefulness
```

Then ask Claude Code:

> Set up AI review usefulness tracking.

### Option 2: Direct CLI (5 steps)

Run these commands from inside the cloned `ai-review-usefulness` folder, using a working directory outside any Git repo (for example `~/review-data`):

```bash
python3 -m scripts.sync --work-dir ~/review-data init --host github --repos https://github.com/org/repo --llm-engine claude --llm-model haiku
python3 -m scripts.sync --work-dir ~/review-data sync --days 42 --skip-git --skip-llm
python3 -m scripts.sync --work-dir ~/review-data discover
python3 -m scripts.sync --work-dir ~/review-data config add-ai-reviewer --key ai_reviewer --label "AI Reviewer" --author "<bot-login>[bot]"
python3 -m scripts.sync --work-dir ~/review-data sync --days 42 --chunk-days 7 --parallel 3 && python3 -m scripts.sync --work-dir ~/review-data render
```

Open `~/review-data/.review-metrics/dashboard.html` in your browser. CSV exports (`working_prs.csv`, `scored_comments.csv`) are saved in the same folder.

> **Tip:** Run `python3 -m scripts.sync --work-dir ~/review-data estimate-cost` before the full sync to preview the Stage 2 LLM token estimate, or pass `--llm-engine none` to run rules-only mode.

## Methodology & Rubric

Hand-labeling bot comments is slow, so teams rarely see whether an AI reviewer improves week over week. This tool applies my four-tier rubric to every scored comment from each AI reviewer and from human reviewers on the same scale:

| Label | Meaning |
| :--- | :--- |
| **U1** | Useful and confirmed (positive author reaction or affirmative reply) |
| **U2** | Useful and fixed in code (applied suggestion, nearby code change, or fix reply) |
| **N1** | Not acted on (ignored or minor; no code change) |
| **N2** | Wrong (rejected by the PR author, or thumbs-down / confused reaction) |

### Two-Stage Classification

1. **Stage 1 — Deterministic rules (no LLM):** Checks PR author reactions, short reply templates (such as "fixed", "good catch", "false positive", "won't fix"), and Git diffs (`Apply suggestion` commits or nearby line changes).
2. **Stage 2 — Low-cost LLM (leftovers only):** Sends only unresolved threads with replies or nearby diffs to your chosen LLM. An LLM label counts only when the model quotes the reply or diff verbatim.

### Working-PR Filter

To keep metrics clean, the sync excludes maintenance PRs (`backport/*`, `cherry-pick/*`, dependency/version bumps, lockfile-only diffs, releases, branch-sync merges, and reverts) from KPIs and LLM calls. Feature PRs targeting `release-*` branches and AI coding agent PRs stay included.

### Pilot Gate (Rule of Thumb)

The dashboard marks a reviewer **PASS** when useful comments (`U1 + U2`) are above **50%** and wrong comments (`N2`) are below **10%**. Treat these thresholds as my personal rule of thumb from running internal and trial AI reviewers—not an industry benchmark. Judge the **weekly trend** first when deciding whether to keep, tune, or stop a reviewer.

## Privacy & Compatibility

- **Local storage:** SQLite cache (`.review-metrics/metrics.db`), HTML dashboard, CSVs, and lightweight partial Git clones stay on your machine.
- **Read-only host access:** The tool makes only read requests and never writes tokens to disk.
- **LLM payload scope:** Only unclear comments, replies, and nearby code snippets are sent to your chosen LLM. Use `--llm-engine none` to send nothing to an LLM.
- **Live-tested:** GitHub (`gh`, Git credential helper, or `GITHUB_TOKEN`) and Claude Code (`claude -p`).
- **Experimental (not yet live-tested):** GitLab (`glab` / `GITLAB_TOKEN`), Codex, Pi, OpenCode, Gemini CLI, OpenAI-compatible HTTP endpoints (DeepSeek, OpenRouter, OpenAI, Ollama), and custom shell commands.

## Cleanup & Removal

To remove scheduled sync jobs and all local data:

```bash
python3 -m scripts.schedule --work-dir ~/review-data --action remove
python3 -m scripts.sync --work-dir ~/review-data delete-all-data --confirm
```

## Companion Resources

- **Video Walkthrough (YouTube):** [Watch how to score AI code review comments in practice](https://youtu.be/W81ky_Xb7-0)
- **Free TCO Calculator:** [Estimate build vs. buy costs for AI code review](https://ai-code-review-tco-calculator.pages.dev/)
- **Author & Field Notes:** [About Agentic Guild on Substack](https://agenticguild.substack.com/about)

## Evaluation Checklist & Templates

Still deciding whether to build an internal AI code reviewer, buy a vendor tool, or run a 2–4 week pilot?

- **[AI Code Review: Build vs. Buy Evaluation Checklist (Pay-What-You-Want on Polar.sh)](https://buy.polar.sh/polar_cl_FPpS4VFux0C3vRG0QwFK7Dwbd6krJOrYw0nOz3VCurI)** — A structured evaluation pack to compare build vs. buy trade-offs, total cost, and trial exit criteria before committing your team.

## Support & License

Report bugs or request features in [GitHub Issues](https://github.com/the-agentic-guild/ai-review-usefulness/issues). Support is best-effort. Corporate VPN, proxy, custom CA, and SSO setup are outside scope.

Licensed under the [MIT License](LICENSE).
