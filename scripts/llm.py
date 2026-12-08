"""Pluggable cheap-LLM classifier engine with quote verification and caching.

Supported engines:
- claude        : `claude -p --model <model> --tools "" --no-session-persistence --output-format text`
- codex         : `codex exec --ephemeral --skip-git-repo-check --sandbox read-only -m <model> -o <tmp> -`
- pi            : `pi -p --no-session --no-tools --no-extensions --no-skills --no-mcp --no-context-files --thinking off`
- opencode      : `opencode run -m <model>`
- gemini        : `gemini -p "" -m <model> -o text`
- openai_compat : Direct stdlib HTTP POST to OpenAI-compatible `/chat/completions`
                  (DeepSeek, OpenRouter, OpenAI, Groq, Ollama/vLLM, corporate LiteLLM)
- custom        : User shell command (`<LLM_CMD>`) reading prompt from stdin and printing JSON
- none          : Rules-only mode (no LLM calls)
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import tempfile
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .detect_env import find_executable
from .storage import MetricsStore

PROMPT_VERSION = "v1"

VALID_REPLY_ANSWERS = {"confirms", "rejects", "says_fixed", "confirms_and_fixed", "neutral"}
VALID_DIFF_ANSWERS = {"addressed", "partly", "not"}

# Strips common markdown tokens, emoji/symbols, and collapses whitespace for quote checks.
_MD_RE = re.compile(r"[`*_~>#\[\]()]")
_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0000FE00-\U0000FE0F"
    "\U0000200D"
    "]+",
    flags=re.UNICODE,
)
_WS_RE = re.compile(r"\s+")


def normalize_for_quote_check(text: str) -> str:
    """Normalize whitespace, markdown, and emoji before verifying a quote."""
    if not text:
        return ""
    cleaned = _EMOJI_RE.sub(" ", text)
    cleaned = _MD_RE.sub(" ", cleaned)
    cleaned = _WS_RE.sub(" ", cleaned).strip().lower()
    return cleaned


def verify_quote_in_source(quote: str, source: str) -> bool:
    """Return True iff `quote` is non-empty and appears in `source` after normalization."""
    nq = normalize_for_quote_check(quote)
    if len(nq) < 2:
        return False
    ns = normalize_for_quote_check(source)
    return nq in ns


def extract_json_object(raw: str) -> Any:
    """Parse JSON from raw model stdout, tolerating markdown fences or surrounding text."""
    text = raw.strip()
    if not text:
        raise ValueError("Empty LLM response")
    # Strip markdown code fences if present
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Fallback: find outermost [...] or {...}
    for opener, closer in (("[", "]"), ("{", "}")):
        start = text.find(opener)
        end = text.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError(f"Could not parse JSON from LLM output: {raw[:200]}")


def build_reply_batch_prompt(items: Sequence[Dict[str, Any]]) -> str:
    payload = [
        {
            "id": it["id"],
            "comment": it["comment"],
            "replies": it["replies"],
        }
        for it in items
    ]
    return (
        "Classify each code-review author reply. Return ONLY a JSON array of objects with keys: "
        '"id", "answer", "quote".\n'
        'Valid "answer" values: "confirms", "rejects", "says_fixed", "confirms_and_fixed", "neutral".\n'
        'Rules: "quote" MUST be a verbatim substring copied from one of the author replies. '
        "Do not paraphrase the quote. If unsure, use \"neutral\" and copy a short verbatim substring.\n"
        f"Input:\n{json.dumps(payload, ensure_ascii=False)}"
    )


def build_diff_batch_prompt(items: Sequence[Dict[str, Any]]) -> str:
    payload = [
        {
            "id": it["id"],
            "comment": it["comment"],
            "diff_snippet": it["diff_snippet"],
        }
        for it in items
    ]
    return (
        "Check whether the nearby code diff addresses each review comment. Return ONLY a JSON array "
        'of objects with keys: "id", "answer", "quote".\n'
        'Valid "answer" values: "addressed", "partly", "not".\n'
        'Rules: "quote" MUST be a verbatim changed line copied from diff_snippet. '
        "Do not invent lines.\n"
        f"Input:\n{json.dumps(payload, ensure_ascii=False)}"
    )


def estimate_llm_cost(num_reply_items: int, num_diff_items: int, batch_size: int = 10) -> Dict[str, Any]:
    total_items = num_reply_items + num_diff_items
    if total_items == 0:
        return {
            "items": 0,
            "reply_items": 0,
            "diff_items": 0,
            "batches": 0,
            "est_input_tokens": 0,
            "est_output_tokens": 0,
            "est_usd_reference": 0.0,
        }
    batches = (num_reply_items + batch_size - 1) // batch_size + (num_diff_items + batch_size - 1) // batch_size
    est_in = num_reply_items * 220 + num_diff_items * 450
    est_out = total_items * 45
    # Rough cheap-model reference ($0.25/M in, $1.25/M out)
    est_usd = round((est_in * 0.25 + est_out * 1.25) / 1_000_000, 4)
    return {
        "items": total_items,
        "reply_items": num_reply_items,
        "diff_items": num_diff_items,
        "batches": batches,
        "est_input_tokens": est_in,
        "est_output_tokens": est_out,
        "est_usd_reference": est_usd,
    }


class LLMRunner:
    """Executes cheap-LLM classification calls via the configured engine."""

    def __init__(self, llm_cfg: Dict[str, Any]) -> None:
        self.cfg = llm_cfg
        self.engine = (llm_cfg.get("engine") or "none").strip().lower()
        self.model = (llm_cfg.get("model") or "").strip()
        self.provider = (llm_cfg.get("provider") or "").strip()
        self.base_url = (llm_cfg.get("base_url") or "").strip().rstrip("/")
        self.api_key_env = (llm_cfg.get("api_key_env") or "").strip()
        self.custom_cmd = (llm_cfg.get("custom_cmd") or "").strip()
        self.batch_size = max(1, int(llm_cfg.get("batch_size") or 10))
        self.prompt_version = llm_cfg.get("prompt_version") or PROMPT_VERSION

    @property
    def enabled(self) -> bool:
        return self.engine not in ("", "none")

    @property
    def cache_model_id(self) -> str:
        parts = [p for p in (self.engine, self.provider, self.model) if p]
        return ":".join(parts) or "default"

    def call_raw(self, prompt: str, timeout: int = 90) -> str:
        if not self.enabled:
            raise RuntimeError("LLM engine is disabled")

        if self.engine == "claude":
            exe = find_executable("claude")
            if not exe:
                raise RuntimeError("claude CLI not found")
            cmd = [
                exe,
                "-p",
                "--tools",
                "",
                "--no-session-persistence",
                "--output-format",
                "text",
            ]
            if self.model:
                cmd.extend(["--model", self.model])
            return self._run_subprocess(cmd, prompt, timeout)

        if self.engine == "codex":
            exe = find_executable("codex")
            if not exe:
                raise RuntimeError("codex CLI not found")
            with tempfile.NamedTemporaryFile(prefix="codex_out_", suffix=".txt", delete=False) as tf:
                out_path = tf.name
            try:
                cmd = [
                    exe,
                    "exec",
                    "--ephemeral",
                    "--skip-git-repo-check",
                    "--sandbox",
                    "read-only",
                    "-o",
                    out_path,
                ]
                if self.model:
                    cmd.extend(["-m", self.model])
                cmd.append("-")
                self._run_subprocess(cmd, prompt, timeout)
                with open(out_path, "r", encoding="utf-8") as f:
                    return f.read().strip()
            finally:
                if os.path.exists(out_path):
                    os.unlink(out_path)

        if self.engine == "pi":
            exe = find_executable("pi")
            if not exe:
                raise RuntimeError("pi CLI not found")
            cmd = [
                exe,
                "-p",
                "--no-session",
                "--no-tools",
                "--no-extensions",
                "--no-skills",
                "--no-mcp",
                "--no-context-files",
                "--thinking",
                "off",
            ]
            if self.provider:
                cmd.extend(["--provider", self.provider])
            if self.model:
                cmd.extend(["--model", self.model])
            cmd.append(prompt)
            return self._run_subprocess(cmd, None, timeout)

        if self.engine == "opencode":
            exe = find_executable("opencode")
            if not exe:
                raise RuntimeError("opencode CLI not found")
            cmd = [exe, "run"]
            if self.model:
                cmd.extend(["-m", self.model])
            cmd.append(prompt)
            return self._run_subprocess(cmd, None, timeout)

        if self.engine == "gemini":
            exe = find_executable("gemini")
            if not exe:
                raise RuntimeError("gemini CLI not found")
            cmd = [exe, "-p", "", "-o", "text"]
            if self.model:
                cmd.extend(["-m", self.model])
            return self._run_subprocess(cmd, prompt, timeout)

        if self.engine == "openai_compat":
            return self._call_openai_compat(prompt, timeout)

        if self.engine == "custom":
            if not self.custom_cmd:
                raise RuntimeError("custom_cmd is empty")
            cmd = shlex.split(self.custom_cmd)
            return self._run_subprocess(cmd, prompt, timeout)

        raise RuntimeError(f"Unsupported LLM engine: {self.engine}")

    def _run_subprocess(self, cmd: List[str], stdin_text: Optional[str], timeout: int) -> str:
        proc = subprocess.run(
            cmd,
            input=stdin_text,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"LLM command failed (exit {proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()[:200]}"
            )
        return proc.stdout.strip()

    def _call_openai_compat(self, prompt: str, timeout: int) -> str:
        base_url = self.base_url
        api_key_env = self.api_key_env
        model = self.model

        if self.provider == "deepseek":
            base_url = base_url or "https://api.deepseek.com/v1"
            api_key_env = api_key_env or "DEEPSEEK_API_KEY"
            model = model or "deepseek-chat"
        elif self.provider == "openrouter":
            base_url = base_url or "https://openrouter.ai/api/v1"
            api_key_env = api_key_env or "OPENROUTER_API_KEY"
        elif self.provider == "ollama":
            base_url = base_url or "http://localhost:11434/v1"
        elif not base_url:
            base_url = "https://api.openai.com/v1"
            api_key_env = api_key_env or "OPENAI_API_KEY"
            model = model or "gpt-5-mini"

        api_key = os.environ.get(api_key_env, "") if api_key_env else ""
        if self.provider != "ollama" and api_key_env and not api_key:
            raise RuntimeError(f"Environment variable {api_key_env} is not set")

        url = f"{base_url}/chat/completions"
        body = json.dumps(
            {
                "model": model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": "Return strict JSON only."},
                    {"role": "user", "content": prompt},
                ],
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"HTTP {exc.code} from {url}: {err_body}") from exc
        return data["choices"][0]["message"]["content"]

    def preflight(self) -> Tuple[bool, str]:
        """Run a minimal test call before sync to verify auth, model ID, and JSON output."""
        if not self.enabled:
            return True, "LLM disabled (rules-only mode)"
        try:
            raw = self.call_raw('Reply with exact JSON: {"ok": true}', timeout=30)
            parsed = extract_json_object(raw)
            if isinstance(parsed, dict) and parsed.get("ok") is True:
                return True, f"Preflight OK ({self.cache_model_id})"
            return False, f"Unexpected preflight payload: {raw[:120]}"
        except Exception as exc:
            return False, f"Preflight failed ({self.cache_model_id}): {exc}"

    def classify_replies_batch(
        self,
        items: Sequence[Dict[str, Any]],
        store: Optional[MetricsStore] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Classify author replies in batches with caching and quote verification."""
        return self._classify_batch(
            task_type="reply",
            items=items,
            valid_answers=VALID_REPLY_ANSWERS,
            prompt_builder=build_reply_batch_prompt,
            source_getter=lambda it: "\n".join(it.get("replies") or []),
            store=store,
        )

    def classify_diffs_batch(
        self,
        items: Sequence[Dict[str, Any]],
        store: Optional[MetricsStore] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Classify nearby diffs in batches with caching and quote verification."""
        return self._classify_batch(
            task_type="diff",
            items=items,
            valid_answers=VALID_DIFF_ANSWERS,
            prompt_builder=build_diff_batch_prompt,
            source_getter=lambda it: it.get("diff_snippet") or "",
            store=store,
        )

    def _classify_batch(
        self,
        task_type: str,
        items: Sequence[Dict[str, Any]],
        valid_answers: set,
        prompt_builder: Any,
        source_getter: Any,
        store: Optional[MetricsStore],
    ) -> Dict[str, Dict[str, Any]]:
        results: Dict[str, Dict[str, Any]] = {}
        pending: List[Dict[str, Any]] = []

        for it in items:
            payload = {k: v for k, v in it.items() if k != "id"}
            if store is not None:
                cached = store.get_llm_cache(task_type, payload, self.cache_model_id, self.prompt_version)
                if cached is not None:
                    results[it["id"]] = {
                        "answer": cached["answer"],
                        "quote": cached["quote"],
                        "verified": cached["verified"],
                        "cached": True,
                    }
                    continue
            pending.append(it)

        if not pending or not self.enabled:
            return results

        for i in range(0, len(pending), self.batch_size):
            chunk = pending[i : i + self.batch_size]
            prompt = prompt_builder(chunk)
            try:
                raw = self.call_raw(prompt)
                parsed = extract_json_object(raw)
                if isinstance(parsed, dict):
                    parsed = [parsed]
                if not isinstance(parsed, list):
                    for it in chunk:
                        results[it["id"]] = {"answer": "error", "quote": "", "verified": False, "cached": False, "error": True}
                    continue
            except Exception as exc:
                for it in chunk:
                    results[it["id"]] = {
                        "answer": "error",
                        "quote": "",
                        "verified": False,
                        "cached": False,
                        "error": True,
                        "error_message": f"{type(exc).__name__}: {exc}",
                    }
                continue

            by_id = {str(obj.get("id")): obj for obj in parsed if isinstance(obj, dict) and "id" in obj}
            for it in chunk:
                obj = by_id.get(str(it["id"]))
                if not obj:
                    results[it["id"]] = {"answer": "error", "quote": "", "verified": False, "cached": False, "error": True}
                    continue
                answer = str(obj.get("answer") or "").strip().lower()
                quote = str(obj.get("quote") or "").strip()
                verified = (
                    answer in valid_answers
                    and verify_quote_in_source(quote, source_getter(it))
                )
                results[it["id"]] = {
                    "answer": answer if verified else "invalid",
                    "quote": quote,
                    "verified": verified,
                    "cached": False,
                    "error": False,
                }
                # Only cache verified LLM verdicts; never permanently cache unverified/failed items.
                if store is not None and verified:
                    payload = {k: v for k, v in it.items() if k != "id"}
                    store.put_llm_cache(
                        task_type,
                        payload,
                        self.cache_model_id,
                        self.prompt_version,
                        answer,
                        quote,
                        True,
                    )
        return results
