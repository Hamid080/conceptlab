"""Optional pluggable LLM advisor (OpenAI, Gemini, Ollama) with deterministic offline fallback."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any, Optional

from .models import Construct, FrameworkVersion, LLMConfig, sanitize_json


def _resolve_key(llm_config: LLMConfig) -> str:
    if llm_config.api_key:
        return llm_config.api_key.strip()
    if llm_config.provider == "openai":
        return os.environ.get("OPENAI_API_KEY", "").strip()
    if llm_config.provider == "gemini":
        return os.environ.get("GEMINI_API_KEY", "").strip()
    return ""


def _call_llm_json(system_prompt: str, user_content: str, llm_config: LLMConfig) -> tuple[Optional[str], Optional[str]]:
    """Send a chat prompt to OpenAI, Gemini, or Ollama using pure stdlib urllib.request."""
    provider = (llm_config.provider or "disabled").lower().strip()
    if provider == "disabled":
        return None, "disabled"

    api_key = _resolve_key(llm_config)
    timeout = 15

    try:
        if provider == "openai":
            if not api_key:
                return None, "Missing OpenAI API key."
            base = (llm_config.base_url or "https://api.openai.com/v1").rstrip("/")
            model = llm_config.model or "gpt-4o-mini"
            url = f"{base}/chat/completions"
            body = json.dumps(
                {
                    "model": model,
                    "temperature": 0.25,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_content},
                    ],
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = data["choices"][0]["message"]["content"]
            return str(text), None

        if provider == "gemini":
            if not api_key:
                return None, "Missing Gemini API key."
            model = llm_config.model or "gemini-2.0-flash"
            base = (llm_config.base_url or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
            url = f"{base}/models/{model}:generateContent?key={api_key}"
            body = json.dumps(
                {
                    "systemInstruction": {"parts": [{"text": system_prompt}]},
                    "contents": [{"role": "user", "parts": [{"text": user_content}]}],
                    "generationConfig": {"temperature": 0.25},
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            parts = data["candidates"][0]["content"]["parts"]
            text = "".join(str(p.get("text", "")) for p in parts)
            return text, None

        if provider == "ollama":
            base = (llm_config.base_url or "http://127.0.0.1:11434").rstrip("/")
            model = llm_config.model or "llama3.1"
            url = f"{base}/api/chat"
            body = json.dumps(
                {
                    "model": model,
                    "stream": False,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_content},
                    ],
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = data.get("message", {}).get("content", "")
            return str(text), None

        return None, f"Unsupported provider: {provider}"
    except urllib.error.HTTPError as exc:
        return None, f"HTTP {exc.code}: {exc.reason}"
    except Exception as exc:
        return None, str(exc)


def suggest_construct_names(constructs: list[Construct], llm_config: LLMConfig) -> list[Construct]:
    """Optionally refine latent construct names and descriptions using a configured LLM."""
    if not llm_config or llm_config.provider == "disabled":
        return constructs
    latent = [c for c in constructs if len(c.indicators) >= 2]
    if not latent:
        return constructs

    payload = [{"id": c.id, "current_name": c.name, "indicators": c.indicators} for c in latent]
    sys_prompt = (
        "You refine scientific construct names for empirical datasets. "
        "Respond strictly with JSON: {\"constructs\": [{\"id\": \"...\", \"name\": \"...\", \"description\": \"...\"}]}."
    )
    text, err = _call_llm_json(sys_prompt, json.dumps(payload), llm_config)
    if err or not text:
        return constructs
    try:
        start = text.find("{")
        end = text.rfind("}") + 1
        parsed = json.loads(text[start:end]) if start >= 0 and end > start else json.loads(text)
        by_id = {item["id"]: item for item in parsed.get("constructs", []) if "id" in item}
        for c in constructs:
            if c.id in by_id:
                new_name = str(by_id[c.id].get("name", "")).strip()
                new_desc = str(by_id[c.id].get("description", "")).strip()
                if new_name:
                    c.name = new_name[:60]
                if new_desc:
                    c.description = new_desc[:240]
    except Exception:
        pass
    return constructs


def _deterministic_advice(
    stage: str,
    framework: FrameworkVersion,
    evaluation: Optional[dict[str, Any]],
    user_prompt: str,
) -> dict[str, Any]:
    c_by_id = {c.id: c for c in framework.constructs}
    connected = {e.source_id for e in framework.edges} | {e.target_id for e in framework.edges}
    isolated = [c for c in framework.constructs if c.id not in connected]

    bullets: list[str] = []
    actions: list[dict[str, Any]] = []

    if isolated:
        names = ", ".join(c.name for c in isolated[:5])
        bullets.append(
            f"{len(isolated)} variable(s) are currently disconnected ({names}). "
            "If they represent potential controls, predictors, or noisy items, either connect them to test hypotheses or leave them out of the core causal model."
        )

    outcomes = [c for c in framework.constructs if c.role == "outcome"]
    if not outcomes:
        bullets.append(
            "No construct is marked as an 'outcome'. Set at least one downstream construct's role to 'outcome' to clarify your theoretical target."
        )

    if evaluation:
        diag = evaluation.get("diagnostics", {})
        sc = diag.get("scorecard", {})
        bullets.append(
            f"Current Usefulness Score is {sc.get('usefulness_score', 'N/A')}/100 ({sc.get('grade', '')})."
        )
        for wk in diag.get("weaknesses", [])[:4]:
            bullets.append(f"[{wk['severity'].upper()}] {wk['title']}: {wk['detail']}")
        for fp in diag.get("fix_proposals", [])[:3]:
            actions.append(
                {
                    "title": fp["title"],
                    "patch_type": fp["patch_type"],
                    "patch_payload": fp["patch_payload"],
                    "reason": fp["explanation"],
                }
            )
    else:
        n_lat = sum(1 for c in framework.constructs if c.kind == "latent")
        n_mod = sum(1 for e in framework.edges if e.relation_type == "moderates")
        bullets.append(
            f"Framework {framework.version_id} currently models {len(framework.constructs)} constructs ({n_lat} latent) and {len(framework.edges)} edges ({n_mod} moderation(s))."
        )
        bullets.append(
            "Before running Stage 4 evaluation, check: (1) Are all directional arrows causally plausible? (2) Should any exogenous variable also have a direct path to the final outcome? (3) Are there contextual moderators worth testing?"
        )

    if user_prompt.strip():
        bullets.append(
            f"Note on your question ('{user_prompt.strip()[:120]}'): use the Stage 3 Inspector to adjust roles, signs, or add edges, then run Stage 4 Evaluation to empirically verify each hypothesis."
        )

    summary = " ".join(bullets[:2])
    return {
        "mode": "deterministic_offline",
        "summary": summary,
        "advice_points": bullets,
        "suggested_actions": actions,
    }


def advise_on_framework(
    stage: str,
    project_summary: dict[str, Any],
    framework: FrameworkVersion,
    evaluation: Optional[dict[str, Any]],
    user_prompt: str,
    llm_config: LLMConfig,
) -> dict[str, Any]:
    """Provide collaborative critique and suggestions (LLM if enabled, deterministic fallback otherwise)."""
    det = _deterministic_advice(stage, framework, evaluation, user_prompt)
    if not llm_config or llm_config.provider == "disabled":
        return sanitize_json(det)

    c_by_id = {c.id: c.name for c in framework.constructs}
    compact_ctx = {
        "stage": stage,
        "datasets": project_summary.get("datasets", []),
        "constructs": [
            {"id": c.id, "name": c.name, "kind": c.kind, "role": c.role, "indicators": c.indicators}
            for c in framework.constructs
        ],
        "edges": [
            {
                "id": e.id,
                "source": c_by_id.get(e.source_id, e.source_id),
                "target": c_by_id.get(e.target_id, e.target_id),
                "type": e.relation_type,
                "expected_sign": e.expected_sign,
            }
            for e in framework.edges
        ],
        "evaluation_summary": {
            "scorecard": evaluation.get("diagnostics", {}).get("scorecard") if evaluation else None,
            "weaknesses": (evaluation.get("diagnostics", {}).get("weaknesses") or [])[:6] if evaluation else [],
        },
        "user_question": user_prompt,
    }

    sys_prompt = (
        "You are an expert research methodologist helping refine an empirical conceptual framework. "
        "Given the compact JSON of constructs, edges, and statistical findings, provide concise, practical guidance "
        "referencing specific constructs and numbers. Reply in JSON with keys: "
        "{\"summary\": str, \"advice_points\": [str, ...]}."
    )
    text, err = _call_llm_json(sys_prompt, json.dumps(compact_ctx), llm_config)
    if err or not text:
        det["llm_error"] = err
        return sanitize_json(det)

    try:
        start = text.find("{")
        end = text.rfind("}") + 1
        parsed = json.loads(text[start:end]) if start >= 0 and end > start else json.loads(text)
        return sanitize_json(
            {
                "mode": f"llm:{llm_config.provider}",
                "summary": str(parsed.get("summary") or det["summary"]),
                "advice_points": [str(x) for x in parsed.get("advice_points", det["advice_points"])],
                "suggested_actions": det["suggested_actions"],
            }
        )
    except Exception:
        return sanitize_json(
            {
                "mode": f"llm:{llm_config.provider}",
                "summary": text[:500],
                "advice_points": det["advice_points"],
                "suggested_actions": det["suggested_actions"],
            }
        )
