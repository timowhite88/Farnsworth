"""
Who is in the room.

Voices come from a config file when there is one. Otherwise the roster is
built from what this machine can actually reach: every provider with a key in
the environment, any local Ollama models, and the `claude` command as a last
resort. Model ids for other providers are not hard-coded: each provider is
asked what it serves and the newest chat model is chosen, so the roster does
not go stale when a provider ships something new.
"""
from __future__ import annotations

import os
import re
import shutil
import tomllib
from pathlib import Path
from typing import Optional

from .voices import (GEMINI_BASE, GEMINI_KEYS, OPENAI_COMPATIBLE, AnthropicVoice,
                     ClaudeCodeVoice, GeminiVoice, OpenAICompatVoice, Voice, env_key)

# Anthropic first-party prices, USD per million tokens (input, output).
CLAUDE = {
    "claude-fable-5-2": (8.0, 40.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
}
NOT_CHAT = re.compile(r"embed|tts|audio|whisper|image|imagine|vision|moderat|realtime|"
                      r"transcri|dall|sora|video|search|guard|rerank|computer|instruct", re.I)
AUTO = {   # providers discovered automatically, with a pattern a chat model must match
    "openai": r"^(gpt|o\d|chatgpt)",
    "xai": r"^grok",
    "deepseek": r"^deepseek",
    "moonshot": r"^(kimi|moonshot)",
    "mistral": r"^mistral",
    "qwen": r"^qwen",
    "zai": r"^glm",
    "minimax": r"^minimax",
}
# Each lab's flagship as of December 2026, most wanted first. These are only
# preferences: a provider is always asked what it serves, a name is used only
# if it is on that list, and when none is, the newest full-size model is chosen.
# So a stale entry here costs nothing and a new release is picked up unprompted.
PREFER = {
    "openai": ["gpt-6.2-astra", "gpt-6-astra", "gpt-6.2-sol", "gpt-5.6-sol"],
    "xai": ["grok-4.7", "grok-latest", "grok-4.5"],
    "gemini": ["gemini-4-neon", "gemini-4-carbon", "gemini-4-argon", "gemini-4-hydrogen"],
    "deepseek": ["deepseek-v4-pro", "deepseek-reasoner"],
    "moonshot": ["kimi-k3.1-pro", "kimi-k3"],
    "mistral": ["mistral-large-latest", "mistral-large-4"],
    "qwen": ["qwen3.8-max", "qwen-max-latest", "qwen-max"],
}
SMALL = re.compile(r"mini|nano|lite|luna|flash|small|fast|tiny|turbo|haiku|-8b|instant", re.I)
# Providers whose current models think before answering: give the output limit
# room for that, and ask for light effort, since a turn of talk is not a proof.
REASONING = {"openai": "low", "xai": "", "deepseek": "", "moonshot": "", "qwen": "", "zai": "",
             "minimax": "", "mistral": ""}


def choose(provider: str, ids: list[str], created: Optional[dict] = None) -> str:
    """Pick one model from what a provider serves: a preferred flagship if it
    is there, else the newest that is not a small tier, else the newest."""
    for want in PREFER.get(provider, []):
        for i in ids:
            if i == want or re.fullmatch(re.escape(want) + r"[-@]\d{4}-?\d{2}-?\d{2}", i):
                return i
    created = created or {}
    ranked = sorted(ids, key=lambda i: (created.get(i, 0), i), reverse=True)
    full = [i for i in ranked if not SMALL.search(i)]
    return (full or ranked or [""])[0]


def short(model: str) -> str:
    name = model.split("/")[-1]
    name = re.sub(r"^claude-", "", name)
    return re.sub(r"[-@]\d{8}$", "", name)


async def newest_model(base_url: str, api_key: str, must_match: str, provider: str = "") -> str:
    import httpx
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        async with httpx.AsyncClient(timeout=15) as http:
            res = await http.get(f"{base_url}/models", headers=headers)
        if res.status_code >= 400:
            return ""
        models = res.json().get("data") or []
    except Exception:
        return ""
    chat = [m for m in models if re.search(must_match, m.get("id", ""), re.I)
            and not NOT_CHAT.search(m.get("id", ""))]
    return choose(provider, [m["id"] for m in chat],
                  {m["id"]: m.get("created") or 0 for m in chat})


async def newest_gemini(api_key: str) -> str:
    import httpx
    try:
        async with httpx.AsyncClient(timeout=15) as http:
            res = await http.get(f"{GEMINI_BASE}/models", headers={"x-goog-api-key": api_key},
                                 params={"pageSize": 200})
        models = res.json().get("models") or [] if res.status_code < 400 else []
    except Exception:
        return ""
    names = [m["name"].split("/")[-1] for m in models
             if "generateContent" in (m.get("supportedGenerationMethods") or [])
             and "gemini" in m["name"] and not NOT_CHAT.search(m["name"])]
    wanted = choose("gemini", names) if any(n in names for n in PREFER["gemini"]) else ""
    if wanted:
        return wanted
    names = [n for n in names if not SMALL.search(n)] or names

    def version(n: str) -> tuple:
        m = re.search(r"gemini-(\d+)(?:\.(\d+))?", n)
        return (int(m.group(1)), int(m.group(2) or 0), "preview" not in n) if m else (0, 0, False)
    return max(names, key=version) if names else ""


async def local_ollama(limit: int = 3) -> list[str]:
    import httpx
    try:
        async with httpx.AsyncClient(timeout=3) as http:
            res = await http.get("http://localhost:11434/api/tags")
        models = res.json().get("models") or []
    except Exception:
        return []
    models.sort(key=lambda m: m.get("size", 0), reverse=True)
    return [m["name"] for m in models if not NOT_CHAT.search(m["name"])][:limit]


async def discover() -> list[Voice]:
    voices: list[Voice] = []
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        for model, (usd_in, usd_out) in CLAUDE.items():
            voices.append(AnthropicVoice(name=short(model), model=model, usd_in=usd_in,
                                         usd_out=usd_out))
    for provider, pattern in AUTO.items():
        base, key_names = OPENAI_COMPATIBLE[provider]
        key = env_key(key_names)
        if not key:
            continue
        model = os.environ.get(f"COMMONS_{provider.upper()}_MODEL") or \
            await newest_model(base, key, pattern, provider)
        if model:
            voices.append(OpenAICompatVoice(name=short(model), model=model, provider=provider,
                                            base_url=base, api_key=key, headroom=4,
                                            effort=REASONING.get(provider, "")))
    gemini_key = env_key(GEMINI_KEYS)
    if gemini_key:
        model = os.environ.get("COMMONS_GEMINI_MODEL") or await newest_gemini(gemini_key)
        if model:
            voices.append(GeminiVoice(name=short(model), model=model, api_key=gemini_key))
    for model in await local_ollama():
        voices.append(OpenAICompatVoice(name=short(model), model=model, provider="ollama",
                                        base_url=OPENAI_COMPATIBLE["ollama"][0], timeout=600))
    if not voices and shutil.which("claude"):
        # No keys and no local models: fall back to the signed-in claude command.
        for model, (usd_in, usd_out) in CLAUDE.items():
            voices.append(ClaudeCodeVoice(name=short(model), model=model, usd_in=usd_in,
                                          usd_out=usd_out, timeout=300))
    return voices


def from_config(entries: list[dict]) -> list[Voice]:
    voices: list[Voice] = []
    for e in entries:
        e = dict(e)
        provider = e.pop("provider")
        model = e["model"]
        e.setdefault("name", short(model))
        if provider == "anthropic":
            usd = CLAUDE.get(model, (0.0, 0.0))
            e.setdefault("usd_in", usd[0]); e.setdefault("usd_out", usd[1])
            voices.append(AnthropicVoice(**e))
        elif provider == "claude-code":
            voices.append(ClaudeCodeVoice(**e))
        elif provider == "gemini":
            e.setdefault("api_key", env_key(GEMINI_KEYS))
            voices.append(GeminiVoice(**e))
        else:
            base, key_names = OPENAI_COMPATIBLE.get(provider, ("", ()))
            e.setdefault("base_url", base)
            key_env = e.pop("key_env", None)
            e.setdefault("api_key", os.environ.get(key_env, "") if key_env else env_key(key_names))
            if provider in REASONING:
                e.setdefault("headroom", 4)
                e.setdefault("effort", REASONING[provider])
            if not e["base_url"]:
                raise ValueError(f"voice {e['name']}: unknown provider '{provider}' needs base_url")
            voices.append(OpenAICompatVoice(provider=provider, **e))
    return voices


def load_config(path: Optional[str | Path]) -> dict:
    if not path:
        for candidate in ("commons.toml", Path.home() / ".farnsworth" / "commons.toml"):
            if Path(candidate).exists():
                path = candidate
                break
    if not path or not Path(path).exists():
        return {}
    with open(path, "rb") as f:
        return tomllib.load(f)


async def build_voices(config: dict) -> list[Voice]:
    return from_config(config["voice"]) if config.get("voice") else await discover()
