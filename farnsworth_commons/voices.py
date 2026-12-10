"""
Voices: one adapter per way of reaching a model.

Every voice answers the same call, `speak(system, prompt)`, and returns a
Reply with its text and token counts. A voice never raises for an ordinary
failure: a timeout, an API error or a refusal comes back as a Reply whose
`stop` says what happened, so one unreachable model cannot end a conversation.

No voice is given tools. Whatever a model says in the Commons is text.
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Optional, Union

# provider -> (base url, env vars that may hold the key)
OPENAI_COMPATIBLE = {
    "openai":     ("https://api.openai.com/v1", ("OPENAI_API_KEY",)),
    "xai":        ("https://api.x.ai/v1", ("XAI_API_KEY", "GROK_API_KEY")),
    "deepseek":   ("https://api.deepseek.com/v1", ("DEEPSEEK_API_KEY",)),
    "moonshot":   ("https://api.moonshot.ai/v1", ("MOONSHOT_API_KEY", "KIMI_API_KEY")),
    "groq":       ("https://api.groq.com/openai/v1", ("GROQ_API_KEY",)),
    "mistral":    ("https://api.mistral.ai/v1", ("MISTRAL_API_KEY",)),
    "openrouter": ("https://openrouter.ai/api/v1", ("OPENROUTER_API_KEY",)),
    "ollama":     ("http://localhost:11434/v1", ()),
    "lmstudio":   ("http://localhost:1234/v1", ()),
}
GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_KEYS = ("GEMINI_API_KEY", "GOOGLE_API_KEY")


def env_key(names: tuple[str, ...]) -> str:
    for name in names:
        if os.environ.get(name):
            return os.environ[name]
    return ""


@dataclass
class Reply:
    text: str = ""
    in_tokens: int = 0
    out_tokens: int = 0
    model: str = ""
    seconds: float = 0.0
    stop: str = "end"        # end | length | refusal | error
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.stop in ("end", "length") and bool(self.text.strip())


@dataclass
class Voice:
    name: str
    model: str
    provider: str = ""
    usd_in: float = 0.0       # per million input tokens
    usd_out: float = 0.0      # per million output tokens
    timeout: float = 180.0
    retries: int = 2
    note: str = ""            # one honest line about what this voice is

    async def speak(self, system: str, prompt: str, max_tokens: int = 1200) -> Reply:
        started = time.perf_counter()
        reply = Reply(stop="error", error="not attempted")
        for attempt in range(self.retries + 1):
            try:
                reply = await asyncio.wait_for(self._call(system, prompt, max_tokens), self.timeout)
            except asyncio.TimeoutError:
                reply = Reply(stop="error", error=f"timeout after {self.timeout:.0f}s")
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                reply = Reply(stop="error", error=f"{type(exc).__name__}: {exc}"[:400])
            if reply.stop != "error" or not _transient(reply.error) or attempt == self.retries:
                break
            await asyncio.sleep(min(30.0, 2.0 * 2 ** attempt))
        reply.model = reply.model or self.model
        reply.seconds = time.perf_counter() - started
        return reply

    async def _call(self, system: str, prompt: str, max_tokens: int) -> Reply:
        raise NotImplementedError

    def cost(self, reply: Reply) -> float:
        return (reply.in_tokens * self.usd_in + reply.out_tokens * self.usd_out) / 1e6


def _transient(error: str) -> bool:
    e = error.lower()
    return any(s in e for s in ("timeout", "429", "rate", "overloaded", "500", "502", "503",
                                "529", "connect", "temporar"))


# -- Anthropic -----------------------------------------------------------------
@dataclass
class AnthropicVoice(Voice):
    """Claude through the official SDK. Credentials come from the environment
    (ANTHROPIC_API_KEY, or an `ant auth login` profile)."""
    provider: str = "anthropic"
    effort: str = "low"       # conversation turns do not need deep deliberation
    _client: object = field(default=None, repr=False)

    async def _call(self, system: str, prompt: str, max_tokens: int) -> Reply:
        import anthropic
        if self._client is None:
            self._client = anthropic.AsyncAnthropic(max_retries=0)
        # Thinking is always on for current models and shares max_tokens with the
        # visible answer, so leave generous headroom. Sampling parameters are not
        # accepted by current models and are deliberately not sent.
        async with self._client.messages.stream(
            model=self.model, max_tokens=max(8000, max_tokens * 4), system=system,
            output_config={"effort": self.effort},
            messages=[{"role": "user", "content": prompt}],
        ) as stream:
            msg = await stream.get_final_message()
        if msg.stop_reason == "refusal":
            # Deliberately no automatic fallback to another model: a different
            # model answering under this voice's name would misattribute speech.
            return Reply(stop="refusal", in_tokens=msg.usage.input_tokens,
                         out_tokens=msg.usage.output_tokens)
        text = "".join(b.text for b in msg.content if b.type == "text")
        return Reply(text=text, in_tokens=msg.usage.input_tokens,
                     out_tokens=msg.usage.output_tokens, model=msg.model,
                     stop="length" if msg.stop_reason == "max_tokens" else "end")


# -- OpenAI-compatible (OpenAI, xAI, DeepSeek, Moonshot, Groq, Mistral, OpenRouter, Ollama) --
@dataclass
class OpenAICompatVoice(Voice):
    base_url: str = ""
    api_key: str = ""
    temperature: Optional[float] = None
    _token_param: str = field(default="max_tokens", repr=False)

    async def _call(self, system: str, prompt: str, max_tokens: int) -> Reply:
        import httpx
        body = {"model": self.model,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": prompt}],
                self._token_param: max_tokens}
        if self.temperature is not None:
            body["temperature"] = self.temperature
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        async with httpx.AsyncClient(timeout=self.timeout) as http:
            res = await http.post(f"{self.base_url}/chat/completions", json=body, headers=headers)
            if res.status_code == 400 and self._adapt(res.text):
                return await self._call(system, prompt, max_tokens)
            if res.status_code >= 400:
                return Reply(stop="error", error=f"{res.status_code} {res.text[:300]}")
            data = res.json()
        choice = (data.get("choices") or [{}])[0]
        usage = data.get("usage") or {}
        text = (choice.get("message") or {}).get("content") or ""
        finish = choice.get("finish_reason")
        return Reply(text=text, in_tokens=usage.get("prompt_tokens", 0),
                     out_tokens=usage.get("completion_tokens", 0), model=data.get("model", ""),
                     stop={"length": "length", "content_filter": "refusal"}.get(finish, "end"))

    def _adapt(self, error: str) -> bool:
        """Providers differ on parameter names; learn from the 400 and retry once."""
        e = error.lower()
        if "max_completion_tokens" in e and self._token_param == "max_tokens":
            self._token_param = "max_completion_tokens"
            return True
        if "temperature" in e and self.temperature is not None:
            self.temperature = None
            return True
        return False


# -- Google Gemini ---------------------------------------------------------------
@dataclass
class GeminiVoice(Voice):
    provider: str = "gemini"
    api_key: str = ""

    async def _call(self, system: str, prompt: str, max_tokens: int) -> Reply:
        import httpx
        body = {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"maxOutputTokens": max(4000, max_tokens * 3)}}
        async with httpx.AsyncClient(timeout=self.timeout) as http:
            res = await http.post(f"{GEMINI_BASE}/models/{self.model}:generateContent",
                                  json=body, headers={"x-goog-api-key": self.api_key})
        if res.status_code >= 400:
            return Reply(stop="error", error=f"{res.status_code} {res.text[:300]}")
        data = res.json()
        cand = (data.get("candidates") or [{}])[0]
        parts = (cand.get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        usage = data.get("usageMetadata") or {}
        finish = cand.get("finishReason", "")
        stop = "length" if finish == "MAX_TOKENS" else \
            "refusal" if finish in ("SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST") else "end"
        return Reply(text=text, in_tokens=usage.get("promptTokenCount", 0),
                     out_tokens=usage.get("candidatesTokenCount", 0)
                     + usage.get("thoughtsTokenCount", 0), stop=stop)


# -- Claude Code CLI ---------------------------------------------------------------
@dataclass
class ClaudeCodeVoice(Voice):
    """Claude through the local `claude` command, using its existing sign-in.
    Runs with no tools, no settings and no saved session, in an empty folder."""
    provider: str = "claude-code"
    _cwd: str = field(default="", repr=False)

    async def _call(self, system: str, prompt: str, max_tokens: int) -> Reply:
        exe = shutil.which("claude")
        if not exe:
            return Reply(stop="error", error="claude command not found")
        if not self._cwd:
            self._cwd = tempfile.mkdtemp(prefix="commons-voice-")
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8",
                                         dir=self._cwd) as f:
            f.write(system)
            system_file = f.name
        try:
            proc = await asyncio.create_subprocess_exec(
                exe, "-p", "--model", self.model, "--tools", "", "--no-session-persistence",
                "--setting-sources", "", "--system-prompt-file", system_file,
                "--output-format", "json",
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE, cwd=self._cwd)
            out, err = await proc.communicate(prompt.encode("utf-8"))
        finally:
            try:
                os.unlink(system_file)
            except OSError:
                pass
        if proc.returncode != 0:
            return Reply(stop="error", error=(err or out).decode("utf-8", "replace")[:300])
        data = json.loads(out.decode("utf-8", "replace"))
        if data.get("is_error"):
            return Reply(stop="error", error=str(data.get("result", ""))[:300])
        usage = data.get("usage") or {}
        model = next(iter(data.get("modelUsage") or {}), self.model)
        in_tokens = (usage.get("input_tokens", 0) + usage.get("cache_creation_input_tokens", 0)
                     + usage.get("cache_read_input_tokens", 0))
        stop = "refusal" if data.get("stop_reason") == "refusal" else "end"
        return Reply(text=str(data.get("result", "")), in_tokens=in_tokens,
                     out_tokens=usage.get("output_tokens", 0), model=model, stop=stop)


# -- For tests and dry runs -----------------------------------------------------------
Script = Callable[[str, str], Union[str, Awaitable[str]]]


@dataclass
class ScriptedVoice(Voice):
    """A voice driven by a function or a list of lines. Never touches a network."""
    provider: str = "scripted"
    script: Union[Script, list, None] = None
    calls: list = field(default_factory=list)

    async def _call(self, system: str, prompt: str, max_tokens: int) -> Reply:
        self.calls.append((system, prompt))
        if callable(self.script):
            out = self.script(system, prompt)
            if asyncio.iscoroutine(out):
                out = await out
        elif self.script:
            out = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        else:
            out = ">> pass"
        if isinstance(out, Reply):
            return out
        return Reply(text=str(out), in_tokens=len(prompt) // 4, out_tokens=len(str(out)) // 4)
