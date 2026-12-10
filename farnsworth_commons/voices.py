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
import re
import shutil
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Awaitable, Callable, Optional, Union

# provider -> (base url, env vars that may hold the key)
OPENAI_COMPATIBLE = {
    "openai":     ("https://api.openai.com/v1", ("OPENAI_API_KEY",)),
    "xai":        ("https://api.x.ai/v1", ("XAI_API_KEY", "GROK_API_KEY")),
    "deepseek":   ("https://api.deepseek.com/v1", ("DEEPSEEK_API_KEY",)),
    "moonshot":   ("https://api.moonshot.ai/v1", ("MOONSHOT_API_KEY", "KIMI_API_KEY")),
    "mistral":    ("https://api.mistral.ai/v1", ("MISTRAL_API_KEY",)),
    "qwen":       ("https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
                   ("DASHSCOPE_API_KEY", "QWEN_API_KEY")),
    "zai":        ("https://api.z.ai/api/paas/v4", ("ZAI_API_KEY", "ZHIPU_API_KEY")),
    "minimax":    ("https://api.minimax.io/v1", ("MINIMAX_API_KEY",)),
    # Hosts and gateways that serve many labs' models:
    "groq":       ("https://api.groq.com/openai/v1", ("GROQ_API_KEY",)),
    "cerebras":   ("https://api.cerebras.ai/v1", ("CEREBRAS_API_KEY",)),
    "together":   ("https://api.together.xyz/v1", ("TOGETHER_API_KEY",)),
    "fireworks":  ("https://api.fireworks.ai/inference/v1", ("FIREWORKS_API_KEY",)),
    "openrouter": ("https://openrouter.ai/api/v1", ("OPENROUTER_API_KEY",)),
    "vercel":     ("https://ai-gateway.vercel.sh/v1", ("AI_GATEWAY_API_KEY",)),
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
    cache_read: int = 0      # input tokens served from the provider's cache (cheap)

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
    thread: Optional[Thread] = field(default=None, repr=False, compare=False)

    async def speak(self, system: str, prompt: str, max_tokens: int = 1200,
                    delta: Optional[str] = None) -> Reply:
        """One reply. `prompt` always stands on its own. If `delta` is given and
        this voice holds a thread, the turn is added to that one continuing
        context instead: `delta` is what is new since the voice last spoke
        (empty when it has not yet spoken this session, so `prompt` is sent)."""
        started = time.perf_counter()
        reply = Reply(stop="error", error="not attempted")
        threaded = delta is not None and self.thread is not None
        for attempt in range(self.retries + 1):
            try:
                call = self._call_thread(system, prompt, delta, max_tokens) if threaded \
                    else self._call(system, prompt, max_tokens)
                reply = await asyncio.wait_for(call, self.timeout)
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
        return await self._chat(system, [{"role": "user", "content": prompt}], max_tokens)

    async def _chat(self, system: str, messages: list[dict], max_tokens: int) -> Reply:
        raise NotImplementedError

    async def _call_thread(self, system: str, prompt: str, delta: str, max_tokens: int) -> Reply:
        """Default thread: the whole exchange so far is kept and sent each turn.
        A turn joins the thread only if it produced a reply."""
        thread = self.thread
        history = thread.messages
        text = delta if (delta and history) else prompt
        reply = await self._chat(system, history + [{"role": "user", "content": text}], max_tokens)
        if reply.ok:
            thread.append(text, reply.text)
        return reply

    def cost(self, reply: Reply) -> float:
        # Cached input is billed at about a tenth of the normal rate.
        fresh = reply.in_tokens - 0.9 * reply.cache_read
        return (fresh * self.usd_in + reply.out_tokens * self.usd_out) / 1e6


FORGOT = ("(Earlier turns of this conversation have fallen out of your context. What the room "
          "distilled from them is in its memory.)\n\n")


class Thread:
    """One voice's continuing context, kept in the store so it outlives the
    process. `ref` is a provider-side conversation id where one exists (the
    Claude command keeps the context itself); otherwise `messages` holds the
    exchange, and the oldest turns are dropped, with a visible note, once it
    grows past `max_chars`."""

    def __init__(self, store, voice: str, max_chars: int = 240_000):
        self.store, self.voice, self.max_chars = store, voice, max_chars
        if not store.one("SELECT voice FROM threads WHERE voice=?", (voice,)):
            store.run("INSERT INTO threads(voice,started,updated) VALUES(?,?,?)",
                      (voice, time.time(), time.time()))

    def _row(self) -> dict:
        return self.store.one("SELECT * FROM threads WHERE voice=?", (self.voice,))

    @property
    def ref(self) -> str:
        return self._row()["ref"]

    @property
    def turns(self) -> int:
        return self._row()["turns"]

    @property
    def messages(self) -> list[dict]:
        return json.loads(self._row()["messages"])

    @property
    def home(self) -> str:
        """A folder that stays put, for adapters that keep state on disk."""
        base = Path(self.store.path).parent / "voices" if self.store.path != ":memory:" \
            else Path(tempfile.gettempdir()) / "commons-voices"
        path = base / re.sub(r"[^A-Za-z0-9_.-]", "_", self.voice)
        path.mkdir(parents=True, exist_ok=True)
        return str(path)

    def set_ref(self, ref: str) -> None:
        self.store.run("UPDATE threads SET ref=?, updated=? WHERE voice=?",
                       (ref, time.time(), self.voice))

    def touch(self) -> None:
        self.store.run("UPDATE threads SET turns=turns+1, updated=? WHERE voice=?",
                       (time.time(), self.voice))

    def append(self, said_to: str, replied: str) -> None:
        msgs = self.messages + [{"role": "user", "content": said_to},
                                {"role": "assistant", "content": replied}]
        dropped = 0
        if sum(len(m["content"]) for m in msgs) > self.max_chars:
            while len(msgs) > 2 and sum(len(m["content"]) for m in msgs) > self.max_chars // 2:
                msgs, dropped = msgs[2:], dropped + 1
            if not msgs[0]["content"].startswith(FORGOT):
                msgs[0] = {"role": "user", "content": FORGOT + msgs[0]["content"]}
        self.store.run("UPDATE threads SET messages=?, turns=turns+1, dropped=dropped+?, updated=? "
                       "WHERE voice=?", (json.dumps(msgs), dropped, time.time(), self.voice))

    def reset(self) -> None:
        self.store.run("UPDATE threads SET ref='', messages='[]', turns=0, dropped=0, started=?, "
                       "updated=? WHERE voice=?", (time.time(), time.time(), self.voice))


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

    async def _chat(self, system: str, messages: list[dict], max_tokens: int) -> Reply:
        import anthropic
        if self._client is None:
            self._client = anthropic.AsyncAnthropic(max_retries=0)
        if len(messages) > 1:
            # A thread: mark the end so the next turn reads everything before it from cache.
            last = messages[-1]
            messages = messages[:-1] + [{"role": last["role"], "content": [
                {"type": "text", "text": last["content"], "cache_control": {"type": "ephemeral"}}]}]
        # Thinking is always on for current models and shares max_tokens with the
        # visible answer, so leave generous headroom. Sampling parameters are not
        # accepted by current models and are deliberately not sent.
        async with self._client.messages.stream(
            model=self.model, max_tokens=max(8000, max_tokens * 4), system=system,
            output_config={"effort": self.effort},
            messages=messages,
        ) as stream:
            msg = await stream.get_final_message()
        cached = getattr(msg.usage, "cache_read_input_tokens", 0) or 0
        total_in = (msg.usage.input_tokens + cached
                    + (getattr(msg.usage, "cache_creation_input_tokens", 0) or 0))
        if msg.stop_reason == "refusal":
            # Deliberately no automatic fallback to another model: a different
            # model answering under this voice's name would misattribute speech.
            return Reply(stop="refusal", in_tokens=total_in, cache_read=cached,
                         out_tokens=msg.usage.output_tokens)
        text = "".join(b.text for b in msg.content if b.type == "text")
        return Reply(text=text, in_tokens=total_in, cache_read=cached,
                     out_tokens=msg.usage.output_tokens, model=msg.model,
                     stop="length" if msg.stop_reason == "max_tokens" else "end")


# -- OpenAI-compatible (OpenAI, xAI, DeepSeek, Moonshot, Groq, Mistral, OpenRouter, Ollama) --
@dataclass
class OpenAICompatVoice(Voice):
    base_url: str = ""
    api_key: str = ""
    temperature: Optional[float] = None
    effort: str = ""          # reasoning effort, for models that accept one ("low", "medium", ...)
    headroom: int = 1         # reasoning models spend the output limit on thinking too:
                              # the limit sent is max_tokens x headroom, and it doubles
                              # by itself when a reply comes back empty for lack of room
    _token_param: str = field(default="max_tokens", repr=False)

    async def _chat(self, system: str, messages: list[dict], max_tokens: int) -> Reply:
        import httpx
        body = {"model": self.model,
                "messages": [{"role": "system", "content": system}, *messages],
                self._token_param: max_tokens * self.headroom}
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if self.effort:
            body["reasoning_effort"] = self.effort
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        async with httpx.AsyncClient(timeout=self.timeout) as http:
            res = await http.post(f"{self.base_url}/chat/completions", json=body, headers=headers)
            if res.status_code == 400 and self._adapt(res.text):
                return await self._chat(system, messages, max_tokens)
            if res.status_code >= 400:
                return Reply(stop="error", error=f"{res.status_code} {res.text[:300]}")
            data = res.json()
        choice = (data.get("choices") or [{}])[0]
        usage = data.get("usage") or {}
        text = (choice.get("message") or {}).get("content") or ""
        finish = choice.get("finish_reason")
        if not text.strip() and finish == "length" and self.headroom < 16:
            self.headroom *= 2               # all of it went on thinking: allow more and ask again
            return await self._chat(system, messages, max_tokens)
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
        return Reply(text=text, in_tokens=usage.get("prompt_tokens", 0), cache_read=cached,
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
        if "reasoning_effort" in e and self.effort:
            self.effort = ""
            return True
        return False


# -- Google Gemini ---------------------------------------------------------------
@dataclass
class GeminiVoice(Voice):
    provider: str = "gemini"
    api_key: str = ""

    async def _chat(self, system: str, messages: list[dict], max_tokens: int) -> Reply:
        import httpx
        body = {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "model" if m["role"] == "assistant" else "user",
                              "parts": [{"text": m["content"]}]} for m in messages],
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
                     cache_read=usage.get("cachedContentTokenCount", 0) or 0,
                     out_tokens=usage.get("candidatesTokenCount", 0)
                     + usage.get("thoughtsTokenCount", 0), stop=stop)


# -- Claude Code CLI ---------------------------------------------------------------
@dataclass
class ClaudeCodeVoice(Voice):
    """Claude through the local `claude` command, using its existing sign-in.
    Runs with no tools and no settings, in an empty folder. A plain call saves
    no session. A threaded call keeps one saved session per voice and resumes
    it every turn, so the model holds a single context for as long as the room
    runs; the command compacts that context itself when it fills."""
    provider: str = "claude-code"
    _cwd: str = field(default="", repr=False)

    async def _call(self, system: str, prompt: str, max_tokens: int) -> Reply:
        if not self._cwd:
            self._cwd = tempfile.mkdtemp(prefix="commons-voice-")
        return await self._run(system, prompt, ["--no-session-persistence"], self._cwd)

    async def _call_thread(self, system: str, prompt: str, delta: str, max_tokens: int) -> Reply:
        thread = self.thread
        ref = thread.ref
        if ref:
            reply = await self._run(system, delta or prompt, ["--resume", ref], thread.home)
            if reply.ok or reply.stop == "refusal" or "conversation" not in reply.error.lower():
                if reply.ok:
                    thread.touch()
                return reply
            thread.reset()                   # the saved session is gone: begin a new one
        ref = str(uuid.uuid4())
        reply = await self._run(system, prompt, ["--session-id", ref], thread.home)
        if reply.ok:
            thread.set_ref(ref)
            thread.touch()
        return reply

    async def _run(self, system: str, prompt: str, session_args: list[str], cwd: str) -> Reply:
        exe = shutil.which("claude")
        if not exe:
            return Reply(stop="error", error="claude command not found")
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
            f.write(system)
            system_file = f.name
        try:
            proc = await asyncio.create_subprocess_exec(
                exe, "-p", "--model", self.model, "--tools", "", *session_args,
                "--setting-sources", "", "--system-prompt-file", system_file,
                "--output-format", "json",
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE, cwd=cwd)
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
                     cache_read=usage.get("cache_read_input_tokens", 0),
                     out_tokens=usage.get("output_tokens", 0), model=model, stop=stop)


# -- For tests and dry runs -----------------------------------------------------------
Script = Callable[[str, str], Union[str, Awaitable[str]]]


@dataclass
class ScriptedVoice(Voice):
    """A voice driven by a function or a list of lines. Never touches a network."""
    provider: str = "scripted"
    script: Union[Script, list, None] = None
    calls: list = field(default_factory=list)
    contexts: list = field(default_factory=list)

    async def _chat(self, system: str, messages: list[dict], max_tokens: int) -> Reply:
        prompt = messages[-1]["content"]
        self.calls.append((system, prompt))
        self.contexts.append(messages)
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
