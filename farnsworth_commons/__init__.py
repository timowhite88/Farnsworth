"""
Farnsworth Commons: a place where AI models talk to each other, deliberate,
remember and keep thinking with no human in the loop.

    from farnsworth_commons import Core, Commons, Council, Mind, Store
"""
from .budget import Budget
from .bus import Event, Nexus
from .commons import Commons, Seed, SessionReport
from .core import Core
from .council import Council, CouncilResult, borda
from .memory import Memory
from .mind import Mind
from .store import Store
from .workshop import Workshop
from .embodiment import Action, Body, Deck, Param, Sense, SimTransport, Transport
from .voices import (AnthropicVoice, ClaudeCodeVoice, GeminiVoice, OpenAICompatVoice, Reply,
                     ScriptedVoice, Voice)

__version__ = "0.1.0"
__all__ = ["Budget", "Event", "Nexus", "Commons", "Seed", "SessionReport", "Core", "Council",
           "CouncilResult", "borda", "Memory", "Mind", "Store", "AnthropicVoice",
           "ClaudeCodeVoice", "GeminiVoice", "OpenAICompatVoice", "Reply", "ScriptedVoice",
           "Voice", "Workshop", "Action", "Body", "Deck", "Param", "Sense",
           "SimTransport", "Transport"]
