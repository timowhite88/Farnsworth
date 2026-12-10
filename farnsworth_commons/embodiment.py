"""
Embodiment: giving the room a body.

A body is a machine the models in the room can sense through and act with: a
rover, an arm, a drone, a simulator. Nothing about a particular robot is
built in. A body is declared in configuration as

  - a transport: how to reach it (ROS 2 through rosbridge, MQTT, plain HTTP,
    the built-in simulator, or any class you name), and
  - senses and actions: named readings and named, bounded commands, each
    mapped onto a topic, service, action or endpoint of that transport.

So an existing platform is integrated by describing it, not by writing code,
and a platform with its own protocol is integrated by writing one small
Transport class.

What the models can do is only what is declared. Every action has typed,
range-checked parameters; anything outside the declared range is refused, not
clamped, and the model is told why. An action proposed by one model runs only
with the consent the operator chose for that body: a second model, the
operator, or (for simulators) nobody. Timed motion always ends with the
action's stop message, even if the harness fails mid-way. Any participant can
halt a body at once, and a halted body stays halted until a person clears it.
Every proposal, refusal and result is written to the `actions` table.

Models answer in seconds, not milliseconds. This layer is for deliberate,
bounded commands ("drive forward at 0.2 m/s for two seconds", "go to the
dock"). Balance, collision avoidance and anything else that must be fast
belong in the robot's own controller, underneath what is declared here.
"""
from __future__ import annotations

import asyncio
import importlib
import json
import math
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from .store import Store


# -- transports --------------------------------------------------------------------
class Transport:
    """How to reach one machine. Subclass this to support a new platform.

    `target` is whatever names a channel on the platform (a ROS topic, an MQTT
    topic, a URL path); `type` is the platform's message type where it has one.
    """

    def __init__(self, **options: Any):
        self.options = options

    async def connect(self) -> None: ...
    async def close(self) -> None: ...

    async def send(self, target: str, payload: dict, type: str = "") -> None:
        """Send one message; do not wait for an answer."""
        raise NotImplementedError

    async def call(self, target: str, payload: dict, type: str = "", kind: str = "service",
                   timeout: float = 30.0) -> dict:
        """Ask for something and wait for the answer (a service, a long-running action)."""
        raise NotImplementedError

    async def read(self, target: str, type: str = "") -> Optional[dict]:
        """The most recent value on a channel, or None if nothing has arrived."""
        raise NotImplementedError


class SimTransport(Transport):
    """A small flat world with one two-wheeled robot in it. No hardware, no
    network: for trying a setup and for tests. Channels: send `cmd_vel`
    ({linear: {x}, angular: {z}}), read `odom` and `bumper`, call `reset`."""

    def __init__(self, **options: Any):
        super().__init__(**options)
        self.size = float(options.get("size", 5.0))        # the room is size x size metres
        self.dt = float(options.get("dt", 0.1))
        self.x = self.y = self.size / 2
        self.heading = 0.0
        self.bumped = False
        self.sent: list[tuple[str, dict]] = []

    async def send(self, target: str, payload: dict, type: str = "") -> None:
        self.sent.append((target, payload))
        if target != "cmd_vel":
            return
        v = float((payload.get("linear") or {}).get("x", 0.0))
        w = float((payload.get("angular") or {}).get("z", 0.0))
        self.heading = (self.heading + w * self.dt + math.pi) % (2 * math.pi) - math.pi
        nx = self.x + v * math.cos(self.heading) * self.dt
        ny = self.y + v * math.sin(self.heading) * self.dt
        self.bumped = not (0 <= nx <= self.size and 0 <= ny <= self.size)
        if not self.bumped:
            self.x, self.y = nx, ny

    async def call(self, target, payload, type="", kind="service", timeout=30.0) -> dict:
        if target == "reset":
            self.x = self.y = self.size / 2
            self.heading, self.bumped = 0.0, False
            return {"ok": True}
        return {"ok": False, "error": f"the simulator has no '{target}'"}

    async def read(self, target: str, type: str = "") -> Optional[dict]:
        if target == "odom":
            return {"x": round(self.x, 3), "y": round(self.y, 3),
                    "heading_deg": round(math.degrees(self.heading), 1)}
        if target == "bumper":
            return {"pressed": self.bumped}
        return None


class HttpTransport(Transport):
    """A machine with a web API. Options: `url` (base), optional `headers`.
    send and call POST JSON to url/target; read GETs url/target."""

    async def _request(self, method: str, target: str, payload: Optional[dict], timeout: float):
        import httpx
        url = f"{str(self.options['url']).rstrip('/')}/{target.lstrip('/')}"
        async with httpx.AsyncClient(timeout=timeout, headers=self.options.get("headers")) as http:
            res = await http.request(method, url, json=payload)
        res.raise_for_status()
        try:
            data = res.json()
        except ValueError:
            data = {"text": res.text[:2000]}
        return data if isinstance(data, dict) else {"value": data}

    async def send(self, target, payload, type="") -> None:
        await self._request("POST", target, payload, 10.0)

    async def call(self, target, payload, type="", kind="service", timeout=30.0) -> dict:
        return await self._request("POST", target, payload, timeout)

    async def read(self, target, type="") -> Optional[dict]:
        return await self._request("GET", target, None, 10.0)


class RosBridgeTransport(Transport):
    """ROS 2 (or ROS 1) through rosbridge's websocket protocol, so no ROS
    install is needed on this machine: run `rosbridge_server` on the robot and
    give its address as `url` (ws://robot:9090). Topics are published and
    subscribed, services called, and actions sent as goals. Needs the
    `websockets` package."""

    def __init__(self, **options: Any):
        super().__init__(**options)
        self._ws = None
        self._reader: Optional[asyncio.Task] = None
        self._latest: dict[str, dict] = {}
        self._waiting: dict[str, asyncio.Future] = {}
        self._advertised: set[str] = set()
        self._subscribed: set[str] = set()
        self._n = 0

    async def connect(self) -> None:
        if self._ws is not None:
            return
        try:
            import websockets
        except ImportError as exc:
            raise RuntimeError("the ros2 transport needs `pip install websockets`") from exc
        self._ws = await websockets.connect(self.options["url"], max_size=None)
        self._reader = asyncio.create_task(self._listen())

    async def _listen(self) -> None:
        async for raw in self._ws:
            try:
                msg = json.loads(raw)
            except ValueError:
                continue
            op = msg.get("op")
            if op == "publish":
                self._latest[msg.get("topic", "")] = msg.get("msg") or {}
            elif op in ("service_response", "action_result"):
                future = self._waiting.pop(msg.get("id", ""), None)
                if future and not future.done():
                    future.set_result(msg)

    async def close(self) -> None:
        if self._reader:
            self._reader.cancel()
        if self._ws is not None:
            await self._ws.close()
        self._ws = self._reader = None
        self._advertised.clear()
        self._subscribed.clear()

    async def _tell(self, message: dict) -> None:
        await self.connect()
        await self._ws.send(json.dumps(message))

    async def send(self, target, payload, type="") -> None:
        if target not in self._advertised:
            await self._tell({"op": "advertise", "topic": target, "type": type})
            self._advertised.add(target)
        await self._tell({"op": "publish", "topic": target, "msg": payload})

    async def call(self, target, payload, type="", kind="service", timeout=30.0) -> dict:
        self._n += 1
        call_id = f"commons-{self._n}"
        future = asyncio.get_running_loop().create_future()
        self._waiting[call_id] = future
        if kind == "action":
            await self._tell({"op": "send_action_goal", "id": call_id, "action": target,
                              "action_type": type, "args": payload, "feedback": False})
        else:
            await self._tell({"op": "call_service", "id": call_id, "service": target,
                              "type": type, "args": payload})
        try:
            msg = await asyncio.wait_for(future, timeout)
        except asyncio.TimeoutError:
            self._waiting.pop(call_id, None)
            if kind == "action":
                await self._tell({"op": "cancel_action_goal", "id": call_id, "action": target})
            return {"ok": False, "error": f"no answer within {timeout:.0f}s"}
        return {"ok": bool(msg.get("result", True)), **(msg.get("values") or {})}

    async def read(self, target, type="") -> Optional[dict]:
        if target not in self._subscribed:
            await self._tell({"op": "subscribe", "topic": target, "type": type,
                              "throttle_rate": 200, "queue_length": 1})
            self._subscribed.add(target)
            for _ in range(20):                    # give the first message up to two seconds
                if target in self._latest:
                    break
                await asyncio.sleep(0.1)
        return self._latest.get(target)


class MqttTransport(Transport):
    """Any machine that speaks MQTT with JSON payloads. Options: `host`,
    optional `port`, `username`, `password_env`. Needs the `paho-mqtt` package.
    MQTT has no request and reply, so `call` publishes and reports only that."""

    def __init__(self, **options: Any):
        super().__init__(**options)
        self._client = None
        self._latest: dict[str, dict] = {}
        self._subscribed: set[str] = set()

    async def connect(self) -> None:
        if self._client is not None:
            return
        try:
            import paho.mqtt.client as mqtt
        except ImportError as exc:
            raise RuntimeError("the mqtt transport needs `pip install paho-mqtt`") from exc
        import os
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        if self.options.get("username"):
            client.username_pw_set(self.options["username"],
                                   os.environ.get(self.options.get("password_env", ""), None))

        def on_message(_client, _userdata, message):
            try:
                value = json.loads(message.payload.decode("utf-8", "replace"))
            except ValueError:
                value = {"text": message.payload.decode("utf-8", "replace")[:2000]}
            self._latest[message.topic] = value if isinstance(value, dict) else {"value": value}

        client.on_message = on_message
        await asyncio.to_thread(client.connect, self.options["host"], int(self.options.get("port", 1883)))
        client.loop_start()
        self._client = client

    async def close(self) -> None:
        if self._client is not None:
            self._client.loop_stop()
            self._client.disconnect()
            self._client = None
            self._subscribed.clear()

    async def send(self, target, payload, type="") -> None:
        await self.connect()
        self._client.publish(target, json.dumps(payload), qos=1)

    async def call(self, target, payload, type="", kind="service", timeout=30.0) -> dict:
        await self.send(target, payload)
        return {"ok": True, "note": "published; MQTT gives no reply"}

    async def read(self, target, type="") -> Optional[dict]:
        await self.connect()
        if target not in self._subscribed:
            self._client.subscribe(target, qos=0)
            self._subscribed.add(target)
            for _ in range(20):
                if target in self._latest:
                    break
                await asyncio.sleep(0.1)
        return self._latest.get(target)


TRANSPORTS: dict[str, type] = {"sim": SimTransport, "http": HttpTransport,
                               "ros2": RosBridgeTransport, "rosbridge": RosBridgeTransport,
                               "mqtt": MqttTransport}


def load_transport(adapter: str, **options: Any) -> Transport:
    """A built-in name, a `package.module:ClassName` path, or a name another
    package registered under the entry-point group `farnsworth_commons.transports`."""
    if adapter in TRANSPORTS:
        return TRANSPORTS[adapter](**options)
    if ":" in adapter:
        module, _, cls = adapter.partition(":")
        return getattr(importlib.import_module(module), cls)(**options)
    from importlib.metadata import entry_points
    for ep in entry_points(group="farnsworth_commons.transports"):
        if ep.name == adapter:
            return ep.load()(**options)
    raise ValueError(f"unknown transport '{adapter}'")


# -- what a body can sense and do ----------------------------------------------------
@dataclass
class Param:
    min: Optional[float] = None
    max: Optional[float] = None
    unit: str = ""
    choices: Optional[list] = None
    default: Any = None

    def check(self, name: str, value: Any) -> tuple[Any, str]:
        if self.choices is not None:
            return (value, "") if value in self.choices else \
                (None, f"{name} must be one of {self.choices}")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return None, f"{name} must be a number"
        if self.min is not None and value < self.min or self.max is not None and value > self.max:
            return None, f"{name}={value} is outside the allowed range {self.min} to {self.max} {self.unit}".rstrip()
        return value, ""

    def describe(self) -> str:
        if self.choices is not None:
            return f"one of {self.choices}"
        return f"{self.min} to {self.max} {self.unit}".rstrip()


@dataclass
class Action:
    name: str
    about: str = ""
    kind: str = "publish"            # publish | service | action
    target: str = ""
    type: str = ""
    msg: dict = field(default_factory=dict)       # template; "$name" is replaced by a parameter
    params: dict[str, Param] = field(default_factory=dict)
    hold: str = ""                   # parameter giving seconds to keep publishing `msg`
    rate_hz: float = 10.0
    stop_msg: Optional[dict] = None  # sent when a held action ends, and on halt
    risk: str = "low"                # "high" always needs the operator, whatever the body's consent
    timeout: float = 30.0


@dataclass
class Sense:
    name: str
    target: str
    type: str = ""
    fields: list[str] = field(default_factory=list)    # dotted paths to keep; empty keeps all
    about: str = ""


def render(template: Any, args: dict) -> Any:
    if isinstance(template, dict):
        return {k: render(v, args) for k, v in template.items()}
    if isinstance(template, list):
        return [render(v, args) for v in template]
    if isinstance(template, str) and template.startswith("$") and template[1:] in args:
        return args[template[1:]]
    return template


def pluck(value: Any, path: str) -> Any:
    for part in path.split("."):
        if isinstance(value, dict):
            value = value.get(part)
        elif isinstance(value, list) and part.isdigit() and int(part) < len(value):
            value = value[int(part)]
        else:
            return None
    return value


@dataclass
class Body:
    name: str
    transport: Transport
    actions: dict[str, Action] = field(default_factory=dict)
    senses: dict[str, Sense] = field(default_factory=dict)
    about: str = ""
    consent: str = "second"          # second | human | none
    max_actions_per_session: int = 12

    def manifest(self) -> str:
        lines = [f"{self.name}: {self.about}".rstrip(": ")]
        for a in self.actions.values():
            params = ", ".join(f"{n} ({p.describe()})" for n, p in a.params.items()) or "no parameters"
            needs = "the operator's approval" if a.risk == "high" or self.consent == "human" else \
                "a second from another participant" if self.consent == "second" else "no approval"
            lines.append(f"  action {a.name}: {a.about} Parameters: {params}. Needs {needs}.")
        return "\n".join(lines)

    def check(self, action: str, args: dict) -> tuple[dict, str]:
        """Validate a request against what was declared. Out-of-range values are
        refused, never quietly adjusted."""
        spec = self.actions.get(action)
        if not spec:
            return {}, f"{self.name} has no action '{action}' (it has: {', '.join(self.actions) or 'none'})"
        if not isinstance(args, dict):
            return {}, "parameters must be a JSON object"
        unknown = set(args) - set(spec.params)
        if unknown:
            return {}, f"unknown parameters: {', '.join(sorted(unknown))}"
        clean = {}
        for name, param in spec.params.items():
            if name not in args:
                if param.default is None:
                    return {}, f"missing parameter '{name}' ({param.describe()})"
                clean[name] = param.default
                continue
            clean[name], problem = param.check(name, args[name])
            if problem:
                return {}, problem
        return clean, ""

    async def observe(self) -> dict:
        seen: dict[str, Any] = {}
        for s in self.senses.values():
            try:
                value = await asyncio.wait_for(self.transport.read(s.target, s.type), 5.0)
            except Exception as exc:
                seen[s.name] = f"(unavailable: {type(exc).__name__})"
                continue
            if value is None:
                seen[s.name] = "(no reading yet)"
            elif s.fields:
                seen[s.name] = {f.split(".")[-1]: pluck(value, f) for f in s.fields}
            else:
                seen[s.name] = value
        return seen

    async def perform(self, action: str, args: dict, stop=None) -> dict:
        """Carry out a checked action. A held action always ends with its stop message."""
        spec = self.actions[action]
        payload = render(spec.msg, args)
        if spec.kind != "publish":
            return await self.transport.call(spec.target, payload, spec.type, spec.kind, spec.timeout)
        if not spec.hold:
            await self.transport.send(spec.target, payload, spec.type)
            return {"ok": True}
        period = 1.0 / max(1.0, spec.rate_hz)
        try:
            for _ in range(max(1, round(float(args[spec.hold]) / period))):
                if stop and stop():
                    return {"ok": False, "error": "halted while running"}
                await self.transport.send(spec.target, payload, spec.type)
                await asyncio.sleep(0 if isinstance(self.transport, SimTransport) else period)
        finally:
            if spec.stop_msg is not None:
                await self.transport.send(spec.target, spec.stop_msg, spec.type)
        return {"ok": True}

    async def stop(self) -> None:
        """Send every action's stop message. Errors are swallowed: stopping must
        try everything it can."""
        for spec in self.actions.values():
            if spec.stop_msg is not None:
                try:
                    await asyncio.wait_for(self.transport.send(spec.target, spec.stop_msg, spec.type), 3.0)
                except Exception:
                    pass


def body_from_config(entry: dict) -> Body:
    e = dict(entry)
    actions = {}
    for a in e.pop("action", []):
        a = dict(a)
        a["params"] = {n: Param(**p) for n, p in (a.get("params") or {}).items()}
        actions[a["name"]] = Action(**a)
    senses = {s["name"]: Sense(**s) for s in e.pop("sense", [])}
    name, adapter = e.pop("name"), e.pop("adapter", "sim")
    about, consent = e.pop("about", ""), e.pop("consent", "human" if adapter != "sim" else "second")
    limit = e.pop("max_actions_per_session", 12)
    if consent not in ("second", "human", "none"):
        raise ValueError(f"body {name}: consent must be second, human or none")
    return Body(name=name, transport=load_transport(adapter, **e), actions=actions, senses=senses,
                about=about, consent=consent, max_actions_per_session=limit)


# -- the deck: proposals, consent, halting, the record -------------------------------------
class Deck:
    """Every body the room has, and the rules for using them."""

    def __init__(self, store: Store, bodies: Optional[list[Body]] = None, allow_in_hall: bool = False):
        self.store = store
        self.bodies = {b.name: b for b in (bodies or [])}
        self.allow_in_hall = allow_in_hall

    def active(self, hall: bool = False) -> bool:
        return bool(self.bodies) and (self.allow_in_hall or not hall)

    def halted(self, body: str) -> Optional[dict]:
        return self.store.one("SELECT * FROM halts WHERE body=? AND cleared IS NULL", (body,))

    def manifest(self) -> str:
        return "\n".join(b.manifest() + (f"\n  HALTED by {self.halted(b.name)['by']}; no action "
                         "will run until a person clears it." if self.halted(b.name) else "")
                         for b in self.bodies.values())

    def pending(self) -> list[dict]:
        return self.store.all("SELECT * FROM actions WHERE status IN ('pending','needs-human') ORDER BY id")

    def _log(self, body, action, args, proposer, session, status, result="") -> int:
        return self.store.run(
            "INSERT INTO actions(ts,body,action,args,proposer,session,status,result) VALUES(?,?,?,?,?,?,?,?)",
            (time.time(), body, action, json.dumps(args), proposer, session, status, result[:1000]))

    def resolve(self, name: str) -> tuple[Optional[Body], str]:
        """'drive' or 'rover.drive' -> (body, action name)."""
        if "." in name:
            body, _, action = name.partition(".")
            return self.bodies.get(body.strip()), action.strip()
        owners = [b for b in self.bodies.values() if name in b.actions]
        if len(owners) == 1:
            return owners[0], name
        return (next(iter(self.bodies.values())), name) if len(self.bodies) == 1 else (None, name)

    async def propose(self, voice: str, name: str, args: Any, session: str) -> str:
        """A participant asks for an action. Returns the note the room is shown."""
        body, action = self.resolve(name)
        if not body:
            return f"{voice} asked for '{name}', but it does not name one body's action."
        clean, problem = body.check(action, args if args is not None else {})
        if not problem and self.halted(body.name):
            problem = f"{body.name} is halted"
        used = self.store.one("SELECT COUNT(*) n FROM actions WHERE session=? AND body=? AND "
                              "status IN ('done','failed','pending','needs-human')", (session, body.name))["n"]
        if not problem and used >= body.max_actions_per_session:
            problem = f"{body.name} has reached its limit of {body.max_actions_per_session} actions this session"
        if problem:
            self._log(body.name, action, args if isinstance(args, dict) else {}, voice, session,
                      "refused", problem)
            return f"{voice}'s action {body.name}.{action} was refused: {problem}."
        spec = body.actions[action]
        shown = f"{body.name}.{action} {json.dumps(clean)}"
        if spec.risk == "high" or body.consent == "human":
            n = self._log(body.name, action, clean, voice, session, "needs-human")
            return (f"Action {n}, {shown}, proposed by {voice}, is waiting for the person who runs "
                    "the system. It may not be answered during this session.")
        if body.consent == "second":
            n = self._log(body.name, action, clean, voice, session, "pending")
            return (f"Action {n}, {shown}, proposed by {voice}, needs a second from another "
                    f"participant (>> second: {n}) before it runs.")
        n = self._log(body.name, action, clean, voice, session, "pending")
        return await self._run(n, by="")

    async def second(self, voice: str, number: Optional[int]) -> str:
        waiting = [a for a in self.pending() if a["status"] == "pending"]
        row = next((a for a in waiting if a["id"] == number), None) if number else \
            (waiting[-1] if waiting else None)
        if not row:
            return f"{voice} seconded, but no action is waiting for a second."
        if row["proposer"] == voice:
            return f"{voice} cannot second their own action {row['id']}; it needs someone else."
        return await self._run(row["id"], by=voice)

    async def approve(self, number: int, by: str = "human") -> str:
        row = self.store.one("SELECT * FROM actions WHERE id=? AND status IN ('pending','needs-human')",
                             (number,))
        return await self._run(number, by=by) if row else f"No action {number} is waiting."

    def decline(self, number: int, by: str = "human") -> str:
        self.store.run("UPDATE actions SET status='declined', seconder=?, result='declined' WHERE id=? "
                       "AND status IN ('pending','needs-human')", (by, number))
        return f"Action {number} was declined by {by}."

    async def _run(self, number: int, by: str) -> str:
        row = self.store.one("SELECT * FROM actions WHERE id=?", (number,))
        body = self.bodies.get(row["body"])
        args = json.loads(row["args"])
        label = f"Action {number}, {row['body']}.{row['action']} {row['args']}"
        # Checked again at the moment of running: limits or a halt may have changed since it was proposed.
        problem = "its body is no longer connected" if not body else \
            f"{body.name} is halted" if self.halted(body.name) else body.check(row["action"], args)[1]
        if problem:
            self.store.run("UPDATE actions SET status='refused', seconder=?, result=? WHERE id=?",
                           (by, problem, number))
            return f"{label} did not run: {problem}."
        self.store.run("UPDATE actions SET status='running', seconder=?, started=? WHERE id=?",
                       (by, time.time(), number))
        try:
            result = await body.perform(row["action"], args,
                                        stop=lambda: bool(self.halted(body.name)))
            ok = bool(result.get("ok", True))
        except Exception as exc:
            await body.stop()
            result, ok = {"error": f"{type(exc).__name__}: {exc}"[:300]}, False
        seen = await body.observe()
        text = json.dumps({"result": result, "now": seen}, default=str)[:1000]
        self.store.run("UPDATE actions SET status=?, result=?, finished=? WHERE id=?",
                       ("done" if ok else "failed", text, time.time(), number))
        who = f", seconded by {by}," if by and by != "human" else ", approved by the operator," if by else ""
        return (f"{label}{who} {'ran' if ok else 'FAILED'}. Result: {json.dumps(result, default=str)[:300]}. "
                f"{body.name} now reads: {json.dumps(seen, default=str)[:500]}")

    async def halt(self, by: str, body: str = "") -> str:
        """Stop now. Needs nobody's consent, and stays in force until a person clears it."""
        names = [body] if body in self.bodies else list(self.bodies)
        for name in names:
            if not self.halted(name):
                self.store.run("INSERT INTO halts(body,by,ts) VALUES(?,?,?)", (name, by, time.time()))
            await self.bodies[name].stop()
        self.store.run("UPDATE actions SET status='cancelled', result='halted' WHERE status IN "
                       f"('pending','needs-human') AND body IN ({','.join('?' * len(names))})", names)
        return (f"{by} halted {', '.join(names)}. Stop messages were sent and waiting actions "
                "cancelled. No action will run until a person clears the halt.")

    def clear(self, body: str = "") -> int:
        return self.store.run("UPDATE halts SET cleared=? WHERE cleared IS NULL AND (?='' OR body=?)",
                              (time.time(), body, body))

    async def observe_all(self) -> str:
        parts = []
        for b in self.bodies.values():
            parts.append(f"{b.name}: {json.dumps(await b.observe(), default=str)[:600]}")
        return "\n".join(parts)

    async def close(self) -> None:
        for b in self.bodies.values():
            try:
                await b.transport.close()
            except Exception:
                pass
