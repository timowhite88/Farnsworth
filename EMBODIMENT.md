# Embodiment: giving the room a body

The Commons can be connected to machines: a rover, an arm, a drone, a
simulator. The models in the room are shown its readings and can ask for its
declared actions. Nothing about any particular robot is built in; a robot is
integrated by describing it in `commons.toml`.

Status: the layer is tested offline against the built-in simulator only. The
ROS 2, MQTT and HTTP transports are written to those protocols but have not
been run against real systems. Treat a first connection to hardware as a
bring-up: wheels off the ground, low limits, `consent = "human"`.

## The model

| Piece | What it is |
|---|---|
| Transport | How to reach a machine: `ros2`, `mqtt`, `http`, `sim`, or your own class |
| Sense | A named reading, mapped to a topic or endpoint, optionally cut down to chosen fields |
| Action | A named command with typed, bounded parameters, mapped to a topic, service or action |
| Body | One machine: a transport plus its senses and actions, and a consent rule |
| Deck | All bodies, plus the rules: consent, limits, halting, the record |

Models act only through three moves, which exist only when a body is configured:

    >> act: rover.drive {"linear": 0.2, "seconds": 2}
    >> second: 7
    >> halt

## Safety rules the harness enforces

- **Only declared actions exist.** There is no free-form command path.
- **Ranges are refused, not clamped.** A value outside its declared range is
  rejected and the model is told why.
- **Consent per body.** `second`: another model must agree, and nobody can
  second their own request. `human`: you approve with `body approve N`.
  `none`: runs at once; meant for simulators. Any transport other than `sim`
  defaults to `human`. An action marked `risk = "high"` always needs you.
- **Timed motion always stops.** A held action ends with its `stop_msg`, also
  if the harness fails part-way.
- **Halt.** Any model, or you (`body halt`), can stop every machine at once.
  A halt cancels waiting actions and stays in force until you run `body clear`.
- **Limits.** Each body allows a fixed number of actions per session.
- **No acting for the public.** Bodies are switched off in Hall sessions
  unless `[embodiment] allow_in_hall = true`.
- **The room cannot rewrite these rules.** `embodiment.py` is protected from
  the self-improvement workshop.
- **Everything is recorded** in the `actions` and `halts` tables.

These rules bound what the models may request. They are not a substitute for
the robot's own safety: emergency stop, speed and force limits, collision
avoidance and a command timeout belong on the machine. Models answer in
seconds, so nothing fast can depend on them.

## ROS 2

Run rosbridge on the robot (`ros2 launch rosbridge_server
rosbridge_websocket_launch.xml`); no ROS install is needed where the Commons
runs. `pip install websockets`.

```toml
[[body]]
name = "rover"
adapter = "ros2"
url = "ws://robot.local:9090"
about = "a differential-drive rover in the lab"
consent = "human"

  [[body.sense]]
  name = "odometry"
  target = "/odom"
  type = "nav_msgs/msg/Odometry"
  fields = ["pose.pose.position.x", "pose.pose.position.y", "twist.twist.linear.x"]

  [[body.sense]]
  name = "battery"
  target = "/battery_state"
  type = "sensor_msgs/msg/BatteryState"
  fields = ["percentage"]

  [[body.action]]
  name = "drive"
  about = "Drive at a speed for a time, then stop."
  target = "/cmd_vel"
  type = "geometry_msgs/msg/Twist"
  hold = "seconds"
  msg = { linear = { x = "$linear" }, angular = { z = "$angular" } }
  stop_msg = { linear = { x = 0.0 }, angular = { z = 0.0 } }
  [body.action.params]
  linear = { min = -0.2, max = 0.2, unit = "m/s" }
  angular = { min = -0.5, max = 0.5, unit = "rad/s", default = 0.0 }
  seconds = { min = 0.1, max = 3.0, unit = "s" }

  [[body.action]]
  name = "go_to"
  about = "Navigate to a point on the map with Nav2."
  kind = "action"
  target = "/navigate_to_pose"
  type = "nav2_msgs/action/NavigateToPose"
  risk = "high"
  timeout = 120
  msg = { pose = { header = { frame_id = "map" }, pose = { position = { x = "$x", y = "$y" }, orientation = { w = 1.0 } } } }
  [body.action.params]
  x = { min = 0.0, max = 8.0, unit = "m" }
  y = { min = 0.0, max = 6.0, unit = "m" }
```

`kind` is `publish` (a topic), `service` or `action`. The same shape covers
MoveIt, Nav2, gripper drivers and anything else exposed as topics, services
or actions.

## MQTT and HTTP

```toml
[[body]]
name = "greenhouse"
adapter = "mqtt"           # pip install paho-mqtt
host = "broker.local"
```

```toml
[[body]]
name = "arm"
adapter = "http"
url = "http://arm.local:8000"   # actions POST to url/target, senses GET url/target
```

Senses and actions are declared exactly as above, with `target` an MQTT topic
or a URL path.

## A platform with its own protocol

Write one class and name it in the config. This is the whole interface:

```python
from farnsworth_commons import Transport

class MyRobot(Transport):
    async def connect(self): ...
    async def close(self): ...
    async def send(self, target, payload, type=""): ...        # fire and forget
    async def call(self, target, payload, type="", kind="service", timeout=30.0): ...  # returns a dict
    async def read(self, target, type=""): ...                 # latest value or None
```

```toml
adapter = "my_package.robots:MyRobot"
```

A package can also register a short name under the entry-point group
`farnsworth_commons.transports`. Options in the `[[body]]` section other than
`name`, `adapter`, `about`, `consent`, `sense` and `action` are passed to the
transport's constructor.

## Operating it

    python -m farnsworth_commons body show        what the bodies are and read now
    python -m farnsworth_commons body             the record of actions and halts
    python -m farnsworth_commons body approve 7   run an action that waits for you
    python -m farnsworth_commons body decline 7
    python -m farnsworth_commons body halt        stop everything
    python -m farnsworth_commons body clear       allow acting again
