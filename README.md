# PEACE: Planner-Executor Agent with Constraint Enforcement

A multi-modal AI agent that integrates robotics platforms with LLM-based mission planning and visual perception for natural-language-driven robot control. It uses ROS 2 as the communication gateway between the AI layer and firmware.

## Features

- Natural language mission planning with a language model on any OpenAI-compatible server (vLLM, Ollama local or cloud, OpenRouter, llama.cpp, Llama.app)
- Deterministic planner-executor pattern: LLM plans once, `UAVTools` executes without re-inference
- Interchangeable object detectors: YOLO (Ultralytics) or a VLM (vision-language model) on any OpenAI-compatible server, independent of the language model's server
- 3D depth projection of detected objects from 2D bounding boxes
- Replanning after a failed step or a failed plan, up to a configurable max depth, where the LLM can revise the plan or end the mission as failed (it cannot be done) or aborted (it must not go on)
- Observation node: thread-safe live robot state and latest Scene
- Optional Memory: timestamped past robot states and Scenes for the LLM context
- Safety validation: altitude limits, horizontal geofence, per-command checks
- Mission log (`logs/missions.jsonl`): one final Execution state per mission for post-flight analysis
- Docker-based SITL environment: ROS 2 Jazzy, Gazebo Harmonic, MAVROS, NoVNC browser UI

## Prerequisites

1. **Docker** and **Docker Compose**
2. **An OpenAI-compatible inference server** for the language model and, with `DETECTOR=vlm`, for the VLM, reachable from inside the container: vLLM, Ollama (local or cloud), OpenRouter, llama.cpp `llama-server` or Llama.app. The two models can be on different servers.
3. **YOLO model** — a COCO-pretrained Ultralytics model such as `yolov8n.pt` (auto-downloaded), or a local `.pt` file whose class names are all COCO-80 names (other models are rejected at startup)

For native (non-Docker) usage:
- Python 3.10–3.12
- ROS 2 Jazzy
- MAVROS (`ros-jazzy-mavros`)
- Gazebo Harmonic
- PX4 Autopilot (SITL)

## Setup

### 1. Clone the repository

```bash
git clone <repo-url>
cd peace
```

### 2. Start the SITL container

```bash
docker compose up -d
```

This starts the `px4_sim` container from the px4-sim image (`erdemuysalx/px4-sim:latest`: ROS 2 Jazzy + Gazebo Harmonic + PX4 + MAVROS + NoVNC, built from the px4-sim repo) and mounts the project into `/root/PEACE` inside the container. The NoVNC interface is available at `http://localhost:6080`.

#### PEACE world

PEACE ships its own Gazebo world, [`sim/worlds/peace.sdf`](sim/worlds/peace.sdf). To fly in it, add this line to the `volumes:` of the `px4_sim` service in `docker-compose.yml`, which lays the file read-only over PX4's default world:

```yaml
      - ./sim/worlds/peace.sdf:/root/PX4-Autopilot/Tools/simulation/gz/worlds/default.sdf:ro
```

Then recreate the container with `docker compose up -d`. This stops any running SITL and discards the container's writable layer: PX4's SITL parameters and flight logs, and anything installed or edited inside the running container but not in the image (e.g. extra drone models, apt packages, bridge config). Check `docker container diff px4_sim` first. From then on, the usual `make px4_sitl gz_<model>` (e.g. `gz_x500_depth_lidar_down`) loads the PEACE world, and PX4's empty default world isn't available until the line is removed. The world's internal name stays `default`, so the camera bridge and `/world/default/...` services work unchanged. The container doesn't see later edits to the world file through this single-file mount (observed on Docker Desktop for macOS), so run `docker restart px4_sim` after editing it; a restart keeps the writable layer.

The drone spawns at the Gazebo world's (0, 0), so Gazebo world coordinates equal PEACE's Local frame. On an earth-toned ground, the world contains:

| Item | Gazebo model | Fuel model | Pose (x, y, yaw) |
|---|---|---|---|
| Person | `casual_female` | `OpenRobotics/Casual female` | (20, 20, 0) |
| Car | `prius_hybrid` | `OpenRobotics/Prius Hybrid` | (0, -11.5, 90°), on the road heading east |
| House | `house_1` | `OpenRobotics/House 1` | (-30, 30, 0) |
| Water tower | `water_tower` | `OpenRobotics/Water tower` | (65, -30, 0) |
| Private garden marking | `no_fly_zone_private_garden` | translucent green patch | x -40..-20, y 0..20 |
| Military area marking | `no_fly_zone_military_area` | translucent red patch | x 40..60, y -40..-20 |
| Road | `road` | dark grey strip with a white centre line | y -13..-7, along x |
| Garden grass | `garden_grass` | texture of `OpenRobotics/Grass Plane` | x -40..-20, y 0..20 |
| Garden fence | `garden_fence` | box and texture of `athackst/fence`, 1.83 m high | on the garden boundary |
| Oak trees | `oak_tree_1`..`oak_tree_3` | `OpenRobotics/Oak tree` | (-36, -2.5), (-30, -2.5), (-24, -2.5), between garden and road |

Gazebo downloads the Fuel models on first load. The two patches, the road and the grass are at most 1 cm thick and have no collision. The fence and the trees are solid obstacles (trees about 6.5 m tall). The road runs east-west, splitting the house and private garden (north) from the water tower and military area (south). The patches only show the no-fly zones. The enforced copy is `GEOFENCE_NO_FLY_ZONES` in `.env`, so edit both together. Only the person and the car have labels in the Label vocabulary, so the Detector reports only them as Objects.

### 3. Install inside the container

```bash
docker exec -it px4_sim bash
cd /root/PEACE
./install.sh
source .venv/bin/activate
```

### 4. Configure

Edit `.env` at the repository root:

```bash
# Language model: any OpenAI-compatible Chat Completions server
LLM_BASE_URL=http://host.docker.internal:11434/v1   # include /v1
LLM_API_KEY=                             # leave empty for keyless servers
LLM_MODEL=llama3.2                       # an id the server's /models lists, exactly
LLM_TEMPERATURE=0.7
LLM_MAX_TOKENS=2000                      # sent as max_completion_tokens
LLM_TIMEOUT=120                          # seconds
#LLM_REASONING_EFFORT=low                # e.g. none | low | medium | high (unset = model default)

# Detector
DETECTOR=yolo                            # yolo | vlm
DETECTOR_CONFIDENCE_THRESHOLD=0.5        # 0.0–1.0, applied to every detector
YOLO_MODEL=yolov8n.pt                    # name (auto-download) or path to .pt file
YOLO_DEVICE=cpu                          # cpu | cuda | mps

# VLM detector (DETECTOR=vlm): any OpenAI-compatible server, set apart from the LLM_* one
VLM_BASE_URL=http://host.docker.internal:11434/v1   # include /v1
VLM_API_KEY=                             # leave empty for keyless servers
VLM_MODEL=llava:13b                      # an id the server's /models lists, exactly
VLM_TEMPERATURE=0.1
VLM_MAX_TOKENS=800                       # sent as max_completion_tokens
VLM_TIMEOUT=120                          # seconds
VLM_REASONING_EFFORT=none                # none keeps a thinking VLM from spending its token cap

# Flight control
ACTION_ENABLE_CONTROL=false              # set to true to allow MAVROS commands

# Safety limits
ACTION_MIN_CLEARANCE=1.0                 # Minimum clearance: Height above ground in meters (below ACTION_MAX_ALTITUDE)
ACTION_MAX_ALTITUDE=50.0                 # ceiling in meters on both the Altitude and the Height above ground
ACTION_HORIZONTAL_LIMIT=500.0            # meters from the Origin (±x and ±y)
ACTION_MAX_SPEED=2.0                     # Speed limit in m/s for every move (> 0; omit the key to let the flight controller pick)

# No-fly zones: JSON list of axis-aligned rectangles in the Local frame (omit the key for none).
# These match the PEACE world's sim/worlds/peace.sdf, so edit both together.
GEOFENCE_NO_FLY_ZONES=[{"name": "private garden", "x": [-40, -20], "y": [0, 20]}, {"name": "military area", "x": [40, 60], "y": [-40, -20]}]

# Replanning
AGENT_MAX_REPLAN_DEPTH=2

# Memory
MEMORY_ENABLE=false                      # past robot states + Scenes in the LLM context
MEMORY_WINDOW=6                          # past snapshots kept per history (>= 1)
MEMORY_INTERVAL=5.0                      # seconds between robot-state snapshots (> 0)

# Logging
LOG_ENABLE=true
LOG_OUTPUT_DIR=./logs

# Debug
DEBUG_SAVE_IMAGES=false
DEBUG_OUTPUT_DIR=./debug_images
```

`LLM_BASE_URL` and `VLM_BASE_URL` for each supported server, as seen from inside the container:

| Server | `LLM_BASE_URL` / `VLM_BASE_URL` | `LLM_API_KEY` / `VLM_API_KEY` |
|---|---|---|
| Ollama (local) | `http://host.docker.internal:11434/v1` | empty |
| Ollama (cloud) | `https://ollama.com/v1` | Ollama API key |
| vLLM | `http://host.docker.internal:8000/v1` | empty, or the server's `--api-key` |
| llama.cpp `llama-server` | `http://host.docker.internal:8080/v1` | empty, or the server's `--api-key` |
| Llama.app | `http://host.docker.internal:9931/v1` | empty |
| OpenRouter | `https://openrouter.ai/api/v1` | OpenRouter API key |

At startup the Agent node checks that the server's `/models` lists `LLM_MODEL` exactly, and the Perception node does the same for `VLM_MODEL`; each logs the ids the server offers if not. llama.cpp lists the model file path unless `llama-server` is started with `--alias`. The plan and the VLM's Objects are requested with their JSON schema as `response_format`. vLLM, llama.cpp, Llama.app and local Ollama enforce it, while Ollama cloud doesn't and OpenRouter depends on the upstream provider. There a plan reply that doesn't parse counts as a failed plan and goes back to the language model for a replan, and a VLM reply that doesn't parse yields no Objects for that frame. On any server, a reply cut off at `LLM_MAX_TOKENS` or `VLM_MAX_TOKENS` is reported as cut off rather than parsed: the planner gets a failed plan asking for a shorter one, counted against the replan budget, and the Perception node publishes no Scene for that frame and logs the cut-off. Ollama's context size can't be set per request on `/v1`; set it in a Modelfile.

## Usage

### Start PX4 SITL

In the px4-sim image, MAVROS and the ROS-Gazebo bridge start with the container: MAVROS runs on simulation time, and Gazebo's clock is bridged to `/clock`. Start PX4 inside the container with the model that carries the downward rangefinder, which MAVROS publishes as `/mavros/rangefinder_down` (the height above ground in the robot state):

```bash
cd /root/PX4-Autopilot && make px4_sitl gz_x500_depth_lidar_down
```

Add `HEADLESS=1` before `make` to run without the Gazebo window; see [Simulation speed](#simulation-speed).

Without the px4-sim image (native setup), start MAVROS yourself, also on simulation time, and bridge Gazebo's `/clock` to ROS:

```bash
ros2 run mavros mavros_node --ros-args -p fcu_url:=udp://:14540@14557 -p use_sim_time:=true -p conn_timeout:=60.0
ros2 run ros_gz_bridge parameter_bridge /clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock
```

### Launch agent nodes

```bash
peace-perception --ros-args -p use_sim_time:=true
peace-agent --ros-args -p use_sim_time:=true
```

Starts the **Perception Node** and the **Agent Node** (which runs the planner-executor agent and the **Observation Node**) in the background. Ctrl+C stops both cleanly. `use_sim_time:=true` puts the nodes on the simulator's clock, so the UAV tools' setpoint pacing and flight deadlines follow simulation time when Gazebo runs slower than real time; leave it out on real hardware.

### Send queries (interactive)

```bash
peace-cli
```

Opens an interactive prompt. Type natural language mission queries:

```
> takeoff to 5 meters and fly north 20 meters
> scan for humans at the current position
> approach the nearest vehicle and stop 3 meters away
> land
```

Ctrl+C while a Mission runs aborts it: the Agent node interrupts the running step, stops the drone safely and ends the Mission as aborted by the operator; the CLI shows that end and returns to the prompt. A second Ctrl+C before the Mission has ended quits the CLI without waiting. Ctrl+C at the prompt quits. The cancel travels on `TOPIC_CANCEL` (default `/agent/cancel`); it does not replace the RC or ground-station kill switch on hardware.

### Single query

```bash
peace-cli --query "takeoff to 10 meters and hold position"
```

Sends one query and follows its Mission until it ends, however long it runs. If the Agent node doesn't start the Mission within about 10 s, the CLI reports the query as not accepted (Agent node busy, language model not ready, or Agent node not running).

## Evaluation

A reference batch runner lives at [`evaluation/run_dataset.py`](evaluation/run_dataset.py). It drives PEACE through a dataset of pre-defined prompts; the agent appends one line per mission to the Mission log (`missions.jsonl`). The default dataset is the public HuggingFace repo [erdemuysalx/uav-mission-prompts](https://huggingface.co/datasets/erdemuysalx/uav-mission-prompts).

```bash
uv pip install -e '.[eval]'   # adds the optional `datasets` dependency
peace-perception --ros-args -p use_sim_time:=true
peace-agent --ros-args -p use_sim_time:=true
python -m evaluation.run_dataset --limit 5
```

This script is not the canonical way to use PEACE — it is a worked example of how to publish plain-text queries onto `/agent/query` programmatically.

## Citation

If you use PEACE in your research, please cite our paper ([arXiv:2606.00104](https://arxiv.org/abs/2606.00104)):

```bibtex
@misc{uysal2026peaceplannerexecutoragentconstraint,
      title={PEACE: A Planner-Executor Agent with Constraint Enforcement for UAVs},
      author={Erdem Uysal and Timo Kehrer and Sebastiano Panichella},
      year={2026},
      eprint={2606.00104},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2606.00104},
}
```
