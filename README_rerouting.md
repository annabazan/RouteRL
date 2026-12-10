# En-route rerouting variant

This variant lets automated vehicles (AVs) change their route **while driving**.
In standard RouteRL each AV picks one route per day. Here, an AV can decide again at every junction where it has a real choice.

## What is implemented

**Environment:** `ReroutingTrafficEnvironment` ([routerl/environment/rerouting_environment.py](routerl/environment/rerouting_environment.py)), a subclass of `TrafficEnvironment`.

- **Decision points.** Every AV starts the day on its precomputed route 0. Whenever it enters a new edge whose downstream junction offers a real choice, it is asked to act. A real choice means at least 2 exits that reach the destination, with free-flow times within `max_detour_ratio` of each other.
  - Short edges (`min_decision_edge_length`, 25 m) are not decision points.
  - A roundabout is handled as a single decision, taken before entering it.
- **Actions.** The action space is `Discrete(K)` (`num_options`, default 3).
  - Action `k` means: drive through the k-th fastest exit, ranked by the current ETA from live SUMO travel times, then follow the fastest route from that exit to the destination. Action 0 is always the fastest exit.
  - Exit slots that do not exist are masked via `infos[agent]["action_mask"]`.
- **Which slower exits are offered.** The fastest exit is always offered. A slower exit is offered only if all of these hold:
  - its ETA is at most `max_detour_ratio` × the fastest exit's ETA;
  - elapsed time + its ETA is at most `max_trip_ratio` × the free-flow trip time;
  - its route does not revisit an edge the AV already drove today.

  These rules stop exploring AVs from wandering around the city.
- **Observation.** Each observation has 3 global features (elapsed time, trip progress, reroutes so far). Then, for each of the K exit slots, it has 6 features: ETA, gap to the best exit, congestion, the share of other AVs heading there, whether the exit is on the current route, and whether the slot is valid.
- **Turn order.** The env is still a PettingZoo AEC env, but it uses a queue of decision requests instead of one turn per AV per day. As a result, an AV may act zero, one or many times per day.
- **Rewards.** Each AV has a stopwatch, and its reward is the negative time (in minutes) until its next decision.
  - When an AV reaches its next decision point, it gets −(minutes since its previous decision).
  - When it arrives, it gets −(minutes since its last decision), and `infos[agent]["arrived"]` is True in that step.
  - The first decision only starts the clock, so an AV's rewards over a day sum to −(minutes from its first decision to arrival).
  - A reward is reported in the step in which it becomes known, which is usually a step in which another AV was acting.
  - The `reward` column of the episode CSVs still holds the usual end-of-day RouteRL reward for the AV's `behavior`.
- **Humans.** Human drivers are unchanged. They pick one route per day with the Gawron model.
- **Logging.** Each day's `episodes/epN.csv` gets three extra columns per vehicle:
  - `decisions`: how many times it was asked;
  - `reroutes`: how many times it actually changed route;
  - `non_fastest`: how many times it picked an exit other than the fastest.

**Training script:** [main_rerouting.py](main_rerouting.py). It is based on `main.py`, and the differences are marked with `# [change]`.
- It uses the Ingolstadt network with 100 agents: 100 days of human learning, then mutation to 10 AVs.
- The AVs are trained with independent DQN (TorchRL) using action masking: 50 iterations × 100 frames, where one frame is one en-route decision.
- After training, 20 test days are run with the greedy policy.

**Analysis script:** [analyze_rerouting.py](analyze_rerouting.py) prints a summary from the episode CSVs:
- mean travel time of AVs and humans in each phase;
- AV decisions, reroute share and non-fastest share per day;
- per-AV travel time in the test phase compared with the same agents' human baseline.

## How to run

Prerequisites: SUMO installed and `SUMO_HOME` set, plus the repo dependencies (`pip install -r requirements.txt`).

```bash
# Train + test (default: K=3, selfish AVs)
python main_rerouting.py

# Other variants
python main_rerouting.py --behavior cooperative
python main_rerouting.py --num-options 2
python main_rerouting.py --max-detour-ratio 1.5 --max-trip-ratio 1.5
```

| Flag | Default | Meaning |
|---|---|---|
| `--num-options` | 3 | K, the number of exit slots (action space size) |
| `--behavior` | `selfish` | AV reward: `selfish`, `cooperative`, `collaborative`, `social`, `altruistic`, ... |
| `--max-detour-ratio` | 2.0 | Offer a slower exit only if its ETA ≤ ratio × the fastest exit's ETA |
| `--max-trip-ratio` | 2.0 | Offer a slower exit only while elapsed + ETA ≤ ratio × the free-flow trip time |

Each run writes to its own folders, named after the network, K and behavior:
- `training_records_ingolstadt_K3_selfish/`: SUMO output and per-day CSVs;
- `plots_ingolstadt_K3_selfish/`: travel time and reward plots.

```bash
# Summarize a finished run
python analyze_rerouting.py training_records_ingolstadt_K3_selfish --test-days 20
```

Set `--test-days` to the number of test days used in `main_rerouting.py`, which is 20.
