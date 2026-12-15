# En-route rerouting variant (simple version)

This variant lets automated vehicles (AVs) change their route **while driving**.
In standard RouteRL each AV picks one route per day. Here, an AV decides again at every junction where more than one exit leads to its destination.

This is the **simple** version of the environment (branch `simple_rerouting`). It differs from the `rerouting` branch in these ways:

- Every exit that can reach the destination is offered, however slow it is. There is no `max_detour_ratio` filter.
- Loops are allowed. An AV may drive back through a junction or an edge it has already used, so while exploring, AVs can wander around the network (a random walk that always keeps a full route to the destination). There is no no-revisit rule and no `max_trip_ratio` budget.
- To keep days finite, a trip limit (`max_trip_minutes`) removes AVs that drive too long.

Roundabouts and short edges are handled the same way as on the `rerouting` branch.

## What is implemented

**Environment:** `ReroutingTrafficEnvironment` ([routerl/environment/rerouting_environment.py](routerl/environment/rerouting_environment.py)), a subclass of `TrafficEnvironment`.

- **Decision points.** Every AV starts the day on its precomputed route 0. Whenever it enters a new edge whose downstream junction has at least 2 exits that reach its destination, it is asked to act.
  - Short edges (`min_decision_edge_length`, 25 m) are not decision points. Their junction is decided on the last normal edge before them.
  - A roundabout is handled as a single decision, taken before entering it (`roundabout_single_decision`). The options are all exits of the roundabout.
  - Exits that cannot reach the destination (e.g. one-way streets, dead ends) are never offered.
- **Actions.** The action space is `Discrete(K)` (`num_options`, default 3).
  - Action `k` means: drive through the k-th fastest exit, ranked by the current ETA from live SUMO travel times, then follow the fastest route from that exit to the destination. Action 0 is always the fastest exit.
  - If a junction has more than K exits, only the K fastest are offered. Exit slots that do not exist are masked via `infos[agent]["action_mask"]`.
- **Trip limit.** An AV still driving `max_trip_minutes` (default 60) after its departure is removed from the simulation and counted as arrived, with travel time = `max_trip_minutes`.
  - Its stopwatch rewards then sum to −(the whole time it was driving), which is more than any normal trip, so timing out never pays off.
  - `max_trip_minutes=None` disables the limit. Without it, a day lasts until every AV reaches its destination, which can take very long while AVs explore.
- **Observation.** Each observation has 3 global features (elapsed time, trip progress, reroutes so far). Then, for each of the K exit slots, it has 6 features: ETA, gap to the best exit, congestion, the share of other AVs heading there, whether the exit is on the current route, and whether the slot is valid.
- **Turn order.** The env is still a PettingZoo AEC env, but it uses a queue of decision requests instead of one turn per AV per day. As a result, an AV may act zero, one or many times per day.
- **Rewards.** Each AV has a stopwatch, and its reward is the negative time (in minutes) until its next decision.
  - When an AV reaches its next decision point, it gets −(minutes since its previous decision).
  - When it arrives (or is removed by the trip limit or teleported), it gets −(minutes since its last decision), and `infos[agent]["arrived"]` is True in that step.
  - The first decision only starts the clock, so an AV's rewards over a day sum to −(minutes from its first decision to arrival). Every reward is ≤ 0.
  - A reward is reported in the step in which it becomes known, which is usually a step in which another AV was acting.
  - The `reward` column of the episode CSVs still holds the usual end-of-day RouteRL reward for the AV's `behavior`.
- **Humans.** Human drivers are unchanged. They pick one route per day with the Gawron model.
- **Logging.** Each day's `episodes/epN.csv` gets four extra columns per vehicle:
  - `decisions`: how many times it was asked;
  - `reroutes`: how many times it actually changed route;
  - `non_fastest`: how many times it picked an exit other than the fastest;
  - `timed_out`: 1 if it was removed by the trip limit. This should go to 0 as the AVs learn.

**Training script:** [main_rerouting.py](main_rerouting.py). It is based on `main.py`, and the differences are marked with `# [change]`.
- It uses the Ingolstadt network with 100 agents: 100 days of human learning, then mutation to 10 AVs.
- The AVs are trained with independent DQN (TorchRL) using action masking: 50 iterations × 100 frames, where one frame is one en-route decision.
- After training, 20 test days are run with the greedy policy.

**Analysis script:** [analyze_rerouting.py](analyze_rerouting.py) prints a summary from the episode CSVs:
- mean travel time of AVs and humans in each phase;
- AV decisions, reroute share and non-fastest share per day;
- per-AV travel time in the test phase compared with the same agents' human baseline.

The `timed_out` column is not summarized by the script; read it from the episode CSVs.

## How to run

Prerequisites: SUMO installed and `SUMO_HOME` set, plus the repo dependencies (`pip install -r requirements.txt`).

```bash
# Train + test (default: K=3, selfish AVs, 60 min trip limit)
python main_rerouting.py

# Other variants
python main_rerouting.py --behavior cooperative
python main_rerouting.py --num-options 2
python main_rerouting.py --max-trip-minutes 30
```

| Flag | Default | Meaning |
|---|---|---|
| `--num-options` | 3 | K, the number of exit slots (action space size) |
| `--behavior` | `selfish` | AV reward: `selfish`, `cooperative`, `collaborative`, `social`, `altruistic`, ... |
| `--max-trip-minutes` | 60 | Remove an AV still driving this many minutes after departure |

Each run writes to its own folders, named after the network, the `simple` variant, K and behavior:
- `training_records_ingolstadt_simple_K3_selfish/`: SUMO output and per-day CSVs;
- `plots_ingolstadt_simple_K3_selfish/`: travel time and reward plots.

These names differ from the `rerouting` branch, so results of the two versions do not overwrite each other.

```bash
# Summarize a finished run
python analyze_rerouting.py training_records_ingolstadt_simple_K3_selfish --test-days 20
```

Set `--test-days` to the number of test days used in `main_rerouting.py`, which is 20.
