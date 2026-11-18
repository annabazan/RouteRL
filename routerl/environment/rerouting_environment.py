"""
Variant of en-route decision making: "reroute now / keep going".

Machine agents (AVs) no longer make a single route choice per day.
Every AV departs on its precomputed route 0 and then, every time it enters
a new edge whose downstream junction offers a real choice, it is asked:

    action 0 -> keep the current route
    action 1 -> reroute now (SUMO computes the fastest route to the
                destination using the *current* edge travel times)

A "real choice" (see _has_choice) means: the edge is not a pass-through edge
(roundabout ring or shorter than `min_decision_edge_length`), and there are
>= 2 options leading to the destination whose free-flow times differ by at
most `max_detour_ratio`. Junctions behind pass-through edges are decided
earlier, on the last normal edge before them (a roundabout = one decision).

Human agents are unchanged: they still pick one route per day and learn
day-to-day.

The environment remains a PettingZoo AEC environment. Instead of iterating
over every AV exactly once per day (agent_selector), it keeps a queue of
decision requests; ``agent_selection`` always points at the AV that is
currently at a decision point. An AV may therefore act zero, one or many
times per day.

Rewards are sparse: 0 for intermediate decisions, and the usual RouteRL
reward (e.g. -travel time for selfish AVs) for every AV at the end of the day.
"""

import heapq
import logging

import numpy as np
import sumolib
from gymnasium.spaces import Box, Discrete

from routerl.environment.environment import TrafficEnvironment
from routerl.keychain import Keychain as kc


KEEP, REROUTE = 0, 1


class _RerouteObservations:
    """Minimal stand-in for RouteRL's observation objects.

    The base TrafficEnvironment calls ``observation_obj.reset_observation()``,
    ``observation_obj.observation_space()`` and ``observation_obj(all_agents)``;
    this class provides exactly those, with a fixed-size feature vector per AV.
    """

    FEATURES = [
        "elapsed_time",          # time since departure / free-flow trip time
        "eta_current_route",     # est. remaining time on current route (current speeds) / ff trip time
        "eta_best_route",        # est. remaining time on fastest route right now / ff trip time
        "gain_if_reroute",       # (eta_current - eta_best) / ff trip time
        "congestion_ratio",      # eta_current / free-flow remaining time on current route
        "trip_progress",         # share of free-flow trip time already covered
        "best_equals_current",   # 1 if rerouting would not change anything
        "reroutes_so_far",       # number of reroutes this day / 5
    ]
    N = len(FEATURES)

    def __init__(self, agent_ids):
        """Create zero observations for the given AV ids."""
        self.agent_ids = list(agent_ids)
        self.observations = self.reset_observation()

    def reset_observation(self):
        """Set all observations to zero vectors."""
        self.observations = {a: np.zeros(self.N, dtype=np.float32) for a in self.agent_ids}
        return self.observations

    def observation_space(self):
        """Observation space of each AV: a Box of N features clipped to [-10, 10]."""
        return {a: Box(low=-10.0, high=10.0, shape=(self.N,), dtype=np.float32) for a in self.agent_ids}

    def __call__(self, all_agents=None):
        """Return the observations of all AVs."""
        return self.observations


class ReroutingTrafficEnvironment(TrafficEnvironment):
    """TrafficEnvironment where AVs decide en route whether to reroute."""

    def __init__(self, *args,
                 min_decision_edge_length: float = 25.0,
                 max_detour_ratio: float = 1.5,
                 roundabout_single_decision: bool = True,
                 vehicle_class: str = "passenger",
                 **kwargs):
        """
        Args (in addition to TrafficEnvironment's):
            min_decision_edge_length: AVs are not asked on edges shorter than this [m].
                0 disables the filter.
            max_detour_ratio: ask only if the second-best option is at most this many times
                slower than the best one (free-flow time). None disables the filter.
            roundabout_single_decision: one decision before entering a roundabout
                instead of one per ring edge.
            vehicle_class: SUMO vehicle class used to ignore edges AVs may not use
                (footways, cycleways, rail, ...).
        """
        self.min_decision_edge_length = min_decision_edge_length
        self.max_detour_ratio = max_detour_ratio
        self.roundabout_single_decision = roundabout_single_decision
        self.vehicle_class = vehicle_class

        # These must exist before super().__init__, because it may call
        # _initialize_machine_agents() when AVs are created up front.
        self.decision_queue = []
        self.pending = None
        super().__init__(*args, **kwargs)

        self._net = sumolib.net.readNet(self.simulator.network_file_path)
        self._ff_time = {e.getID(): e.getLength() / max(e.getSpeed(), 0.1) for e in self._net.getEdges()}
        self._normal_edges = [e.getID() for e in self._net.getEdges() if not e.getID().startswith(":")]
        self._roundabout_edges = {e for r in self._net.getRoundabouts() for e in r.getEdges()}
        self._choice_cache = {}
        self._new_day_state()
        self.last_episode_reroutes = {}

        # Guard against stale arrivals after a mid-day reset (see _sim_step_without_stale_arrivals)
        self._original_sim_step = self.simulator.step
        self.simulator.step = self._sim_step_without_stale_arrivals

    def _sim_step_without_stale_arrivals(self):
        """SumoSimulator.step(), ignoring arrivals left over from before a reset.

        The simulator reads getArrivedIDList() *before* advancing. Right after
        traci.load() that list still holds the vehicles that arrived in the last
        step of the previous (interrupted) simulation, e.g. when TorchRL calls
        reset() in the middle of a day. Those vehicles are not part of the new
        day, so they are dropped. Nothing can genuinely arrive at timestep 0.
        """
        first_step = self.simulator.timestep == 0
        timestep, stopped, arrivals, teleported = self._original_sim_step()
        if first_step:
            arrivals, teleported = [], []
        return timestep, stopped, arrivals, teleported

    ##################################
    ####### Spaces & observations ####
    ##################################

    def _initialize_machine_agents(self) -> None:
        """Register AVs as PettingZoo agents with reroute observations and a Discrete(2) action space."""
        sorted_machine_agents = sorted(self.machine_agents, key=lambda agent: agent.start_time)
        self.possible_agents = [str(agent.id) for agent in sorted_machine_agents]
        self.n_agents = len(self.possible_agents)
        self.agent_name_mapping = dict(zip(self.possible_agents, range(self.n_agents)))

        self.observation_obj = _RerouteObservations(self.possible_agents)
        self.observations = self.observation_obj.observations
        self._observation_spaces = self.observation_obj.observation_space()
        self._action_spaces = {agent: Discrete(2) for agent in self.possible_agents}
        # action_space() is lru_cached in the base class; spaces change after mutation
        type(self).action_space.cache_clear()

    def observe(self, agent: str) -> np.ndarray:
        """Return a copy of the agent's last observation."""
        return self.observations[agent].copy()

    ##################################
    ########## PettingZoo API ########
    ##################################

    def reset(self, seed: int = None, options: dict = None) -> tuple:
        """Reset the day and simulate until the first AV decision (sets agent_selection)."""
        observations, infos = super().reset(seed, options)
        if self.possible_agents:
            self._new_day_state()
            self._advance_to_next_decision()
        return self.observations, infos

    def step(self, machine_action: int = None) -> None:
        """Apply the current AV's action, then simulate until the next decision or the end of the day."""
        # Human-only phase (before mutation): original behaviour
        if not self.possible_agents:
            return super().step(machine_action)

        if self.terminations[self.agent_selection] or self.truncations[self.agent_selection]:
            self._was_dead_step(machine_action)
            return

        agent = self.agent_selection
        self._cumulative_rewards[agent] = 0

        # 1) apply the action of the AV that was asked
        if self.pending is not None and self.pending[0] == agent:
            self._apply_action(agent, self.pending[1], machine_action)
        self.pending = None

        # 2) run SUMO until the next AV has to decide or the day is over
        self._advance_to_next_decision()

        if self._day_over():
            self.day += 1
            self._add_reroute_stats_to_records()
            self._assign_rewards()
            done = not (self.day % self.number_of_days)
            self.truncations = {a: done for a in self.agents}
            self.terminations = {a: done for a in self.agents}
            self.infos = {a: {"reroutes": self.reroutes.get(a, 0)} for a in self.agents}
            self.last_episode_reroutes = dict(self.reroutes)
            self._reset_episode()
            # Multi-day episodes: immediately simulate up to the first decision of the next day.
            # Single-day episodes: the next reset() (called by TorchRL / the user) does this.
            if not done:
                self._new_day_state()
                self._advance_to_next_decision()
        else:
            self._clear_rewards()

        self._accumulate_rewards()

    ##################################
    ######## Simulation helpers ######
    ##################################

    def _new_day_state(self):
        """Reset per-day bookkeeping (decision queue, reroute counters, departures schedule)."""
        self.decision_queue = []
        self.pending = None
        self._last_edge = {}
        self._dest_edge = {}
        self._ff_trip = {}
        self.reroutes = {}
        self.decisions = {}
        self._weights_timestep = None
        self._departures = {}
        for a in getattr(self, "all_agents", []):
            self._departures.setdefault(a.start_time, []).append(a)

    def _add_reroute_stats_to_records(self) -> None:
        """Add per-vehicle reroute statistics to the day's records (columns of epN.csv).

        reroutes:  successful reroutes during the day
        decisions: how many times the vehicle was asked (keep / reroute)
        Humans are never asked, so both are 0 for them. Every entry gets both keys,
        so the CSV has a consistent schema.
        """
        for entry in self.travel_times_list:
            vid = str(entry[kc.AGENT_ID])
            entry["reroutes"] = self.reroutes.get(vid, 0)
            entry["decisions"] = self.decisions.get(vid, 0)

    def _day_over(self) -> bool:
        """True when the simulation time is over and every vehicle has arrived."""
        return (self.simulator.timestep >= self.simulation_params[kc.SIMULATION_TIMESTEPS]
                and len(self.travel_times_list) >= len(self.all_agents))

    def _advance_to_next_decision(self) -> None:
        """Step SUMO until an AV reaches a decision point (sets agent_selection) or the day ends."""
        conn = self.simulator.sumo_connection
        while not self._day_over():
            while self.decision_queue:
                vid, edge = self.decision_queue.pop(0)
                # still valid? (vehicle in network and on that edge)
                if vid in conn.vehicle.getIDList() and conn.vehicle.getRoadID(vid) == edge:
                    self.pending = (vid, edge)
                    self.agent_selection = vid
                    self.decisions[vid] = self.decisions.get(vid, 0) + 1
                    self.observations[vid] = self._build_observation(vid, edge)
                    return

            # departures at this timestep: humans choose a route as usual, AVs start on route 0
            actions = []
            for agent in self._departures.get(self.simulator.timestep, []):
                if agent.kind == kc.TYPE_HUMAN:
                    action = agent.act(0)
                else:
                    action = 0
                agent.last_action = action
                actions.append((agent, action))

            travel_times = self._help_step(actions)   # adds vehicles + one simulationStep
            self.travel_times_list.extend(travel_times)
            self.decision_queue.extend(self._detect_decision_points())

    def _detect_decision_points(self) -> list:
        """Return (vid, edge) for AVs that just entered a new edge with a real route choice."""
        conn = self.simulator.sumo_connection
        active = set(conn.vehicle.getIDList())
        requests = []
        for vid in self.possible_agents:
            if vid not in active:
                continue
            edge = conn.vehicle.getRoadID(vid)
            if not edge or edge.startswith(":") or self._last_edge.get(vid) == edge:
                continue
            self._last_edge[vid] = edge
            if vid not in self._dest_edge:
                route = conn.vehicle.getRoute(vid)
                self._dest_edge[vid] = route[-1]
                self._ff_trip[vid] = max(sum(self._ff_time[e] for e in route), 1.0)
            if edge != self._dest_edge[vid] and self._has_choice(edge, self._dest_edge[vid]):
                requests.append((vid, edge))
        return requests

    # Upper bound on edges explored when looking through short edges / roundabouts.
    MAX_LOOKAHEAD_EDGES = 50

    def _has_choice(self, edge: str, dest: str) -> bool:
        """True if the vehicle on `edge` should be asked (keep / reroute).

        Some edges never ask, they are "pass-through" edges (see _is_pass_through):
        edges of a roundabout ring and edges shorter than `min_decision_edge_length`.
        Their junctions are not lost: the last normal edge before them asks instead,
        and its options are all the ways out of the group of pass-through edges ahead
        (e.g. every exit of a roundabout = one decision before entering it).

        The vehicle is asked if there are >= 2 options that reach `dest` and the second
        best is at most `max_detour_ratio` times slower than the best (free-flow time).
        Only edges the vehicle class may use are considered. Cached per (edge, dest).
        """
        key = (edge, dest)
        if key not in self._choice_cache:
            self._choice_cache[key] = self._compute_has_choice(edge, dest)
        return self._choice_cache[key]

    def _is_pass_through(self, edge) -> bool:
        """True if no decision is asked on this edge (roundabout ring or very short edge)."""
        if self.roundabout_single_decision and edge.getID() in self._roundabout_edges:
            return True
        return edge.getLength() < self.min_decision_edge_length

    def _compute_has_choice(self, edge: str, dest: str) -> bool:
        """Uncached version of _has_choice: compare free-flow costs of all options to `dest`."""
        e = self._net.getEdge(edge)
        if self._is_pass_through(e):
            return False

        dest_edge = self._net.getEdge(dest)
        costs = []
        for option, cost_before in self._options(e, dest_edge):
            if option is dest_edge:
                cost = self._ff_time[dest]
            else:
                path, cost = self._net.getFastestPath(option, dest_edge, vClass=self.vehicle_class)
                if path is None:
                    continue
            costs.append(cost_before + cost)

        if len(costs) < 2:
            return False
        if self.max_detour_ratio is None:
            return True
        best, second = sorted(costs)[:2]
        return second <= self.max_detour_ratio * best

    def _options(self, edge, dest_edge) -> list:
        """Ways to continue after `edge`, as (option_edge, cost_before).

        Starts from the edges leaving the junction at the end of `edge`. Pass-through
        edges (roundabout ring, very short edges) are followed further, so the options are
        the first normal edges reached after them (or the destination). cost_before is the
        free-flow time spent on pass-through edges before reaching the option. Each option
        is listed once, with its cheapest cost (Dijkstra order).
        """
        options = []
        reached = set()
        heap = []
        counter = 0  # tie-breaker, edges are not comparable
        for out in edge.getOutgoing():
            if out.allows(self.vehicle_class):
                heapq.heappush(heap, (0.0, counter, out)); counter += 1

        explored = 0
        while heap:
            cost_before, _, e = heapq.heappop(heap)
            if e.getID() in reached:
                continue
            reached.add(e.getID())

            if e is dest_edge or not self._is_pass_through(e) or explored >= self.MAX_LOOKAHEAD_EDGES:
                options.append((e, cost_before))
                continue

            explored += 1
            cost_after = cost_before + self._ff_time[e.getID()]
            for out in e.getOutgoing():
                if out.allows(self.vehicle_class) and out.getID() not in reached:
                    heapq.heappush(heap, (cost_after, counter, out)); counter += 1
        return options

    def _refresh_weights(self) -> None:
        """Load current edge travel times into SUMO's routing weights (once per timestep)."""
        if self._weights_timestep == self.simulator.timestep:
            return
        conn = self.simulator.sumo_connection
        for e in self._normal_edges:
            conn.edge.adaptTraveltime(e, conn.edge.getTraveltime(e))
        self._weights_timestep = self.simulator.timestep

    def _build_observation(self, vid: str, edge: str) -> np.ndarray:
        """Build the 8-feature observation of AV `vid` standing on `edge` (see FEATURES)."""
        conn = self.simulator.sumo_connection
        self._refresh_weights()

        route = conn.vehicle.getRoute(vid)
        remaining = list(route[conn.vehicle.getRouteIndex(vid):])
        ff_remaining = max(sum(self._ff_time[e] for e in remaining), 1.0)

        best = conn.simulation.findRoute(edge, self._dest_edge[vid])
        best_edges = list(best.edges) if best.edges else remaining
        # both ETAs computed the same way (sum of current edge travel times), so they are comparable
        eta_current = self._route_eta(remaining)
        eta_best = self._route_eta(best_edges)

        agent = next(a for a in self.machine_agents if str(a.id) == vid)
        ff_trip = self._ff_trip[vid]
        elapsed = self.simulator.timestep - agent.start_time

        obs = np.array([
            elapsed / ff_trip,                    # elapsed travel time / free-flow trip time
            eta_current / ff_trip,                # remaining time on current route (KEEP) / ff trip time
            eta_best / ff_trip,                   # remaining time on fastest route (REROUTE) / ff trip time
            (eta_current - eta_best) / ff_trip,   # time saved by rerouting / ff trip time
            eta_current / ff_remaining,           # congestion on current route (1 = free flow)
            1.0 - ff_remaining / ff_trip,         # trip progress (0 = start, ~1 = destination)
            float(best_edges == remaining),       # 1 if rerouting would not change the route
            self.reroutes.get(vid, 0) / 5.0,      # reroutes so far this day / 5
        ], dtype=np.float32)
        return np.clip(obs, -10.0, 10.0)

    def _route_eta(self, edges) -> float:
        """Estimated travel time of a list of edges, using the current edge travel times."""
        conn = self.simulator.sumo_connection
        return sum(conn.edge.getAdaptedTraveltime(e, self.simulator.timestep) for e in edges)

    def _apply_action(self, vid: str, edge: str, action) -> None:
        """Apply the AV's action: KEEP does nothing, REROUTE asks SUMO for the fastest route now."""
        if action is None or int(action) != REROUTE:
            return
        conn = self.simulator.sumo_connection
        try:
            self._refresh_weights()
            # use the weights loaded above, so the route matches what the agent observed
            conn.vehicle.rerouteTraveltime(vid, currentTravelTimes=False)
            self.reroutes[vid] = self.reroutes.get(vid, 0) + 1
        except Exception as e:  # e.g. vehicle too close to the junction
            logging.warning(f"Reroute failed for vehicle {vid} on edge {edge}: {e}")