"""
Variant of en-route decision making: "which exit of the junction ahead?".

Machine agents (AVs) no longer make a single route choice per day.
Every AV departs on its precomputed route 0 and then, every time it enters
a new edge whose downstream junction offers a real choice, it picks one of
up to ``num_options`` (K) exits of that junction:

    action k -> drive through the k-th fastest exit (by current ETA, so
                action 0 = fastest exit), then follow the fastest route
                from that exit to the destination (current travel times)

The action space is Discrete(K). Junctions with fewer than K usable exits
mask the missing actions via ``infos[agent]["action_mask"]`` (TorchRL's
PettingZooWrapper exposes it as ("agents", "action_mask")). Picking a slower
exit lets cooperative AVs give way to others.

A decision point (see _has_choice) is every edge that is not a pass-through
edge (roundabout ring or shorter than `min_decision_edge_length`) and whose
junction ahead has >= 2 options leading to the destination. Junctions behind
pass-through edges are decided earlier, on the last normal edge before them
(a roundabout = one decision).

Simple variant: no other filters. Every exit that can reach the destination is
offered (up to K), however slow, and loops / revisiting edges are allowed, so
exploring AVs may wander around the network (a random walk that always keeps
a full route to the destination). To keep days finite, an AV still driving
`max_trip_minutes` after its departure is removed from the simulation and
counted as arrived with travel time = max_trip_minutes (see _enforce_trip_limit).

Human agents are unchanged: they still pick one route per day and learn
day-to-day.

The environment remains a PettingZoo AEC environment. Instead of iterating
over every AV exactly once per day (agent_selector), it keeps a queue of
decision requests; ``agent_selection`` always points at the AV that is
currently at a decision point. An AV may therefore act zero, one or many
times per day.

Rewards are per decision (a stopwatch per AV): when an AV reaches its next
decision point it gets -(minutes since its previous decision); when it arrives,
-(minutes since its last decision). The first decision only starts the clock, so
an AV's rewards over a day sum to -(minutes from its first decision to arrival),
so every reward is <= 0 and a timed-out AV pays the whole time it was driving.
The reward appears in ``rewards`` in the step in which it becomes known, i.e. in
the step of whichever AV was acting then. ``infos[agent]["arrived"]`` is True in
the step in which the AV arrived (its last reward).
"""

import heapq
import logging

import numpy as np
import sumolib
from gymnasium.spaces import Box, Discrete

from routerl.environment.environment import TrafficEnvironment
from routerl.keychain import Keychain as kc


class _RerouteObservations:
    """Minimal stand-in for RouteRL's observation objects.

    The base TrafficEnvironment calls ``observation_obj.reset_observation()``,
    ``observation_obj.observation_space()`` and ``observation_obj(all_agents)``;
    this class provides exactly those, with a fixed-size feature vector per AV:
    OPTION_GLOBAL followed by one OPTION_FEATURES block per exit slot.
    """

    OPTION_GLOBAL = [
        "elapsed_time",          # time since departure / free-flow trip time
        "trip_progress",         # share of free-flow trip time already covered
        "reroutes_so_far",       # number of route changes this day / 5
    ]
    OPTION_FEATURES = [
        "eta",                   # remaining time via this exit (current speeds) / ff trip time
        "gap_to_best",           # (eta - eta of the fastest exit) / ff trip time
        "congestion",            # eta / free-flow time of the same route (1 = free flow)
        "av_load",               # share of other AVs whose route uses the edges right after this exit
        "is_current",            # 1 if this exit is on the current route
        "valid",                 # 1 if this slot holds a real option, 0 if masked
    ]

    def __init__(self, agent_ids, num_options: int):
        """Create zero observations for the given AV ids and K = num_options exit slots."""
        self.agent_ids = list(agent_ids)
        self.n = len(self.OPTION_GLOBAL) + len(self.OPTION_FEATURES) * num_options
        self.observations = self.reset_observation()

    def reset_observation(self):
        """Set all observations to zero vectors."""
        self.observations = {a: np.zeros(self.n, dtype=np.float32) for a in self.agent_ids}
        return self.observations

    def observation_space(self):
        """Observation space of each AV: a Box of n features clipped to [-10, 10]."""
        return {a: Box(low=-10.0, high=10.0, shape=(self.n,), dtype=np.float32) for a in self.agent_ids}

    def __call__(self, all_agents=None):
        """Return the observations of all AVs."""
        return self.observations


class ReroutingTrafficEnvironment(TrafficEnvironment):
    """TrafficEnvironment where AVs pick an exit at every junction with >= 2 ways to the destination."""

    def __init__(self, *args,
                 num_options: int = 3,
                 min_decision_edge_length: float = 25.0,
                 roundabout_single_decision: bool = True,
                 vehicle_class: str = "passenger",
                 max_trip_minutes: float = 60.0,
                 **kwargs):
        """
        Args (in addition to TrafficEnvironment's):
            num_options: number of exit slots K = size of the action space Discrete(K).
                Action k = k-th fastest exit (by current ETA). Missing exits are masked
                (infos[agent]["action_mask"]).
            min_decision_edge_length: AVs are not asked on edges shorter than this [m].
                0 disables the filter.
            roundabout_single_decision: one decision before entering a roundabout
                instead of one per ring edge.
            vehicle_class: SUMO vehicle class used to ignore edges AVs may not use
                (footways, cycleways, rail, ...).
            max_trip_minutes: an AV still driving this many minutes after departure is
                removed and counted as arrived with travel time = max_trip_minutes
                (loops are allowed, so without it a day could last very long).
                None disables the limit.
        """
        if num_options < 2:
            raise ValueError("num_options must be >= 2")
        self.num_options = num_options
        self.min_decision_edge_length = min_decision_edge_length
        self.roundabout_single_decision = roundabout_single_decision
        self.vehicle_class = vehicle_class
        self.max_trip_minutes = max_trip_minutes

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
        self._reach_cache = {}  # (edge id, dest id) -> a path exists in the static network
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
        """Register AVs as PettingZoo agents with exit observations and a Discrete(num_options) space."""
        sorted_machine_agents = sorted(self.machine_agents, key=lambda agent: (agent.start_time, agent.id))
        self.possible_agents = [str(agent.id) for agent in sorted_machine_agents]
        self.n_agents = len(self.possible_agents)
        self.agent_name_mapping = dict(zip(self.possible_agents, range(self.n_agents)))

        self.observation_obj = _RerouteObservations(self.possible_agents, self.num_options)
        self.observations = self.observation_obj.observations
        self._observation_spaces = self.observation_obj.observation_space()
        self._action_spaces = {agent: Discrete(self.num_options) for agent in self.possible_agents}
        # action_space() is lru_cached in the base class; spaces change after mutation
        type(self).action_space.cache_clear()

    def _mask(self, n_valid: int = None) -> np.ndarray:
        """Action mask: the first n_valid actions are allowed (all if None)."""
        mask = np.zeros(self.num_options, dtype=np.int8)
        mask[: self.num_options if n_valid is None else n_valid] = 1
        return mask

    def _reset_infos(self, extra: dict = None) -> None:
        """Give every AV 'action_mask', 'arrived' and 'reroutes' in infos.

        TorchRL's PettingZooWrapper builds its info spec from env.infos right
        after reset() (when the wrapper is built), so every key used later in the
        day must already be there. Only the mask of the currently acting AV is used.
        """
        extra = extra or {}
        self.infos = {a: {"action_mask": self._mask(), "arrived": False, "reroutes": 0,
                          **extra.get(a, {})} for a in self.possible_agents}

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
            self._reset_infos()
            self._new_day_state()
            self._advance_to_next_decision()
            infos = self.infos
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
        # rewards and arrival flags describe only what happens during this step
        self._clear_rewards()
        for a in self.infos:
            self.infos[a]["arrived"] = False

        # 1) apply the action of the AV that was asked
        if self.pending is not None and self.pending[0] == agent:
            self._apply_option(agent, self.pending[1], self.pending[2], machine_action)
        self.pending = None

        # 2) run SUMO until the next AV has to decide or the day is over
        self._advance_to_next_decision()

        if self._day_over():
            self.day += 1
            self._add_reroute_stats_to_records()
            stopwatch_rewards = {a: self.rewards.get(a, 0.0) for a in self.possible_agents}
            # still needed: writes the reward column of the records and lets humans learn;
            # it also sets the end-of-day AV rewards, which are replaced by the stopwatch ones
            self._assign_rewards()
            self.rewards.update(stopwatch_rewards)
            done = not (self.day % self.number_of_days)
            self.truncations = {a: done for a in self.agents}
            self.terminations = {a: done for a in self.agents}
            self._reset_infos({a: {"reroutes": self.reroutes.get(a, 0),
                                   "arrived": self.infos[a]["arrived"]} for a in self.agents})
            self.last_episode_reroutes = dict(self.reroutes)
            self._reset_episode()
            # Multi-day episodes: immediately simulate up to the first decision of the next day.
            # Single-day episodes: the next reset() (called by TorchRL / the user) does this.
            if not done:
                self._new_day_state()
                self._advance_to_next_decision()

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
        self.non_fastest = {}
        self._weights_timestep = None
        self._clock = {}  # vid -> sim time [s] of its last decision (stopwatch)
        self.timed_out = set()  # AVs removed by the trip limit today
        self._departures = {}
        for a in getattr(self, "all_agents", []):
            self._departures.setdefault(a.start_time, []).append(a)

    def _add_reroute_stats_to_records(self) -> None:
        """Add per-vehicle reroute statistics to the day's records (columns of epN.csv).

        reroutes:    successful route changes during the day
        decisions:   how many times the vehicle was asked
        non_fastest: how many times it picked an exit other than the fastest one;
                     should go to ~0 for selfish AVs
        timed_out:   1 if the vehicle was removed by the trip limit (max_trip_minutes)
        Humans are never asked, so all are 0 for them. Every entry gets all keys,
        so the CSV has a consistent schema.
        """
        for entry in self.travel_times_list:
            vid = str(entry[kc.AGENT_ID])
            entry["reroutes"] = self.reroutes.get(vid, 0)
            entry["decisions"] = self.decisions.get(vid, 0)
            entry["non_fastest"] = self.non_fastest.get(vid, 0)
            entry["timed_out"] = int(vid in self.timed_out)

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
                    self._refresh_weights()
                    options = self._route_options(vid, edge)
                    if len(options) < 2:  # only one sensible exit right now: nothing to decide
                        continue
                    self.observations[vid] = self._build_option_observation(vid, options)
                    self.infos[vid]["action_mask"] = self._mask(len(options))
                    # options are stored, so the action refers to exactly what the AV observed
                    self.pending = (vid, edge, options)
                    self.agent_selection = vid
                    self.decisions[vid] = self.decisions.get(vid, 0) + 1
                    self._lap(vid, self.simulator.timestep)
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
            # a vehicle removed by the trip limit is already in travel_times_list;
            # ignore it if SUMO reports it again
            travel_times = [t for t in travel_times if str(t[kc.AGENT_ID]) not in self.timed_out]
            travel_times += self._enforce_trip_limit()
            self.travel_times_list.extend(travel_times)
            self._stop_clocks_on_arrival(travel_times)
            self.decision_queue.extend(self._detect_decision_points())

    def _lap(self, vid: str, now: float) -> None:
        """Stopwatch: close the AV's current decision interval and start a new one.

        If the AV has decided before, it is rewarded -(minutes since that decision).
        The first decision of the day only starts the clock.
        """
        start = self._clock.get(vid)
        if start is not None:
            self.rewards[vid] = self.rewards.get(vid, 0.0) - (now - start) / 60.0
        self._clock[vid] = now

    def _stop_clocks_on_arrival(self, travel_times) -> None:
        """Give arriving AVs the reward of their last decision and mark them as arrived.

        The arrival time is the current simulation time (for a normal arrival this
        equals start time + travel time). Teleported vehicles get a fixed penalty
        travel time in the records, which is not used here: the stopwatch counts the
        real time, so the last reward is never positive.
        """
        for entry in travel_times:
            vid = str(entry[kc.AGENT_ID])
            if vid not in self._clock:  # human, or an AV that never had to decide
                continue
            self._lap(vid, self.simulator.timestep)
            del self._clock[vid]
            self.infos[vid]["arrived"] = True

    def _enforce_trip_limit(self) -> list:
        """Remove AVs driving longer than max_trip_minutes; return their travel time entries.

        Each entry looks like the ones built by _help_step (travel time + the AV's
        action dict), with travel time = max_trip_minutes.
        """
        if self.max_trip_minutes is None:
            return []
        conn = self.simulator.sumo_connection
        limit = self.max_trip_minutes * 60.0
        active = set(conn.vehicle.getIDList())
        entries = []
        for vid in self.possible_agents:
            if vid not in active or vid in self.timed_out:
                continue
            action = self.episode_actions.get(int(vid))
            if action is None or self.simulator.timestep - action[kc.AGENT_START_TIME] < limit:
                continue
            conn.vehicle.remove(vid)
            self.simulator.waiting_vehicles.pop(vid, None)
            self.timed_out.add(vid)
            logging.info(f"Timestep #{self.simulator.timestep}: removing {vid}, "
                         f"trip longer than {self.max_trip_minutes} min")
            entries.append({kc.TRAVEL_TIME: self.max_trip_minutes, **action})
        if entries:  # drop decision requests of removed vehicles
            self.decision_queue = [(v, e) for v, e in self.decision_queue if v not in self.timed_out]
        return entries

    def _detect_decision_points(self) -> list:
        """Return (vid, edge) for AVs that just entered a new decision edge (see _has_choice)."""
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
        """True if the vehicle on `edge` should be asked which exit to take.

        Some edges never ask, they are "pass-through" edges (see _is_pass_through):
        edges of a roundabout ring and edges shorter than `min_decision_edge_length`.
        Their junctions are not lost: the last normal edge before them asks instead,
        and its options are all the ways out of the group of pass-through edges ahead
        (e.g. every exit of a roundabout = one decision before entering it).

        The vehicle is asked if there are >= 2 options that reach `dest`, however slow.
        Only edges the vehicle class may use are considered. Cached per (edge, dest).
        """
        key = (edge, dest)
        if key not in self._choice_cache:
            self._choice_cache[key] = self._compute_has_choice(edge, dest)
        return self._choice_cache[key]

    def _reachable(self, edge, dest_edge) -> bool:
        """True if `dest_edge` can be reached from `edge` (static network, vehicle class). Cached."""
        key = (edge.getID(), dest_edge.getID())
        if key not in self._reach_cache:
            path, _ = self._net.getFastestPath(edge, dest_edge, vClass=self.vehicle_class)
            self._reach_cache[key] = path is not None
        return self._reach_cache[key]

    def _is_pass_through(self, edge) -> bool:
        """True if no decision is asked on this edge (roundabout ring or very short edge)."""
        if self.roundabout_single_decision and edge.getID() in self._roundabout_edges:
            return True
        return edge.getLength() < self.min_decision_edge_length

    def _compute_has_choice(self, edge: str, dest: str) -> bool:
        """Uncached version of _has_choice: count the options that can reach `dest`."""
        e = self._net.getEdge(edge)
        if self._is_pass_through(e):
            return False

        dest_edge = self._net.getEdge(dest)
        n = sum(1 for option, _, _ in self._options(e, dest_edge)
                if option is dest_edge or self._reachable(option, dest_edge))
        return n >= 2

    def _options(self, edge, dest_edge) -> list:
        """Ways to continue after `edge`, as (option_edge, cost_before, head).

        Starts from the edges leaving the junction at the end of `edge`. Pass-through
        edges (roundabout ring, very short edges) are followed further, so the options are
        the first normal edges reached after them (or the destination). cost_before is the
        free-flow time spent on pass-through edges before reaching the option, and head is
        the tuple of those pass-through edge ids (in driving order). Each option is listed
        once, with its cheapest cost (Dijkstra order).
        """
        options = []
        reached = set()
        heap = []
        counter = 0  # tie-breaker, edges are not comparable
        for out in edge.getOutgoing():
            if out.allows(self.vehicle_class):
                heapq.heappush(heap, (0.0, counter, out, ())); counter += 1

        explored = 0
        while heap:
            cost_before, _, e, head = heapq.heappop(heap)
            if e.getID() in reached:
                continue
            reached.add(e.getID())

            if e is dest_edge or not self._is_pass_through(e) or explored >= self.MAX_LOOKAHEAD_EDGES:
                options.append((e, cost_before, head))
                continue

            explored += 1
            cost_after = cost_before + self._ff_time[e.getID()]
            new_head = head + (e.getID(),)
            for out in e.getOutgoing():
                if out.allows(self.vehicle_class) and out.getID() not in reached:
                    heapq.heappush(heap, (cost_after, counter, out, new_head)); counter += 1
        return options

    ##################################
    ######## Exits & actions #########
    ##################################

    def _route_options(self, vid: str, edge: str) -> list:
        """Exits of the junction ahead of AV `vid` on `edge`, each with a full route.

        Each option is a dict: edge (exit id), route ([edge] + pass-through edges +
        fastest path from the exit to the destination), eta (current travel times),
        ff (free-flow time of that route) and is_current (exit lies on the current route).
        Only exits that cannot reach the destination are dropped; loops are allowed.
        Sorted by eta (index 0 = fastest), at most num_options. Call _refresh_weights() first.
        """
        conn = self.simulator.sumo_connection
        dest = self._dest_edge[vid]
        dest_edge = self._net.getEdge(dest)
        remaining = set(conn.vehicle.getRoute(vid)[conn.vehicle.getRouteIndex(vid):])

        options = []
        for opt, _, head in self._options(self._net.getEdge(edge), dest_edge):
            oid = opt.getID()
            if opt is dest_edge:
                tail = [oid]
            else:
                # skip exits with no path to dest (e.g. one-way streets) before asking SUMO,
                # otherwise findRoute prints "No connection between edge ... found"
                if not self._reachable(opt, dest_edge):
                    continue
                tail = list(conn.simulation.findRoute(oid, dest).edges)
                if not tail:  # unreachable
                    continue
            route = [edge] + list(head) + tail
            options.append({
                "edge": oid,
                "route": route,
                "eta": self._route_eta(route),
                "ff": max(sum(self._ff_time[e] for e in route), 1.0),
                "is_current": oid in remaining,
            })

        options.sort(key=lambda o: o["eta"])
        return options[: self.num_options]

    # number of edges right after the junction used to measure how many AVs plan to go there
    AV_LOAD_EDGES = 5

    def _build_option_observation(self, vid: str, options: list) -> np.ndarray:
        """Observation: OPTION_GLOBAL + one OPTION_FEATURES block per exit slot.

        Slots without an option stay zero (valid = 0) and are masked in the action space.
        """
        conn = self.simulator.sumo_connection
        agent = next(a for a in self.machine_agents if str(a.id) == vid)
        ff_trip = self._ff_trip[vid]
        route = conn.vehicle.getRoute(vid)
        ff_remaining = sum(self._ff_time[e] for e in route[conn.vehicle.getRouteIndex(vid):])

        # remaining routes of the other AVs currently driving
        active = set(conn.vehicle.getIDList())
        others = [set(conn.vehicle.getRoute(a)[max(conn.vehicle.getRouteIndex(a), 0):])
                  for a in self.possible_agents if a != vid and a in active]
        n_others = max(len(self.possible_agents) - 1, 1)

        n_global = len(_RerouteObservations.OPTION_GLOBAL)
        n_block = len(_RerouteObservations.OPTION_FEATURES)
        obs = np.zeros(self.observation_obj.n, dtype=np.float32)
        obs[:n_global] = [
            (self.simulator.timestep - agent.start_time) / ff_trip,  # elapsed / ff trip time
            1.0 - ff_remaining / ff_trip,                            # trip progress
            self.reroutes.get(vid, 0) / 5.0,                         # route changes so far / 5
        ]

        best = options[0]["eta"]
        for k, o in enumerate(options):
            near = set(o["route"][1:1 + self.AV_LOAD_EDGES])  # edges right after the junction
            load = sum(1 for r in others if r & near)
            i = n_global + n_block * k
            obs[i:i + n_block] = [
                o["eta"] / ff_trip,              # remaining time via this exit
                (o["eta"] - best) / ff_trip,     # how much slower than the fastest exit
                o["eta"] / o["ff"],              # congestion of this option
                load / n_others,                 # share of other AVs planning to use it
                float(o["is_current"]),          # exit is on the current route
                1.0,                             # valid slot
            ]
        return np.clip(obs, -10.0, 10.0)

    def _apply_option(self, vid: str, edge: str, options: list, action) -> None:
        """Drive through exit `action`, then follow the fastest route from it to the destination."""
        if action is None:
            return
        k = int(action)
        if not 0 <= k < len(options):  # should not happen when the mask is used
            logging.warning(f"Masked action {k} chosen by vehicle {vid} "
                            f"({len(options)} options), using 0")
            k = 0
        opt = options[k]
        try:
            self.simulator.sumo_connection.vehicle.setRoute(vid, opt["route"])
        except Exception as e:  # e.g. vehicle too close to the junction
            logging.warning(f"setRoute failed for vehicle {vid} on edge {edge}: {e}")
            return
        if not opt["is_current"]:
            self.reroutes[vid] = self.reroutes.get(vid, 0) + 1
        if k > 0:
            self.non_fastest[vid] = self.non_fastest.get(vid, 0) + 1

    def _refresh_weights(self) -> None:
        """Load current edge travel times into SUMO's routing weights (once per timestep)."""
        if self._weights_timestep == self.simulator.timestep:
            return
        conn = self.simulator.sumo_connection
        for e in self._normal_edges:
            conn.edge.adaptTraveltime(e, conn.edge.getTraveltime(e))
        self._weights_timestep = self.simulator.timestep

    def _route_eta(self, edges) -> float:
        """Estimated travel time of a list of edges, using the current edge travel times."""
        conn = self.simulator.sumo_connection
        return sum(conn.edge.getAdaptedTraveltime(e, self.simulator.timestep) for e in edges)