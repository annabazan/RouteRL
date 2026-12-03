# Variant: AVs decide en route which of K exits of the junction ahead to take
# (then the fastest route from that exit to the destination).
# Based on main.py. Differences are marked with  # [change]
#
# Usage:
#   python main_rerouting.py                                   # K=3, selfish AVs
#   python main_rerouting.py --behavior cooperative            # K=3, cooperative AVs
#   python main_rerouting.py --num-options 2                   # K=2

# Introduction to the TrafficEnvironment

# TrafficEnvironment integrates multi-agent reinforcement learning (MARL) with
# a microscopic traffic simulation tool to explore the potential of MARL in optimizing urban route choice.
# The aim of the framework is to simulate the coexistence of human drivers and Automated Vehicles (AVs) in city networks.


import argparse
import sys
import os
from tqdm import tqdm

import torch
from tensordict.nn import TensorDictModule, TensorDictSequential
from torchrl.envs.libs.pettingzoo import PettingZooWrapper
from torchrl.envs.transforms import TransformedEnv, RewardSum
from torch import nn
from torchrl.collectors import SyncDataCollector
from torchrl.data import TensorDictReplayBuffer
from torchrl.data.replay_buffers.samplers import SamplerWithoutReplacement
from torchrl.data.replay_buffers.storages import LazyTensorStorage
from torchrl.modules import EGreedyModule, QValueModule, SafeSequential
from torchrl.modules.models.multiagent import MultiAgentMLP
from torchrl.objectives import SoftUpdate, ValueEstimators, DQNLoss

sys.path.append(os.path.abspath(os.path.join(os.getcwd(), '../')))

from routerl import ReroutingTrafficEnvironment  # [change]

if __name__ == "__main__":
    # [change] command line flags
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-options", type=int, default=3,
                        help="number of exit slots K = size of the action space")
    parser.add_argument("--behavior", default="selfish",
                        help="AV reward: selfish, cooperative, collaborative, social, altruistic, ...")
    parser.add_argument("--max-detour-ratio", type=float, default=2.0,
                        help="offer a slower exit only if its ETA <= this x the fastest exit's ETA")
    parser.add_argument("--max-trip-ratio", type=float, default=2.0,
                        help="offer a slower exit only while elapsed + ETA <= this x free-flow trip time")
    args = parser.parse_args()

    #### Define hyperparameters
    # Sampling
    frames_per_batch = 100  # Number of team frames collected per training iteration
    # [change] one frame = one en-route decision; on ingolstadt ~100 decisions/day,
    # so 50 x 100 frames is roughly 50 training days
    n_iters = 50  # Number of sampling and training iterations
    total_frames = frames_per_batch * n_iters

    # Training
    num_epochs = 1  # Number of optimization steps per training iteration
    minibatch_size = 16  # Size of the mini-batches in each optimization step
    lr = 3e-3  # Learning rate
    max_grad_norm = 5.0  # Maximum norm for the gradients
    memory_size = 5_000  # Size of the replay buffer
    tau = 0.05
    gamma = 0.99  # discount factor
    exploration_fraction = 1 / 3  # Fraction of frames over which the exploration rate is annealed

    eps = 1 - tau
    eps_init = 0.99
    eps_end = 0

    mlp_depth = 2
    mlp_cells = 32

    # Human learning phase
    human_learning_episodes = 100
    new_machines_after_mutation = 10

    training_episodes = (frames_per_batch / new_machines_after_mutation) * n_iters

    # [change] network and per-network output folders (RouteRL clears the records folder at start)
    network_name = "ingolstadt"
    run_name = f"{network_name}_K{args.num_options}_{args.behavior}"  # [change] one folder per variant
    records_folder = f"training_records_{run_name}"
    plots_folder = f"plots_{run_name}"

    env_params = {
        "agent_parameters": {
            "num_agents": 100,
            "new_machines_after_mutation": new_machines_after_mutation,
            "human_parameters": {
                "model": "gawron"
            },
            "machine_parameters":
                {
                    "behavior": args.behavior,  # [change]
                }
        },
        "simulator_parameters": {
            "network_name": network_name  # [change]
        },
        "plotter_parameters": {
            "records_folder": records_folder,  # [change]
            "plots_folder": plots_folder,  # [change]
            # [change] one TorchRL frame = one en-route decision (not one day), so the number of
            # training days is not known in advance -> only mark the mutation
            "phases": [0, human_learning_episodes],
            "phase_names": ["Human learning", "Mutation - Machine learning"],
            "plot_choices": "basic",  # [change] action plots assume action = route index
            "smooth_by": 50,
        },
        "path_generation_parameters":
            {
                "number_of_paths": 2,
                "beta": -5,
            }
    }

    device = (
        torch.device(0)
        if torch.cuda.is_available()
        else torch.device("cpu")
    )

    print("device is: ", device)

    #### Environment initialization

    # In this example, the environment initially contains only human agents.


    # In our setup, road networks initially consist of human agents, with AVs introduced later. However, RouteRL is flexible and can operate with only AV agents, only human agents, or a mix of both.

    env = ReroutingTrafficEnvironment(
        seed=42, save_detectors_info=False,
        num_options=args.num_options,  # [change]
        max_detour_ratio=args.max_detour_ratio,  # [change]
        max_trip_ratio=args.max_trip_ratio,  # [change]
        **env_params,
    )

    print("Number of total agents is: ", len(env.all_agents), "\n")
    print("Number of human agents is: ", len(env.human_agents), "\n")
    print("Number of machine agents (autonomous vehicles) is: ", len(env.machine_agents), "\n")

    # Reset the environment and the connection with SUMO
    env.start()

    #### Human learning
    for episode in range(human_learning_episodes):
        env.step()

    print("--------- Mutation ---------")

    #### Mutation
    # Mutation: a portion of human agents are converted into machine agents (autonomous vehicles).
    env.mutation()

    print("Number of total agents is: ", len(env.all_agents), "\n")
    print("Number of human agents is: ", len(env.human_agents), "\n")
    print("Number of machine agents (autonomous vehicles) is: ", len(env.machine_agents), "\n")

    print(env.machine_agents)

    # PettingZoo environment wrapper
    group = {'agents': [str(machine.id) for machine in env.machine_agents]}

    env = PettingZooWrapper(
        env=env,
        use_mask=True,
        categorical_actions=True,
        done_on_any=False,
        group_map=group,
        device=device
    )

    # TorchRL environment transforms
    env = TransformedEnv(
        env,
        RewardSum(in_keys=[env.reward_key], out_keys=[("agents", "episode_reward")]),
    )

    # Policy network
    net = MultiAgentMLP(
        n_agent_inputs=env.observation_spec["agents", "observation"].shape[-1],
        n_agent_outputs=env.action_spec.space.n,
        n_agents=env.n_agents,
        centralised=False,
        share_params=False,
        device=device,
        depth=mlp_depth,
        num_cells=mlp_cells,
        activation_class=nn.ReLU,
    )

    module = TensorDictModule(
        net, in_keys=[("agents", "observation")], out_keys=[("agents", "action_value")]
    )

    # [change] the env puts an "action_mask" in infos (exits that do not exist are masked);
    # PettingZooWrapper exposes it under this key, Q-values of masked actions are ignored
    action_mask_key = ("agents", "action_mask")

    value_module = QValueModule(
        action_value_key=("agents", "action_value"),
        action_mask_key=action_mask_key,  # [change]
        out_keys=[
            env.action_key,
            ("agents", "action_value"),
            ("agents", "chosen_action_value"),
        ],
        spec=env.action_spec,
        action_space=None,
    )

    qnet = SafeSequential(module, value_module)

    qnet_explore = TensorDictSequential(
        qnet,
        EGreedyModule(
            eps_init=eps_init,
            eps_end=eps_end,
            annealing_num_steps=int(total_frames * exploration_fraction),
            action_key=env.action_key,
            action_mask_key=action_mask_key,  # [change] explore only among existing exits
            spec=env.action_spec,
        ),
    )

    # Collector
    collector = SyncDataCollector(
        env,
        qnet_explore,
        device=device,
        storing_device=device,
        frames_per_batch=frames_per_batch,
        total_frames=total_frames,
    )

    # Replay buffer
    replay_buffer = TensorDictReplayBuffer(
        storage=LazyTensorStorage(memory_size, device=device),
        sampler=SamplerWithoutReplacement(),
        batch_size=minibatch_size,
    )

    # IQL loss function
    loss_module = DQNLoss(qnet, delay_value=True)

    loss_module.set_keys(
        action_value=("agents", "action_value"),
        action=env.action_key,
        value=("agents", "chosen_action_value"),
        reward=env.reward_key,
        done=("agents", "done"),
        terminated=("agents", "terminated"),
    )

    loss_module.make_value_estimator(ValueEstimators.TD0, gamma=gamma)
    target_net_updater = SoftUpdate(loss_module, eps=eps)

    optim = torch.optim.Adam(loss_module.parameters(), lr)

    # Training loop
    for i, tensordict_data in tqdm(enumerate(collector), total=n_iters, desc="Training"):

        current_frames = tensordict_data.numel()
        data_view = tensordict_data.reshape(-1)
        replay_buffer.extend(data_view)

        training_tds = []

        ## Update the policies of the learning agents
        for _ in range(num_epochs):
            for _ in range(frames_per_batch // minibatch_size):
                subdata = replay_buffer.sample()
                loss_vals = loss_module(subdata)
                training_tds.append(loss_vals.detach())

                loss_value = loss_vals["loss"]
                loss_value.backward()

                total_norm = torch.nn.utils.clip_grad_norm_(loss_module.parameters(), max_grad_norm)
                training_tds[-1].set("grad_norm", total_norm.mean())

                optim.step()
                optim.zero_grad()
            target_net_updater.step()

        qnet_explore[1].step(frames=current_frames)  # Update exploration annealing
        collector.update_policy_weights_()

        training_tds = torch.stack(training_tds)

    collector.shutdown()

    # Testing phase
    num_episodes = 20
    for episode in range(num_episodes):
        # [change] number of decisions per day varies -> roll out until the day ends
        env.rollout(max_steps=100_000, policy=qnet, break_when_any_done=True)  # greedy policy

    # Plot the training of the agents
    env.plot_results()

    # Close the connection with SUMO.
    env.stop_simulation()