# Adaptive Chemotherapy Scheduling via Reinforcement Learning

This project explores how reinforcement learning (RL) can be used to discover adaptive chemotherapy treatment strategies. An RL agent learns dosing policies that balance three competing dynamics: tumor reduction, treatment toxicity, and the evolution of drug resistance.

The environment simulates tumor growth and treatment effects, allowing RL agents to learn effective policies through interaction with a virtual patient model.

# Overview

Traditional chemotherapy often uses maximum tolerated dose (MTD) strategies that aggressively target tumor cells but can lead to severe toxicity and rapid emergence of resistant cancer cells.

This project investigates whether RL can discover adaptive dosing strategies that manage resistance and toxicity while effectively reducing tumor burden.

Two RL algorithms are evaluated:

* Proximal Policy Optimization (PPO)
* Deep Q-Network (DQN)

Their performance is compared against several clinical-inspired heuristic policies.

# Environment

The treatment problem is modeled as a finite-horizon Markov Decision Process.

## State

The environment state consists of:

* `x`: tumor burden
* `y`: accumulated toxity
* `z`: resistance fraction


## Actions

The agent chooses among four dosing actions:

| Actions | Description|
|---------|------------|
| 0       | Treatment holiday |
| 1       | Low dose |
| 2       | Medium dose |
| 3       | High dose |

## Dynamics

The simulator models:

* Gompertzian tumor growth
* Drug-induced tumor kill
* Toxicity accumulation and decay
* Resistance evolution

High doses increase resistance while lower doses allow resistance to decay, creating a tradeoff between immediate tumor reduction and long-term treatment effectiveness.

## Reward Function

The reward balances treatment goals:

* Penalize tumor burden
* Penalize toxicity cost
* Penalize resistance
* Encourage survival

Terminal rewards:

* Positive reward for tumor elimination
* Negative reward for toxicity-induced death

# Baseline Policies

RL policies are compared against several heuristic treatment strategies:

* Maximum Tolerated Dose (MTD)
* Bang-Bang control
* Adaptive therapy
* Escalating dosing
* Metronomic therapy

# Results

In the challenging treatment scenario:

| Policy | Cure Rate |
|--------|-----------|
| PPO | 92% |
| MTD | 32% |
| DQN | 0%|

PPO learns an adaptive dosing strategy that cycles treatment intensity to manage resistance while controlling toxicity.

# Key Insight

The experiments highlight a structural difference between algorithms:

* PPO uses stochastic policies and entropy regularization, enabling exploration of coordinated multi-step strategies.
* DQN relies on epsilon-greedy exploration, which struggles to discover long-horizon treatment plans.

This makes policy-gradient methods better suited for problems requiring temporally extended decision making.