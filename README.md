# PAMRIS

**preference-aware multi-objective reinforcement learning method for microservice instance selection**

## Model Overview

PAMRIS is a novel model designed to tackle the critical challenge of selecting optimal microservice instances for requests within dynamic edge computing environments. These environments are characterized by:


* Time-varying network conditions

* Numerous interdependent microservice instances

* Dynamic request generation patterns

The model intelligently navigates this complexity to jointly optimize request SLA satisfaction, end-to-end delay, and node load balancing under a multi-objective MOMDP formulation.

## Key Components

The primary components of this work are as follows:



1. **Edge-Enhanced Graph Attention Network**

   Description: Enhances the standard Graph Attention Network (GAT) by incorporating specific edge features, allowing the model to better capture the complex relationships and states between interdependent microservice instances and edge servers.

   Relevant Codes: EGAT.py, GAT.py

2. **Action Space Partition and Invalid Action Masking**

   Description: Effectively manages the large and complex action space by partitioning it into logical segments. This is combined with invalid action masking to prevent the selection of unavailable or inappropriate microservice instances, significantly improving learning efficiency and stability.

   Relevant Codes: AdvancedAgent.py

3. **Improved Action Exploration with Noisy Networks and Hierarchical Noise Control**

   Description: Integrates Noisy Networks into the reinforcement learning agent to replace the conventional epsilon-greedy strategy, and further introduces a hierarchical cooperative exploration scheme (HCES) that adaptively schedules the noise scale according to the current load-balance situation, leading to better policy discovery.

   Relevant Codes: NoisyNet.py, SystemPlatform.py

4. **Enhanced Experience Replay with Gradient Surgery**

   Description: Improves the experience replay mechanism by integrating gradient surgery techniques. This approach helps to mitigate the issue of conflicting gradients when learning from a batch of diverse experiences, resulting in more stable and convergent training.

   Relevant Codes: PCGrad.py, Memory.py, SumTree.py

5. **Competition-Driven Preference Selection (CDPS)**

   Description: Maintains a preference library covering different trade-offs between delay and load balancing, and selects the winner preference for each decision step via a tournament competition among K candidates, balancing online Q-value estimation with historical scores.

   Relevant Codes: tournament\_preference.py

6. **Preference-Conditioned Q-Network**

   Description: Embeds the selected preference vector into the state and stores it with each transition in the replay buffer, so that the Q-network learns preference-conditioned value estimates and different preferences lead to different decision behaviors.

   Relevant Codes: AdvancedAgent.py, SystemPlatform.py

## Environment

We develop our codes in the following environment using PyCharm

CUDA==12.6

Python==3.12.7

torch==2.7.0+cu126

## How to run the codes

Please run the codes in the SystemPlatform.py file.

```
if __name__ == "__main__":
    # sp.resume_train(episodes=150)   # uncomment to train
    ckpt = 29
    sp.test_agent(break_point=ckpt, episodes=10)
```