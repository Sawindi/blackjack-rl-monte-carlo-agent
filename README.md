# Blackjack Monte Carlo Reinforcement Learning Project

## Overview
This project implements a simulated Blackjack environment and compares Monte Carlo Exploring Starts (ES), On-Policy First-Visit Monte Carlo Control and Simple baseline policy. The goal is to learn an optimal Hit/Stick strategy and compare performance using generated results and visualisations.

## Requirements
Install required libraries => pip install -r requirements.txt

Main libraries: numpy, matplotlib, seaborn, tqdm

To run => python main.py

## Outputs
Running the project will generate: 
- Training convergence graph
- Policy heatmaps
- 3D value function plots
- Win/loss/draw performance metrics

All result images are saved in results/

## Example Performance
- Monte Carlo ES => Win rate = ~43%  Loss rate = ~48%
- On-Policy MC => Win rate = ~43%  Loss rate = ~48%
- Baseline => Win rate = ~29%  Loss rate = ~65%

## Additional Experiments and Analysis

### Effect of Exploration Rate (Epsilon)

Different epsilon values were tested for the On-Policy Monte Carlo agent:

| Epsilon | Win Rate | Avg Reward |
|--------|---------|-----------|
| 0.05 | 0.4276 | -0.0548 |
| 0.10 | 0.4319 | -0.0446 |
| 0.30 | 0.4308 | -0.0493 |

The results show that epsilon = 0.10 provides the best balance between exploration and exploitation.  
Lower epsilon reduces exploration, while higher epsilon introduces too much randomness.

---

### Effect of Training Episodes

Performance was evaluated with different numbers of training episodes:

| Episodes | Win Rate | Avg Reward |
|---------|---------|-----------|
| 100k | 0.4253 | -0.0588 |
| 300k | 0.4282 | -0.0529 |
| 500k | 0.4315 | -0.0467 |

Increasing the number of episodes improves performance, as the agent learns from more experience.  
However, improvements become smaller at higher values, indicating convergence.

## Reference
Based on concepts from:
Sutton, R.S., & Barto, A.G. (2018). Reinforcement Learning: An Introduction.
