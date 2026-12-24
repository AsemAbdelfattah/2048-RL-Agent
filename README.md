# 2048 RL Agent

An agent that learned to play 2048 by reinforcement learning. It reaches the 32768 tile in about 30% of its games, without searching ahead and without being given any strategy.

**[Watch it play, or play against it](https://2048-dqn-agent.replit.app/)**

## How it works

A single neural network can learn to play 2048 well, but it struggles with the rare positions near the end of a long game. This agent is therefore a relay of seven networks, and each of them plays one stage of the game. The stages are based on the sum of all tiles on the board, which grows by 2 or 4 with every move. When the sum reaches a set value, the next network takes over.

Each network estimates the value of a board right after a move, before the new tile appears (the afterstate). It learns these values by temporal-difference learning. The only feedback is the points the game gives for each merge.

The networks are trained from the last stage to the first. Each one can then learn which positions the network after it rates highly. Training for the later stages starts from positions that the agent reached in its own earlier games.

## Results

Average scores over new games. None of these players searches ahead.

| Player | Training | Average score | Reaches 32768 |
|---|---|---|---|
| One network | 357 million moves | 300,792 | 0.05% |
| Relay of four networks, average of three training runs | 357 million moves | 330,113 | 17.3% |
| [Wang and Matsuzaki, 2026](https://doi.org/10.1109/TG.2025.3606517), one network | 2,250 million moves | 337,168 | 19.7% |
| [Wang, 2025](https://doi.org/10.32149/0002000372), one network | up to 4,750 million moves | 364,083 | 23.3% |
| **Relay of seven networks** | **617 million moves** | **377,299** | **30.0%** |
| [Guei, Chen and Wu, 2021](https://arxiv.org/abs/2111.11090), lookup tables | over 200 million games | 412,492 | 33.6% |

Two points matter when reading this table:

- **Results vary between training runs.** The relay of seven networks was trained only once. The three runs of the smaller relay averaged between 302,050 and 353,466 points, so another run of the full relay could also score much higher or lower.
- **The relay has more weights.** Its seven networks have 13.8 million in total, compared with 2.9 million for the single networks. How much of the difference this explains was not measured.

The [project README](RL-online/README.md#relay) describes the tests, the separate checks and the limitations in full.

## Run it yourself

You need Python 3.10 or later. The trained networks are included.

```bash
git clone https://github.com/AsemAbdelfattah/2048-RL-Agent.git
cd 2048-RL-Agent/RL-online
pip install -r requirements.txt
python web/app.py --port 5050
```

Then open http://localhost:5050.

## What is in this repository

- [`RL-online/`](RL-online) holds the training code, the tests, the trained networks and the web app.
- The files next to it set up the live site on Replit.

Built by Asem Abdelfattah: [asem@asem.build](mailto:asem@asem.build)
