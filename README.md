# CarAI

A self-driving car simulation that uses artificial neural networks and genetic algorithms to evolve autonomous driving agents.

Built from scratch using Python, NumPy and Pygame, without machine learning frameworks such as TensorFlow or PyTorch.

## Features

- Autonomous car navigation
- Ray-cast environmental sensors
- Custom feedforward neural network
- Genetic algorithm-based training
- Gaussian mutation
- Uniform crossover
- Elitism and random population injection
- Checkpoint-based fitness evaluation
- Accelerated simulation using fixed timesteps
- Neural network parameter saving and loading
- Real-time training statistics

## How It Works

Each car is controlled by a neural network that receives information about its surroundings and current velocity.

The cars navigate a track, earning fitness based on their performance. At the end of each generation, the best-performing agents are selected to produce the next generation through mutation and crossover.

Over successive generations, the population evolves increasingly effective driving behaviour.

## Neural Network Architecture

The neural network is implemented entirely from scratch using NumPy.

```text
Input Layer       Hidden Layer 1     Hidden Layer 2     Output Layer
  6 neurons   →     8 neurons    →     8 neurons    →    4 neurons
```

### Inputs

- Five ray-cast sensor distances
- Normalized car speed

### Outputs

- W — Accelerate
- A — Steer left
- S — Brake / Reverse
- D — Steer right

### Network Specifications

| Parameter | Value |
|---|---|
| Architecture | 6–8–8–4 |
| Hidden activation | Tanh |
| Output activation | Sigmoid |
| Weights | 144 |
| Biases | 20 |
| Trainable parameters | 164 |

## Neuroevolution

The next generation is created using four reproduction strategies:

| Strategy | Description |
|---|---|
| Elitism | Preserves the best-performing agents |
| Mutation | Introduces Gaussian noise into selected parameters |
| Uniform crossover | Combines parameters from two selected parents |
| Random immigrants | Introduces entirely new neural networks |

The neural networks are evolved without backpropagation or gradient descent.

## Installation

Clone the repository:

```bash
git clone https://github.com/aadhhar/CarAI.git
cd CarAI
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Running the Simulation

```bash
cd MainProject
python3 generational_run.py
```

## Project Structure

```text
CarAI/
├── Images/
├── TrackLayers/
├── MainProject/
│   ├── models/
│   ├── agent.py
│   ├── car.py
│   ├── checkpoints.py
│   ├── generational_run.py
│   ├── load_gen.py
│   ├── main.py
│   ├── neural_network.py
│   ├── track.py
│   └── utils.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Technologies

- Python
- NumPy
- Pygame

## Future Improvements

- [ ] Headless training mode
- [ ] Optimized ray casting
- [ ] Parallel agent simulation
- [ ] Fitness visualization across generations
- [ ] Interactive neural network visualization
- [ ] Training across multiple tracks
- [ ] Adaptive mutation rates
- [ ] Graphical training configuration

## Project Motivation

CarAI is an experimental project developed to explore neural networks, evolutionary algorithms, autonomous navigation and simulation by implementing the underlying algorithms from scratch.