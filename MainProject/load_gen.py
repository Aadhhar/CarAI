from car import Car
from agent import Agent
from neural_network import NeuralNetwork
import random
import numpy as np

carry_to_next_gen = 30
generation_duration = 60000

elites = 5
mutated_clones = 40
uniform_crossover_clones = 45
random_new = 10

mutation_rate = 0.1
mutation_strength = 0.1


def load_generation(
    cars, screen, player_sprite, player_pos, gen_number, top_cars_last_gen
):
    agents = []
    fitnesses = {}
    if gen_number == 1:
        for i in range(cars):
            agent = Agent(
                Car(screen, player_sprite, player_pos.copy(), 90, 0),
                NeuralNetwork([6, 8, 8, 4]),
            )
            fitnesses[agent] = agent.fitness
            agents.append(agent)
    else:
        parameters = []
        parameters += mutate(top_cars_last_gen, mutated_clones)
        parameters += uniform_crossover(top_cars_last_gen, uniform_crossover_clones)

        for i in top_cars_last_gen[:elites]:
            params = i.get_params()
            agent = Agent(
                Car(screen, player_sprite, player_pos.copy(), 90, 0),
                NeuralNetwork([6, 8, 8, 4], load_new=False),
            )
            agent.set_params(params)
            fitnesses[agent] = agent.fitness
            agents.append(agent)

        for i in parameters:
            agent = Agent(
                Car(screen, player_sprite, player_pos.copy(), 90, 0),
                NeuralNetwork([6, 8, 8, 4], load_new=False),
            )
            agent.set_params(i)
            fitnesses[agent] = agent.fitness
            agents.append(agent)

        for i in range(random_new):
            agent = Agent(
                Car(screen, player_sprite, player_pos.copy(), 90, 0),
                NeuralNetwork([6, 8, 8, 4]),
            )
            fitnesses[agent] = agent.fitness
            agents.append(agent)

    return agents, fitnesses


def run_generation(agents, screen, track, bg_mask, dt, checkpoints, fitnesses):
    for agent in agents:
        if agent.car.alive:
            screen.blit(agent.car.sprite, agent.car.position)
            agent.update(track, bg_mask, dt, checkpoints)
            fitnesses[agent] = agent.fitness

    return fitnesses


def mutate(top_cars_last_gen, mutated):
    params = []
    for i in range(mutated):
        parent = random.choice(top_cars_last_gen)
        weights = []
        biases = []
        for j in range(len(parent.nn.weights)):
            mutation_mask_weights = (
                np.random.random(parent.nn.weights[j].shape) < mutation_rate
            )
            noise_weights = np.random.normal(
                0, mutation_strength, parent.nn.weights[j].shape
            )
            weights.append(parent.nn.weights[j] + mutation_mask_weights * noise_weights)

            mutation_mask_biases = (
                np.random.random(parent.nn.biases[j].shape) < mutation_rate
            )
            noise_biases = np.random.normal(
                0, mutation_strength, parent.nn.biases[j].shape
            )
            biases.append(parent.nn.biases[j] + mutation_mask_biases * noise_biases)

        params.append([weights, biases])

    return params


def uniform_crossover(top_cars_last_gen, uniform_crossover_clones):
    params = []
    for i in range(uniform_crossover_clones):
        parent1, parent2 = random.sample(top_cars_last_gen, 2)
        weights = []
        biases = []

        for j in range(len(parent1.nn.weights)):
            mask_weights = np.random.random(parent1.nn.weights[j].shape) < 0.5
            mask_weights_inverted = np.logical_not(mask_weights)

            weights.append(
                mask_weights * parent1.nn.weights[j]
                + mask_weights_inverted * parent2.nn.weights[j]
            )

            mask_biases = np.random.random(parent1.nn.biases[j].shape) < 0.5
            mask_biases_inverted = np.logical_not(mask_biases)

            biases.append(
                mask_biases * parent1.nn.biases[j]
                + mask_biases_inverted * parent2.nn.biases[j]
            )

        params.append([weights, biases])

    return params
