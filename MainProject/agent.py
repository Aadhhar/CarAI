from car import Car
from neural_network import NeuralNetwork
import numpy as np


class Agent:
    def __init__(self, car: Car, nn: NeuralNetwork):
        self.car = car
        self.nn = nn
        self.fitness = 0
        self.checkpoints_hit = []

    def get_inputs(self, track_mask):
        distances = self.car.get_ray_cast_distances(track_mask, 1280, 5, 10)
        speed = self.car.get_normalized_speed()

        final_input = np.append(distances, speed)
        return final_input

    def decide(self, track_mask):
        output = self.nn.forward(self.get_inputs(track_mask))
        for i in range(len(output)):
            if output[i] < 0.5:
                output[i] = False
            else:
                output[i] = True

        return output

    def update(self, track, track_mask, dt, checkpoints: list):
        if not self.car.alive:
            return

        keys = self.decide(track_mask)

        self.car.update(keys, dt)
        self.car.detect_collision(track)
        hit = self.car.detect_checkpoint(checkpoints, self.checkpoints_hit)
        if hit[0]:
            self.checkpoints_hit.append(hit[1])
            self.get_fitness(checkpoints)

    def get_fitness(self, checkpoints):
        if checkpoints[0] in self.checkpoints_hit:
            self.fitness += 100
            if checkpoints[1] in self.checkpoints_hit:
                self.fitness += 100
                if checkpoints[2] in self.checkpoints_hit:
                    self.fitness += 100
                    if checkpoints[3] in self.checkpoints_hit:
                        self.fitness += 100

    def get_params(self):
        return (self.nn.weights, self.nn.biases)

    def set_params(self, params):
        self.nn.load_params(params)
