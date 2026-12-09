import pygame
from car import Car
from track import Track
from agent import Agent
from neural_network import NeuralNetwork
from checkpoints import Checkpoint
import load_gen

cars = 100
carry_to_next_gen = 30

pygame.init()
SCREEN_WIDTH = 1280
SCREEN_HEIGHT = 720
screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
checkpoint_list = [
    "Images/image(1).png",
    "Images/image(2).png",
    "Images/image(3).png",
    "Images/image(4).png",
]
clock = pygame.time.Clock()
running = True
dt = 0


bg_image = pygame.image.load("Images/track1.png").convert()
bg_image = pygame.transform.scale(bg_image, (SCREEN_WIDTH, SCREEN_HEIGHT))

bg_mask = pygame.image.load("Images/track1mask.png")
bg_mask = pygame.transform.scale(bg_mask, (SCREEN_WIDTH, SCREEN_HEIGHT))

bg_mask_rect = bg_mask.get_rect()

bg_mask = pygame.mask.from_threshold(
    bg_mask,
    (255, 255, 255),
    threshold=(20, 20, 20, 255),
)

track = Track(bg_mask, bg_mask_rect)

checkpoints = []

for i in checkpoint_list:
    checkpoint = Checkpoint(i, SCREEN_WIDTH, SCREEN_HEIGHT)
    checkpoints.append(checkpoint)


player_pos = pygame.Vector2(140, 340)

player_sprite = pygame.image.load(
    "Images/Electric Blue Supercar Sprite.png"
).convert_alpha()
player_sprite = pygame.transform.scale(player_sprite, (64, 64))
player_sprite = pygame.transform.rotate(player_sprite, -90)

# player = Car(screen, player_sprite, player_pos, 90, 0)
agents = []
fitnesses = {}

for i in range(cars):
    agent = Agent(
        Car(screen, player_sprite, player_pos, 90, 0), NeuralNetwork([6, 8, 8, 4])
    )
    fitnesses[agent] = agent.fitness
    agents.append(agent)

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    screen.blit(bg_image, (0, 0))
    for agent in agents:
        if agent.car.alive:
            screen.blit(agent.car.sprite, agent.car.position)
            agent.update(track, bg_mask, dt, checkpoints)
            fitnesses[agent] = agent.fitness

    pygame.display.flip()

    dt = clock.tick(60) / 1000

sorted_fitnesses = dict(sorted(fitnesses.items(), key=lambda x: x[1], reverse=True))
selected = sorted_fitnesses[:30]

pygame.quit()
