import pygame
from track import Track
from checkpoints import Checkpoint
from load_gen import load_generation, run_generation
from utils import draw_text

cars = 100
carry_to_next_gen = 30

generations = 20
generation_duration = 60
generation_start = 0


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
dt = 1 / 60

font = pygame.font.SysFont("Arial", 24)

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

agents, fitnesses = load_generation(cars, screen, player_sprite, player_pos, 1, None)

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
    is_gen_alive = True

    for gen in range(generations):
        elapsed_time = 0
        while is_gen_alive:
            screen.blit(bg_image, (0, 0))
            fitnesses = run_generation(
                agents, screen, track, bg_mask, dt, checkpoints, fitnesses
            )
            alive_count = sum(agent.car.alive for agent in agents)
            best_fitness = max(agent.fitness for agent in agents)
            elapsed_time += dt

            draw_text(screen, font, f"Alive: {alive_count}/{len(agents)}", (20, 80))
            draw_text(screen, font, f"Best fitness: {best_fitness}", (20, 110))
            draw_text(screen, font, f"FPS: {clock.get_fps():.0f}", (20, 140))
            draw_text(screen, font, f"Generation: {gen}", (20, 20))
            draw_text(screen, font, f"Time: {elapsed_time:.1f}s", (20, 50))
            pygame.display.flip()
            clock.tick(0)

            if (
                elapsed_time >= generation_duration
                or not any(agent.car.alive for agent in agents)
                or (elapsed_time >= 20 and best_fitness < 100)
            ):
                for agent in agents:
                    agent.car.alive = False
                is_gen_alive = False

        is_gen_alive = True

        selected_cars = sorted(fitnesses, key=fitnesses.get, reverse=True)[:30]
        selected_cars[0].nn.save_params(f"models/gen_{gen}.npz")

        agents, fitnesses = load_generation(
            cars, screen, player_sprite, player_pos, gen + 1, selected_cars
        )
    running = False


pygame.quit()
