import pygame
import numpy as np


def calculate_distance(point1: pygame.Vector2, point2: pygame.Vector2):
    displacement_vector = point1 - point2
    return displacement_vector.length()


def raycast_mask(mask, ray_start: pygame.Vector2, ray_angle: float, max_distance=1280):

    start_x, start_y = ray_start

    dir_x = np.cos(np.radians(ray_angle))
    dir_y = -np.sin(np.radians(ray_angle))

    width, height = mask.get_size()

    for dist in range(max_distance):
        curr_x = start_x + dir_x * dist
        curr_y = start_y + dir_y * dist

        local_x = int(curr_x)
        local_y = int(curr_y)

        if 0 <= local_x < width and 0 <= local_y < height:
            if mask.get_at((local_x, local_y)):
                return (int(curr_x), int(curr_y))

    return None


def draw_ray(screen, bg_mask, player, angle, max_distance):
    mid_point = player.midpoint
    ray_angle = angle

    hit = raycast_mask(
        bg_mask,
        mid_point,
        ray_angle,
        max_distance,
    )

    direction = pygame.Vector2(
        np.cos(np.radians(ray_angle)), -np.sin(np.radians(ray_angle))
    )

    ray_end = hit if hit else mid_point + direction * max_distance

    # pygame.draw.line(screen, "yellow", mid_point, ray_end, 2)

    if hit is not None:
        # pygame.draw.circle(screen, "pink", hit, 6)
        return calculate_distance(mid_point, pygame.Vector2(hit))

    return 100000


def cast_multiple_rays(
    screen, bg_mask, player, max_distance: int, n: int, spacing: float
):
    angles = player.get_ray_angles(n, spacing)
    distances = []
    for angle in angles:
        distance = draw_ray(screen, bg_mask, player, angle, max_distance)
        distances.append(distance)
    normalized_distances = np.array(distances) / max_distance
    return normalized_distances


def draw_text(screen, font, text, position, color="black"):
    text_surface = font.render(text, True, color)
    screen.blit(text_surface, position)
