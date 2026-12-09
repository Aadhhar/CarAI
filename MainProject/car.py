import pygame
import numpy as np
from utils import *


class Car(pygame.sprite.Sprite):
    def __init__(
        self,
        screen,
        sprite: pygame.sprite.Sprite,
        position: pygame.Vector2,
        angle: float,
        speed: int,
    ):
        super().__init__()
        self.sprite = sprite
        self.original_sprite = sprite
        self.screen = screen
        self.alive = True
        self.position = position.copy()
        self.angle = angle
        self.speed = speed
        self.accleration = 2000
        self.retardation = 20
        self.rotation_speed = 40
        self.frictional_retardation = 2
        self.air_drag_coeff = 0.2

        self.mask = pygame.mask.from_surface(self.sprite)
        self.rect = self.sprite.get_rect()
        self.calculate_midpoint()

    def update_params(self, keys, dt: float):
        if keys[0]:  # W
            self.speed += self.accleration * dt
        if keys[1]:  # A
            self.angle += self.rotation_speed * dt
        if keys[2]:  # S
            self.speed -= self.retardation * dt
        if keys[3]:  # D
            self.angle -= self.rotation_speed * dt

        self.speed = (
            self.speed
            - self.frictional_retardation * dt
            - (self.air_drag_coeff * ((self.speed) ** 2)) * dt
        )

        if self.speed < 0:
            self.speed = 0

    def calculate_midpoint(self):
        top_left = self.position
        width, height = self.sprite.get_size()
        mid_point = top_left + pygame.Vector2(width / 2, height / 2)

        self.midpoint = mid_point

    def update_pos(self, dt):
        direction = pygame.Vector2(
            np.cos(np.radians(self.angle)), -np.sin(np.radians(self.angle))
        )
        displacement = direction * self.speed * dt

        self.position += displacement

    def rotate(self):
        self.sprite = pygame.transform.rotate(self.original_sprite, self.angle)

    def update(self, keys, dt):
        self.update_params(keys, dt)
        self.rotate()
        self.update_pos(dt)

        self.mask = pygame.mask.from_surface(self.sprite)
        self.rect = self.sprite.get_rect(topleft=self.position)

        self.calculate_midpoint()

    def detect_collision(self, collided_with: pygame.mask.Mask):
        hits = pygame.sprite.collide_mask(self, collided_with)
        if hits:
            self.alive = False

    def detect_checkpoint(self, checkpoints: list, already_checked: list):
        for checkpoint in checkpoints:
            if checkpoint in already_checked:
                pass
            else:
                hits = pygame.sprite.collide_mask(self, checkpoint)
                if hits:
                    return (True, checkpoint)
        return (False, None)

    def get_ray_angles(self, n: int, spacing: float):

        max_angle = self.angle + ((n - 1) / 2) * spacing
        angles = []
        curr_angle = max_angle + spacing
        for i in range(n):
            curr_angle = curr_angle - spacing
            angles.append(curr_angle)

        return angles

    def get_normalized_speed(self):
        max_speed = np.sqrt(
            (self.accleration - self.frictional_retardation) / self.air_drag_coeff
        )
        normalized_speed = np.clip(self.speed / max_speed, 0, 1)

        return normalized_speed

    def get_ray_cast_distances(self, bg_mask, max_distance, n, spacing):
        return cast_multiple_rays(self.screen, bg_mask, self, max_distance, n, spacing)
