import pygame


class Track(pygame.sprite.Sprite):
    def __init__(self, mask, rect):
        super().__init__()
        self.mask = mask
        self.rect = rect
