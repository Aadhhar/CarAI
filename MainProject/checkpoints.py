import pygame


class Checkpoint(pygame.sprite.Sprite):
    def __init__(self, checkpoint, SCREEN_WIDTH, SCREEN_HEIGHT):
        image = pygame.image.load(checkpoint)
        mask = pygame.transform.scale(image, (SCREEN_WIDTH, SCREEN_HEIGHT))
        self.rect = mask.get_rect()
        self.mask = pygame.mask.from_threshold(
            mask,
            (255, 255, 255),
            threshold=(20, 20, 20, 255),
        )
