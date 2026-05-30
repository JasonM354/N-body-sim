import numpy as np
import sys, pygame

pygame.init()
screen = pygame.display.set_mode((800, 600))
pygame.display.set_caption("N-Body Simulation")
clock = pygame.time.Clock()

BLACK = (0, 0, 0)
RED = (255, 0, 0)

gravconst = 6.67e-3
timestep = 0.01

pos = np.array([[0, 0], [-1, 2], [1, 1], [-6, 0], [9, -3], [-1, 6], [9, -2], [-8, 1], [6, 5], [-4, 3]], dtype='f')
mass = np.array([10, 20, 50, 100, 60, 15, 25, 5, 65, 35])
velocity = np.array([[0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0]], dtype='f')
accel = np.array([[0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0]], dtype='f')
accelfuture = np.array([[0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0]], dtype='f')

objcount = pos.shape[0]
while True:
    
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            sys.exit()
        
    screen.fill(BLACK)
        
    for obj in range(objcount):
        accel[obj] = [0, 0]
        pos2 = np.concatenate((pos[:obj], pos[obj + 1:]))
        mass2 = np.concatenate((mass[:obj], mass[obj + 1:]))
        screen_x = int(pos[obj, 0] * 10 + 400)
        screen_y = int(pos[obj, 1] * 10 + 300)
        pygame.draw.circle(screen, RED, (screen_x, screen_y), np.sqrt(mass[obj]))
        for exobj in range(objcount - 1):
            accel[obj] += ((pos2[exobj] - pos[obj]) * gravconst * mass2[exobj]) / (((np.linalg.norm(pos[obj] - pos2[exobj])) ** 3) + 1e-20)
            pos[obj] += (velocity[obj] * timestep) + (0.5 * accel[obj] * (timestep ** 2))

    for obj in range(objcount):
        accelfuture[obj] = [0, 0]
        pos2 = np.concatenate((pos[:obj], pos[obj + 1:]))
        mass2 = np.concatenate((mass[:obj], mass[obj + 1:]))
        for exobj in range(objcount - 1):
            accelfuture[obj] += ((pos2[exobj] - pos[obj]) * gravconst * mass2[exobj]) / (((np.linalg.norm(pos[obj] - pos2[exobj])) ** 3) + 1e-20)

    for obj in range(objcount):
        velocity[obj] += ((accel[obj] + accelfuture[obj]) / 2) * timestep
            
    pygame.display.flip()
    clock.tick(60)
    print(pos)
            
