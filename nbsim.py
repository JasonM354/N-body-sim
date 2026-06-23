import numpy as np
import sys, pygame

pygame.init()
screen = pygame.display.set_mode((800, 600))
pygame.display.set_caption("N-Body Simulation")
clock = pygame.time.Clock()

BLACK = (0, 0, 0)
RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLUE = (0, 0, 255)
YELLOW = (255, 255, 0)
CYAN = (0, 255, 255)
MAGENTA = (255, 0, 255)
WHITE = (255, 255, 255)

gravconst = 6.67e-3
timestep = 0.01
step = 0

pos = np.array([[0, 0], [-1, 2], [1, 1], [-6, 0], [9, -3], [-1, 6], [9, -2], [-8, 1], [6, 5], [-4, 3]], dtype='f')
mass = np.array([10, 20, 50, 100, 60, 15, 25, 5, 65, 35])
velocity = np.array([[0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0]], dtype='f')
accel = np.array([[0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0]], dtype='f')
accel2 = np.array([[0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0]], dtype='f')
accelfuture = np.array([[0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0]], dtype='f')
color = np.array([RED, GREEN, BLUE, YELLOW, CYAN, MAGENTA, WHITE, RED, GREEN, BLUE])
size = np.array(np.sqrt(mass))

objcount = pos.shape[0]
while True:
    
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            sys.exit()
        
    screen.fill(BLACK)
        
    # UI
    for obj in range(objcount):
        
        # Draw a circle at position of object
        screen_x = int(pos[obj, 0] * 10 + 400)
        screen_y = int(pos[obj, 1] * 10 + 300)
        pygame.draw.circle(screen, color[obj], (screen_x, screen_y), size[obj])
        
    accel = accel2
    
    if step > 0:
        pos += (velocity * timestep) + (0.5 * accel * (timestep ** 2))
    
    # Find displacement vector for all pairs of objects
        
    # Use Broadcasting to create a (10, 10, 2) array
    # vector_dist[i, j] would return the vector (x, y) from object i to object j
    vector_dist = pos[None, :, :] - pos[:, None, :]
        
    # Find distance between all pairs of objects
        
    # Square all values in the array
    # Collapse array to (N, N)
    # Each value is a sum of the (x, y) pairs from the (N, N, 2) array
    distance = np.sqrt(np.sum(vector_dist ** 2, axis=-1) + 1e-9)
        
    # Find acceleration
        
    # Calculate gravitational acceleration for all pairs of objects
    accel_magnitude = gravconst * mass[None, :] / (distance ** 3)
        
    # Zero out the diagonal to avoid objects self gravitating
    np.fill_diagonal(accel_magnitude, 0)
        
    # Vectorize
        
    # Expand accel_hide to (N, N, 1)
    accel_magnitude_3d = accel_magnitude[:, :, None]
        
    # Vectorize Acceleration
    vector_accel = accel_magnitude_3d * vector_dist
        
    # Collapse array to (N, 2)
    # Each value is the sum of all acceleration on object i in accel[i]
    if step == 0:
        accel = np.sum(vector_accel, axis=1)
    else:
        accel2 = np.sum(vector_accel, axis=1)
        
    # Velocity Verlet Integration
        
    # Find next position
    if step == 0:
        pos += (velocity * timestep) + (0.5 * accel * (timestep ** 2))
        
    # Find acceleration at new position
    # Uses all the same steps as before, but with the new positions
    if step == 0:
        vector_dist = pos[None, :, :] - pos[:, None, :]
        distance = np.sqrt(np.sum(vector_dist ** 2, axis=-1) + 1e-9)
        accel_magnitude = gravconst * mass[None, :] / (distance ** 3)
        np.fill_diagonal(accel_magnitude, 0)
        accel_magnitude_3d = accel_magnitude[:, :, None]
        vector_accel = accel_magnitude_3d * vector_dist
        accel2 = np.sum(vector_accel, axis=1)
        
    # Find new velocity
    # Uses the average of the new and all acceleration
    velocity += (accel + accel2) / 2 * timestep
    
    
    pygame.display.flip()
    clock.tick(600)
    print(pos)
    step += 1
            
