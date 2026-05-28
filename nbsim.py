import numpy as np

gravconst = 6.67e-1
timestep = 0.01

pos = np.array([[0, 0], [-1, 2], [1, 1], [-6, 0], [9, -3], [-1, 6], [9, -2], [-8, 1], [6, 5], [-4, 3]], dtype='f')
mass = np.array([10, 20, 50, 100, 60, 15, 25, 5, 65, 35])
velocity = np.array([[0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0]], dtype='f')
accel = np.array([[0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0]], dtype='f')
accelfuture = np.array([[0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0]], dtype='f')

objcount = pos.shape[0]

for step in range(500):

  print(pos)

  for obj in range(objcount):
    accel[obj] = [0, 0]
    pos2 = np.concatenate((pos[:obj], pos[obj + 1:]))
    mass2 = np.concatenate((mass[:obj], mass[obj + 1:]))
    for exobj in range(objcount - 1):
      accel[obj] += ((pos2[exobj] - pos[obj]) * gravconst * mass2[exobj]) / (((np.linalg.norm(pos[obj] - pos2[exobj])) ** 3) + 1e-20)
    pos[obj] += (velocity[obj] * timestep) + (0.5 * accel[obj] * (timestep ** 2))

  for obj in range(objcount - 1):
    accelfuture[obj] = [0, 0]
    pos2 = np.concatenate((pos[:obj], pos[obj + 1:]))
    mass2 = np.concatenate((mass[:obj], mass[obj + 1:]))
    for exobj in range(objcount - 1):
      accelfuture[obj] += ((pos2[exobj] - pos[obj]) * gravconst * mass2[exobj]) / (((np.linalg.norm(pos[obj] - pos2[exobj])) ** 3) + 1e-20)

  for obj in range(objcount - 1):
    velocity[obj] += ((accel[obj] + accelfuture[obj]) / 2) * timestep

print(pos)
print("Done!")
