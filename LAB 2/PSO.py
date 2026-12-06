
import random

# Objective function
def fitness(x):
    return x ** 2

# PSO parameters
NUM_PARTICLES = 20
MAX_ITERATIONS = 100

W = 0.5       # Inertia weight
C1 = 1.5      # Cognitive coefficient
C2 = 1.5      # Social coefficient

# Initialize particles
positions = [
    random.uniform(-10, 10)
    for _ in range(NUM_PARTICLES)
]

velocities = [
    random.uniform(-1, 1)
    for _ in range(NUM_PARTICLES)
]

# Initialize personal best
pbest = positions.copy()

# Initialize global best
gbest = min(pbest, key=fitness)

# PSO algorithm
for iteration in range(MAX_ITERATIONS):

    for i in range(NUM_PARTICLES):

        r1 = random.random()
        r2 = random.random()

        # Update velocity
        velocities[i] = (
            W * velocities[i]
            + C1 * r1 * (pbest[i] - positions[i])
            + C2 * r2 * (gbest - positions[i])
        )

        # Update position
        positions[i] += velocities[i]

        # Evaluate fitness
        current_fitness = fitness(positions[i])

        # Update personal best
        if current_fitness < fitness(pbest[i]):
            pbest[i] = positions[i]

        # Update global best
        if fitness(pbest[i]) < fitness(gbest):
            gbest = pbest[i]

# Display results
print("Optimal Solution:", round(gbest, 6))
print("Minimum Function Value:", round(fitness(gbest), 6))
