
import random
import math

# Objective function
def fitness(x):
    return x ** 2

# Levy flight using Mantegna's algorithm
def levy_flight():
    beta = 1.5

    sigma = (
        math.gamma(1 + beta) *
        math.sin(math.pi * beta / 2) /
        (
            math.gamma((1 + beta) / 2) *
            beta *
            2 ** ((beta - 1) / 2)
        )
    ) ** (1 / beta)

    u = random.gauss(0, sigma)
    v = random.gauss(0, 1)

    step = u / (abs(v) ** (1 / beta))

    return step

# Cuckoo Search parameters
NUM_NESTS = 15
MAX_ITERATIONS = 100
PA = 0.25
STEP_SIZE = 0.01

# Search space
LOWER = -10
UPPER = 10

# Initialize nests
nests = [
    random.uniform(LOWER, UPPER)
    for _ in range(NUM_NESTS)
]

# Cuckoo Search
for iteration in range(MAX_ITERATIONS):

    for i in range(NUM_NESTS):

        # Select a random nest
        j = random.randint(0, NUM_NESTS - 1)

        # Generate new solution using Levy Flight
        new_solution = (
            nests[i] +
            STEP_SIZE * levy_flight() *
            (nests[i] - nests[j])
        )

        # Keep solution within bounds
        new_solution = max(
            LOWER, min(UPPER, new_solution)
        )

        # Replace nest if new solution is better
        if fitness(new_solution) < fitness(nests[i]):
            nests[i] = new_solution

    # Abandon a fraction of worst nests
    for i in range(NUM_NESTS):

        if random.random() < PA:

            nests[i] = random.uniform(LOWER, UPPER)

    # Identify best nest
    best_nest = min(nests, key=fitness)

# Final result
best_solution = min(nests, key=fitness)

print("Best Solution:", round(best_solution, 6))
print("Minimum Function Value:", round(
    fitness(best_solution), 6
))
