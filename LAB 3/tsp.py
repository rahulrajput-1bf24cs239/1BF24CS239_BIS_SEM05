
import random

# Distance matrix between cities
distances = [
    [0, 10, 15, 20],
    [10, 0, 35, 25],
    [15, 35, 0, 30],
    [20, 25, 30, 0]
]

# ACO parameters
NUM_CITIES = len(distances)
NUM_ANTS = 10
NUM_ITERATIONS = 50

ALPHA = 1.0
BETA = 2.0
EVAPORATION = 0.5
Q = 100

# Initialize pheromone levels
pheromone = [
    [1.0 for _ in range(NUM_CITIES)]
    for _ in range(NUM_CITIES)
]

# Calculate route distance
def calculate_distance(route):
    total = 0

    for i in range(len(route) - 1):
        total += distances[route[i]][route[i + 1]]

    total += distances[route[-1]][route[0]]

    return total

# Select next city
def select_city(current, unvisited):
    probabilities = []

    for city in unvisited:
        pheromone_value = pheromone[current][city] ** ALPHA
        heuristic = (1 / distances[current][city]) ** BETA

        probabilities.append(pheromone_value * heuristic)

    total = sum(probabilities)

    probabilities = [
        p / total for p in probabilities
    ]

    return random.choices(
        unvisited,
        weights=probabilities,
        k=1
    )[0]

# Generate ant route
def generate_route():
    start = random.randint(0, NUM_CITIES - 1)

    route = [start]
    unvisited = list(range(NUM_CITIES))

    unvisited.remove(start)

    while unvisited:
        current = route[-1]

        next_city = select_city(current, unvisited)

        route.append(next_city)
        unvisited.remove(next_city)

    return route

# Main ACO algorithm
best_route = None
best_distance = float("inf")

for iteration in range(NUM_ITERATIONS):

    routes = []

    # Generate routes for all ants
    for ant in range(NUM_ANTS):

        route = generate_route()
        distance = calculate_distance(route)

        routes.append((route, distance))

        if distance < best_distance:
            best_distance = distance
            best_route = route.copy()

    # Evaporate pheromones
    for i in range(NUM_CITIES):
        for j in range(NUM_CITIES):
            pheromone[i][j] *= (1 - EVAPORATION)

    # Deposit pheromones
    for route, distance in routes:

        deposit = Q / distance

        for i in range(NUM_CITIES):
            city1 = route[i]
            city2 = route[(i + 1) % NUM_CITIES]

            pheromone[city1][city2] += deposit
            pheromone[city2][city1] += deposit

# Display results
print("Best Route:")

print(" -> ".join(
    str(city) for city in best_route + [best_route[0]]
))

print("Minimum Distance:", best_distance)
