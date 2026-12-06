
import numpy as np
from concurrent.futures import ThreadPoolExecutor

# Predefined patterns
patterns = {
    "A": np.array([
        [0, 1, 1, 0],
        [1, 0, 0, 1],
        [1, 1, 1, 1],
        [1, 0, 0, 1]
    ]),

    "B": np.array([
        [1, 1, 1, 0],
        [1, 0, 0, 1],
        [1, 1, 1, 0],
        [1, 0, 0, 1]
    ]),

    "C": np.array([
        [0, 1, 1, 1],
        [1, 0, 0, 0],
        [1, 0, 0, 0],
        [0, 1, 1, 1]
    ])
}

# Input pattern
input_pattern = np.array([
    [0, 1, 1, 0],
    [1, 0, 0, 1],
    [1, 1, 1, 1],
    [1, 0, 0, 1]
])

# Function to compare patterns
def compare_pattern(item):

    label, pattern = item

    # Calculate mismatching cells
    mismatch = np.sum(input_pattern != pattern)

    return label, mismatch

# Parallel pattern comparison
with ThreadPoolExecutor() as executor:

    results = list(
        executor.map(
            compare_pattern,
            patterns.items()
        )
    )

# Find best matching pattern
best_match = min(results, key=lambda x: x[1])

# Display results
print("Input Pattern:")
print(input_pattern)

print("\nPattern Matching Results:")

for label, mismatch in results:
    print(label, "Mismatch:", mismatch)

print("\nRecognized Pattern:", best_match[0])
print("Minimum Mismatch:", best_match[1])
