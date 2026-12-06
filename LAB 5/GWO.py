
import numpy as np
import matplotlib.pyplot as plt
from skimage import data, color

# Load a sample medical-style grayscale image
image = data.camera()

# Convert image to grayscale if required
if len(image.shape) == 3:
    image = color.rgb2gray(image)

image = (image * 255).astype(np.uint8) if image.max() <= 1 else image.astype(np.uint8)

# Calculate histogram
hist, _ = np.histogram(
    image.ravel(), bins=256, range=(0, 256)
)

hist = hist.astype(float)
hist = hist / hist.sum()

# GWO parameters
NUM_WOLVES = 10
MAX_ITERATIONS = 50
NUM_THRESHOLDS = 3

LOWER = 0
UPPER = 255

# Objective function using Otsu's between-class variance
def fitness(thresholds):

    thresholds = np.sort(
        np.clip(np.round(thresholds).astype(int),
                LOWER, UPPER - 1)
    )

    boundaries = [0] + thresholds.tolist() + [256]

    total_variance = 0

    for i in range(len(boundaries) - 1):

        start = boundaries[i]
        end = boundaries[i + 1]

        probabilities = hist[start:end]
        pixels = np.arange(start, end)

        weight = np.sum(probabilities)

        if weight == 0:
            continue

        mean = np.sum(
            pixels * probabilities
        ) / weight

        total_variance += weight * mean ** 2

    return -total_variance

# Initialize wolf population
wolves = np.random.uniform(
    LOWER, UPPER,
    (NUM_WOLVES, NUM_THRESHOLDS)
)

# Grey Wolf Optimization
for iteration in range(MAX_ITERATIONS):

    scores = np.array([
        fitness(wolf) for wolf in wolves
    ])

    # Identify Alpha, Beta and Delta
    sorted_indices = np.argsort(scores)

    alpha = wolves[sorted_indices[0]].copy()
    beta = wolves[sorted_indices[1]].copy()
    delta = wolves[sorted_indices[2]].copy()

    # Decrease parameter from 2 to 0
    a = 2 - 2 * iteration / MAX_ITERATIONS

    # Update wolf positions
    for i in range(NUM_WOLVES):

        for j in range(NUM_THRESHOLDS):

            r1, r2 = np.random.rand(), np.random.rand()
            A1 = 2 * a * r1 - a
            C1 = 2 * r2

            D_alpha = abs(C1 * alpha[j] - wolves[i][j])
            X1 = alpha[j] - A1 * D_alpha

            r1, r2 = np.random.rand(), np.random.rand()
            A2 = 2 * a * r1 - a
            C2 = 2 * r2

            D_beta = abs(C2 * beta[j] - wolves[i][j])
            X2 = beta[j] - A2 * D_beta

            r1, r2 = np.random.rand(), np.random.rand()
            A3 = 2 * a * r1 - a
            C3 = 2 * r2

            D_delta = abs(C3 * delta[j] - wolves[i][j])
            X3 = delta[j] - A3 * D_delta

            wolves[i][j] = (X1 + X2 + X3) / 3

        wolves[i] = np.clip(wolves[i], LOWER, UPPER)

# Get optimal thresholds
best_thresholds = np.sort(
    np.round(alpha).astype(int)
)

print("Optimal Thresholds:", best_thresholds)

# Segment image
segmented_image = np.digitize(
    image, bins=best_thresholds
)

# Display images
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(image, cmap="gray")
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(segmented_image, cmap="gray")
plt.title("GWO Segmented Image")
plt.axis("off")

plt.tight_layout()
plt.show()
