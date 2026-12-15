"""DAY 001: A manually specified weighted computation.

This is an educational numerical example, NOT a trained ML model.
The weights and threshold are chosen by the programmer.
"""


def weighted_sum(features, weights, bias):
    """Return the weighted sum plus bias after validating dimensions."""
    if len(features) != len(weights):
        raise ValueError("features and weights must have the same length")

    return sum(x * w for x, w in zip(features, weights)) + bias


def classify_score(score, threshold=500.0):
    """Apply a manually chosen threshold to a numerical score."""
    return "High Value Category" if score >= threshold else "Low Value Category"


def main():
    # Illustrative inputs; units and scaling are intentionally simplified.
    house_size = 1000
    bedrooms = 2

    features = [house_size, bedrooms]
    weights = [0.5, 0.8]
    bias = 2.0

    score = weighted_sum(features, weights, bias)
    prediction = classify_score(score)

    print(f"House Size: {house_size}")
    print(f"Bedrooms: {bedrooms}")
    print(f"Weighted Sum: {score}")
    print(f"Prediction: {prediction}")


if __name__ == "__main__":
    main()
