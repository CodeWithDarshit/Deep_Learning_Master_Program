"""DAY 001: A manually specified weighted computation.

This is an educational numerical example, NOT a trained ML model.
The weights and threshold are chosen by the programmer.
"""

def weighted_sum(features, weights, bias):
    if len(features) != len(weights):
        raise ValueError("features and weights must have the same length")
    return sum(x * w for x, w in zip(features, weights)) + bias


def classify_score(score, threshold=500.0):
    return "High Value Category" if score >= threshold else "Low Value Category"


def main():
    house_size, bedrooms = 1000, 2
    features, weights, bias = [house_size, bedrooms], [0.5, 0.8], 2.0
    score = weighted_sum(features, weights, bias)
    print(f"House Size: {house_size}")
    print(f"Bedrooms: {bedrooms}")
    print(f"Weighted Sum: {score}")
    print(f"Prediction: {classify_score(score)}")


if __name__ == "__main__":
    main()
