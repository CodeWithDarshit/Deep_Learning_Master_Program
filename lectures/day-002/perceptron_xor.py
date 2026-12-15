"""DAY 002: train a tiny perceptron on AND and inspect XOR limitation.

Run from repository root:
    python lectures/day-002/perceptron_xor.py

Uses only Python standard-library arithmetic.
"""

def step(value: float) -> int:
    return 1 if value >= 0 else 0


class Perceptron:
    def __init__(self, learning_rate: float = 0.1, epochs: int = 20):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights = [0.0, 0.0]
        self.bias = 0.0

    def predict(self, features: list[int]) -> int:
        score = sum(w * x for w, x in zip(self.weights, features)) + self.bias
        return step(score)

    def fit(self, samples: list[tuple[list[int], int]]) -> None:
        for _ in range(self.epochs):
            errors = 0
            for features, target in samples:
                prediction = self.predict(features)
                error = target - prediction
                if error:
                    errors += 1
                for index, feature in enumerate(features):
                    self.weights[index] += self.learning_rate * error * feature
                self.bias += self.learning_rate * error
            if errors == 0:
                break


def evaluate(model: Perceptron, samples: list[tuple[list[int], int]]) -> int:
    return sum(model.predict(x) == y for x, y in samples)


def main() -> None:
    and_data = [
        ([0, 0], 0),
        ([0, 1], 0),
        ([1, 0], 0),
        ([1, 1], 1),
    ]
    xor_data = [
        ([0, 0], 0),
        ([0, 1], 1),
        ([1, 0], 1),
        ([1, 1], 0),
    ]

    and_model = Perceptron()
    and_model.fit(and_data)
    print("AND task")
    print("Weights:", and_model.weights, "Bias:", and_model.bias)
    for features, target in and_data:
        print(f"input={features}, target={target}, prediction={and_model.predict(features)}")
    print("AND correct:", evaluate(and_model, and_data), "/", len(and_data))

    xor_model = Perceptron()
    xor_model.fit(xor_data)
    print("\nXOR task (single-layer perceptron)")
    print("Weights:", xor_model.weights, "Bias:", xor_model.bias)
    for features, target in xor_data:
        print(f"input={features}, target={target}, prediction={xor_model.predict(features)}")
    print("XOR correct:", evaluate(xor_model, xor_data), "/", len(xor_data))
    print("\nInterpretation: a single linear decision boundary cannot represent XOR.")


if __name__ == "__main__":
    main()
