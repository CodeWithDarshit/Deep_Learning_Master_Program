"""DAY 004: Calculus foundations for Deep Learning.

Run from the repository root:
    python practicals/day-004/calculus.py

No third-party packages are required.
"""


def square(x: float) -> float:
    return x * x


def cubic(x: float) -> float:
    return x * x * x


def central_difference(function, x: float, h: float = 1e-5) -> float:
    """Approximate f'(x) using the central-difference formula."""
    if h <= 0:
        raise ValueError("h must be positive.")
    return (function(x + h) - function(x - h)) / (2 * h)


def simple_loss(weight: float, input_value: float, target: float) -> float:
    """L(w) = 1/2 * (w*x - target)^2."""
    prediction = weight * input_value
    error = prediction - target
    return 0.5 * error * error


def simple_loss_gradient(weight: float, input_value: float, target: float) -> float:
    """Analytical derivative dL/dw for the simple squared-error model."""
    prediction = weight * input_value
    error = prediction - target
    return error * input_value


def gradient_descent_step(weight: float, gradient: float, learning_rate: float) -> float:
    """Perform one update: w_new = w_old - learning_rate * gradient."""
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")
    return weight - learning_rate * gradient


def main() -> None:
    x = 3.0
    print("Square function value at x=3:", square(x))
    print("Numerical derivative of x^2 at x=3:", round(central_difference(square, x), 5))
    print("Numerical derivative of x^3 at x=2:", round(central_difference(cubic, 2.0), 5))

    weight = 0.5
    input_value = 2.0
    target = 2.0
    loss = simple_loss(weight, input_value, target)
    gradient = simple_loss_gradient(weight, input_value, target)
    updated_weight = gradient_descent_step(weight, gradient, learning_rate=0.1)

    print("Simple model loss:", round(loss, 5))
    print("Gradient with respect to weight:", round(gradient, 5))
    print("Weight after one gradient descent step:", round(updated_weight, 5))


if __name__ == "__main__":
    main()
