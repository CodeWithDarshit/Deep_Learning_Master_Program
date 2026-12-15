# DAY 004 — Calculus for Deep Learning

## Learning objectives
By the end of this lesson, you should be able to:
1. Explain a function, slope, and derivative.
2. Interpret a derivative as an instantaneous rate of change.
3. Estimate a derivative numerically using central differences.
4. Connect a loss derivative to a neural-network weight update.
5. Run the practical and the automated tests.

## 1. Function: input to output
A function maps an input to an output. For example, f(x) = x².
- If x = 2, f(x) = 4.
- If x = 3, f(x) = 9.

In machine learning, a model is also a function: it maps input features and parameters to a prediction.

## 2. Slope
For two points on a curve, average slope is:
slope = (f(x₂) - f(x₁)) / (x₂ - x₁)

For f(x) = x² between x=2 and x=3:
(9 - 4) / (3 - 2) = 5.

This is the average rate of change over that interval.

## 3. Derivative
A derivative measures the instantaneous rate of change:
f'(x) = lim[h→0] (f(x+h) - f(x-h)) / (2h)

For f(x)=x², the derivative is f'(x)=2x. At x=3, the slope is 6.

We cannot set h to exactly zero in a computer calculation. We choose a small positive h and approximate the derivative with a central difference.

## 4. Why derivatives matter in Deep Learning
A neural network has parameters (weights and biases). A loss function measures how far predictions are from targets. The derivative tells us how the loss changes when a parameter changes.

For this simple one-weight model:
- prediction = w × x
- error = prediction - target
- loss L(w) = 1/2 × error²
- dL/dw = (w × x - target) × x

Gradient descent updates the weight:
w_new = w_old - learning_rate × gradient

If the gradient is negative, this update increases the weight. If positive, it decreases the weight. The learning rate controls the step size.

## 5. Worked example
Let w=0.5, x=2, target=2.
- prediction = 0.5 × 2 = 1
- error = 1 - 2 = -1
- loss = 1/2 × (-1)² = 0.5
- gradient = (-1) × 2 = -2
- with learning rate 0.1: new weight = 0.5 - 0.1 × (-2) = 0.7

The code's expected values should match this derivation.

## 6. Practical: exact steps
1. Open the repository folder in VS Code.
2. Open Terminal → New Terminal.
3. Run: `git pull origin main`
4. Run the practical: `python practicals/day-004/calculus.py`
5. Compare your output with the expected output in this README.
6. Run the tests: `python -m unittest tests.test_day_004 -v`
7. Finally run the complete suite: `python -m unittest discover -s tests -v`
8. Send me the terminal output. Do not edit the test file.

If `python` is not recognized on Windows, try `py` in place of `python`.

## 7. Expected practical output
```text
Square function value at x=3: 9.0
Numerical derivative of x^2 at x=3: 6.0
Numerical derivative of x^3 at x=2: 12.0
Simple model loss: 0.5
Gradient with respect to weight: -2.0
Weight after one gradient descent step: 0.7
```

## 8. Google DeepMind connection
Google DeepMind's AlphaFold research describes neural networks that predict protein-related geometric properties and an optimization stage using gradient descent. This is a concrete example of optimization mathematics contributing to AI-for-science. Read:
- AlphaFold: Using AI for scientific discovery: https://deepmind.google/blog/alphafold-using-ai-for-scientific-discovery/
- AlphaFold science page: https://deepmind.google/science/alphafold/

Important distinction: this lesson's one-weight model is a teaching example, not a reproduction of AlphaFold. Real systems have far more complex architectures, objectives, data pipelines, and optimization procedures.

## 9. Career and industry relevance
Derivatives and gradients are foundational for:
- training neural networks,
- debugging optimization behavior,
- understanding learning rates and loss curves,
- reading ML research papers,
- implementing optimizers and backpropagation.

## 10. Assignment
1. Calculate the derivative of f(x)=x² at x=5 by hand.
2. For f(x)=x³, calculate the derivative at x=2 using the power rule.
3. In your own words, explain why a negative gradient increases the parameter under gradient descent.
4. Change the practical input x from 3 to 5 for the square-function derivative experiment. Do not change the test file. Restore or note your change after the experiment.

## Completion rule
DAY 004 is complete only after you run the practical, run the DAY 004 tests, and share the actual outputs. The tests are written for you; you do not need to write them.
