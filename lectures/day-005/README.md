# DAY 005 — Chain Rule and Computational Graph

## Learning objectives
By the end of this lesson, you should be able to:
1. Explain why the derivative of a composite function uses the Chain Rule.
2. Calculate a derivative by following intermediate operations.
3. Trace a small computational graph in a forward pass.
4. Implement the forward pass and analytical derivative in Python.

## 1. Why do we need the Chain Rule?

A neural network is a composition of functions. One operation produces a value that becomes the input to another operation. To understand how the final output changes when the original input changes, we use the Chain Rule.

If:
- u = g(x)
- y = f(u)

then:

dy/dx = (dy/du) × (du/dx)

In words: multiply the derivative of the outer function by the derivative of the inner function.

## 2. Worked example

Consider:

y = (3x + 2)^2

Break it into two steps:
- u = 3x + 2
- y = u²

Derivatives:
- du/dx = 3
- dy/du = 2u

Therefore:

dy/dx = 2u × 3 = 6(3x + 2)

At x = 2:
- u = 3(2) + 2 = 8
- y = 8² = 64
- dy/dx = 6 × 8 = 48

Correction to note carefully: the derivative is 6(3x+2), so at x=2 it is 48. The automated test uses 48.

## 3. Computational graph

For y = (3x + 2)²:

x → multiply by 3 → add 2 → square → y

At x=2:
2 → 6 → 8 → 64

This is the forward pass. During backpropagation, gradients travel in the reverse direction, using local derivatives and the Chain Rule.

## 4. Practical — you write this file

Create this file in VS Code:

practicals/day_005/chain_rule.py

Implement these two functions yourself:

```python
def forward_pass(x):
    # Step 1: u = 3*x
    # Step 2: v = u + 2
    # Step 3: y = v*v
    # Return (u, v, y)
    pass


def chain_rule_derivative(x):
    # Use dy/dx = 6*(3*x + 2)
    pass
```

Do not edit the automated test file. The tests are prepared separately for you.

## 5. Run the practical

From the repository root:

```bash
git pull origin main
python practicals/day_005/chain_rule.py
```

Your file should print the forward-pass values and derivative for x=2. Add a main block that calls both functions and prints their results.

Expected values for x=2:
- Forward pass: (6, 8, 64)
- Derivative: 48

## 6. Run the automated tests

```bash
python -m unittest tests.test_day_005 -v
```

The six tests check forward-pass values and derivatives at x=0, x=2, and x=-1. A passing result is not assumed until you run it and share your actual terminal output.

To run the full suite:

```bash
python -m unittest discover -s tests -v
```

If the `python` command is unavailable on Windows, try `py`.

## 7. Google / DeepMind connection

Modern neural-network training relies on gradients through compositions of operations. Computational graphs make those dependencies explicit and support automatic differentiation. This mathematical foundation is relevant to deep-learning frameworks such as JAX and TensorFlow and to training large neural networks. The lesson here is the underlying calculus, not a claim that this small example reproduces a production training system.

## 8. Research notebook prompts

Record:
1. Why is the Chain Rule essential when a network has many layers?
2. What information must each node in a computational graph retain for backpropagation?
3. How might numerical rounding affect gradients in deep computational graphs?

## 9. Career connection

This is foundational for ML Engineer and Deep Learning Engineer work. You will use this reasoning when debugging loss functions, understanding gradient flow, and interpreting automatic-differentiation results.

## Completion rule

DAY 005 practical and tests remain pending until you run them locally and share the output. The assistant-authored tests are committed separately; you write the practical implementation.
