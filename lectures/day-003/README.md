# DAY 003 — Linear Algebra for Deep Learning

## Learning objectives
- Distinguish scalars, vectors, matrices, and higher-rank tensors.
- Explain vector shape, matrix dimensions, and compatible multiplication shapes.
- Calculate vector addition, dot products, transpose, matrix addition, matrix-vector products, and matrix multiplication.
- Interpret a dense neural-network layer as y = Wx + b.
- Implement these operations with Python lists before using NumPy or PyTorch.

## 1. Scalars, vectors, matrices, tensors
- Scalar: one number, e.g. 7. Shape: ().
- Vector: an ordered 1-D collection, e.g. [2, 4, 6]. Shape: (3,).
- Matrix: a rectangular 2-D collection, e.g. [[1, 2], [3, 4]]. Shape: (2, 2).
- Tensor: a general multi-dimensional array. A 3-D example with shape (2, 2, 2) contains two 2x2 matrices.

Rank/order means the number of axes; shape gives the size along each axis.

## 2. Vector addition
For equal-length vectors, add corresponding components:
[1, 2, 3] + [4, 5, 6] = [5, 7, 9].
The shapes must match.

## 3. Dot product
For vectors of equal length:
a · b = a1*b1 + a2*b2 + ... + an*bn.
Example: [1, 2, 3] · [4, 5, 6] = 4 + 10 + 18 = 32.
A dot product maps two vectors to one scalar.

## 4. Matrix shape and transpose
A matrix with m rows and n columns has shape (m, n).
Transpose swaps rows and columns. A (2, 3) matrix becomes (3, 2).

## 5. Matrix multiplication
If A has shape (m, n) and B has shape (n, p), then AB is valid and has shape (m, p). The inner dimensions must match.

Example:
[[1, 2], [3, 4]] × [[5, 6], [7, 8]] = [[19, 22], [43, 50]].

Each output cell is the dot product of one row of A and one column of B. Matrix multiplication is generally not commutative: AB need not equal BA.

## 6. Neural-network connection
A fully connected layer computes z = W x + b.
W has shape (output_neurons, input_features), x has shape (input_features,), and b has shape (output_neurons,). Therefore z has shape (output_neurons,).

The practical implements this calculation using Python lists. No NumPy or PyTorch is used yet, so the learner can see the underlying arithmetic.

## 7. Google DeepMind research connection — AlphaTensor
Fawzi et al. introduced AlphaTensor, a deep-reinforcement-learning system that searches for efficient, provably correct matrix-multiplication algorithms. The Nature paper reports algorithms improving multiplication complexity for several matrix sizes and explores hardware-specific runtime optimization. Matrix multiplication is therefore a research problem, not merely a classroom operation.

Primary sources:
- Nature paper: https://www.nature.com/articles/s41586-022-05172-4
- Google DeepMind explanation: https://deepmind.google/blog/discovering-novel-algorithms-with-alphatensor/
- Official research code/data: https://github.com/google-deepmind/alphatensor

Research questions:
1. What is the difference between reducing scalar multiplication count and reducing actual wall-clock runtime?
2. Why can a mathematically lower-operation algorithm be slower on particular hardware?
3. How does AlphaTensor represent matrix multiplication as a search/decomposition problem?
4. What baseline and correctness checks would be required to reproduce a small result?

## 8. Run the practical
From the repository root:
python practicals/day-003/linear_algebra.py
python -m unittest tests.test_day_003 -v
python -m unittest discover -s tests -v

## 9. Research notebook
Record:
- The shape of every input and output.
- One hand-calculated dot product and matrix product.
- Why a shape mismatch is mathematically invalid.
- The result of comparing your hand calculation with Python output.
- A research question about operation count versus real runtime.

## 10. Completion criteria
Do not mark DAY 003 complete until the learner:
- Runs the practical in VS Code.
- Explains why (2, 3) × (3, 2) produces shape (2, 2).
- Passes all DAY 003 tests.
- Completes the hand-calculation and research questions.
