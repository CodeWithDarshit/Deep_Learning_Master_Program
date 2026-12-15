"""DAY 003: Linear Algebra foundations implemented with Python lists.

Run from the repository root:
    python practicals/day-003/linear_algebra.py

No third-party packages are required.
"""


def vector_add(a: list[float], b: list[float]) -> list[float]:
    if len(a) != len(b):
        raise ValueError("Vectors must have the same length.")
    return [x + y for x, y in zip(a, b)]


def dot_product(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError("Vectors must have the same length.")
    return sum(x * y for x, y in zip(a, b))


def matrix_shape(matrix: list[list[float]]) -> tuple[int, int]:
    if not matrix:
        return (0, 0)
    columns = len(matrix[0])
    if any(len(row) != columns for row in matrix):
        raise ValueError("All matrix rows must have the same length.")
    return (len(matrix), columns)


def matrix_add(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    if matrix_shape(a) != matrix_shape(b):
        raise ValueError("Matrices must have the same shape.")
    return [[x + y for x, y in zip(row_a, row_b)]
            for row_a, row_b in zip(a, b)]


def transpose(matrix: list[list[float]]) -> list[list[float]]:
    rows, columns = matrix_shape(matrix)
    if rows == 0 or columns == 0:
        return []
    return [[matrix[row][column] for row in range(rows)]
            for column in range(columns)]


def matrix_vector_multiply(matrix: list[list[float]], vector: list[float]) -> list[float]:
    rows, columns = matrix_shape(matrix)
    if columns != len(vector):
        raise ValueError(
            f"Shape mismatch: matrix has {columns} columns "
            f"but vector has {len(vector)} elements."
        )
    return [dot_product(row, vector) for row in matrix]


def matrix_multiply(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    a_rows, a_columns = matrix_shape(a)
    b_rows, b_columns = matrix_shape(b)
    if a_columns != b_rows:
        raise ValueError(
            f"Shape mismatch: cannot multiply ({a_rows}, {a_columns}) "
            f"by ({b_rows}, {b_columns})."
        )
    b_transposed = transpose(b)
    return [[dot_product(row, column) for column in b_transposed] for row in a]


def tensor_shape(data: list) -> tuple[int, ...]:
    if not isinstance(data, list):
        return ()
    if not data:
        return (0,)
    child_shapes = [tensor_shape(item) for item in data]
    if any(shape != child_shapes[0] for shape in child_shapes):
        raise ValueError("Tensor data must be rectangular at every level.")
    return (len(data),) + child_shapes[0]


def linear_layer(weights: list[list[float]], inputs: list[float], bias: list[float]) -> list[float]:
    output = matrix_vector_multiply(weights, inputs)
    if len(output) != len(bias):
        raise ValueError("Bias length must equal the number of output neurons.")
    return vector_add(output, bias)


def main() -> None:
    vector_a = [1, 2, 3]
    vector_b = [4, 5, 6]
    print("Vector addition:", vector_add(vector_a, vector_b))
    print("Dot product:", dot_product(vector_a, vector_b))

    matrix_a = [[1, 2], [3, 4]]
    matrix_b = [[5, 6], [7, 8]]
    print("Shape of matrix A:", matrix_shape(matrix_a))
    print("Matrix multiplication:", matrix_multiply(matrix_a, matrix_b))

    weights = [[0.2, 0.4], [-0.5, 0.3]]
    inputs = [1.0, 2.0]
    bias = [0.1, -0.1]
    print("Neural network layer output:", linear_layer(weights, inputs, bias))

    example_tensor = [[[1, 2], [3, 4]], [[5, 6], [7, 8]]]
    print("Example tensor shape:", tensor_shape(example_tensor))


if __name__ == "__main__":
    main()
