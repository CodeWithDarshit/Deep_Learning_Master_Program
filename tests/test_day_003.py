import unittest

from practicals.day_003.linear_algebra import (
    dot_product, linear_layer, matrix_add, matrix_multiply, matrix_shape,
    matrix_vector_multiply, tensor_shape, transpose, vector_add,
)


class TestDay003LinearAlgebra(unittest.TestCase):
    def test_vector_add(self):
        self.assertEqual(vector_add([1, 2], [3, 4]), [4, 6])

    def test_dot_product(self):
        self.assertEqual(dot_product([1, 2, 3], [4, 5, 6]), 32)

    def test_vector_length_mismatch(self):
        with self.assertRaises(ValueError):
            dot_product([1, 2], [3])

    def test_matrix_shape_and_transpose(self):
        matrix = [[1, 2, 3], [4, 5, 6]]
        self.assertEqual(matrix_shape(matrix), (2, 3))
        self.assertEqual(transpose(matrix), [[1, 4], [2, 5], [3, 6]])

    def test_matrix_add(self):
        self.assertEqual(matrix_add([[1, 2]], [[3, 4]]), [[4, 6]])

    def test_matrix_multiply(self):
        self.assertEqual(
            matrix_multiply([[1, 2], [3, 4]], [[5, 6], [7, 8]]),
            [[19, 22], [43, 50]],
        )

    def test_matrix_multiply_shape_mismatch(self):
        with self.assertRaises(ValueError):
            matrix_multiply([[1, 2, 3]], [[1, 2], [3, 4]])

    def test_matrix_vector_multiply(self):
        self.assertEqual(matrix_vector_multiply([[1, 2], [3, 4]], [5, 6]), [17, 39])

    def test_tensor_shape(self):
        self.assertEqual(
            tensor_shape([[[1, 2], [3, 4]], [[5, 6], [7, 8]]]),
            (2, 2, 2),
        )

    def test_ragged_tensor_rejected(self):
        with self.assertRaises(ValueError):
            tensor_shape([[1, 2], [3]])

    def test_linear_layer(self):
        result = linear_layer(
            [[0.2, 0.4], [-0.5, 0.3]],
            [1.0, 2.0],
            [0.1, -0.1],
        )
        self.assertAlmostEqual(result[0], 1.1)
        self.assertAlmostEqual(result[1], 0.0)


if __name__ == "__main__":
    unittest.main()
