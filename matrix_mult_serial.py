import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np
import time


def data_initialization(size):
    matrix_a = np.random.rand(size, size).astype('f')
    matrix_b = np.random.rand(size, size).astype('f')
    return matrix_a, matrix_b


def result_calculation(matrix_a, matrix_b, size):
    return np.matmul(matrix_a, matrix_b)


def main():
    sizes = [10, 100, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000]

    print("Matrix size. Time (sec)")

    for size in sizes:
        matrix_a, matrix_b = data_initialization(size)

        start = time.time()
        result_calculation(matrix_a, matrix_b, size)
        finish = time.time()

        duration = finish - start
        print(f"{size:<11} | {duration:.6f}")


if __name__ == "__main__":
    main()