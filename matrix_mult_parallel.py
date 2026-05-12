import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
from mpi4py import MPI
import numpy as np
import sys

comm = MPI.COMM_WORLD
proc_num = comm.Get_size()
proc_rank = comm.Get_rank()


def process_initialization(size):
    if proc_rank == 0:
        matrix_a = np.random.rand(size, size).astype('f')
        matrix_b = np.random.rand(size, size).astype('f')
    else:
        matrix_a = None
        matrix_b = np.empty((size, size), dtype='f')
    return matrix_a, matrix_b


def data_distribution(matrix_a, matrix_b, size):
    comm.Bcast(matrix_b, root=0)

    row_num = size // proc_num
    local_a = np.empty((row_num, size), dtype='f')
    comm.Scatter(matrix_a, local_a, root=0)

    return local_a, matrix_b, row_num


def parallel_result_calculation(local_a, matrix_b):
    return np.matmul(local_a, matrix_b)


def main():
    size = 10000

    if proc_rank == 0:
        print("Parallel matrix-matrix multiplication")

    matrix_a, matrix_b = process_initialization(size)

    comm.Barrier()
    start = MPI.Wtime()

    local_a, matrix_b, row_num = data_distribution(matrix_a, matrix_b, size)

    local_result = parallel_result_calculation(local_a, matrix_b)

    if proc_rank == 0:
        result_matrix = np.empty((size, size), dtype='f')
    else:
        result_matrix = None

    comm.Gather(local_result, result_matrix, root=0)

    finish = MPI.Wtime()

    if proc_rank == 0:
        duration = finish - start
        print(f"Time of execution = {duration:.6f}")


if __name__ == "__main__":
    main()