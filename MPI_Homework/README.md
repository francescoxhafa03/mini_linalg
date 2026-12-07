
# MPI Homework - Orthogonalizing 3 Vectors

## Group members

- Ivan Hidalgo Rovira
- Francesco Xhafa
- Irene Núñez Garachana

## Objective

The objective of this project is to orthonormalize three distributed vectors using the Modified Gram-Schmidt process and MPI.

Each rank has its own piece of the three vectors and does not initially know the local sizes of the other ranks.

We first implemented the serial version to understand the mathematical process and then implemented the parallel version using mpi4py.

## Files

- `homeworkfinaltask.py`: Main code of the project.
- `test_homeworkfinaltask.py`: Tests to check if our results are correct.
- `README.md`: Explanation of the project and execution instructions.

## Requirements

- Python
- NumPy
- mpi4py
- MPI (for example, Open MPI)

To install the Python libraries:

    python -m pip install numpy mpi4py

## How to run the program

    mpiexec -n 1 python homeworkfinaltask.py
    mpiexec -n 3 python homeworkfinaltask.py
    mpiexec -n 5 python homeworkfinaltask.py

## Tests

We check three things:

- The new vectors maintain the original local sizes.
- The norm of each vector is equal to 1.
- The dot product between different vectors is approximately 0.

We use a tolerance of 1e-10 because of numerical precision errors.

To run the tests:

    mpiexec -n 1 python test_homeworkfinaltask.py
    mpiexec -n 3 python test_homeworkfinaltask.py
    mpiexec -n 5 python test_homeworkfinaltask.py

## Test results

The program and the tests were executed in Google Colab using Open MPI.

| Number of processes | Local sizes | Normalization | Orthogonality |
|---|---|---|---|
| 1 | Passed | Passed | Passed |
| 3 | Passed | Passed | Passed |
| 5 | Passed | Passed | Passed |

All tests passed without errors.

## Reference

Lecture slides: Introduction to Parallel Computing with MPI & Python.
