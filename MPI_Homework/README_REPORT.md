
# MPI Homework - Orthogonalizing 3 Vectors

## Group members

- Ivan Hidalgo Rovira
- Francesco Xhafa
- Irene Núñez Garachana

## Objective

The objective of this project is to orthonormalize three distributed vectors using the Modified Gram-Schmidt process and MPI.

Each rank has its own piece of the three vectors and does not initially know the local sizes of the other ranks.

We first implemented the serial version to understand the mathematical process and then implemented the parallel version using mpi4py.

## Notes about this work

In this work we followed the instructions given in the slides (*Introduction to Parallel Computing with MPI & Python*) and the ones explained in class.

We solved the final task as it was asked: we took the code provided in the slides as a reference, but we always made sure we understood what each part was doing. While developing our own version, we added comments explaining the code step by step.

## Files

- `homeworkfinaltask.py`: Main code of the project.
- `test_homeworkfinaltask.py`: Tests to check if our results are correct.
- `README_REPORT.md`: Explanation of the project, our work and execution instructions.
- `requirements.txt`: Python libraries needed to run the project.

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

We also wrote a test file (`test_homeworkfinaltask.py`) to make sure our code really works. In the main program, the `check` function only prints the results, and we have to look at the numbers ourselves to see if they are right.

The test does this for us: it runs our Gram-Schmidt code and then checks three things.

- First, that each process still has the same number of elements in its piece of the vectors.
- Second, that q1, q2 and q3 have length 1.
- Third, that they are perpendicular to each other, so their dot products are 0.

We used `global_norm` and `global_dot` for this, because each process only has a piece of the vectors and we need the result for the whole vector.

Since the computer can give results that are not exactly 1 or 0 (it gives things like 0.9999999999999999), we round the results to 6 decimals before comparing them.

If one of these checks is wrong, the test stops with an error, so we know straight away that something is not working.

GitHub Actions is configured to run this test automatically with 1, 3 and 5 processes, and it shows a green check when all the checks pass.

To run the tests:

    mpiexec -n 1 python test_homeworkfinaltask.py
    mpiexec -n 3 python test_homeworkfinaltask.py
    mpiexec -n 5 python test_homeworkfinaltask.py

## Test results

The previous version of the tests was validated using GitHub Actions with 1, 3 and 5 processes.

| Number of processes | Local sizes | Normalization | Orthogonality |
|---|---|---|---|
| 1 | Passed | Passed | Passed |
| 3 | Passed | Passed | Passed |
| 5 | Passed | Passed | Passed |

All these tests passed without errors.

## GitHub repository

https://github.com/francescoxhafa03/mini_linalg

## Reference

Lecture slides: Introduction to Parallel Computing with MPI & Python.
