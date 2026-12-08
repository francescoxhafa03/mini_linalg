from mpi4py import MPI

# We take the functions we already wrote in homeworkfinaltask.py
# This way we don't have to write the Gram-Schmidt process again.
from homeworkfinaltask import make_my_pieces, gram_schmidt, global_norm, global_dot


# This is our test. It checks if our Gram-Schmidt code gives the right result.
# In our main code we printed the results, but here we want the program
# to check by itself if these results are correct or not.
# The name must start with "test_" so that pytest can find it.
def test_gram_schmidt():

    # We do the same as in our main file:
    # 1. connect all the processes
    comm = MPI.COMM_WORLD

    # 2. create the three vectors (each rank has only a piece of them)
    v1, v2, v3 = make_my_pieces(comm)

    # 3. orthonormalize them
    q1, q2, q3 = gram_schmidt(comm, v1, v2, v3)

    # Now we check the results with "assert".
    # assert means: "this must be true".
    # If it is true, nothing happens. If it is false, the test stops with an error.

    # We use round(number, 6) to keep only 6 decimals,
    # because the computer gives numbers like 0.9999999999999999 instead of 1.

    # CHECK 1: the pieces of q1, q2, q3 have the same size as the pieces of v1, v2, v3
    # (len counts how many numbers there are in the piece)
    assert len(q1) == len(v1)
    assert len(q2) == len(v2)
    assert len(q3) == len(v3)

    # CHECK 2: the length of each q is 1
    # (we use global_norm because each rank only has a piece of the vector)
    length_q1 = global_norm(comm, q1)
    length_q2 = global_norm(comm, q2)
    length_q3 = global_norm(comm, q3)

    assert round(length_q1, 6) == 1
    assert round(length_q2, 6) == 1
    assert round(length_q3, 6) == 1

    # CHECK 3: the q's are perpendicular, so the dot product of each pair is 0
    # (we use global_dot because each rank only has a piece of the vectors)
    dot_q1_q2 = global_dot(comm, q1, q2)
    dot_q1_q3 = global_dot(comm, q1, q3)
    dot_q2_q3 = global_dot(comm, q2, q3)

    assert round(dot_q1_q2, 6) == 0
    assert round(dot_q1_q3, 6) == 0
    assert round(dot_q2_q3, 6) == 0

    # If we get here, all the checks are correct.
    # Only rank 0 prints the message, so we don't see it repeated.
    if comm.Get_rank() == 0:
        print("All tests passed!")


# This line runs the test when we start this file with mpiexec
if __name__ == "__main__":
    test_gram_schmidt()
