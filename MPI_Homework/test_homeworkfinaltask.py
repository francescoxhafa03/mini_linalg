from mpi4py import MPI

# We import the functions that we have already defined in our main file.
# This way we don't have to write the Gram-Schmidt process again.
from homeworkfinaltask import make_my_pieces, gram_schmidt, global_norm, global_dot


# Now we want to check automatically if our Gram-Schmidt process works.
# In our main code we printed the results, but here we want the program
# to check by itself if these results are correct or not.

def test_gram_schmidt():

    # first we need to connect all the processes
    comm = MPI.COMM_WORLD

    # we generate the three original vectors (v1, v2 and v3)
    # remember that each rank only knows its own piece of the vectors
    # and that different ranks can have different local sizes
    v1, v2, v3 = make_my_pieces(comm)

    # now we apply our parallel Gram-Schmidt process
    # we obtain three new vectors that should be orthonormal
    q1, q2, q3 = gram_schmidt(comm, v1, v2, v3)

    # Why do we need a tolerance?
    # because computers have a limited numerical precision,
    # so the results are not always exactly 0 or 1.
    # We accept a small difference between the result and the expected value.
    tolerance = 1e-10

    # What is assert?
    # assert checks if a condition is true.
    # If the condition is true the program continues,
    # but if it is false the program gives us an error.


    # TEST 1: Checking the local sizes of the vectors

    # In the slides they tell us that the new distributed vectors
    # have to maintain the same local sizes as the original ones.
    # Gram-Schmidt changes the values of the vectors,
    # but it shouldn't change the number of elements that each rank has.

    assert len(q1) == len(v1)
    assert len(q2) == len(v2)
    assert len(q3) == len(v3)


    # TEST 2: Checking if the vectors are normalized

    # What does normalized mean?
    # It means that the length (norm) of the vector is equal to 1.

    # Why don't we use np.linalg.norm here?
    # because each rank only has a piece of the vector.
    # We need the norm of the entire vector, not just our local piece.
    # That's why we use the global_norm function that we defined before.

    # We subtract the expected value (1) from the result.
    # We use abs because the difference can be positive or negative.
    # This difference has to be smaller than our tolerance.

    assert abs(global_norm(comm, q1) - 1) < tolerance
    assert abs(global_norm(comm, q2) - 1) < tolerance
    assert abs(global_norm(comm, q3) - 1) < tolerance


    # TEST 3: Checking if the vectors are orthogonal

    # What does orthogonal mean?
    # It means that two vectors are perpendicular to each other.
    # If two vectors are perpendicular, their dot product is 0.

    # As we have three vectors we need to check three combinations:
    # q1 with q2, q1 with q3 and q2 with q3.

    # Again, we use global_dot instead of np.dot because
    # we need to take into account the pieces of all the ranks.

    # The expected value is 0, so we just check if the absolute
    # value of the dot product is smaller than our tolerance.

    assert abs(global_dot(comm, q1, q2)) < tolerance
    assert abs(global_dot(comm, q1, q3)) < tolerance
    assert abs(global_dot(comm, q2, q3)) < tolerance


    # If the program arrives here, all the checks on this rank worked.
    # We only print the message on rank 0 because otherwise
    # every rank would print the same message.

    if comm.Get_rank() == 0:
        print("All tests passed!")


# Finally we call our test function when we execute this file.
# If we import this file from another Python file,
# the test will not run automatically.

if __name__ == "__main__":
    test_gram_schmidt()