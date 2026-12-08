from mpi4py import MPI
import numpy as np

# PART 1: Gram-Schmidt process
# Modified Gram-Schmidt process for orthogonalization
# we define 3 random vectors (we use Numpy arrays to store lists of numbers because they are fast and easy to do math with
v1 = np.array([1.0, 1.0, 1.0])
v2 = np.array([1.0, 0.0, 0.0])
v3 = np.array([0.0, 1.0, 0.0])

#if we use serial_gram_schmidt(v1,v2,v3) we don't need to define the vectors. 

def serial_gram_schmidt(v1,v2,v3):

    # now we want to orthogonalise them to do that, we use modified Gram-Schmidt process
    # # normalize the first vector
    q1 = v1 / np.linalg.norm(v1)
    #remove q1's shadow from both v2 and v3
    v2 = v2 - np.dot(v2, q1) * q1
    v3 = v3 - np.dot(v3, q1) * q1
    
    # normalize the updated v2
    q2 = v2 / np.linalg.norm(v2)

    # remove q2's shadow from v3
    v3 = v3 - np.dot(v3, q2) * q2

    # normalize the updated v3
    q3 = v3 / np.linalg.norm(v3)
    
    return q1, q2, q3
#After doing this, we have orthogonalized vectors q1, q2, and q3.


# The goal of the task is to compute three new distribued vectors 
# q1 , q2 , q3 (with the exact same local sizes on each rank) 
# that form an orthonormal basis spanning the same space

# what else do we have to do now? 
# what we have written until now is a sequential version of the Gram-Schmidt process, we need to parallelize it using MPI

# What is a rank? A unique ID number assigned to each process. Different ranks do different jobs (rank 0 is the coordinator usually)


#PART 2. ACTUAL PROJECT 

# STEP 1 : Parallel Gram-Schmidt Process Using MPI (before we've done linear, we need parallel MPI)

#we have to generate 3 vectors with unknown local sizes, here each rank only holds a part of the vectors 
#we need to distribute the vectors among the ranks (which is the goal of the assignment)

def make_my_pieces(comm):
    rank = comm.Get_rank()
    # Each rank gets a different random generator (seed depends on rank), so each one picks a different length for its piece.
    rng = np.random.default_rng(seed=100 + rank)
    n_local = int(rng.integers(50, 200))   # length of our piece

    # We don't know the other ranks lengths, so we ask MPI:
    # "add up the lengths of all ranks BEFORE me" -> that is where the piece starts.
    offset = comm.exscan(n_local, op=MPI.SUM)
    if rank == 0:
        offset = 0          # rank 0 has nobody before it, exscan gives None

    # Global positions of my elements, e.g. rank 1 might hold positions 3,4,5,6,7
    x = np.arange(offset, offset + n_local, dtype=np.float64)

    # We define three vectors that are not perpendicular and not parallel to each other
    # all of them have a constant part (1, 2, 1), so they all "point"
    # and they have different waves (different graph shapes), so none is a multiple of another.
    v1 = np.ones(n_local)
    v2 = 2.0 + np.sin(0.1 * x)
    v3 = 0.3 * v1 - 0.6 * v2 + np.cos(0.2 * x)
    return v1, v2, v3

# STEP 2. Distributed Dot Product & Norm Helpers

# The slides tell us that we have to write a code that computes two clean functions that work across all ranks
# Initially we have a problem that is that each rank only has a piece of each vector, so np.dot and np.linalg.norm only see part of the numbers and give a partial result
# np.dot is a function that computes the dot product of two vectors
# np.linalg.norm computes the norm of a vector

#to solve this we compute the dot product of our own piece (the piece is the part of the vector that one rank holds)
#and we add up the partial sums of all ranks
#we will use allreduce because every rank needs the total and after each rank uses it to divide or subtract its own piece
#what is allreduce? allreduce is a collective MPI operation

def global_dot(comm, a, b):
    my_part = np.dot(a, b)                        # dot product of our piece only
    return comm.allreduce(my_part, op=MPI.SUM)    # sum of all pieces, sent to every rank

def global_norm(comm, a):
    # the length of a vector is the square root of its dot product with itself so: 
    return np.sqrt(global_dot(comm, a, a))


#STEP 3. Orhtogonalizing v1, v2, v3 step by step 
#we have to do more or less the same that we did in part 1, the 5-step math to orthogonalize 
#in the slides we have an example of how directly the 5-step math recipe translates into Python 

def gram_schmidt(comm, v1, v2, v3):
    w1, w2, w3 = v1.copy(), v2.copy(), v3.copy()
    q1 = w1 / global_norm(comm, w1)               # step 1, it's like what we did in part one, transforming v1 into q1
    w2 = w2 - global_dot(comm, w2, q1) * q1       # step 2
    w3 = w3 - global_dot(comm, w3, q1) * q1       # here we are removing the shadows 
    q2 = w2 / global_norm(comm, w2)               # step 3
    w3 = w3 - global_dot(comm, w3, q2) * q2       # step 4
    q3 = w3 / global_norm(comm, w3)               # step 5
    return q1, q2, q3

#what is gram_schmidt? A function that will take the three vectors and return them othodonormalized
#what does global_norm do? It computes the norm of a vector across all ranks, so it takes into account the pieces of the vector that are distributed across different ranks.
#what does global_dot do? It computes the dot product of two vectors across all ranks, so it takes into account the pieces of the vectors that are distributed across different ranks.



#STEP 4. Verifying that our basis is orthonormal 
#here we have to prove if our distributed vectors (the q ones) are really orthonormal?
#we do the check by verifying that every lenght is 1 and that every dot product is 0.0

#first of all we define a function called check (like check_basis in the slides)
def check(comm, q1, q2, q3):
    n1, n2, n3 = global_norm(comm, q1), global_norm(comm, q2), global_norm(comm, q3)
    d12 = global_dot(comm, q1, q2)
    d13 = global_dot(comm, q1, q3)
    d23 = global_dot(comm, q2, q3)
    if comm.Get_rank() == 0:
        print(f"Lengths (should be 1): {n1:.6f} {n2:.6f} {n3:.6f}")
        print(f"Dots    (should be 0): {d12:.1e} {d13:.1e} {d23:.1e}")


#We decided to skip the bonus step 
# In this step we would have had to collect uneven vectors onto rank 0 that means that we would have to gather the pieces of the vectors from all ranks and combine them into a single vector on rank 0.

#FINAL: Running the Complete Final Project
#For this last part of the assignment we have to write a code that will run the final project entirely 

def main():

    # first we need to connect all the processes
    comm = MPI.COMM_WORLD

    # STEP 1: we generate the three vectors
    # each rank only creates its own piece of the vectors
    v1, v2, v3 = make_my_pieces(comm)

    # STEP 2: now we use the function we defined before
    # to orthogonalize the three vectors using MPI
    q1, q2, q3 = gram_schmidt(comm, v1, v2, v3)

    # STEP 3: how do we know if the process worked?
    # we check if the norms are 1 and the dot products are 0
    check(comm, q1, q2, q3)


# this allows us to run the main function when we execute
# this file, but not when we import its functions for the tests
if __name__ == "__main__":
    main()


#It has all been uploaded to GITHUB in our repository: https://github.com/francescoxhafa03/mini_linalg/pull/6
