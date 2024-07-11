#!/usr/bin/env python
# coding: utf-8

# # Quantum Similarities over N-qubit Embeddings
# 
# (C) 2024 by [Damir Cavar](http://damir.cavar.me/)
# 
# 

# In[16]:


import numpy as np
import math
from scipy.optimize import minimize_scalar #to find the minimum of a function

from qiskit import QuantumCircuit
from qiskit_aer import Aer #qiskit simulator
from qiskit import transpile
from encoding import Encoding #this is the class that contains the amplitude encoding function
from qiskit.quantum_info import Operator # to get the unitary matrix of the circuit


# The following function returns a `np.array` paded with 0 to `size` given the `vector` submitted to it. The padding can be left or right as specified with `right`. If the vector is larger than `size` it is returned unchanged. 

# In[6]:


def vector_padding(vector: np.array, size: int, right=True) -> np.array:
    if vector.size <= size:
        if right:
            return np.append(vector, np.zeros(size - len(vector)) )
        else:
            return np.append(np.zeros(size - len(vector)), vector)
    return vector


# The following function returns the number of bits necessary to encode the number of scalars in a vector.

# In[7]:


def get_num_bits(vector: np.array) -> int:
    return math.ceil(math.log2(len(vector)))


# The following code creates a numpy array, gets the number of bits needed to encode it, and padds it with 0 on the right to the length 2^n:

# In[8]:


test = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9])
n = get_num_bits(test)
print(2 ** n)
test = vector_padding(test, 2 ** n)
print(test, len(test))


# ### SWAP Distance for Word Vectors

# We choose the QSAM Simulator from `qiskit-aer` as our simulator. And we take 12000 shots to compute the SWAP distance. It doesn't make much difference to take shots greater than 12000. And we choose the embedding dimension (the dimension of word vectors) to be 512. If the dimension of the vector is less than 512, we use zero padding to pad the vector into 512 dimension. 

# In[13]:


backend = Aer.get_backend('qasm_simulator')
shots = 12000
enc_dim = 512


# The following function takes two quantum circuits `circ1` and `circ2` of the same size (having `num_qubits` many qubits). And the return is the quantum circuit performing the SWAP test between `circ1` and `circ2`. 

# In[ ]:


def swap_test_circ(circ1, circ2, num_qubits):
    circ1_qubits = [i for i in range(1, num_qubits+1)] # list of qubits in circ1
    circ2_qubits = [i for i in range(num_qubits+1, 2*num_qubits+1)] # list of qubits in circ2
    swap_test_circuit = QuantumCircuit(2*num_qubits+1, 1) # create a quantum circuit with 2*num_qubits+1 qubits and 1 classical bit
                                                        # e.g. if num_qubits = 8, we have 17 qubits and 1 classical bit
    swap_test_circuit.compose(circ1, qubits=circ1_qubits, inplace=True) # add all qubits and gates from circ1 to swap_test_circuit, in location circ1_qubits
    swap_test_circuit.compose(circ2, qubits=circ2_qubits, inplace=True) # add all qubits and gates from circ2 to swap_test_circuit, in location circ2_qubits
    swap_test_circuit.h(0) # apply Hadamard gate to qubit 0
    for i in range(num_qubits): # apply CSWAP gates to qubits 0, i+1, i+num_qubits+1 
        swap_test_circuit.cswap(0, i+1, i+num_qubits+1)
    swap_test_circuit.h(0) # apply Hadamard gate to qubit 0 again
    swap_test_circuit.measure([0], [0]) # measure qubit 0 and store the result in classical bit 0
    return swap_test_circuit


# The following function simulates the probability of measuring '1' in of the SWAP test circuit returned by the function `swap_test_circ(circ1, circ2, num_qubits)`. `shots` is the times of measurement, and `b` is the times when the result of measurement is '1'. And `s` is the SWAP distance between `circ1` and `circ2`. The larger the `shots` is, the more accurate `s` is.

# In[ ]:


def prob(counts, shots):
    if '1' in counts:
        b = counts['1']
    else:
        b = 0
    s = 1 - (2/shots)* (b)
    return s


# The following function computes the SWAP distance between two word. `word1` and `word2` take two strings, and the `vectorizer` take the word-to-vector models, e.g. fastText model and GloVe model, etc.. And `backend` take the quantum simulator used, in our case it is `Aer.get_backend('qasm_simulator')`. The `enc_dim` takes the embedding dimension we need, and the default value is set to 512.

# In[ ]:


def swap_distance(word1: str, word2: str, vectorizer, backend, shots, enc_dim = 512):
    num_qubits = int(math.log2(enc_dim)) # number of qubits needed to encode the vectors
    u = vectorizer.get_word_vector(word1) # get the vector representation of word1
    v = vectorizer.get_word_vector(word2) # get the vector representation of word2
    u = vector_padding(u, enc_dim) # pad the vector u to the size of enc_dim
    v = vector_padding(v, enc_dim) # pad the vector v to the size of enc_dim
    u = u/np.linalg.norm(u) # normalize the vector u
    v = v/np.linalg.norm(v) # normalize the vector v
    u_circuit = Encoding(u, 'amplitude_encoding').qcircuit # encode the vector u into quantum circuit using amplitude encoding
    v_circuit = Encoding(v, 'amplitude_encoding').qcircuit # encode the vector v into quantum circuit using amplitude encoding
    swap_test_circuit = swap_test_circ(u_circuit, v_circuit, num_qubits) # create the swap test circuit
    b_swap_test_circuit = transpile(swap_test_circuit, backend) # transpile the swap test circuit
    job = backend.run(b_swap_test_circuit, shots=shots) # run the swap test circuit on the backend
    counts = job.result().get_counts() # get the counts of the results
    return prob(counts, shots)  # return the probability 
    


# ## Matrix Distances for Quantum Cicrcuits
# 
# Other than SWAP distance, we can define many other distances between quantum circuits. The basic idea is, if we view each circuit lives in $\mathbb{C} = \mathbb{R}^2$, then the whole circuit lives in $\mathbb{C}^{\otimes n} = \mathbb{R}^{2^n}$. So the composition of all gates acting on the circuits can beviewed as a rank $2^n$ matrix. If we can extract this matrix for each quantum circuit, we can define the difference between the circuits by the difference between the corresponding matrices. And various concepts from linear algebra, like eigenvalues and Frobenius norms can be applied here.  

# ### Frobenius Norm Distance
# 
# One way to define the the distance is by $|U^\dagger V - I|$, where $U$ and $V$ are the corresponding unitary matrices of the circuits, and $I$ is the identity matrix. And the norm here is the Frobenius norm, which is the length of the matrix viewed as a vector. The function `frob_norm_dist()` takes 2 strings and a vectorizer, and returns a float. 

# In[ ]:


def frob_norm_dist(word1: str, word2: str, vectorizer, enc_dim = 512):  
    u = vectorizer.get_word_vector(word1)  # get the vector representation of word1
    u = vector_padding(u, enc_dim) # pad the vector u to the size of enc_dim
    u = u/np.linalg.norm(u) # normalize the vector u
    u_circuit = Encoding(u, 'amplitude_encoding').qcircuit # encode the vector u into quantum circuit using amplitude encoding
    u_matrix = Operator(u_circuit).data # get the unitary matrix of the circuit

    v = vectorizer.get_word_vector(word2)
    v = vector_padding(v, enc_dim)
    v = v/np.linalg.norm(v)
    v_circuit = Encoding(v, 'amplitude_encoding').qcircuit
    v_matrix = Operator(v_circuit).data
    u_matrix_dagger = np.conjugate(u_matrix.T)

    mult_result = u_matrix_dagger @ v_matrix

    m_rank = mult_result.shape[0]

    frob_norm = np.linalg.norm(mult_result - np.identity(m_rank))
    return frob_norm


# #### Symmetrized Frobenius Norm Distance

# The following distance is based on symmetrized Frobenius norm, i.e., the distance is defined by $|\frac{1}{2}(U^\dagger V + V^\dagger U) -I|$, we symmetrize $U, V$ because the symmetrization makes the distance between `word1` and `word2` equals to that between `word2` and `word1`. 

# In[ ]:


def sym_frob_norm_dist(word1: str, word2: str, vectorizer, enc_dim = 512):  
    u = vectorizer.get_word_vector(word1)
    # u = u/np.linalg.norm(u)
    u = vector_padding(u, enc_dim)
    u_circuit = Encoding(u, 'amplitude_encoding').qcircuit
    u_matrix = Operator(u_circuit).data

    v = vectorizer.get_word_vector(word2)
    # v = v/np.linalg.norm(v)
    v = vector_padding(v, enc_dim)
    v_circuit = Encoding(v, 'amplitude_encoding').qcircuit
    v_matrix = Operator(v_circuit).data
    u_matrix_dagger = np.conjugate(u_matrix.T)
    v_matrix_dagger = np.conjugate(v_matrix.T)

    sym_result  = 0.5 * (u_matrix_dagger @ v_matrix + v_matrix_dagger @ u_matrix)

    m_rank = sym_result.shape[0]

    sym_frob_norm = np.linalg.norm(sym_result - np.identity(m_rank))
    return sym_frob_norm


# 

# #### Minimalized Frobenius Norm Distance
# 
# We can also explore another version of the Frobenius norm distance. In quantum mechanics, the operaters are up to a phase factor. That is to say, given any operator $A$, it is equivalent to the operator $e^{i \phi} A$ that differs a phase angle $\phi \in [0, 2\pi)$ to $A$. Thus we can define the distance between the matrix $U, V$ by $\min_{\phi \in [0, 2\pi)}|U^\dagger V - e^{i \phi}I|$, implemented via `min_frob_norm_dist()` function below. And we use `minimize_scalar` from `scipy.optimize` to find the minimal value of the function $f(\phi) = |U^\dagger V - e^{i \phi}I|$. 

# In[ ]:


def min_frob_norm_dist(word1: str, word2: str, vectorizer, optimizer, enc_dim = 512):  
    u = vectorizer.get_word_vector(word1)
    u = vector_padding(u, enc_dim)
    u = u/np.linalg.norm(u)

    u_circuit = Encoding(u, 'amplitude_encoding').qcircuit
    u_matrix = Operator(u_circuit).data

    v = vectorizer.get_word_vector(word2)
    v = vector_padding(v, enc_dim)
    v = v/np.linalg.norm(v)
    v_circuit = Encoding(v, 'amplitude_encoding').qcircuit
    v_matrix = Operator(v_circuit).data
    u_matrix_dagger = np.conjugate(u_matrix.T)

    mult_result = u_matrix_dagger @ v_matrix

    m_rank = mult_result.shape[0]

    f_norm = lambda x: np.linalg.norm(mult_result - np.exp(1j*x)*np.identity(m_rank))

    frob_norm = optimizer(f_norm, bounds=(0, 2*np.pi), method='bounded').fun
    return frob_norm


# ### Eigenvalue Distance
# 
# Another way to define the distance between two unitary matrices $U, V$ is to find out the eigenvalue of minimal norm of the matrix $U^\dagger V -I$, which is used in [D. Janzing, P. Wocjan, and T. Beth, “Identity check is QMA-complete.”](https://arxiv.org/abs/quant-ph/0305050). And our implementation of the distance in that paper is `eigen_dist()`.  

# In[ ]:


def min_max_eigenvalues(matrix):
    eigvals = np.linalg.eigvals(matrix)
    norms = np.abs(eigvals)
    min_abs = np.min(norms)
    max_abs = np.max(norms)
    return min_abs, max_abs


# In[ ]:


def eigen_dist(word1: str, word2: str, vectorizer, enc_dim = 512):
    u = vectorizer.get_word_vector(word1)
    u = vector_padding(u, enc_dim)
    u = u/np.linalg.norm(u)

    u_circuit = Encoding(u, 'amplitude_encoding').qcircuit
    u_matrix = Operator(u_circuit).data

    v = vectorizer.get_word_vector(word2)
    v = vector_padding(v, enc_dim)
    v = v/np.linalg.norm(v)
    v_circuit = Encoding(v, 'amplitude_encoding').qcircuit
    v_matrix = Operator(v_circuit).data
    u_matrix_dagger = np.conjugate(u_matrix.T)

    result = u_matrix_dagger @ v_matrix - np.identity(u_matrix.shape[0])

    min_eigen_dist, max_eigen_dist = min_max_eigenvalues(result)

    return min_eigen_dist, max_eigen_dist


# ### Symmetrized Eigenvalue Distance
# 
# The distance defined in [D. Janzing, P. Wocjan, and T. Beth, “Identity check is QMA-complete.”](https://arxiv.org/abs/quant-ph/0305050) has a problem: the eigenvalues of the matrix $U^\dagger V -I$ could be complex values. To get real eigenvalues, we can use the eigenvalues of the matrix $\frac{1}{2}(U^\dagger V + V^\dagger U) - 1$, which is an Hermitian matrix. By the spectral theorem  [S. Axler, “Linear Algebra Done Right”](https://linear.axler.net/LADR4e.pdf), the latter matrix is diagonolizable and only has real eigenvalues. And our implementation of this symmetrized version of eigen distance is via function `sym_eigen_dist()`.
# 

# In[ ]:


def sym_eigen_dist(word1: str, word2: str, vectorizer, enc_dim = 512):
    u = vectorizer.get_word_vector(word1)
    u = vector_padding(u, enc_dim)
    u = u/np.linalg.norm(u)
    u_circuit = Encoding(u, 'amplitude_encoding').qcircuit
    u_matrix = Operator(u_circuit).data

    v = vectorizer.get_word_vector(word2)
    v = vector_padding(v, enc_dim) 
    v = v/np.linalg.norm(v)
    v_circuit = Encoding(v, 'amplitude_encoding').qcircuit
    v_matrix = Operator(v_circuit).data
    u_matrix_dagger = np.conjugate(u_matrix.T)
    v_matrix_dagger = np.conjugate(v_matrix.T)
    result = 0.5* (u_matrix_dagger @ v_matrix + v_matrix_dagger @ u_matrix) - np.identity(u_matrix.shape[0])

    min_eigen_dist, max_eigen_dist = min_max_eigenvalues(result)

    return min_eigen_dist, max_eigen_dist

