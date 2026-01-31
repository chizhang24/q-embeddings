# Quantum and Classical Embeddings

This is the code repository for the IEEE QCE24 poster [Semantic Similarities using Classical Embeddings in Quantum NLP](https://ieeexplore.ieee.org/document/10821048). 

Quantum and classical embeddings comparison


Tasks:

- We use Amplitude Encoding for vectorization of classical embeddings to quantum embeddings.
- We compare similarity measures between words in the classical domain with the similarity scores in the quantum domain.

## Installation and Configuration

### Dataset

Download the following data:

- [Glove vectors](https://nlp.stanford.edu/projects/glove/) (cite: pennington2014glove) 
- [fastText vectors](https://fasttext.cc/docs/en/pretrained-vectors.html) (cite: bojanowski2017enriching)
- [Numberbatch vectors](https://github.com/commonsense/conceptnet-numberbatch) (cite: speer2017conceptnet)
- [word2vec](https://code.google.com/archive/p/word2vec/) (cite: )

Copy the English Numberbatch file `numberbatch-en.txt` into the root folder of this repo.



## Conversion of Classical Embeddings to Quantum Embeddings

### Amplitude Encoding

See for an example implementation:

[Divide-and-conquer state preparation](https://github.com/adjs/dcsp)



## Similarity scores in the Q-domain

- [Calculate Quantum Euclidean Distance with Qiskit](https://medium.com/qiskit/calculate-quantum-euclidean-distance-with-qiskit-df85525ab485)




