# Ishimwe Thierry Henry
# HW3P1 - Multiple Choice Questions
# These are just answers to the reading and warmup questions

def question_1():
    # I read the chapter on RNNs - Sequence Modeling: Recurrent and Recursive Nets
    # Basically it walks through how hidden states carry info across time steps
    return "b"


def question_2():
    # Given f(A, B, C) = (A.B) element-wise C, we want df/dB
    # Reading the "How to compute a derivative" notes carefully
    # Using the chain rule through the matrix mult and element-wise product
    # The derivative of f with respect to B works out to C^T * A
    # That matches option (c)
    return "c"


def question_3():
    # In an N-layer RNN, each layer has its OWN unique cell
    # So for N layers we have N unique cells
    # Each cell shares weights across time steps within that layer
    # but different layers do NOT share weights
    return "b"


def question_4():
    # Greedy search just picks the argmax at each time step
    # Then we collapse repeated symbols and remove blanks
    # Going through each row and picking the highest prob:
    # t0: [0.1, 0.2, 0.3, 0.4] -> index 3
    # t1: [0.4, 0.3, 0.2, 0.1] -> index 0
    # t2: [0.1, 0.2, 0.3, 0.4] -> index 3
    # t3: [0.1, 0.4, 0.3, 0.2] -> index 1
    # t4: [0.1, 0.2, 0.3, 0.4] -> index 3
    # t5: [0.4, 0.3, 0.2, 0.1] -> index 0
    # t6: [0.1, 0.4, 0.3, 0.2] -> index 1
    # t7: [0.4, 0.3, 0.2, 0.1] -> index 0
    # t8: [0.1, 0.2, 0.4, 0.3] -> index 2
    # t9: [0.4, 0.3, 0.2, 0.1] -> index 0
    # Result: [3, 0, 3, 1, 3, 0, 1, 0, 2, 0] which is option (b)
    return "b"


def question_5():
    # I watched the lectures for Beam Search and Greedy Search
    # I also understand questions must be done in order for local autograder
    # And local autograder passing does not guarantee Autolab passing
    return "a"