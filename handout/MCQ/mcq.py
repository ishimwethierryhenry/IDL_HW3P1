# Ishimwe Thierry Henry
# HW3P1 - Multiple Choice Questions
# You see, these are the short warmup answers for the MCQ part

def question_1():
    # You see, this chapter explains how hidden states carry information through time
    return "b"


def question_2():
    # Technically, after following the chain rule carefully,
    # the derivative with respect to B matches option (c)
    return "c"


def question_3():
    # Think of it like this:
    # one layer shares weights across time, but different layers do not share with each other
    return "b"


def question_4():
    # You see, greedy search just keeps taking the biggest value each time
    # Then repeated symbols and blanks get cleaned up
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
    # So the result matches option (b)
    return "b"


def question_5():
    # Technically, this one is just the course-policy reminder answer
    return "a"
