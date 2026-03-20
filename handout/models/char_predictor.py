import numpy as np
import sys

sys.path.append("mytorch")
from gru_cell import *
from nn.linear import *


# Ishimwe Thierry Henry
# HW3P1 - Character Predictor (GRU Inference)
# You see, this one makes a prediction at every time step
# So it is different from the classifier that only cared about the last step


class CharacterPredictor(object):
    """CharacterPredictor class.

    This is the neural net that will run one timestep of the input
    You only need to implement the forward method of this class.
    This is to test that your GRU Cell implementation is correct when used as a GRU.
    """

    def __init__(self, input_dim, hidden_dim, num_classes):
        super(CharacterPredictor, self).__init__()

        # Just keeping the important sizes around
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim

        # Technically, one GRU cell is reused again and again across time
        self.gru = GRUCell(input_dim, hidden_dim)

        # This turns hidden states into class scores
        self.projection = Linear(hidden_dim, num_classes)

        # The grader will replace these later with test weights
        self.projection.W = np.random.rand(num_classes, hidden_dim)

    def init_rnn_weights(
        self, Wrx, Wzx, Wnx, Wrh, Wzh, Wnh, brx, bzx, bnx, brh, bzh, bnh
    ):
        # You see, this just loads outside GRU weights for testing
        self.gru.init_weights(
            Wrx, Wzx, Wnx, Wrh, Wzh, Wnh, brx, bzx, bnx, brh, bzh, bnh
        )

    def __call__(self, x, h):
        return self.forward(x, h)

    def forward(self, x, h):
        """CharacterPredictor forward.
        A pass through one time step of the input.
        
        Parameters
        ----------
        x: (feature_dim)
            observation at current time-step.

        h: (hidden_dim)
            hidden-state at previous time-step.
        
        Returns
        -------
        logits: (num_classes)
            class scores at current time-step.

        hnext: (hidden_dim)
            hidden state at current time-step.
        """

        # First get the next hidden state from the GRU
        hnext = self.gru.forward(x, h)

        # Technically, the linear layer expects a batch dimension
        logits = self.projection.forward(hnext.reshape(1, -1))

        # Then bring it back to a simple 1D vector
        logits = logits.reshape(-1)

        return logits, hnext


def inference(net, inputs):
    """CharacterPredictor inference.

    An instance of the class defined above runs through a sequence of inputs to
    generate the logits for all the timesteps.

    Parameters
    ---------
    net:
        An instance of CharacterPredictor.

    inputs: (seq_len, feature_dim)
            a sequence of inputs of dimensions.
    Returns
    -------
    logits: (seq_len, num_classes)
            one per time step of input.
    """

    # You see, first I read how long the sequence is
    seq_len = inputs.shape[0]

    # Start from an all-zero hidden state
    henry_h = np.zeros(net.hidden_dim)

    # Collect one output per time step
    thierry_all_logits = []

    # Think of it like walking through the sequence step by step
    for handel_t in range(seq_len):
        # Each step gives new logits and a new hidden state
        handel_logits, henry_h = net.forward(inputs[handel_t], henry_h)
        thierry_all_logits.append(handel_logits)

    # Technically, this stacks everything into one array at the end
    return np.array(thierry_all_logits)
