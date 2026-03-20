import numpy as np
import sys

sys.path.append("mytorch")
from gru_cell import *
from nn.linear import *


# Ishimwe Thierry Henry
# HW3P1 - Character Predictor (GRU Inference)
# This is a many-to-many model - it predicts something at EVERY time step
# Unlike the RNN classifier which only used the final hidden state


class CharacterPredictor(object):
    """CharacterPredictor class.

    This is the neural net that will run one timestep of the input
    You only need to implement the forward method of this class.
    This is to test that your GRU Cell implementation is correct when used as a GRU.
    """

    def __init__(self, input_dim, hidden_dim, num_classes):
        super(CharacterPredictor, self).__init__()

        # Save the dimensions for later use
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim

        # One GRU cell that we will unroll manually across time steps
        self.gru = GRUCell(input_dim, hidden_dim)

        # One linear layer to convert hidden state to class scores at each step
        self.projection = Linear(hidden_dim, num_classes)

        # Initialize projection weights with something (gets replaced by init_rnn_weights)
        self.projection.W = np.random.rand(num_classes, hidden_dim)

    def init_rnn_weights(
        self, Wrx, Wzx, Wnx, Wrh, Wzh, Wnh, brx, bzx, bnx, brh, bzh, bnh
    ):
        # DO NOT MODIFY - loads GRU weights from outside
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

        # Run one step of the GRU cell to get the new hidden state
        hnext = self.gru.forward(x, h)

        # Pass the new hidden state through the linear projection layer
        # projection expects (batch_size, hidden_dim) so reshape to (1, hidden_dim)
        logits = self.projection.forward(hnext.reshape(1, -1))

        # Squeeze back to (num_classes,) since we only have one sample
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

    # How many time steps do we have?
    seq_len = inputs.shape[0]

    # Start with zero hidden state
    henry_h = np.zeros(net.hidden_dim)

    # Collect logits at each time step
    thierry_all_logits = []

    # Unroll the GRU across the full sequence
    for handel_t in range(seq_len):
        # Run one forward step and update hidden state
        handel_logits, henry_h = net.forward(inputs[handel_t], henry_h)
        thierry_all_logits.append(handel_logits)

    # Stack all time step logits into one big array
    return np.array(thierry_all_logits)   # shape: (seq_len, num_classes)