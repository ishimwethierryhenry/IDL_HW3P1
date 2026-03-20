import numpy as np
import sys

sys.path.append("mytorch")
from rnn_cell import *
from nn.linear import *


# Ishimwe Thierry Henry
# HW3P1 - RNN Phoneme Classifier
# You see, this stacks RNN cells across both time and layers
# In the end, only the last hidden state goes into the classifier


class RNNPhonemeClassifier(object):
    """RNN Phoneme Classifier class."""

    def __init__(self, input_size, hidden_size, output_size, num_layers=2):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # Technically, the first layer reads the raw input
        # and the later layers read hidden states from the layer below
        self.rnn = [
            RNNCell(input_size, hidden_size) if i == 0
                else RNNCell(hidden_size, hidden_size)
                    for i in range(num_layers)
        ]

        # This last layer turns the final hidden state into class scores
        self.output_layer = Linear(hidden_size, output_size)

        # I keep all hidden states because backward needs the full history
        self.hiddens = []

    def init_weights(self, rnn_weights, linear_weights):
        """Initialize weights.
        -----
        Input
        rnn_weights:
                    [
                        [W_ih_l0, W_hh_l0, b_ih_l0, b_hh_l0],
                        [W_ih_l1, W_hh_l1, b_ih_l1, b_hh_l1],
                        ...
                    ]
        linear_weights:
                        [W, b]
        """
        # You see, each RNN layer gets its own weights
        for henry_layer_idx, henry_rnn_cell in enumerate(self.rnn):
            henry_rnn_cell.init_weights(*rnn_weights[henry_layer_idx])

        # Then I load the linear layer weights too
        self.output_layer.W = linear_weights[0]
        self.output_layer.b = linear_weights[1].reshape(-1, 1)

    def __call__(self, x, h_0=None):
        return self.forward(x, h_0)

    def forward(self, x, h_0=None):
        """RNN forward, multiple layers, multiple time steps.
        -----
        Input (see writeup for explanation)
        x: (batch_size, seq_len, input_size)

        h_0: (num_layers, batch_size, hidden_size)
            Initial hidden states - defaults to zeros if not specified
        -------
        Returns
        logits: (batch_size, output_size)
        """

        # Just getting shapes once so the loop stays cleaner
        batch_size, seq_len = x.shape[0], x.shape[1]

        # If nothing is given, we start with zeros
        if h_0 is None:
            hidden = np.zeros((self.num_layers, batch_size, self.hidden_size), dtype=float)
        else:
            hidden = h_0

        # Save input for backward
        self.x = x

        # Think of it like taking a snapshot at every time step
        self.hiddens = []
        self.hiddens.append(hidden.copy())

        # Walk through time
        for thierry_t in range(seq_len):

            # At one time step, we go layer by layer from bottom to top
            henry_h_new = np.zeros_like(hidden)

            for handel_l in range(self.num_layers):

                # You see, layer 0 reads x directly
                # but higher layers read the layer below
                if handel_l == 0:
                    henry_layer_input = x[:, thierry_t, :]
                else:
                    henry_layer_input = henry_h_new[handel_l - 1]

                # This is the hidden state from the previous time step
                henry_h_prev = self.hiddens[-1][handel_l]

                # Technically, each layer runs one RNN cell step here
                henry_h_new[handel_l] = self.rnn[handel_l].forward(henry_layer_input, henry_h_prev)

            # Save the full hidden snapshot for this time step
            self.hiddens.append(henry_h_new.copy())

        # Think of it like this:
        # the classifier only looks at the top layer at the final time step
        thierry_last_hidden = self.hiddens[-1][-1]

        logits = self.output_layer.forward(thierry_last_hidden)

        return logits

    def backward(self, delta):
        """RNN Back Propagation Through Time (BPTT).

        Input (see writeup for explanation)
        ------
        delta: (batch_size, hidden_size)

        gradient: dY(seq_len-1)
                
        Returns
        -------
        dh_0: (num_layers, batch_size, hidden_size)

        gradient w.r.t. the initial hidden states
        """

        # Shapes again for the backward loop
        batch_size, seq_len = self.x.shape[0], self.x.shape[1]

        # This holds the gradient flowing through hidden states
        dh = np.zeros((self.num_layers, batch_size, self.hidden_size), dtype=float)

        # You see, backward starts from the classifier output
        dh[-1] = self.output_layer.backward(delta)

        # Then we go backward through time
        for thierry_t in range(seq_len - 1, -1, -1):

            # And inside one time step, go from top layer down to bottom layer
            for handel_l in range(self.num_layers - 1, -1, -1):

                # Same rule as forward for what this layer received as input
                if handel_l == 0:
                    henry_h_prev_l = self.x[:, thierry_t, :]
                else:
                    henry_h_prev_l = self.hiddens[thierry_t + 1][handel_l - 1]

                # Hidden state from the previous time step
                henry_h_prev_t = self.hiddens[thierry_t][handel_l]

                # Hidden state from the current time step
                henry_h_t = self.hiddens[thierry_t + 1][handel_l]

                # Technically, this cell gets gradient from future time and upper layers
                handel_dx, handel_dh_prev_t = self.rnn[handel_l].backward(
                    dh[handel_l],
                    henry_h_t,
                    henry_h_prev_l,
                    henry_h_prev_t
                )

                # Send gradient backward through time
                dh[handel_l] = handel_dh_prev_t

                # If there is a lower layer, it also receives gradient from this layer
                if handel_l != 0:
                    dh[handel_l - 1] += handel_dx

        # Average over the batch at the end
        return dh / batch_size
