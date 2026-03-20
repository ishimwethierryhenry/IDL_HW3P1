import numpy as np
import sys

sys.path.append("mytorch")
from rnn_cell import *
from nn.linear import *


# Ishimwe Thierry Henry
# HW3P1 - RNN Phoneme Classifier
# This stacks multiple RNN cells across time and layers
# Only the FINAL hidden state at the LAST time step goes to the linear layer


class RNNPhonemeClassifier(object):
    """RNN Phoneme Classifier class."""

    def __init__(self, input_size, hidden_size, output_size, num_layers=2):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # Create one RNN cell per layer
        # Layer 0 takes the actual input (input_size -> hidden_size)
        # All other layers take hidden states as input (hidden_size -> hidden_size)
        self.rnn = [
            RNNCell(input_size, hidden_size) if i == 0
                else RNNCell(hidden_size, hidden_size)
                    for i in range(num_layers)
        ]

        # One linear layer at the end to produce class scores
        self.output_layer = Linear(hidden_size, output_size)

        # Store all hidden states across time for use during backward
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
        # Load weights into each RNN cell
        for henry_layer_idx, henry_rnn_cell in enumerate(self.rnn):
            henry_rnn_cell.init_weights(*rnn_weights[henry_layer_idx])

        # Load the output linear layer weights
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

        # Get sizes we will need throughout
        batch_size, seq_len = x.shape[0], x.shape[1]

        # If no initial hidden states given, start with zeros
        if h_0 is None:
            hidden = np.zeros((self.num_layers, batch_size, self.hidden_size), dtype=float)
        else:
            hidden = h_0

        # Save x so backward can use it
        self.x = x

        # Clear previous hiddens and store the initial hidden state
        # hiddens will grow as we process each time step
        # hiddens[t] has shape (num_layers, batch_size, hidden_size)
        self.hiddens = []
        self.hiddens.append(hidden.copy())

        # Loop through every time step
        for thierry_t in range(seq_len):

            # At each time step we process all layers bottom to top
            # henry_h_new will store the new hidden states for all layers at this t
            henry_h_new = np.zeros_like(hidden)

            for handel_l in range(self.num_layers):

                # Figure out what the input to this layer is
                # Layer 0 gets the actual input x at time t
                # Other layers get the hidden state from the layer below at time t
                if handel_l == 0:
                    henry_layer_input = x[:, thierry_t, :]   # (batch_size, input_size)
                else:
                    henry_layer_input = henry_h_new[handel_l - 1]  # hidden from layer below

                # Get the previous hidden state for this layer (from previous time step)
                henry_h_prev = self.hiddens[-1][handel_l]  # (batch_size, hidden_size)

                # Run this layer's RNN cell forward for one time step
                henry_h_new[handel_l] = self.rnn[handel_l].forward(henry_layer_input, henry_h_prev)

            # Save the full hidden state snapshot for this time step
            self.hiddens.append(henry_h_new.copy())

        # Only the FINAL hidden state from the TOPMOST layer goes to the linear layer
        # hiddens[-1] is the last time step, [-1][num_layers-1] is the top layer
        thierry_last_hidden = self.hiddens[-1][-1]   # (batch_size, hidden_size)

        # Pass through the output linear layer to get class scores
        logits = self.output_layer.forward(thierry_last_hidden)  # (batch_size, output_size)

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

        # Get sizes again
        batch_size, seq_len = self.x.shape[0], self.x.shape[1]

        # dh will accumulate gradients for all layers at each time step
        # Start at zero, and we will fill it in as we go backwards
        dh = np.zeros((self.num_layers, batch_size, self.hidden_size), dtype=float)

        # First: push delta through the output linear layer backward
        # This gives us the gradient flowing into the last hidden state of top layer
        dh[-1] = self.output_layer.backward(delta)

        # Now go backward through time (from last time step to first)
        for thierry_t in range(seq_len - 1, -1, -1):

            # Within each time step, go backward through layers (top to bottom)
            for handel_l in range(self.num_layers - 1, -1, -1):

                # Figure out what was the input to this cell during forward pass
                # Same logic as forward: layer 0 used x, others used layer below's hidden
                if handel_l == 0:
                    henry_h_prev_l = self.x[:, thierry_t, :]   # original input
                else:
                    henry_h_prev_l = self.hiddens[thierry_t + 1][handel_l - 1]  # layer below at same t

                # The hidden state at previous time step for this layer
                # hiddens[thierry_t] is the snapshot BEFORE time step thierry_t
                henry_h_prev_t = self.hiddens[thierry_t][handel_l]

                # The hidden state at current time step for this layer
                henry_h_t = self.hiddens[thierry_t + 1][handel_l]

                # Run the RNN cell backward
                # dh[handel_l] has the gradient flowing into this cell from above/future
                handel_dx, handel_dh_prev_t = self.rnn[handel_l].backward(
                    dh[handel_l],
                    henry_h_t,
                    henry_h_prev_l,
                    henry_h_prev_t
                )

                # Update dh for previous time step at this layer
                dh[handel_l] = handel_dh_prev_t

                # If not the bottom layer, the gradient for the layer below
                # gets dx from this layer added in
                if handel_l != 0:
                    dh[handel_l - 1] += handel_dx

        # Normalize dh by batch size - initial hidden states are treated as parameters
        return dh / batch_size