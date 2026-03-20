import numpy as np
from mytorch.nn.activation import *


# Ishimwe Thierry Henry
# HW3P1 - RNN Cell
# This is the core unit of the RNN - one single cell that processes one time step


class RNNCell(object):
    """RNN Cell class."""

    def __init__(self, input_size, hidden_size):

        self.input_size = input_size
        self.hidden_size = hidden_size

        # Activation function for the hidden state - we use tanh here
        self.activation = Tanh()

        # Shortcuts so I don't type self.hidden_size everywhere
        h = self.hidden_size
        d = self.input_size

        # Weights and biases - two sets: one for input, one for previous hidden
        self.W_ih = np.random.randn(h, d)   # connects input to hidden
        self.W_hh = np.random.randn(h, h)   # connects previous hidden to current hidden
        self.b_ih = np.random.randn(h)       # bias for input side
        self.b_hh = np.random.randn(h)       # bias for hidden side

        # Gradient buffers - start at zero and accumulate over time steps
        self.dW_ih = np.zeros((h, d))
        self.dW_hh = np.zeros((h, h))
        self.db_ih = np.zeros(h)
        self.db_hh = np.zeros(h)

    def init_weights(self, W_ih, W_hh, b_ih, b_hh):
        # Just loads in the weights from outside - used for testing
        self.W_ih = W_ih
        self.W_hh = W_hh
        self.b_ih = b_ih
        self.b_hh = b_hh

    def zero_grad(self):
        # Resets all gradient buffers back to zero before a fresh backward pass
        d = self.input_size
        h = self.hidden_size
        self.dW_ih = np.zeros((h, d))
        self.dW_hh = np.zeros((h, h))
        self.db_ih = np.zeros(h)
        self.db_hh = np.zeros(h)

    def __call__(self, x, h_prev_t):
        # So we can call the cell like a function: cell(x, h)
        return self.forward(x, h_prev_t)

    def forward(self, x, h_prev_t):
        """
        RNN Cell forward (single time step).
        -----
        Input (see writeup for explanation)
        x: (batch_size, input_size)

        h_prev_t: (batch_size, hidden_size)
        -----
        Returns
        h_t: (batch_size, hidden_size)
            hidden state at the current time step and current layer
        """

        # The RNN formula is: h_t = tanh(W_ih * x + b_ih + W_hh * h_prev + b_hh)
        # Basically combine current input and previous memory, then squash with tanh
        # Note: x is (batch, input_size), W_ih is (hidden, input_size)
        # So we need x @ W_ih.T to get (batch, hidden)
        henry_input_part = x @ self.W_ih.T + self.b_ih
        henry_hidden_part = h_prev_t @ self.W_hh.T + self.b_hh

        # Add both parts and apply tanh activation
        h_t = self.activation.forward(henry_input_part + henry_hidden_part)

        return h_t

    def backward(self, delta, h_t, h_prev_l, h_prev_t):
        """
        RNN Cell backward (single time step).

        -----
        Input (see writeup for explanation)
        
        delta: (batch_size, hidden_size)
        
        h_t: (batch_size, hidden_size)

        h_prev_l: (batch_size, input_size)
            This is the input from the previous layer (or x if layer 0)

        h_prev_t: (batch_size, hidden_size)
            This is the hidden state from the previous time step

        ------
        Returns

        dx: (batch_size, input_size)
            Derivative w.r.t. the current time step and previous layer

        dh_prev_t: (batch_size, hidden_size)
            Derivative w.r.t. the previous time step and current layer

        """
        # How big is our batch?
        batch_size = delta.shape[0]

        # Step 1: Push delta back through the tanh activation
        # tanh backward needs the stored hidden state h_t so it can compute 1 - tanh^2
        dz = self.activation.backward(delta, state=h_t)

        # Step 2: Accumulate gradients for the weights and biases
        # These are averaged over the batch (divide by batch_size)
        # dW_ih: how much each input weight contributed to the loss
        self.dW_ih += (dz.T @ h_prev_l) / batch_size

        # dW_hh: how much each hidden-to-hidden weight contributed
        self.dW_hh += (dz.T @ h_prev_t) / batch_size

        # db_ih and db_hh: just sum over batch dimension, then average
        self.db_ih += np.sum(dz, axis=0) / batch_size
        self.db_hh += np.sum(dz, axis=0) / batch_size

        # Step 3: Compute dx and dh_prev_t - these propagate further back
        # NOT averaged - they flow as-is to the previous layer/time step
        dx = dz @ self.W_ih
        dh_prev_t = dz @ self.W_hh

        return dx, dh_prev_t