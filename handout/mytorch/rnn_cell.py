import numpy as np
from mytorch.nn.activation import *


# Ishimwe Thierry Henry
# HW3P1 - RNN Cell
# You see, this is the small RNN block that handles one time step


class RNNCell(object):
    """RNN Cell class."""

    def __init__(self, input_size, hidden_size):

        self.input_size = input_size
        self.hidden_size = hidden_size

        # Technically, tanh is the non-linearity that shapes the hidden state
        self.activation = Tanh()

        # Just short names so the code below stays easy to read
        h = self.hidden_size
        d = self.input_size

        # Think of it like this:
        # one set looks at the input, and one set looks at the old hidden state
        self.W_ih = np.random.randn(h, d)   # input to hidden
        self.W_hh = np.random.randn(h, h)   # hidden to hidden
        self.b_ih = np.random.randn(h)      # input bias
        self.b_hh = np.random.randn(h)      # hidden bias

        # These store gradients during backward
        self.dW_ih = np.zeros((h, d))
        self.dW_hh = np.zeros((h, h))
        self.db_ih = np.zeros(h)
        self.db_hh = np.zeros(h)

    def init_weights(self, W_ih, W_hh, b_ih, b_hh):
        # You see, this just loads fixed weights from outside for testing
        self.W_ih = W_ih
        self.W_hh = W_hh
        self.b_ih = b_ih
        self.b_hh = b_hh

    def zero_grad(self):
        # Technically, every new backward pass should start from clean gradients
        d = self.input_size
        h = self.hidden_size
        self.dW_ih = np.zeros((h, d))
        self.dW_hh = np.zeros((h, h))
        self.db_ih = np.zeros(h)
        self.db_hh = np.zeros(h)

    def __call__(self, x, h_prev_t):
        # Think of it like a shortcut so we can write cell(x, h)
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

        # You see, here I mix the current input with the old hidden state
        # Then tanh squeezes everything into the new hidden state
        henry_input_part = x @ self.W_ih.T + self.b_ih
        henry_hidden_part = h_prev_t @ self.W_hh.T + self.b_hh

        # Technically, both pieces are added before activation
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
        # Just to keep averaging correct
        batch_size = delta.shape[0]

        # You see, the first thing is to move delta back through tanh
        dz = self.activation.backward(delta, state=h_t)

        # Technically, these parameter gradients are averaged over the batch
        self.dW_ih += (dz.T @ h_prev_l) / batch_size

        self.dW_hh += (dz.T @ h_prev_t) / batch_size

        self.db_ih += np.sum(dz, axis=0) / batch_size
        self.db_hh += np.sum(dz, axis=0) / batch_size

        # Think of it like sending the gradient backward in two directions:
        # one toward the input and one toward the previous hidden state
        dx = dz @ self.W_ih
        dh_prev_t = dz @ self.W_hh

        return dx, dh_prev_t
