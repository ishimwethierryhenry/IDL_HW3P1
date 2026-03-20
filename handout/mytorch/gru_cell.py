import numpy as np
from mytorch.nn.activation import *


# Ishimwe Thierry Henry
# HW3P1 - GRU Cell
# This is the GRU cell - a smarter version of RNN that has gates to control memory
# The gates decide what to remember and what to forget


class GRUCell(object):
    """GRU Cell class."""

    def __init__(self, input_size, hidden_size):
        self.d = input_size
        self.h = hidden_size

        # Shortcuts for cleaner code
        h = self.h
        d = self.d

        self.x_t = 0

        # Weight matrices - 6 total (2 per gate: one for input, one for hidden)
        # Reset gate weights
        self.Wrx = np.random.randn(h, d)
        self.Wrh = np.random.randn(h, h)

        # Update gate weights
        self.Wzx = np.random.randn(h, d)
        self.Wzh = np.random.randn(h, h)

        # Candidate hidden state weights
        self.Wnx = np.random.randn(h, d)
        self.Wnh = np.random.randn(h, h)

        # Bias vectors - 6 total (one per weight matrix)
        # Reset gate biases
        self.brx = np.random.randn(h)
        self.brh = np.random.randn(h)

        # Update gate biases
        self.bzx = np.random.randn(h)
        self.bzh = np.random.randn(h)

        # Candidate hidden state biases
        self.bnx = np.random.randn(h)
        self.bnh = np.random.randn(h)

        # Gradient buffers for each weight matrix
        self.dWrx = np.zeros((h, d))
        self.dWzx = np.zeros((h, d))
        self.dWnx = np.zeros((h, d))

        self.dWrh = np.zeros((h, h))
        self.dWzh = np.zeros((h, h))
        self.dWnh = np.zeros((h, h))

        # Gradient buffers for each bias vector
        self.dbrx = np.zeros((h))
        self.dbzx = np.zeros((h))
        self.dbnx = np.zeros((h))

        self.dbrh = np.zeros((h))
        self.dbzh = np.zeros((h))
        self.dbnh = np.zeros((h))

        # Activation functions - sigmoid for gates, tanh for candidate
        self.r_act = Sigmoid()
        self.z_act = Sigmoid()
        self.h_act = Tanh()

        # These will be set during forward and used during backward
        # Storing them here so backward can access them
        self.x = None
        self.hidden = None
        self.r = None
        self.z = None
        self.n = None
        self.henry_rh_term = None   # stores Wnh * h_prev + bnh (used in backward for n gate)

    def init_weights(self, Wrx, Wzx, Wnx, Wrh, Wzh, Wnh, brx, bzx, bnx, brh, bzh, bnh):
        # Load in weights from outside - used for testing
        self.Wrx = Wrx
        self.Wzx = Wzx
        self.Wnx = Wnx
        self.Wrh = Wrh
        self.Wzh = Wzh
        self.Wnh = Wnh
        self.brx = brx
        self.bzx = bzx
        self.bnx = bnx
        self.brh = brh
        self.bzh = bzh
        self.bnh = bnh

    def __call__(self, x, h_prev_t):
        return self.forward(x, h_prev_t)

    def forward(self, x, h_prev_t):
        """GRU cell forward.

        Parameters
        ----------
        x: (input_dim)
            observation at current time-step.

        h_prev_t: (hidden_dim)
            hidden-state at previous time-step.

        Returns
        -------
        h_t: (hidden_dim)
            hidden state at current time-step.
        """

        # Save input and previous hidden for use in backward
        self.x = x
        self.hidden = h_prev_t

        # Step 1: Compute the reset gate
        # r tells the network how much of the previous hidden state to use
        # When r is close to 0, we basically ignore the previous hidden state
        self.r = self.r_act.forward(
            self.Wrx @ x + self.brx + self.Wrh @ h_prev_t + self.brh
        )

        # Step 2: Compute the update gate
        # z decides how much of the OLD hidden state vs NEW candidate to keep
        # When z is close to 1, we keep more of the old hidden state
        self.z = self.z_act.forward(
            self.Wzx @ x + self.bzx + self.Wzh @ h_prev_t + self.bzh
        )

        # Step 3: Compute the candidate hidden state (n)
        # This is what the new memory content looks like
        # The reset gate r controls how much of h_prev_t flows in here
        # Store the inner hidden part so backward can use it
        self.henry_rh_term = self.Wnh @ h_prev_t + self.bnh
        self.n = self.h_act.forward(
            self.Wnx @ x + self.bnx + self.r * self.henry_rh_term
        )

        # Step 4: Blend old hidden state and new candidate
        # (1 - z) * n gives the new info we want to add
        # z * h_prev_t keeps the old info we want to remember
        h_t = (1 - self.z) * self.n + self.z * h_prev_t

        assert self.x.shape == (self.d,)
        assert self.hidden.shape == (self.h,)
        assert self.r.shape == (self.h,)
        assert self.z.shape == (self.h,)
        assert self.n.shape == (self.h,)
        assert h_t.shape == (self.h,)

        return h_t

    def backward(self, delta):
        """GRU cell backward.

        Parameters
        ----------
        delta: (hidden_dim)
                summation of derivative wrt loss from next layer at
                the same time-step and derivative wrt loss from same layer at
                next time-step.

        Returns
        -------
        dx: (input_dim)
            derivative of the loss wrt the input x.

        dh_prev_t: (hidden_dim)
            derivative of the loss wrt the input hidden h.
        """

        # We work backwards through the four forward equations
        # Starting from equation 4 (h_t) and working back to equation 1 (r_t)

        # -----------------------------------------------
        # Backprop through equation 4: h_t = (1-z)*n + z*h_prev
        # -----------------------------------------------

        # Gradient w.r.t. z: delta flows through both (1-z)*n and z*h_prev
        # d(h_t)/d(z) = -n + h_prev (element-wise)
        thierry_dz_pre = delta * (-self.n + self.hidden)

        # Gradient w.r.t. n: delta flows through (1-z)*n
        # d(h_t)/d(n) = (1 - z) element-wise
        thierry_dn_pre = delta * (1 - self.z)

        # Gradient w.r.t. h_prev from the z*h_prev term directly
        # This will be accumulated later
        henry_dh_from_ht = delta * self.z

        # -----------------------------------------------
        # Backprop through equation 3: n = tanh(Wnx*x + bnx + r*(Wnh*h_prev + bnh))
        # -----------------------------------------------

        # Push dn through the tanh activation
        # tanh backward: dL/d(input) = dL/d(tanh_output) * (1 - tanh^2)
        dn = self.h_act.backward(thierry_dn_pre, state=self.n)

        # Gradient for Wnx: dn flows through Wnx*x
        # dL/dWnx = dn (outer product with x)
        # Reshape for outer product: dn is (h,), x is (d,) -> result is (h, d)
        self.dWnx = np.outer(dn, self.x)
        self.dbnx = dn

        # Gradient for Wnh: dn flows through r * (Wnh*h_prev + bnh)
        # dL/dWnh = (dn * r) outer product with h_prev
        henry_dn_times_r = dn * self.r
        self.dWnh = np.outer(henry_dn_times_r, self.hidden)
        self.dbnh = henry_dn_times_r

        # Gradient w.r.t. r from equation 3
        # dn flows through r * (Wnh*h_prev + bnh)
        # d(n)/d(r) = Wnh*h_prev + bnh = self.henry_rh_term
        thierry_dr_pre = dn * self.henry_rh_term

        # -----------------------------------------------
        # Backprop through equation 2: z = sigmoid(Wzx*x + bzx + Wzh*h_prev + bzh)
        # -----------------------------------------------

        # Push dz through the sigmoid activation
        dz = self.z_act.backward(thierry_dz_pre)

        # Gradient for Wzx and Wzh
        self.dWzx = np.outer(dz, self.x)
        self.dbzx = dz
        self.dWzh = np.outer(dz, self.hidden)
        self.dbzh = dz

        # -----------------------------------------------
        # Backprop through equation 1: r = sigmoid(Wrx*x + brx + Wrh*h_prev + brh)
        # -----------------------------------------------

        # Push dr through the sigmoid activation
        dr = self.r_act.backward(thierry_dr_pre)

        # Gradient for Wrx and Wrh
        self.dWrx = np.outer(dr, self.x)
        self.dbrx = dr
        self.dWrh = np.outer(dr, self.hidden)
        self.dbrh = dr

        # -----------------------------------------------
        # Compute dx and dh_prev_t - these propagate further back
        # -----------------------------------------------

        # dx gets contributions from all three gates (r, z, n)
        # Each gate had Wix*x in it, so we backprop through each
        dx = self.Wnx.T @ dn + self.Wzx.T @ dz + self.Wrx.T @ dr

        # dh_prev_t gets contributions from:
        # 1. The direct z*h_prev term in h_t (henry_dh_from_ht)
        # 2. The r gate path through n (dn * r flows through Wnh)
        # 3. The z gate path (dz flows through Wzh)
        # 4. The r gate path (dr flows through Wrh)
        dh_prev_t = (
            henry_dh_from_ht
            + self.Wnh.T @ henry_dn_times_r
            + self.Wzh.T @ dz
            + self.Wrh.T @ dr
        )

        assert dx.shape == (self.d,)
        assert dh_prev_t.shape == (self.h,)

        return dx, dh_prev_t