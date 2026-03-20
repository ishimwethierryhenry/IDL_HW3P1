import numpy as np
from mytorch.nn.activation import *


# Ishimwe Thierry Henry
# HW3P1 - GRU Cell
# You see, a GRU is like an RNN with gates
# Those gates help decide what to keep and what to let go


class GRUCell(object):
    """GRU Cell class."""

    def __init__(self, input_size, hidden_size):
        self.d = input_size
        self.h = hidden_size

        # Just short names so the formulas look less crowded
        h = self.h
        d = self.d

        self.x_t = 0

        # Technically, each gate looks at both x and the old hidden state
        # So we keep separate weights for those two parts
        self.Wrx = np.random.randn(h, d)
        self.Wrh = np.random.randn(h, h)

        self.Wzx = np.random.randn(h, d)
        self.Wzh = np.random.randn(h, h)

        self.Wnx = np.random.randn(h, d)
        self.Wnh = np.random.randn(h, h)

        # Same idea for the biases
        self.brx = np.random.randn(h)
        self.brh = np.random.randn(h)

        self.bzx = np.random.randn(h)
        self.bzh = np.random.randn(h)

        self.bnx = np.random.randn(h)
        self.bnh = np.random.randn(h)

        # These are gradient holders for backward
        self.dWrx = np.zeros((h, d))
        self.dWzx = np.zeros((h, d))
        self.dWnx = np.zeros((h, d))

        self.dWrh = np.zeros((h, h))
        self.dWzh = np.zeros((h, h))
        self.dWnh = np.zeros((h, h))

        self.dbrx = np.zeros((h))
        self.dbzx = np.zeros((h))
        self.dbnx = np.zeros((h))

        self.dbrh = np.zeros((h))
        self.dbzh = np.zeros((h))
        self.dbnh = np.zeros((h))

        # Think of it like this:
        # sigmoid opens and closes gates, tanh builds the candidate state
        self.r_act = Sigmoid()
        self.z_act = Sigmoid()
        self.h_act = Tanh()

        # You see, I save these during forward because backward needs them later
        self.x = None
        self.hidden = None
        self.r = None
        self.z = None
        self.n = None
        self.henry_rh_term = None

    def init_weights(self, Wrx, Wzx, Wnx, Wrh, Wzh, Wnh, brx, bzx, bnx, brh, bzh, bnh):
        # Technically, this only loads fixed weights for testing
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

        # Save what backward will need later
        self.x = x
        self.hidden = h_prev_t

        # You see, the reset gate decides how much old memory helps the candidate
        self.r = self.r_act.forward(
            self.Wrx @ x + self.brx + self.Wrh @ h_prev_t + self.brh
        )

        # Technically, the update gate mixes old memory and new candidate memory
        self.z = self.z_act.forward(
            self.Wzx @ x + self.bzx + self.Wzh @ h_prev_t + self.bzh
        )

        # Think of it like this:
        # n is the new memory proposal before the final mix happens
        self.henry_rh_term = self.Wnh @ h_prev_t + self.bnh
        self.n = self.h_act.forward(
            self.Wnx @ x + self.bnx + self.r * self.henry_rh_term
        )

        # Then the update gate blends old memory and new memory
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

        # You see, backward follows the same forward steps but in reverse
        thierry_dz_pre = delta * (-self.n + self.hidden)

        thierry_dn_pre = delta * (1 - self.z)

        # This is the direct path from h_t back to the old hidden state
        henry_dh_from_ht = delta * self.z

        # Technically, dn has to pass back through tanh first
        dn = self.h_act.backward(thierry_dn_pre, state=self.n)

        self.dWnx = np.outer(dn, self.x)
        self.dbnx = dn

        henry_dn_times_r = dn * self.r
        self.dWnh = np.outer(henry_dn_times_r, self.hidden)
        self.dbnh = henry_dn_times_r

        # Think of it like this:
        # r only matters because it changes the candidate branch
        thierry_dr_pre = dn * self.henry_rh_term

        # Push the update-gate gradient through sigmoid
        dz = self.z_act.backward(thierry_dz_pre)

        self.dWzx = np.outer(dz, self.x)
        self.dbzx = dz
        self.dWzh = np.outer(dz, self.hidden)
        self.dbzh = dz

        # Push the reset-gate gradient through sigmoid
        dr = self.r_act.backward(thierry_dr_pre)

        self.dWrx = np.outer(dr, self.x)
        self.dbrx = dr
        self.dWrh = np.outer(dr, self.hidden)
        self.dbrh = dr

        # Technically, x receives gradient from all three branches
        dx = self.Wnx.T @ dn + self.Wzx.T @ dz + self.Wrx.T @ dr

        # The old hidden state also gets gradients from several places
        dh_prev_t = (
            henry_dh_from_ht
            + self.Wnh.T @ henry_dn_times_r
            + self.Wzh.T @ dz
            + self.Wrh.T @ dr
        )

        assert dx.shape == (self.d,)
        assert dh_prev_t.shape == (self.h,)

        return dx, dh_prev_t
