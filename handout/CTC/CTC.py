import numpy as np


# Ishimwe Thierry Henry
# HW3P1 - CTC (Connectionist Temporal Classification)
# You see, CTC helps when we know the target sequence
# but do not know exactly which frame matches which label


class CTC(object):

    def __init__(self, BLANK=0):
        """
        Initialize instance variables

        Argument(s)
        -----------
        BLANK (int, optional): blank label index. Default 0.
        """
        # No need to modify
        self.BLANK = BLANK

    def extend_target_with_blank(self, target):
        """Extend target sequence with blank.

        Input
        -----
        target: (np.array, dim = (target_len,))
                target output
        ex: [B,IY,IY,F]

        Return
        ------
        extSymbols: (np.array, dim = (2 * target_len + 1,))
                    extended target sequence with blanks
        ex: [-,B,-,IY,-,IY,-,F,-]

        skipConnect: (np.array, dim = (2 * target_len + 1,))
                    skip connections
        ex: [0,0,0,1,0,0,0,1,0]
        """

        # Think of it like inserting little blank spaces everywhere
        # before, between, and after the target symbols
        extended_symbols = [self.BLANK]
        for henry_sym in target:
            extended_symbols.append(henry_sym)
            extended_symbols.append(self.BLANK)

        N = len(extended_symbols)

        # Technically, a skip connection means we can jump over a blank
        # But that only works for a real symbol that is different from two steps back
        thierry_skip = np.zeros(N, dtype=int)

        for handel_j in range(2, N):
            henry_is_not_blank = extended_symbols[handel_j] != self.BLANK
            henry_different_from_j2 = extended_symbols[handel_j] != extended_symbols[handel_j - 2]

            if henry_is_not_blank and henry_different_from_j2:
                thierry_skip[handel_j] = 1

        return extended_symbols, thierry_skip

    def get_forward_probs(self, logits, extended_symbols, skip_connect):
        """Compute forward probabilities.

        Input
        -----
        logits: (np.array, dim = (input_len, len(Symbols)))
                predict (log) probabilities

                To get a certain symbol i's logit as a certain time stamp t:
                p(t,s(i)) = logits[t, extSymbols[i]]

        extSymbols: (np.array, dim = (2 * target_len + 1,))
                    extended label sequence with blanks

        skipConnect: (np.array, dim = (2 * target_len + 1,))
                    skip connections

        Return
        ------
        alpha: (np.array, dim = (input_len, 2 * target_len + 1))
                forward probabilities
        """

        S = len(extended_symbols)
        T = len(logits)

        # You see, alpha[t][s] stores forward probability up to time t at state s
        alpha = np.zeros(shape=(T, S))

        # At time 0, only the first blank or the first real symbol can be active
        alpha[0][0] = logits[0][extended_symbols[0]]
        alpha[0][1] = logits[0][extended_symbols[1]]

        # Then move forward in time and fill the table
        for henry_t in range(1, T):
            for thierry_s in range(0, S):

                # First way: stay at the same state
                henry_val = alpha[henry_t - 1][thierry_s]

                # Second way: come from one state back
                if thierry_s >= 1:
                    henry_val += alpha[henry_t - 1][thierry_s - 1]

                # Third way: jump from two states back if skipping is allowed
                if thierry_s >= 2 and skip_connect[thierry_s] == 1:
                    henry_val += alpha[henry_t - 1][thierry_s - 2]

                # Multiply by the chance of seeing this symbol now
                alpha[henry_t][thierry_s] = henry_val * logits[henry_t][extended_symbols[thierry_s]]

        return alpha

    def get_backward_probs(self, logits, extended_symbols, skip_connect):
        """Compute backward probabilities.

        Input
        -----
        logits: (np.array, dim = (input_len, len(symbols)))
                predict (log) probabilities

        extSymbols: (np.array, dim = (2 * target_len + 1,))
                    extended label sequence with blanks

        skipConnect: (np.array, dim = (2 * target_len + 1,))
                    skip connections

        Return
        ------
        beta: (np.array, dim = (input_len, 2 * target_len + 1))
                backward probabilities
        """

        S = len(extended_symbols)
        T = len(logits)

        # Think of beta like the backward version of alpha
        beta = np.zeros(shape=(T, S))

        # At the last time step, only the final two positions can finish the path
        beta[T - 1][S - 1] = 1.0
        beta[T - 1][S - 2] = 1.0

        # Then walk backward through time
        for henry_t in range(T - 2, -1, -1):
            for thierry_s in range(S - 1, -1, -1):

                # First option: stay at the same state
                henry_val = beta[henry_t + 1][thierry_s] * logits[henry_t + 1][extended_symbols[thierry_s]]

                # Second option: move one step ahead
                if thierry_s < S - 1:
                    henry_val += (
                        beta[henry_t + 1][thierry_s + 1]
                        * logits[henry_t + 1][extended_symbols[thierry_s + 1]]
                    )

                # Third option: skip over a blank if allowed
                if thierry_s < S - 2 and skip_connect[thierry_s + 2] == 1:
                    henry_val += (
                        beta[henry_t + 1][thierry_s + 2]
                        * logits[henry_t + 1][extended_symbols[thierry_s + 2]]
                    )

                beta[henry_t][thierry_s] = henry_val

        return beta

    def get_posterior_probs(self, alpha, beta):
        """Compute posterior probabilities.

        Input
        -----
        alpha: (np.array, dim = (input_len, 2 * target_len + 1))
                forward probability

        beta: (np.array, dim = (input_len, 2 * target_len + 1))
                backward probability

        Return
        ------
        gamma: (np.array, dim = (input_len, 2 * target_len + 1))
                posterior probability
        """

        [T, S] = alpha.shape
        gamma = np.zeros(shape=(T, S))
        sumgamma = np.zeros((T,))

        # Technically, gamma is alpha times beta, then normalized per time step
        for henry_t in range(T):
            gamma[henry_t] = alpha[henry_t] * beta[henry_t]

            # Small epsilon is just for safety
            sumgamma[henry_t] = np.sum(gamma[henry_t]) + 1e-16

            gamma[henry_t] /= sumgamma[henry_t]

        return gamma


class CTCLoss(object):

    def __init__(self, BLANK=0):
        """
        Initialize instance variables

        Argument(s)
        -----------
        BLANK (int, optional): blank label index. Default 0.
        """
        # No need to modify
        super(CTCLoss, self).__init__()

        self.BLANK = BLANK
        self.gammas = []
        self.ctc = CTC()

    def __call__(self, logits, target, input_lengths, target_lengths):
        # No need to modify
        return self.forward(logits, target, input_lengths, target_lengths)

    def forward(self, logits, target, input_lengths, target_lengths):
        """CTC loss forward

        Computes the CTC Loss by calculating forward, backward, and
        posterior probabilities, and then calculating the avg. loss between
        targets and predicted log probabilities

        Input
        -----
        logits [np.array, dim=(seq_length, batch_size, len(symbols)]:
            log probabilities (output sequence) from the RNN/GRU

        target [np.array, dim=(batch_size, padded_target_len)]:
            target sequences

        input_lengths [np.array, dim=(batch_size,)]:
            lengths of the inputs

        target_lengths [np.array, dim=(batch_size,)]:
            lengths of the target

        Returns
        -------
        loss [float]:
            avg. divergence between the posterior probability and the target
        """

        # No need to modify
        self.logits = logits
        self.target = target
        self.input_lengths = input_lengths
        self.target_lengths = target_lengths

        # We will average the loss over the batch at the end
        B, _ = target.shape
        total_loss = np.zeros(B)
        self.extended_symbols = []

        # Save gamma for backward later
        self.gammas = []

        for handel_b in range(B):

            # You see, first I remove padding and keep only the real lengths
            henry_target_b = target[handel_b, :target_lengths[handel_b]]
            henry_logits_b = logits[:input_lengths[handel_b], handel_b]

            # Then I build the blank-extended target
            thierry_ext_sym, thierry_skip = self.ctc.extend_target_with_blank(henry_target_b)
            self.extended_symbols.append(thierry_ext_sym)

            # Technically, alpha and beta are the forward and backward tables
            henry_alpha = self.ctc.get_forward_probs(henry_logits_b, thierry_ext_sym, thierry_skip)
            henry_beta = self.ctc.get_backward_probs(henry_logits_b, thierry_ext_sym, thierry_skip)

            # Gamma tells us how likely each expanded state is at each time
            henry_gamma = self.ctc.get_posterior_probs(henry_alpha, henry_beta)
            self.gammas.append(henry_gamma)

            # Think of it like comparing the model probabilities
            # against the posterior distribution that CTC builds
            henry_T = input_lengths[handel_b]
            henry_S = len(thierry_ext_sym)

            for handel_t in range(henry_T):
                for thierry_s in range(henry_S):
                    henry_sym_prob = henry_logits_b[handel_t][thierry_ext_sym[thierry_s]]
                    total_loss[handel_b] -= henry_gamma[handel_t][thierry_s] * np.log(henry_sym_prob + 1e-16)

        total_loss = np.sum(total_loss) / B

        return total_loss

    def backward(self):
        """
        CTC loss backward

        Returns
        -------
        dY [np.array, dim=(seq_length, batch_size, len(extended_symbols))]:
            derivative of divergence w.r.t the input symbols at each time
        """

        T, B, C = self.logits.shape
        dY = np.full_like(self.logits, 0)

        for handel_b in range(B):
            # Again, only use the real part without padding
            henry_target = self.target[handel_b][:self.target_lengths[handel_b]]
            henry_logit = self.logits[:self.input_lengths[handel_b], handel_b]

            # Build the extended symbols for this sample
            henry_ext, _ = self.ctc.extend_target_with_blank(henry_target)

            # Pull gamma from the forward pass
            henry_gamma = self.gammas[handel_b]

            henry_T = self.input_lengths[handel_b]
            henry_S = len(henry_ext)

            # Technically, each class gradient adds contributions
            # from every expanded state that maps to that class
            for handel_t in range(henry_T):
                for thierry_s in range(henry_S):
                    henry_sym_idx = henry_ext[thierry_s]
                    henry_sym_prob = henry_logit[handel_t][henry_sym_idx]
                    dY[handel_t][handel_b][henry_sym_idx] -= (
                        henry_gamma[handel_t][thierry_s] / (henry_sym_prob + 1e-16)
                    )

        return dY
