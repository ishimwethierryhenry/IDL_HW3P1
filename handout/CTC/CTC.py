import numpy as np


# Ishimwe Thierry Henry
# HW3P1 - CTC (Connectionist Temporal Classification)
# CTC lets us train sequence models without knowing the exact alignment
# between input frames and output labels ahead of time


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

        # Build the extended symbol list by putting a blank between every symbol
        # and also at the start and end
        # So [B, IY, IY, F] becomes [-, B, -, IY, -, IY, -, F, -]
        extended_symbols = [self.BLANK]
        for henry_sym in target:
            extended_symbols.append(henry_sym)
            extended_symbols.append(self.BLANK)

        # Total length of the extended sequence
        N = len(extended_symbols)

        # Now figure out the skip connections
        # A skip connection at position j means we can jump from j-2 to j
        # (skipping over the blank in between)
        # This is only allowed when:
        # 1. j >= 2 (there is a j-2 to jump from)
        # 2. The symbol at j is NOT a blank
        # 3. The symbol at j is DIFFERENT from the symbol at j-2
        #    (if they are the same, like IY...IY, we cannot skip)
        thierry_skip = np.zeros(N, dtype=int)

        for handel_j in range(2, N):
            # Check if we can skip from j-2 to j
            # Must be a non-blank symbol and must differ from two positions back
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

        # alpha[t][r] = probability of all paths that end at symbol r at time t
        alpha = np.zeros(shape=(T, S))

        # Initialize time step 0
        # Only the first symbol (blank) and second symbol (first real label) can start
        alpha[0][0] = logits[0][extended_symbols[0]]
        alpha[0][1] = logits[0][extended_symbols[1]]

        # Fill in the rest of the table going left to right (forward in time)
        for henry_t in range(1, T):
            for thierry_s in range(0, S):

                # The basic contribution: same symbol continued from previous time step
                henry_val = alpha[henry_t - 1][thierry_s]

                # Can also come from the symbol one position back (if exists)
                if thierry_s >= 1:
                    henry_val += alpha[henry_t - 1][thierry_s - 1]

                # Can also skip two positions back if skip connection allows it
                if thierry_s >= 2 and skip_connect[thierry_s] == 1:
                    henry_val += alpha[henry_t - 1][thierry_s - 2]

                # Multiply by the probability of emitting this symbol at this time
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

        # beta[t][r] = probability of all paths that go from symbol r at time t
        # all the way to the end of the sequence
        beta = np.zeros(shape=(T, S))

        # Initialize the last time step to 1.0 for the last two valid positions
        # This is the base case - no logit multiplication here
        beta[T - 1][S - 1] = 1.0
        beta[T - 1][S - 2] = 1.0

        # Fill in the rest going right to left (backward in time)
        # The recurrence: beta(t, r) = sum of [beta(t+1, q) * logits[t+1][ext[q]]]
        # for all valid successors q of r
        # Notice: we use logits at t+1 (NOT at t) for each SUCCESSOR symbol
        for henry_t in range(T - 2, -1, -1):
            for thierry_s in range(S - 1, -1, -1):

                # Case 1: stay at same position (successor = same symbol)
                henry_val = beta[henry_t + 1][thierry_s] * logits[henry_t + 1][extended_symbols[thierry_s]]

                # Case 2: move to next symbol position
                if thierry_s < S - 1:
                    henry_val += (
                        beta[henry_t + 1][thierry_s + 1]
                        * logits[henry_t + 1][extended_symbols[thierry_s + 1]]
                    )

                # Case 3: skip two positions if skip connection allows it
                if thierry_s < S - 2 and skip_connect[thierry_s + 2] == 1:
                    henry_val += (
                        beta[henry_t + 1][thierry_s + 2]
                        * logits[henry_t + 1][extended_symbols[thierry_s + 2]]
                    )

                # Store directly - NO multiplication by current symbol logit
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

        # gamma is just alpha times beta, normalized so each time step sums to 1
        for henry_t in range(T):
            # Element-wise multiply at each time step
            gamma[henry_t] = alpha[henry_t] * beta[henry_t]

            # Sum everything up at this time step (add small epsilon for safety)
            sumgamma[henry_t] = np.sum(gamma[henry_t]) + 1e-16

            # Normalize so probabilities at this time step add up to 1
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

        # Output losses should be the mean loss over the batch
        B, _ = target.shape
        total_loss = np.zeros(B)
        self.extended_symbols = []

        # Also save gammas for each batch item (needed in backward)
        self.gammas = []

        for handel_b in range(B):

            # Step 1: Trim to actual lengths (padding removed)
            henry_target_b = target[handel_b, :target_lengths[handel_b]]
            henry_logits_b = logits[:input_lengths[handel_b], handel_b]

            # Step 2: Extend the target with blanks
            thierry_ext_sym, thierry_skip = self.ctc.extend_target_with_blank(henry_target_b)
            self.extended_symbols.append(thierry_ext_sym)

            # Step 3: Forward and backward probabilities
            henry_alpha = self.ctc.get_forward_probs(henry_logits_b, thierry_ext_sym, thierry_skip)
            henry_beta = self.ctc.get_backward_probs(henry_logits_b, thierry_ext_sym, thierry_skip)

            # Step 4: Posterior probabilities (gamma)
            henry_gamma = self.ctc.get_posterior_probs(henry_alpha, henry_beta)
            self.gammas.append(henry_gamma)

            # Step 5: Compute the divergence loss for this batch item
            # DIV = -sum over t and r of gamma(t,r) * log(y_t^S(r))
            # Basically how different are our predictions from the posterior
            henry_T = input_lengths[handel_b]
            henry_S = len(thierry_ext_sym)

            for handel_t in range(henry_T):
                for thierry_s in range(henry_S):
                    # Get the probability of the symbol at this position
                    henry_sym_prob = henry_logits_b[handel_t][thierry_ext_sym[thierry_s]]
                    # Accumulate the loss (with small epsilon to avoid log(0))
                    total_loss[handel_b] -= henry_gamma[handel_t][thierry_s] * np.log(henry_sym_prob + 1e-16)

        # Average over the batch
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
            # Trim to actual length
            henry_target = self.target[handel_b][:self.target_lengths[handel_b]]
            henry_logit = self.logits[:self.input_lengths[handel_b], handel_b]

            # Get the extended symbols for this batch item (saved during forward)
            henry_ext, _ = self.ctc.extend_target_with_blank(henry_target)

            # Get the gamma we saved during forward
            henry_gamma = self.gammas[handel_b]

            henry_T = self.input_lengths[handel_b]
            henry_S = len(henry_ext)

            # Compute the gradient for each time step and each symbol class
            # dDIV/dy_t^l = -sum over r where S(r)=l of gamma(t,r) / y_t^l
            for handel_t in range(henry_T):
                for thierry_s in range(henry_S):
                    henry_sym_idx = henry_ext[thierry_s]
                    henry_sym_prob = henry_logit[handel_t][henry_sym_idx]
                    # Accumulate gradient for this class at this time step
                    dY[handel_t][handel_b][henry_sym_idx] -= (
                        henry_gamma[handel_t][thierry_s] / (henry_sym_prob + 1e-16)
                    )

        return dY