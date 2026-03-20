import numpy as np


# Ishimwe Thierry Henry
# HW3P1 - CTC Decoding: Greedy Search and Beam Search
# After training, we need to turn the probability distributions into actual text
# Two strategies: fast but dumb (greedy) vs slower but smarter (beam search)


class GreedySearchDecoder(object):

    def __init__(self, symbol_set):
        """
        Initialize instance variables

        Argument(s)
        -----------
        symbol_set [list[str]]:
            all the symbols (the vocabulary without blank)
        """
        self.symbol_set = symbol_set

    def decode(self, y_probs):
        """
        Perform greedy search decoding

        Input
        -----
        y_probs [np.array, dim=(len(symbols) + 1, seq_length, batch_size)]

        Returns
        -------
        decoded_path [str]:
            compressed symbol sequence i.e. without blanks or repeated symbols

        path_prob [float]:
            forward probability of the greedy path
        """

        # Blank is always at index 0
        blank = 0
        path_prob = 1.0
        henry_raw_path = []
        thierry_seq_len = y_probs.shape[1]

        # Step 1: Pick the highest probability symbol at each time step (greedy)
        for handel_t in range(thierry_seq_len):
            henry_probs_at_t = y_probs[:, handel_t, 0]
            henry_best_idx = np.argmax(henry_probs_at_t)
            path_prob *= henry_probs_at_t[henry_best_idx]
            henry_raw_path.append(henry_best_idx)

        # Step 2: Collapse the raw path - remove blanks and repeated symbols
        decoded_path = ""
        henry_prev_sym = None
        for handel_idx in henry_raw_path:
            if handel_idx == blank:
                # Blank means nothing - reset the repeat tracker
                henry_prev_sym = None
            else:
                if handel_idx != henry_prev_sym:
                    # New symbol that is different from last - append it
                    decoded_path += self.symbol_set[handel_idx - 1]
                henry_prev_sym = handel_idx

        return decoded_path, path_prob


class BeamSearchDecoder(object):

    def __init__(self, symbol_set, beam_width):
        """
        Initialize instance variables

        Argument(s)
        -----------
        symbol_set [list[str]]:
            all the symbols (the vocabulary without blank)

        beam_width [int]:
            beam width for selecting top-k hypotheses for expansion
        """
        self.symbol_set = symbol_set
        self.beam_width = beam_width

    def decode(self, y_probs):
        """
        Perform beam search decoding

        Input
        -----
        y_probs [np.array, dim=(len(symbols) + 1, seq_length, batch_size)]

        Returns
        -------
        best_path [str]:
            the symbol sequence with the best path score (forward probability)

        merged_paths [dict]:
            all the final merged paths with their scores
        """

        thierry_T = y_probs.shape[1]

        # Helper: decode a raw tuple path into its output string
        # Removes blanks and collapses consecutive repeated symbols
        def handel_decode(raw_path):
            henry_out = ""
            henry_prev = None
            for idx in raw_path:
                if idx == 0:
                    henry_prev = None   # blank resets repeat tracker
                else:
                    if idx != henry_prev:
                        henry_out += self.symbol_set[idx - 1]
                    henry_prev = idx
            return henry_out

        # We start from one empty path with score 1.0
        henry_active_paths = {(): 1.0}

        for handel_t in range(thierry_T):
            henry_probs_t = y_probs[:, handel_t, 0]

            # Step 1: Prune active_paths to top beam_width BEFORE expanding
            # Group paths by (decoded_string, last_raw_symbol) - these are our 'beams'
            # Sort groups by their best individual path score, keep top beam_width groups
            henry_group_best = {}    # (decoded, last_sym) -> best score in this group
            henry_group_paths = {}   # (decoded, last_sym) -> list of (path, score)

            for handel_path, handel_score in henry_active_paths.items():
                henry_decoded = handel_decode(handel_path)
                # Last raw symbol (blank=0, or actual symbol index)
                henry_last = handel_path[-1] if len(handel_path) > 0 else -1
                henry_key = (henry_decoded, henry_last)

                henry_group_paths.setdefault(henry_key, []).append((handel_path, handel_score))
                if henry_key not in henry_group_best or henry_group_best[henry_key] < handel_score:
                    henry_group_best[henry_key] = handel_score

            # Keep top beam_width groups sorted by best individual path score
            henry_top_groups = sorted(
                henry_group_best,
                key=lambda k: -henry_group_best[k]
            )[:self.beam_width]

            # Rebuild active_paths keeping ALL raw paths from top groups
            henry_pruned = {}
            for henry_grp in henry_top_groups:
                for handel_path, handel_score in henry_group_paths[henry_grp]:
                    henry_pruned[handel_path] = handel_score

            # Step 2: Expand ALL pruned paths (no pruning after expansion)
            thierry_temp = {}

            for handel_path, handel_score in henry_pruned.items():

                # Extend with blank
                henry_blank_path = handel_path + (0,)
                henry_blank_score = handel_score * henry_probs_t[0]
                thierry_temp[henry_blank_path] = (
                    thierry_temp.get(henry_blank_path, 0) + henry_blank_score
                )

                # Extend with each real symbol
                for henry_sym in range(1, len(self.symbol_set) + 1):
                    henry_new_score = handel_score * henry_probs_t[henry_sym]

                    # Three CTC cases for determining the new raw path
                    if len(handel_path) == 0:
                        # Empty path - just add this symbol
                        henry_new_path = (henry_sym,)
                    elif handel_path[-1] == 0:
                        # Last was blank - always append the new symbol
                        henry_new_path = handel_path + (henry_sym,)
                    elif handel_path[-1] == henry_sym:
                        # Same symbol as last non-blank - stay on same raw path
                        # This is the CTC repeat collapse rule
                        henry_new_path = handel_path
                    else:
                        # Different symbol - append normally
                        henry_new_path = handel_path + (henry_sym,)

                    thierry_temp[henry_new_path] = (
                        thierry_temp.get(henry_new_path, 0) + henry_new_score
                    )

            # Step 3: Replace active_paths with ALL expanded paths (no pruning here)
            henry_active_paths = thierry_temp

        # Final step: merge all surviving paths by decoded string and find best
        merged_paths = {}
        for handel_path, handel_score in henry_active_paths.items():
            henry_decoded = handel_decode(handel_path)
            if henry_decoded in merged_paths:
                merged_paths[henry_decoded] += handel_score
            else:
                merged_paths[henry_decoded] = handel_score

        # Pick the best scoring decoded sequence
        best_path = max(merged_paths, key=merged_paths.get) if merged_paths else ""

        return best_path, merged_paths