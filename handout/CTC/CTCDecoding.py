import numpy as np

# Ishimwe Thierry Henry
# HW3P1 - CTC Decoding: Greedy Search and Beam Search
# After training, we turn probability outputs into text
# You see, here I use two simple ideas: greedy search and beam search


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

        handel_blank = 0
        henry_path_prob = 1.0
        handel_raw_path = []
        ishimwe_seq_len = y_probs.shape[1]

        for handel_t in range(ishimwe_seq_len):
            henry_probs = y_probs[:, handel_t, 0]
            handel_best_index = np.argmax(henry_probs)
            henry_path_prob *= henry_probs[handel_best_index]
            handel_raw_path.append(handel_best_index)

        decoded_path = ""
        henry_previous_symbol = None

        for handel_index in handel_raw_path:
            if handel_index == handel_blank:
                henry_previous_symbol = None
            else:
                if handel_index != henry_previous_symbol:
                    decoded_path += self.symbol_set[handel_index - 1]
                henry_previous_symbol = handel_index

        return decoded_path, henry_path_prob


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

        handel_blank_paths = {""}
        henry_blank_scores = {"": y_probs[0, 0, 0]}

        handel_symbol_paths = set()
        henry_symbol_scores = {}

        # You see, here I start with the very first time step
        # We can either stay blank or begin with one symbol
        for handel_symbol_index, henry_symbol in enumerate(self.symbol_set, start=1):
            handel_symbol_paths.add(henry_symbol)
            henry_symbol_scores[henry_symbol] = y_probs[handel_symbol_index, 0, 0]

        # Then we walk through the rest of the time steps one by one
        for handel_t in range(1, y_probs.shape[1]):
            henry_probs = y_probs[:, handel_t, 0]

            # Technically, beam search only keeps the strongest paths
            # So I first gather all current scores in one list
            handel_all_scores = []
            for handel_path in handel_blank_paths:
                handel_all_scores.append(henry_blank_scores[handel_path])
            for handel_path in handel_symbol_paths:
                handel_all_scores.append(henry_symbol_scores[handel_path])

            handel_all_scores.sort(reverse=True)
            handel_cutoff = handel_all_scores[min(self.beam_width, len(handel_all_scores)) - 1]

            handel_kept_blank_paths = set()
            henry_kept_blank_scores = {}
            for handel_path in handel_blank_paths:
                if henry_blank_scores[handel_path] >= handel_cutoff:
                    handel_kept_blank_paths.add(handel_path)
                    henry_kept_blank_scores[handel_path] = henry_blank_scores[handel_path]

            handel_kept_symbol_paths = set()
            henry_kept_symbol_scores = {}
            for handel_path in handel_symbol_paths:
                if henry_symbol_scores[handel_path] >= handel_cutoff:
                    handel_kept_symbol_paths.add(handel_path)
                    henry_kept_symbol_scores[handel_path] = henry_symbol_scores[handel_path]

            handel_new_blank_paths = set()
            henry_new_blank_scores = {}

            # Think of it like pressing a pause button
            # Adding blank keeps the written path the same
            for handel_path in handel_kept_blank_paths:
                handel_new_blank_paths.add(handel_path)
                henry_new_blank_scores[handel_path] = henry_new_blank_scores.get(
                    handel_path, 0.0
                ) + (
                    henry_kept_blank_scores[handel_path] * henry_probs[0]
                )

            for handel_path in handel_kept_symbol_paths:
                handel_new_blank_paths.add(handel_path)
                henry_new_blank_scores[handel_path] = henry_new_blank_scores.get(
                    handel_path, 0.0
                ) + (
                    henry_kept_symbol_scores[handel_path] * henry_probs[0]
                )

            handel_new_symbol_paths = set()
            henry_new_symbol_scores = {}

            # You see, when a path ended with blank,
            # adding any symbol simply grows the path
            for handel_path in handel_kept_blank_paths:
                for handel_symbol_index, henry_symbol in enumerate(self.symbol_set, start=1):
                    ishimwe_new_path = handel_path + henry_symbol
                    handel_new_symbol_paths.add(ishimwe_new_path)
                    henry_new_symbol_scores[ishimwe_new_path] = henry_new_symbol_scores.get(
                        ishimwe_new_path, 0.0
                    ) + (
                        henry_kept_blank_scores[handel_path] * henry_probs[handel_symbol_index]
                    )

            # Technically, if the same symbol comes again right away,
            # CTC keeps the written path the same
            for handel_path in handel_kept_symbol_paths:
                for handel_symbol_index, henry_symbol in enumerate(self.symbol_set, start=1):
                    if handel_path[-1] == henry_symbol:
                        ishimwe_new_path = handel_path
                    else:
                        ishimwe_new_path = handel_path + henry_symbol

                    handel_new_symbol_paths.add(ishimwe_new_path)
                    henry_new_symbol_scores[ishimwe_new_path] = henry_new_symbol_scores.get(
                        ishimwe_new_path, 0.0
                    ) + (
                        henry_kept_symbol_scores[handel_path] * henry_probs[handel_symbol_index]
                    )

            handel_blank_paths = handel_new_blank_paths
            henry_blank_scores = henry_new_blank_scores
            handel_symbol_paths = handel_new_symbol_paths
            henry_symbol_scores = henry_new_symbol_scores

        # Think of it like this:
        # different hidden routes can still spell the same final text
        # so here I merge those scores together
        henry_merged_scores = dict(henry_symbol_scores)
        for handel_path in handel_blank_paths:
            henry_merged_scores[handel_path] = henry_merged_scores.get(
                handel_path, 0.0
            ) + henry_blank_scores[handel_path]

        best_path = max(henry_merged_scores, key=henry_merged_scores.get)
        return best_path, henry_merged_scores
