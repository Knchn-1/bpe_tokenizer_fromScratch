"""
Minimal Byte Pair Encoding (BPE) Tokenizer Implementation
Author: Created for ML Engineer Recruitment Drive 2025-26
"""
'''
Byte Pair Algorithm: Most common pair of consecutive bytes of data is replaced with a byte that does not occur in data
'''

import re
import json
from collections import Counter


class BPETokenizer:
    """
    A Byte Pair Encoding (BPE) tokenizer.

    Features:
    - Train on a text corpus
    - Encode new text into list of integer token IDs
    - Decode token IDs back to clean text
    - Save/load trained model
    """

    def __init__(self):
        # Learned merges: list of tuples representing merged symbols
        self.merge_rules = []
        # Mapping from token string -> integer ID
        self.token_to_id = {}
        # Mapping from integer ID -> token string
        self.id_to_token = {}

    # -------------------------
    # 🔹 Training
    # -------------------------
    def train(self, text, num_merges=100, min_freq=2):
        """
        Train the BPE tokenizer on a given text corpus.

        Args:
            text (str): Input text for training
            num_merges (int): Maximum number of merges to perform
            min_freq (int): Minimum frequency a pair must have to be merged
        """
        # Step 1: Pre-tokenize text into words and punctuation
        tokens = re.findall(r"\w+|[^\w\s]", text, re.UNICODE)
        word_freqs = Counter(tokens)

        # Step 2: Build initial vocabulary
        # Each word is represented as a tuple of symbols with end-of-word marker
        vocab = {tuple(self._word_to_symbols(word)): freq for word, freq in word_freqs.items()}

        # Step 3: Iteratively perform BPE merges
        for _ in range(num_merges):
            pair_freqs = self._count_pair_frequencies(vocab)
            if not pair_freqs:
                break

            # Find the most frequent pair
            best_pair, best_count = pair_freqs.most_common(1)[0]
            if best_count < min_freq:
                break

            # Save the merge rule
            self.merge_rules.append(best_pair)
            # Update vocabulary by merging the pair
            vocab = {tuple(self._merge_pair_in_word(best_pair, symbols)): freq for symbols, freq in vocab.items()}

        # Step 4: Build token <-> ID mappings
        unique_tokens = set()
        for symbols in vocab.keys():
            unique_tokens.update(symbols)

        self.token_to_id = {tok: i for i, tok in enumerate(sorted(unique_tokens))}
        self.id_to_token = {i: tok for tok, i in self.token_to_id.items()}

    # -------------------------
    # 🔹 Encoding
    # -------------------------
    def encode(self, text):
        """
        Encode input text into a list of token IDs.

        Args:
            text (str): Text to encode
        Returns:
            List[int]: Token IDs
        """
        tokens = re.findall(r"\w+|[^\w\s]", text, re.UNICODE)
        token_ids = []

        for word in tokens:
            # Convert word to symbols
            symbols = self._word_to_symbols(word)
            # Apply learned merges
            symbols = self._apply_merges(symbols)
            # Convert symbols to IDs
            for sym in symbols:
                if sym in self.token_to_id:
                    token_ids.append(self.token_to_id[sym])
                else:
                    raise ValueError(f"Unknown token encountered: {sym}")

        return token_ids

    # -------------------------
    # 🔹 Decoding
    # -------------------------
    def decode(self, token_ids):
        """
        Decode a list of token IDs back into clean text.

        Args:
            token_ids (List[int]): List of token IDs
        Returns:
            str: Decoded text
        """
        tokens = []

        # Convert IDs back to tokens
        for token_id in token_ids:
            if token_id in self.id_to_token:
                tokens.append(self.id_to_token[token_id])
            else:
                tokens.append("<UNK>")  # Unknown token

        # Join all tokens
        text = "".join(tokens)

        # Replace </w> markers with spaces to separate words
        text = text.replace("</w>", " ")

        # Clean up extra spaces
        text = text.strip()

        # Fix spacing around punctuation (optional refinement)
        # Remove spaces before punctuation
        text = re.sub(r'\s+([.,!?;:\'""])', r'\1', text)
        # Add space after punctuation if not at end
        text = re.sub(r'([.,!?;:\'""])([^\s.,!?;:\'""])', r'\1 \2', text)

        return text

    # -------------------------
    # 🔹 Save & Load
    # -------------------------
    def save(self, path):
        """
        Save the trained tokenizer to a JSON file.

        Args:
            path (str): File path to save the tokenizer
        """
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"merge_rules": self.merge_rules, "token_to_id": self.token_to_id},
                      f, ensure_ascii=False, indent=2)

    def load(self, path):
        """
        Load a tokenizer from a JSON file.

        Args:
            path (str): File path to load the tokenizer
        """
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.merge_rules = [tuple(p) for p in data["merge_rules"]]
        self.token_to_id = data["token_to_id"]
        self.id_to_token = {int(i): t for t, i in self.token_to_id.items()}

    # -------------------------
    # 🔹 Helper Functions
    # -------------------------
    def _word_to_symbols(self, word):
        """Convert a word to a list of characters + end-of-word marker."""
        return list(word) + ["</w>"]

    def _count_pair_frequencies(self, vocab):
        """Count frequencies of all adjacent symbol pairs in the vocabulary."""
        pair_counts = Counter()
        for symbols, freq in vocab.items():
            for i in range(len(symbols) - 1):
                pair_counts[(symbols[i], symbols[i + 1])] += freq
        return pair_counts

    def _merge_pair_in_word(self, pair, symbols):
        """Merge a given symbol pair in a word."""
        a, b = pair
        merged = []
        i = 0
        while i < len(symbols):
            if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
                merged.append(a + b)
                i += 2
            else:
                merged.append(symbols[i])
                i += 1
        return merged

    def _apply_merges(self, symbols):
        """Apply all learned merges to a list of symbols."""
        symbols = list(symbols)
        for a, b in self.merge_rules:
            i = 0
            new_symbols = []
            while i < len(symbols):
                if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
                    new_symbols.append(a + b)
                    i += 2
                else:
                    new_symbols.append(symbols[i])
                    i += 1
            symbols = new_symbols
        return symbols
