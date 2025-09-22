import argparse
from tokenizer import BPETokenizer
import ast  # safely parse string representation of list


def main():
    """
    Main CLI for minimal BPE tokenizer.
    Modes:
        - train: Train BPE tokenizer on a text file
        - encode: Encode a given text into token IDs
        - decode: Decode a list of token IDs back to text
    """
    parser = argparse.ArgumentParser(description="Minimal BPE Tokenizer")

    # Required positional argument: mode of operation
    parser.add_argument("mode", choices=["train", "encode", "decode"], help="Operation mode")

    # Optional arguments
    parser.add_argument("--file", type=str, help="File path for training text")
    parser.add_argument("--merges", type=int, default=100, help="Number of BPE merges")
    parser.add_argument("--text", type=str, help="Text to encode or token IDs to decode")
    parser.add_argument("--model", type=str, default="bpe_model.json", help="Path to save/load the BPE model")
    parser.add_argument("--output", type=str, help="Output file to save encoded/decoded results (optional)")

    args = parser.parse_args()
    tokenizer = BPETokenizer()

    # -------------------------
    # Training mode
    # -------------------------
    if args.mode == "train":
        if not args.file:
            print("Error: Training file path is required for training.")
            return

        # Read the text corpus
        with open(args.file, "r", encoding="utf-8") as f:
            text = f.read()

        # Train the tokenizer
        tokenizer.train(text, num_merges=args.merges)
        # Save the trained model
        tokenizer.save(args.model)
        print(f"Tokenizer trained and saved to {args.model}")

    # -------------------------
    # Encoding mode
    # -------------------------
    elif args.mode == "encode":
        if not args.text:
            print("Error: Text is required to encode.")
            return

        # Load the trained model
        tokenizer.load(args.model)
        # Encode text into token IDs
        token_ids = tokenizer.encode(args.text)
        print("Encoded IDs:", token_ids)

        # Optionally save to output file
        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(str(token_ids))
            print(f"Encoded IDs saved to {args.output}")

    # -------------------------
    # Decoding mode
    # -------------------------
    elif args.mode == "decode":
        if not args.text:
            print("Error: Token IDs are required to decode.")
            return

        # Load the trained model
        tokenizer.load(args.model)

        try:
            # Safely parse string input like "[16, 153, 61, 80, ...]"
            token_ids = ast.literal_eval(args.text)
            if not isinstance(token_ids, list):
                raise ValueError
        except Exception:
            print("Error: Invalid format for token IDs. Use a list format like [16, 153, 61, ...]")
            return

        # Decode token IDs to text
        decoded_text = tokenizer.decode(token_ids)
        print("Decoded text:", decoded_text)

        # Optionally save decoded text to output file
        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(decoded_text)
            print(f"Decoded text saved to {args.output}")


if __name__ == "__main__":
    main()
