# Minimal BPE Tokenizer

**ML Engineer Recruitment Drive 2025-26 - Task 1 Submission**

A clean, minimal implementation of Byte Pair Encoding (BPE) tokenizer from scratch in Python.

## 🎯 Task Completion

✅ **Core Requirements Met:**
- Train on arbitrary UTF-8 text file (alice.txt)
- Encode text into integer token IDs  
- Decode token IDs back to original text (lossless)
- No external tokenization libraries used

✅ **Bonus Features Implemented:**
- Regex-based pre-tokenization for proper punctuation handling
- CLI interface with multiple operation modes
- Model persistence (save/load trained models)
- Comprehensive error handling and validation

## 🚀 Quick Start

```bash
# Train tokenizer
python src/main.py train --file alice.txt --merges 200

# Encode text
python src/main.py encode --text "Alice was beginning to get very tired"

# Decode tokens  
python src/main.py decode --text "[16, 153, 61, 80, 88, 107, 90, 145]"
```

## Features

- **Training**: Learn BPE merge rules from UTF-8 text corpus
- **Regex Pre-tokenization**: Properly separates words and punctuation  
- **Encoding**: Convert text into token IDs with special character handling
- **Decoding**: Convert token IDs back to text (lossless for training data)
- **CLI Interface**: Easy-to-use command-line interface
- **Model Persistence**: Save and load trained models

## Enhanced Punctuation Handling

Unlike basic BPE implementations, this tokenizer uses regex-based pre-tokenization to properly handle special characters:

```python
# Input text
text = "Hello, world! How are you?"

# Basic approach would create:
# ['Hello,</w>', 'world!</w>', 'How</w>', 'are</w>', 'you?</w>']

# Our enhanced approach creates:
# ['hello</w>', ',', 'world</w>', '!', 'how</w>', 'are</w>', 'you</w>', '?']
```

**Benefits:**
- Punctuation is treated as separate, atomic tokens
- Better vocabulary efficiency (no duplication like "hello" vs "hello,")
- More robust handling of unseen punctuation combinations
- Cleaner subword learning focused on actual word structure

## Project Structure

```
bpe_tokenizer/
│
├── src/
│   ├── tokenizer.py    # Core BPE implementation
│   └── main.py         # CLI interface
│
├── alice.txt           # Training corpus (Alice in Wonderland sample)
├── README.md           # This file
├── output.txt          # Demo results
├── demo_output.txt     # Full demonstration results
└── bpe_model.json      # Trained model (generated)
```

## Algorithm Overview

The BPE algorithm works in three main phases:

1. **Initialization**: Start with a character-level vocabulary
2. **Training**: Iteratively merge the most frequent character pairs
3. **Application**: Apply learned merge rules to encode new text

### Training Process

1. Split text into words and add end-of-word markers (`</w>`)
2. Initialize vocabulary with all unique characters
3. Repeat until desired vocabulary size:
   - Find most frequent adjacent character pair
   - Merge this pair into a single token
   - Update vocabulary and merge rules

### Encoding Process

1. **Pre-tokenization**: Split input using regex (`\w+|[^\w\s]`)
2. **Word Processing**: Add end-of-word markers to word tokens only  
3. **BPE Application**: Apply merge rules to word tokens (punctuation stays atomic)
4. **ID Conversion**: Convert tokens to IDs using vocabulary

### Decoding Process

1. Convert token IDs back to tokens using vocabulary
2. Concatenate tokens (maintaining spaces around punctuation)
3. Replace end-of-word markers with appropriate spacing

## Demonstration Examples

### Input Processing
```python
# Input
text = "Alice said, 'Hello!' Then she left."

# Pre-tokenization
tokens = ['alice', ',', 'said', ',', "'", 'hello', '!', "'", 'then', 'she', 'left', '.']

# After adding </w> markers  
processed = ['alice</w>', ',', 'said</w>', ',', "'", 'hello</w>', '!', "'", 'then</w>', 'she</w>', 'left</w>', '.']
```

### Vocabulary Comparison
```python
# Enhanced approach vocabulary:
vocab = {
    'a': 0, 'l': 1, 'i': 2, 'c': 3, 'e': 4, '</w>': 5,
    'alice</w>': 6,    # Learned subword
    'hello</w>': 7,    # Learned subword  
    ',': 8,            # Punctuation token
    '!': 9,            # Punctuation token
    "'": 10,           # Punctuation token
    # ... more tokens
}

# Basic approach would have:
# 'alice,</w>': 6, 'alice.</w>': 7, 'hello!</w>': 8, 'hello.</w>': 9
# Leading to vocabulary explosion and poor generalization
```

## Usage

### Quick Start

Run the full demonstration:

```bash
python main.py demo --corpus alice.txt --vocab-size 500
```

### Training a Model

```bash
# Train on Alice in Wonderland with vocabulary size 1000
python main.py train alice.txt --vocab-size 1000 --output my_model.json
```

### Encoding Text

```bash
# Encode text from command line
python main.py encode --model my_model.json --text "Hello world"

# Encode from file
python main.py encode --model my_model.json --file input.txt --output tokens.txt

# Encode from stdin
echo "Hello world" | python main.py encode --model my_model.json
```

### Decoding Tokens

```bash
# Decode tokens from command line
python main.py decode --model my_model.json --tokens "42 17 8 99"

# Decode from file
python main.py decode --model my_model.json --file tokens.txt --output decoded.txt

# Decode from stdin
echo "42 17 8 99" | python main.py decode --model my_model.json
```

### Programmatic Usage

```python
from tokenizer import BPETokenizer

# Initialize and train
tokenizer = BPETokenizer(vocab_size=1000)
with open('alice.txt', 'r') as f:
    text = f.read()
tokenizer.train(text)

# Encode text
token_ids = tokenizer.encode("Hello world")
print(f"Token IDs: {token_ids}")

# Decode tokens
decoded_text = tokenizer.decode(token_ids)
print(f"Decoded: {decoded_text}")

# Save model
tokenizer.save("my_model.json")

# Load model
new_tokenizer = BPETokenizer.load("my_model.json")
```

## Testing

The implementation includes comprehensive tests to ensure correctness:

```bash
# Run all tests
python -m pytest tests/

# Test specific functionality
python -m pytest tests/test_encoding.py
python -m pytest tests/test_decoding.py
```

## Implementation Details

### Key Design Decisions

1. **Regex Pre-tokenization**: Uses `\w+|[^\w\s]` pattern to separate words from punctuation
2. **End-of-word Markers**: Only applied to word tokens, not punctuation
3. **Case Handling**: Converts to lowercase during training for better generalization
4. **Vocabulary Management**: Maintains both token-to-ID and ID-to-token mappings

### Performance Considerations

- Time complexity: O(n²) for training, O(n) for encoding/decoding
- Space complexity: O(v) where v is vocabulary size
- Optimized for readability over speed (suitable for educational purposes)

## Limitations

- Training is case-insensitive but preserves case during encoding
- Designed for English text (may need modifications for other languages)
- No handling for very large vocabularies (memory constraints)
- Greedy merge strategy may not be optimal for all corpora

## Acknowledgement of LLM Usage  

While the core idea and implementation of this project were done by me, I used the help of an LLM (ChatGPT by OpenAI) for certain parts that I found complicated:  

- Guidance on implementing regex-based pre-tokenization.  
- Refinement of the `decode()` function to properly remove `</w>` markers and handle punctuation spacing.  
- Structuring the command-line interface with `argparse`.  

All other parts (training loop, merging logic, vocabulary construction, encoding flow, and testing) were written and reviewed by me.  

I ensured I understood each piece of code suggested by the LLM and integrated it into my implementation only after verifying it worked correctly.