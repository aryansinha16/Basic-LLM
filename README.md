# Basic-LLM: a GPT-style language model from scratch

A decoder-only transformer written from first principles in PyTorch, built to understand every piece of an LLM end to end: tokenisation, data pipeline, attention, training loop and sampling. No `transformers` model classes, no pretrained weights.

## What's inside

| File | What it does |
|---|---|
| `bigram.ipynb` | Starting point: a bigram model on *The Wizard of Oz*, character-level, to get the train/val loop and loss estimation right |
| `data-extract-v2.py`, `data-extract-v3.py` | Streams the OpenWebText `.xz` shards in parallel (4 processes), samples ~1% of files, writes train/val splits (90/10) and builds the character vocabulary |
| `finaltraining.py` | The GPT model and training loop |
| `chatbot.py` | Loads the trained model and generates text from a prompt |
| `bpe_tokenizer.json` | A byte-pair-encoding tokenizer trained with Hugging Face `tokenizers`, for the sub-word experiments |

## Model

```
token embedding + learned position embedding
  -> N x [ multi-head causal self-attention -> add & LayerNorm
           -> feed-forward (4x, ReLU, dropout) -> add & LayerNorm ]
  -> final LayerNorm -> linear head -> softmax over vocab
```

- Causal masking with a lower-triangular buffer, scaled dot-product attention (`1/sqrt(d_k)`)
- Context 128 tokens, embedding 384, dropout 0.2, AdamW at 3e-4
- Weights initialised N(0, 0.02), biases zero
- Data loading uses `mmap` to read random chunks of a multi-GB text file without loading it into memory, which is what made training possible on a laptop GPU

Layer and head counts are kept small (see the top of `finaltraining.py`) so the model trains in limited compute; raise `n_layer` / `n_head` if you have the GPU for it.

## Run

```bash
pip install -r requirements.txt

# 1. put OpenWebText .xz shards in ./openwebtext, then
python data-extract-v3.py

# 2. train (saves model-01.pkl)
python finaltraining.py -batch_size 32

# 3. chat with it
python chatbot.py -batch_size 32
```

## What I learned building it

- Why the mask has to be applied before the softmax, and what breaks when it isn't
- How much the data pipeline matters: naive loading ran out of RAM long before the model did
- The gap between train and val loss is the fastest overfitting signal at this scale
