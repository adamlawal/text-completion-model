# Text completion model

Probability is the pillar and language of statistics, and apparently it quietly shapes how we actually talk too. In a world dominated by big data and rapidly evolving tech, it's a lil captivating to watch textbook theory power everyday keyboard wars. So I built a tiny text completion n-gram model from scratch, no neural nets, just counting, conditional probabilities, and a sprinkle of random sampling 

## System design

![System design](system-design.svg)

## What it does

- Loads Google's **Africa Galore** dataset (232 synthetic paragraphs about African culture, history, and geography)
- Simple space tokenizer, no fancy BPE here, just `.split()`
- Builds unigram, bigram, trigram and quadgram models from n-gram counts
- Computes `P(next_token | context) = Count(context + next_token) / Count(context)`
- Generates text by sampling the next word from the distribution given a prompt

Try something like `generate_text(trigram_model, "I like", 5)` and watch it ramble about Senegal, Gambia, and onion salad.

## What this proves

- Sparsity gets ugly fast, 99.95% of possible bigrams never co-occur, and trigrams are at 99.98%
- Longer contexts mean richer completions but more "sorry, I can't help you complete that" moments when the context isn't in the training data
- This is exactly why we eventually need smoothing, backoff, or just... neural networks

The dataset is pulled straight from a public GCS bucket, so nothing to download or commit.

## Layout

```
text-completion.ipynb   # the whole thing — data, tokenizer, n-grams, generation
README.md
```

## Run it

Open the notebook and run top to bottom. You'll need `pandas` and that's about it, everything else is standard library.
