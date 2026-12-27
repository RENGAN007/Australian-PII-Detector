# Australian PII Detector

A model that finds Australian personal identifiers (TFN, ABN, Medicare, etc.)
in free text, benchmarked against existing PII detection tools.

All identifiers in this project are **synthetic**. A randomly generated number
with a valid checksum can coincide with a real one, so treat generated data as
sensitive-looking and never present it as real.

## Project levels

| Level | Milestone | Status |
|---|---|---|
| 1 | Domain knowledge and identifier rules | Done |
| 2 | Synthetic data generation | Done (v2: 120 PII + 18 negative templates) |
| 3 | Text preprocessing and annotation (BIO) | Done |
| 4 | Rule-based baseline | Done (v2 test micro F1 0.906, macro 0.943) |
| 5 | Classical ML baseline (CRF) | Done (v2 CRF test micro F1 0.945, macro 0.962) |
| 6 | Neural NER (BiLSTM-CRF / spaCy) | Done (v2 hybrid test micro F1 0.927, macro 0.932) |
| 7 | Transformer fine-tuning | Code done; results after first GPU run |
| 8 | Evaluation and benchmarking | |
| 9 | Hybrid pipeline, demo and write-up | |

## Project layout

```
au-pii-detector/
├── aupii/
│   ├── labels.py        # L1: entity label scheme (13 labels)
│   ├── validators.py    # L1: format + checksum validators
│   ├── generators.py    # L1: seeded generators, surface styles, hard negatives
│   ├── templates.py     # L2: 120 PII + 18 negative document templates
│   ├── synth.py         # L2: renderer (records spans), distractors, noise
│   ├── tokenizer.py     # L3: regex tokeniser with character offsets
│   ├── bio.py           # L3: spans <-> BIO, validation/repair, BIOES, windows
│   ├── evaluate.py      # L4: entity-level P/R/F1 (strict + relaxed), used by every model
│   ├── rules.py         # L4: rule recognisers, cue scoring, RuleDetector
│   ├── features.py      # L5: token features (shape, context, cues, checksum runs, gazetteer)
│   ├── crf.py           # L5: linear-chain CRF from scratch (NumPy, scaled forward-backward)
│   ├── ml.py            # L5: logistic regression tagger, data prep, detect() wrapper
│   ├── neural_data.py   # L6: vocabularies, encoding, padding (no PyTorch needed)
│   ├── neural.py        # L6: char-CNN + BiLSTM + CRF in PyTorch, NeuralDetector
│   ├── transformer_align.py  # L7: word <-> subword label alignment (no torch needed)
│   └── transformer.py   # L7: fine-tuned BERT-style tagger, TransformerDetector
├── tests/
│   ├── test_validators.py    # L1: hand-checked known examples
│   ├── test_generators.py    # L1: property tests
│   ├── test_dataset.py       # L2: spans, leakage, coverage, unlabelled IDs
│   ├── test_preprocessing.py # L3: offsets, round trips, edge cases, windows
│   ├── test_evaluate.py      # L4: metrics vs hand-worked examples
│   ├── test_rules.py         # L4: each recogniser on tricky strings
│   ├── test_crf.py           # L5: CRF vs brute force, gradient check, constraints
│   ├── test_features.py      # L5: features and the ML glue
│   ├── test_neural_data.py   # L6: encoding and padding
│   ├── test_neural.py        # L6: PyTorch CRF vs brute force, model checks (needs torch)
│   ├── test_transformer_align.py  # L7: subword alignment
│   └── test_transformer.py   # L7: tiny offline BERT: training, decoding, saving
├── data/                # L2 output: train/val/test.jsonl + manifest.json
│   └── processed/       # L3 output: tokenised JSONL, CoNLL, labels.json
├── results/             # L4+: thresholds and scores per model and split
├── models/              # L5+: trained model weights (crf.npz + crf.json)
├── build_dataset.py     # L2: builds the dataset
├── dataset_stats.py     # L2: stats + sanity checks
├── prepare_data.py      # L3: tokenise + BIO-tag, checks, OOV report
├── run_rules.py         # L4: tune on val, score on test, error analysis
├── run_ml.py            # L5: train logreg + CRF, tune on val, score test
├── run_neural.py        # L6: train BiLSTM-CRF (pure + hybrid), early-stop on val
├── run_transformer.py   # L7: fine-tune BERT-style model, multi-seed, early-stop on val
├── check_gpu.py         # is PyTorch really using the GPU?
├── requirements.txt
├── level1_demo.py
├── DATASET_CARD.md
└── pyproject.toml
```

Run it (Python 3.10+, needs `pytest` and `pandas`):

```bash
pip install -r requirements.txt
python -m pytest -q                 # 244 tests (14 need torch + transformers)
python level1_demo.py               # Level 1 samples and hard negatives
python build_dataset.py             # Level 2: writes data/
python dataset_stats.py --show 3    # counts, checks, 3 example documents
python prepare_data.py              # Level 3: writes data/processed/
python run_rules.py                 # Level 4: tune on val, report test
python run_rules.py --explain val-000123   # why each candidate was kept/dropped
python run_ml.py                    # Level 5: logreg + CRF (~4 min, needs scikit-learn, scipy)
python run_neural.py                # Level 6: BiLSTM-CRF, pure + hybrid (~15-30 min on CPU)
python run_neural.py --epochs 2 --variants pure   # quick smoke test first
python check_gpu.py --seconds 20    # Level 7: confirm the GPU is used
python run_transformer.py --smoke   # Level 7: 1-2 min sanity run
python run_transformer.py --seeds 13 21 42   # Level 7: BERT-base, 3 seeds
```

## Current results: dataset v2 (test set, strict entity-level)

Dataset v2 expanded the templates from 37 to 120 (every label in 18+
templates, with and without cue words, in varied positions) and made the
split stratified (every label in at least 3 val, 3 test and 6 train
templates). **Scores are not comparable with v1**: the test set itself
changed, and it is now harder and fairer.

| Model | micro F1 | macro F1 | invalid BIO docs |
|---|---|---|---|
| Rules (L4) | 0.906 | 0.943 | n/a |
| Logistic regression (L5) | 0.842 | 0.909 | 25% |
| **CRF (L5)** | **0.945** | **0.962** | 0% |
| BiLSTM-CRF pure (L6) | 0.870 | 0.869 | 0% |
| BiLSTM-CRF hybrid (L6) | 0.927 | 0.932 | 0% |

Per-label test F1:

| | TFN | ABN | ACN | Medicare | BSB | Account | Passport | Licence | Phone | Address | PERSON | Email | DOB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Rules | .99 | 1.00 | .98 | 1.00 | 1.00 | 1.00 | 1.00 | .86 | 1.00 | 1.00 | .74 | 1.00 | .69 |
| LogReg | .99 | 1.00 | .98 | .93 | .94 | .95 | 1.00 | .95 | 1.00 | .61 | .64 | 1.00 | .83 |
| CRF | .99 | 1.00 | 1.00 | .93 | .95 | .97 | 1.00 | .95 | 1.00 | .95 | .86 | 1.00 | .92 |

What changed:

- **The CRF now beats the rules overall.** With varied training contexts it
  learns cues the rules don't have: driver licences go from 0.00 (v1) to
  0.95, and DOB without a "DOB" cue reaches 0.92 vs the rules' 0.69.
- **The rules fall on cue-less entities**: dates of birth in bare lists and
  licences without the word "licence" are invisible to hand-written cue
  rules. That is an honest weakness that v1's test set happened not to show.
- **The neural models gained the most from better data.** On v1 they
  overfitted the 22 training templates; on v2 the BiLSTM-CRF hybrid goes from
  0.770 to 0.927 micro F1 and the pure model from 0.626 to 0.870. Same code,
  better data.
- **Domain features still pay off**: hybrid beats pure by +0.057 micro F1.
- **The CRF is still the best model** (0.945). With ~6,000 short synthetic
  documents, 59 hand-designed features plus a linear model generalise a
  little better than a 460k-parameter network that must learn its own.
- **PERSON is still the hardest label** for the rules, logistic regression
  and CRF (best 0.86).

## Level 5 results on dataset v1 (37 templates, superseded)

| Model | micro F1 | macro F1 | invalid BIO docs |
|---|---|---|---|
| Rules (L4) | **0.951** | **0.912** | n/a |
| Logistic regression | 0.748 | 0.807 | 51% |
| CRF (ours, NumPy) | 0.905 | 0.835 | 0% |

Per label, the CRF **beats the rules on PERSON (0.92 vs 0.87) and ACN without a
cue (0.35 vs 0.00)**, but scores 0.00 on driver licences, which the rules get
right.

What we learned:

- **ML only learns what the training data shows.** The only training template
  with a driver licence (`rental_03`) never uses the word "licence", so the
  CRF can't learn that cue. The rules know it because a human wrote it in.
  With 37 templates, some labels get one narrow training context. More
  templates per label (Level 2) is the real fix, before Level 6.
- **Gazetteer leakage.** Built from all training names, `gaz` predicted PERSON
  perfectly on train, so the CRF leaned on it (weight +4.35) and PERSON val F1
  fell to 0.28. Listing only half the train names fixed it (CRF test F1
  0.808 -> 0.905, PERSON 0.40 -> 0.92).
- **Transitions matter.** Logistic regression decides each token alone and
  produces an invalid BIO sequence in half of the documents; the CRF's
  learned transitions and BIO constraints make that impossible.

## Level 5 key ideas

- **Features, not rules**: identity, shape, affixes, ±2 context, line breaks,
  cue words and Level 1 checksums as *inputs*; the model learns the weights.
- **Linear-chain CRF**: emission + transition scores; forward-backward for
  log Z and expected counts; Viterbi for decoding; L-BFGS for training.
- **Scaled forward-backward** (Rabiner): probabilities renormalised each step
  turn the inner loop into matrix products, 10x faster than log-space.
- **Proven correct**: log Z and Viterbi checked against brute force over every
  tag sequence; gradient checked against finite differences.
- **Tune on val only**: C for logistic regression, L2 for the CRF
  (warm-started from the previous, more regularised solution).

## Level 6 results on dataset v1 (37 templates, superseded; CPU)

| Model | micro F1 | macro F1 |
|---|---|---|
| Rules (L4) | **0.951** | **0.912** |
| CRF (L5) | 0.902 | 0.824 |
| Logistic regression (L5) | 0.748 | 0.807 |
| BiLSTM-CRF hybrid | 0.770 | 0.690 |
| BiLSTM-CRF pure | 0.626 | 0.547 |

What we learned:

- **The neural models overfit the templates.** Training loss falls to ~0.01
  while val F1 jumps around between 0.58 and 0.67 from one epoch to the next.
  With 400k parameters and only ~22 training templates, the BiLSTM memorises
  sentence structure instead of learning what PII looks like. The CRF, with
  fewer and hand-chosen features, generalises better on this data.
- **Shortcut learning: EMAIL scores 0.00.** In training, emails only appear in
  two templates: last word of the document (`...my email is <EMAIL>`) or after
  `/`. The network learned "unknown word in that position = email" and never
  needed the `@`, so it misses every `Email: <EMAIL>` line in val/test.
- **Domain features still matter**: hybrid beats pure by +0.14 micro F1
  (checksums take TFN 0.84 -> 0.86, ABN 0.39 -> 0.82, passport 0.43 -> 0.98).
- **Same data-coverage wall as Level 5**: driver licences stay at 0.00, since
  no training example shows the word "licence" next to one.
- Conclusion: the bottleneck is **template diversity**, not the model. More
  templates per label (Level 2) should come before trusting further model
  comparisons. This led to dataset v2.

## Level 6 key ideas

- **Learned features**: a character CNN learns what names, numbers and emails
  look like; a BiLSTM reads context in both directions; a CRF layer on top
  adds transitions and BIO constraints (the Level 5 maths, now with autograd).
- **Two variants**: `pure` (everything learned) vs `hybrid` (plus 59 Level 5
  domain features such as checksum validity and cue words). The comparison
  shows how much hand-made domain knowledge is still worth.
- **Handling unseen words**: digits become `0` in the word vocabulary, the
  char-CNN sees real characters, and *word dropout* hides 10% of known words
  in training so the model learns to cope with `<unk>`.
- **Early stopping on val entity F1** (not val loss); the best epoch's weights
  are restored before the single test evaluation.
- **Testable without PyTorch**: data preparation lives in `neural_data.py`; the
  PyTorch CRF is checked against brute force in `tests/test_neural.py`.

## Level 7 key ideas

- **Transfer learning**: start from a pretrained encoder (default
  `bert-base-cased`; cased, because capitals matter for names) and fine-tune
  it with a new 27-way tagging head.
- **Subword alignment**: our Level 3 words are fed with
  `is_split_into_words=True`; `word_ids()` maps subwords back to words. Only a
  word's first subword is graded; the rest get `-100` and are ignored by the
  loss. Predictions are read the same way, repaired to valid BIO, and turned
  into spans, so `evaluate.py` scores the transformer exactly like every other
  model.
- **Recipe**: AdamW (lr 3e-5, weight decay 0.01 except biases/LayerNorm),
  linear warm-up over 10% of steps then linear decay, gradient clipping,
  fp16 mixed precision on GPU, early stopping on val entity F1.
- **Seeds**: fine-tuning is noisy, so `--seeds 13 21 42` reports test
  mean +/- std; the best-*val* seed is kept as the model.
- **Tested offline**: `tests/test_transformer.py` builds a tiny BERT and
  WordPiece vocabulary from our own data, so the whole pipeline is tested
  without downloading anything. As a sanity check, a tiny random BERT
  trained this way scores 0.86 F1 on training documents but only 0.22 on
  val: without pretraining it just memorises, which is the gap pretrained
  weights should close.

## Level 4 results on dataset v1 (37 templates, superseded)

| | P | R | F1 |
|---|---|---|---|
| micro avg | 0.970 | 0.933 | **0.951** |
| macro F1 | | | **0.912** |

Weak spots, which are exactly what the ML levels need to fix:

- **AU_ACN: F1 0.00.** All test ACNs come from one template with no cue word
  (`Registered: <company> - <ACN> - <address>`). Adding "registered" as a cue
  would fix it, but that was learned from *test* errors, so it is
  deliberately left out: fixing it would turn the test set into a tuning set.
- **PERSON: F1 0.87.** The gazetteer only holds train names, test names are
  held out, and capitalisation rules break on all-caps or lower-case text
  and on company names.
- Most other labels score ~1.00 because the data is templated. Treat that as
  an upper bound, not as real-world performance.

## Level 4 key ideas

- **One interface for every model**: `detect(text) -> [{start, end, label}]`,
  scored by the same `evaluate.py`.
- **Candidates -> validate -> score -> threshold -> resolve overlaps.**
- **Context scoring**: own cue nearby (+), nearest cue is a negative cue like
  "invoice" (-), nearest cue belongs to another label (-), BSB+account pair (+).
- **Fuzzy cues** with edit distance, so "Mdeicare" still counts.
- **Thresholds tuned on val only**, taking the middle of any tied range.
- **Strict vs relaxed F1** separates boundary errors from real misses.

## Level 3 key ideas

- **Identifiers span several tokens** (`+`, `61`, `412`, `345`, `678`); BIO
  tags (`B-AU_PHONE I-AU_PHONE ...`) group them. 13 labels -> 27 tags.
- **Keep offsets, never edit the text**: normalisation (NFKC) lives on
  `Token.norm`, so every prediction maps back to the original characters.
- **Misalignments are reported, not lost** (`strict` drops, `expand` widens).
  The current dataset has none.
- **Exact round trip** spans -> BIO -> spans over every document.
- **Lenient decoding**: a stray `I-X` starts a new entity, as seqeval does.
- Documents are short (max 72 tokens), so no windowing is needed yet;
  `windows()` is ready for transformers in Level 7.

## Level 2 key ideas

- **Record spans while building**, never search for them afterwards.
- **Split by template**, so val/test measure generalisation to unseen wording.
  The split is **stratified**: every label appears in at least 3 val, 3 test
  and 6 train templates, so no label's training signal comes from one
  sentence shape.
- **Hold out names, suburbs and streets per split**, so val/test PERSON and
  ADDRESS entities use values never seen in training. Names that share a word
  (`Luca` / `De Luca`, `Smith` / `Smith-Jones`) are split as one group.
- **Cue and no-cue templates**, so the model can't just learn "TFN:".
- **Distractors and negative documents**: order IDs, invoice numbers, and
  lookalikes that fail *every* checksum (a fake TFN can be a valid ACN).
- **Noise only around identifiers**, never inside them.

See `DATASET_CARD.md` for the labelling policy and limitations.

## Checksum rules implemented

| Identifier | Digits | Rule |
|---|---|---|
| TFN | 9 | weights 1,4,3,7,5,8,6,9,10; sum mod 11 = 0 |
| ABN | 11 | subtract 1 from first digit; weights 10,1,3,5,...,19; sum mod 89 = 0 |
| ACN | 9 | weights 8..1 on first 8; check = (10 - sum mod 10) mod 10 |
| Medicare | 10 (+IRN) | first digit 2-6; weights 1,3,7,9,1,3,7,9 on first 8; check = sum mod 10; issue 1-9 |

Format-only (no public checksum): BSB, bank account, passport, driver licence,
phone, email, date of birth. Driver licence patterns are approximations and
should be checked against each state's road authority before Level 4.

## Key ideas from Level 1

- **Solve for the check digit** instead of generating random numbers and hoping.
- **One number, many surface forms** (`123456782`, `123 456 782`, `123-456-782`).
- **Hard negatives**: right shape, wrong checksum. They teach the model that
  "nine digits" is not the same as "a TFN".
- **Weak checksums leak**: ACN's mod 10 misses some typos, which is why
  `corrupt()` re-validates every candidate (see `test_acn_weakness`).
- **Seeded randomness** (`PIIGenerator(seed=...)`) makes every dataset reproducible.
