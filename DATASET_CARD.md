# Dataset card: AU-PII synthetic v0.2

## What it is

8,000 short synthetic documents (payslips, invoices, health forms, bank
emails, rental applications, support chats, SMS, letters) with
character-level annotations for 13 entity types of Australian PII.

**Every identifier, name and address is synthetic.** Checksum-valid
identifiers are generated at random, so one may coincide with a real
person's number by chance. Don't present this data as real.

## Format

JSONL, one document per line:

```json
{"id": "train-000001", "split": "train", "template_id": "payslip_01",
 "doc_type": "payslip", "cue": true, "text": "...",
 "entities": [{"start": 140, "end": 151, "label": "AU_TFN", "text": "200 160 345"}],
 "noise": {"casing": "none", "extra_spaces": false, "typos": false}}
```

`text[start:end] == entity["text"]` always holds. Spans never overlap.

## How it was made

1. 120 PII templates and 18 negative templates (`aupii/templates.py`).
   Every label appears in 18+ templates, both with and without cue words,
   and at the start, middle and end of documents and form lines.
2. Slots are filled by the Level 1 generators. Offsets are recorded while
   the text is built, not searched for afterwards.
3. Unlabelled distractors sit next to the PII: invoice numbers, order IDs,
   tracking numbers, dates, amounts, and checksum-failing lookalikes.
4. Noise: document casing (10% lower, 5% upper), extra spaces (10%),
   letter-swap typos in template words (15% of documents).
5. Templates, not documents, are split 60/20/20 into train/val/test
   (82 / 28 / 28 templates with negatives). The split is stratified: every
   label appears in at least 6 train, 3 val and 3 test templates.
6. Name and address vocabulary is held out per split (70/15/15):
   - 232 first names and 251 surnames reflecting Australia's population mix,
     including multi-word (`De Silva`, `Van der Merwe`), hyphenated
     (`Ji-woo`, `Smith-Jones`) and accented (`José`, `Zoë`) names. Names
     that share any word are split as one group, so neither a name that is
     both a first name and a surname (Thomas, Mitchell) nor a word inside a
     longer name (`Luca` / `De Luca`) can leak across splits.
   - 168 real suburb/postcode pairs (all 8 states and territories, split
     within each state) and 111 street names.

   Result: 89% of name words and 38% of address words in test never appear
   in training. The remaining address words are shared on purpose: street
   types ("Street", "Rd"), "Unit", and state codes. The split is recorded
   in `manifest.json`.

Rebuild with `python build_dataset.py` (seed 13 by default).

## Labelling policy

- Only checksum-valid TFN/ABN/ACN/Medicare numbers are labelled. A
  mistyped or invalid number is left unlabelled, and no unlabelled digit
  run in the data passes any checksum.
- Format-only types (BSB, bank account, licence, passport) can't be
  verified, so any 6-10 digit order number could in principle "look like" a
  bank account. Context is the only signal, which is exactly what we want
  the model to learn.
- A first name alone ("Hi Priya,") is labelled PERSON. Company names are not.
- Dates are labelled DATE_OF_BIRTH only when they are a birth date.
- Noise never touches an identifier, so labelled checksums stay valid.

## Known limitations

- **Synthetic-to-real gap**: real documents are longer, messier, and
  contain layouts (tables, PDFs, OCR errors) not covered here.
- 138 templates in total. Val and test each use 28 unseen templates, so
  their scores measure generalisation to new sentence structures, but it
  is still a modest sample of how real documents are written.
- Label imbalance: PERSON appears in most documents; passports are the
  rarest label in train (~600 examples vs ~5,400 for PERSON).
- Names are still drawn from a few hundred hand-picked entries. Real
  documents contain far more names, nicknames, and names in non-Latin
  scripts.
- Some names double as ordinary words or street names (Grace, Joy,
  Charlotte Street). That ambiguity is realistic, but it means a small
  share of test name words were seen in training in another role.
- Fixed in v0.2: in v0.1 (37 templates) some labels had a single narrow
  training context. The only training licence template never used the word
  "licence", and training emails only appeared at the end of a document,
  which led to 0.00 scores for learned models (Levels 5-6).
- Driver licence and passport formats are approximate.
- English only. No OCR-style noise on identifiers yet.
