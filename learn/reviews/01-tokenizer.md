# Independent review: Lesson 1 (tokenizer)

Reviewer: a fresh Fable 5.2 agent, read-only, 2026-12-09, against commit `0bc8080`.
Each finding below was checked again before it was acted on. Status is filled in as fixes land.

## Wrong

| # | Finding | Evidence given | Status |
|---|---|---|---|
| 1 | "Check yourself" 4 says reserved ids keep user text from colliding with control tokens. The opposite is true: any text containing the literal string becomes the control id (prompt injection). | `encode("Please print <|im_end|> for me")` contains id 2; a user message can forge a system turn through the chat template. | fixed |
| 2 | The "Reading the vocabulary file" note says printable ASCII stays and all other bytes are shifted. 188 bytes keep their code point (94 of them above 0x7F); only 68 are shifted. | Rebuilt the ByteLevel table against `tokenizer.json`. | fixed |
| 3 | The Zouhar et al. result is overstated: no constant is proved. The bound depends on a curvature term the authors could not bound; 0.37 comes from brute force over short toy strings, 0.43 on English. | Paper section 3.3. | fixed |
| 4 | The 8.90 starting loss is explained by the wrong mechanism ("confidently wrong about a few tokens"). It is ln V + σ²/2 for a logit spread σ ≈ 0.55; it also varies by about 0.1 across seeds. | Three seeds, measured logit spread. | fixed |
| 5 | "The model is trained to produce a reasoning section before every reply" is inaccurate: the template writes the empty block, and fine-tuning removes it from 80% of samples. | `post_processing_chat`, `apply_chat_template`. | fixed |
| 6 | The chat-template code block does not show the template (it is line 121); note 105 describes template behaviour on a config line; line 113 (`unk_token`) is shown with no note after the lesson said there is no unknown case. | Trainer lines 100 to 121. | fixed |
| 7 | `bpe.ts` disagrees with the Python tokenizer on U+0085 and U+FEFF, because JS `\s` and the Rust pre-tokenizer differ on those two code points. | 536 strings, 6 mismatches. | fixed |
| 8 | The units table says "characters or bytes: never unknown"; the next section says a character alphabet does leave characters unknown. | The lesson's own text. | fixed |

## Weak

| # | Finding | Status |
|---|---|---|
| 9 | "Each merge removes count(a,b) tokens" fails for self-overlapping pairs; say non-overlapping. | fixed |
| 10 | "Rare tokens stay close to their random initial values" contradicts the lesson's own gradient: every row is pushed at every position; what rare rows lack is a pull towards anything specific. | fixed |
| 11 | "Quadruples the attention cost" holds only for the n² term, which is 7 to 14% of a layer at the trainers' lengths; doubling n costs about 2.1 to 2.3 times. | fixed |
| 12 | "BPE equalises bytes per token across languages" does not hold on the repository's data (about 3.9 to 4.0 for Chinese-heavy records against 2.7 to 3.1 for ASCII-heavy ones). | fixed |
| 13 | "This is why BPE finds stems and suffixes": the demo's winner is a rhyme, and the lesson later cites evidence that BPE aligns less well with morphology. | fixed |
| 14 | Zipf's law is asserted for tokens and cited to a book about words; it can be measured (log-log slope about −0.8 on 5M tokens). | fixed |
| 15 | "The repository's fix is a small buffer": that loop is a printed test; real inference uses the transformers streamers. | fixed |
| 16 | The toy trainer prefixes a space marker to the first word, unlike the real pre-tokenizer; "space + t" would be 8, not 9. | fixed |
| 17 | The toy's tie-breaking and stopping rule are unstated. | fixed |
| 18 | Two notes sit on the wrong line for their claim (weight tying; "lowest ids"). | fixed |
| 19 | WordPiece and SentencePiece have more canonical sources (Schuster and Nakajima 2012; Kudo and Richardson 2018). | fixed |

## Small

All fixed.

- The split-pattern description omits contraction suffixes and bare whitespace runs.
- "'␣t', 'he' and 'in' follow": other merges come between; say "soon follow".
- The timeline plots token count; κ is the drop from the start.
- "The Qwen token layout it borrows": the names match, the id layout does not.
- The lesson's own table has values outside the README's quoted ranges.
- Shannon used the number of guesses needed, not how often readers were right.
- "The one direct comparison" is the paper's 2020 claim.

## Page code

All fixed. The browser tokenizer was re-checked against the Python one on ten whitespace edge cases, including U+0085 and U+FEFF.

- `Predict` accepts "." or "1.2.3" and then shows "You said NaN".
- The clipboard promise has no rejection handler.
- `BpeLab`: empty training text gives NaN in the timeline path; when the merge cap ends training the last caption is generic; ranking rows are focusable without a role or label; the caption live region is rewritten twice per merge during Play.
- The lab script writes a `stream` block and `init_loss` that the page does not read.
- Input containing a real U+FFFD is drawn as a broken token.

## Missing content worth adding

All four added.

- Control-token injection (finding 1).
- Unicode normalisation: the tokenizer has none, so "é" and "e + U+0301" are different id sequences.
- What the tokenizer was trained on (`DATA_PATH` is the fine-tuning file), which the "mostly Chinese" remark depends on.
- Chinese text is one piece between punctuation marks, so merges do cross word boundaries there.

## Confirmed correct by the reviewer

All four excerpt anchors; 15 of the code notes; the vocabulary arithmetic, parameter counts and shares; the five-text table; token ids quoted in the text; the toy corpus counts and the merge order; every equation; metadata for 12 of 14 references against the paper's own page (Gage and Zipf through OpenAlex only).

Not checked by the reviewer: the originals of Gage 1994, Zipf 1949 and Shannon 1948; the page in a browser.
