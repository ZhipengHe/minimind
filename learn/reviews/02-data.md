# Independent review: Lesson 2 (data and the objective)

Reviewer: a fresh Fable 5.2 agent, read-only, 2026-12-09, against commit `fb03b22`.
The reviewer re-ran `lab/data.py`; its output was byte-identical to the committed `data.json`.
Each finding below was checked again before it was acted on. Status is filled in as fixes land.

## Wrong

| # | Finding | Evidence given | Status |
|---|---|---|---|
| 1 | Bits per byte is understated (0.49 shown, about 0.69 correct): the numerator is the loss on the kept tokens, the denominator the bytes of the full untruncated text. | 6 of 16 examples are truncated; 18,295 bytes in full, 12,880 kept. | fixed |
| 2 | The explanation of the no-shift loss is wrong. The current token is not specially suppressed; it is the least penalised wrong target. Any non-continuation scores far below 1/6400 because the model is sharp. | Mean loss in nats: next token 1.71, current 11.47, previous 12.20, 20 back 12.79, random 18.17. | fixed |
| 3 | The position view describes a 32-token excerpt as the whole example ("Of the 31 positions in this example, 27 are graded and 4 are padding"). The trainer receives 339 positions, 312 of them padding. | `data.py` keeps `raw_len + 4` tokens. | fixed |

## Weak

| # | Finding | Status |
|---|---|---|
| 4 | "What follows an end marker" explains 10 of 1,887 padding targets; nearly all are padding after padding, which scores about chance (7.6 nats). | fixed |
| 5 | The "floor" on the loss is about expected loss on new text. Every loss on the page is measured on training-file lines, and the trainers have no held-out loop. | fixed |
| 6 | Shannon 1948 is credited with cross-entropy and the entropy-plus-KL split; neither is in the paper. Cite Kullback and Leibler (1951) or Cover and Thomas for the split. | fixed |
| 7 | "In its first neural form" is contradicted by Bengio et al. 2003 itself, which names earlier neural language models. Also: a fixed window and a regulariser. | fixed |
| 8 | GPT-1's second stage trains a classification head with the language-model loss as an auxiliary term; it is not "the same loss". | fixed |
| 9 | The fine-tuning explorer opens at 760 while the marker says 768, and shows "about 6%" next to a table that says 5.0%. | fixed |
| 10 | Two predictions are answered on the page before the reader commits (padding share by the explorer below it; the end-marker question by the code notes above it). | fixed |
| 11 | The lede says every stage minimises the same quantity; the closing section says the loss changes from lesson 11. | fixed |
| 12 | The system-prompt excerpt does not show the 0.2 default, the list, or the early return for tool conversations that its note asserts. | fixed |
| 13 | Not told: the mean is over tokens, not examples; what truncation costs (about a fifth of pretraining tokens never seen; the appended end marker after a cut is a wrong label); document packing as the usual alternative; the first token is never a target; why 20% of empty think blocks are kept (inference prefills one); tool definitions and responses are not graded. | fixed |
| 14 | The KL-direction paragraph claims more than the math: mass-covering holds when the model cannot match the truth, and the link to wandering samples is a conjecture. | fixed |
| 15 | Excerpt anchors that could fail silently: `def __getitem__` and the `bos_id` line occur in several classes; the excerpt relies on order. | fixed |
| 16 | The mask view marks graded tokens by colour only. | fixed |

## Small

All fixed, except that the length slider still has an unused leftmost stop (its value is clamped to one bin).

- The Vaswani quotation is not verbatim (the original lacks "the" before "fact").
- Mask view, pretraining rule: counts the first token as graded; nothing predicts it.
- Explorer boundary: bins at the limit count as cut, the exact rule is strictly longer; last bar tooltip reads oddly.
- Fine-tuning length rows are measured without the random edits; through the real pipeline the median is 495, not 497.
- Typed-in values the JSON already carries ("16 pretraining examples", "340").
- "Two more lines of the dataset class": both are module-level functions.
- "Most people guess lower." is unsupported.
- Deeper title "Why maximum likelihood is the right thing to minimise": one maximises likelihood.
- Partial-byte tokens show as the replacement character in the mask view.
- Unreachable branch in the position view; slider minimum 0 clamped to 1; status and value text both announce.
- Four decimals from 16 examples: batches of 16 vary with a standard deviation of about 0.15.

## Confirmed correct by the reviewer

All excerpts and all 14 notes; the mask patterns (header and end patterns matched the number of assistant messages in 8,000 conversations); right padding needs no attention mask (graded logits unchanged to 0.0 when padding ids are randomised); which trainer uses which dataset class and default length; every equation; the demos' counts against exact values; metadata and quoted support for all seven references.

Not checked by the reviewer: the page in a browser; claims about lessons 11 to 13; whether the released weights were trained at length 340.
