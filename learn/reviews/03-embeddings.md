# Independent review: Lesson 3 (embeddings, norms and the residual stream)

Reviewer: a fresh Fable 5.2 agent, read-only, 2026-12-09, against commit `7eb3dda`.
The reviewer re-ran `lab/residual.py` (byte-identical output) and ran its own probe on the same weights.
Each finding below was checked again before it was acted on. All findings were applied on 2026-12-09; the page was then exercised in a browser.

## Wrong

| # | Finding | Evidence given | Status |
|---|---|---|---|
| 1 | The rare-token test rests on a false premise ("a rarely updated row stays near its small starting value"). With tied weights every row is updated at every step through its output role. No band is near the starting length. | Fresh model: mean row length 0.554. Released weights: shortest row 0.59, never-seen tokens average 1.05; the commonest punctuation marks are as short (1.00 to 1.07). | fixed: passage rewritten around the measurement (fresh model 0.55, shortest trained row 0.59, never-seen rows 1.05, commonest punctuation as short); row length is no longer offered as a test of training signal |
| 2 | "The answer does not build up gradually ... arrives in the last one or two blocks" is contradicted by two of the four prompts (Sunset leads from block 6 with a gradual rise; in "1 + 1" the lens favours " 2" mid-depth and the end moves away). | The committed JSON. | fixed: per-prompt summary rewritten (late, not sudden); the "1 + 1" prompt replaced by a seasons prompt |

## Weak

| # | Finding | Status |
|---|---|---|
| 3 | Lens generalisation: over 3,674 positions the final top token takes the lead in the last two blocks for about 65%, but its log-probability rises at every block. And the lens only shows what is already in the output layer's coordinates (Belrose et al. 2023 call the logit lens unreliable for this reason). | fixed: all-positions table added (agreement and log-probability by depth), with the caveat and Belrose et al. cited |
| 4 | "Those are the same blocks whose updates were largest" compares absolute sizes; relative to the stream each block writes a similar amount (FFN update over stream: 4.0, then 0.65 to 1.12). | fixed: sentence removed; updates are now compared with the stream they are added to |
| 5 | Stream growth is presented as forced by the architecture. Updates can cancel; growth happens because updates are nearly orthogonal to the stream (cosines between −0.30 and +0.20), so squared sizes add. | fixed: growth explained by the measured cosines; cancelling updates stated |
| 6 | The stream figure pools the start-marker position with ordinary ones. Position 0 grows to RMS 5 to 6 and supplies about half the mean square in the middle blocks. `tokens_each: 128` is wrong for 10 of 32 texts. | fixed: the script measures positions 1 onward and reports the start marker separately; `tokens_each` removed |
| 7 | "Most of what this model has learned is stored in its feed-forward layers" reads a parameter share as where knowledge is. | fixed: "most of this model's parameters, and so most of its capacity" |
| 8 | "Needs no warm-up" is causal where the evidence is "does not use one"; the trainer also clips gradients, and larger pre-norm models still warm up. | fixed: title, text and the check question say "gets away without", with clipping, depth and common practice named |
| 9 | The depth-zero explanation credits dimensionality; it holds empirically (minimum self-probability 0.989 over all 6,400 tokens) but is not guaranteed by it. | fixed: stated as an empirical result over all 6,400 tokens |
| 10 | "About 51" is the vocabulary average of the own-score; for " is" it is 44. | fixed: the worked number uses the row of the prompt's own last token and is compared with the measured score |
| 11 | The scale-invariance row mixes the 0.1x case (an epsilon effect, 2e-4) with the 10x case (2e-6). | fixed: two rows, and the epsilon effect is pointed out |
| 12 | The mean-share measurement shows the two norms would agree on this model's vectors; the paper's hypothesis is about training. | fixed: the measurement is said to show agreement on this model's vectors; training is left as the paper's hypothesis |
| 13 | "Across the vocabulary" is seen tokens only (0.43); over all 6,400 it is 0.53. | fixed: the page says "over the tokens that occur"; the all-token figure is in the JSON |
| 14 | The neighbour table is left unread, and the " cat" row does not show the claimed effect. | fixed: the table is read aloud, including the row that fails |

## Missing

All seven added: the three sources and the GPT-2 citation; why updates grow with depth; the 1/d baseline; the initialisation (library default, no depth scaling, contrasted with GPT-2); the reasons for the 70 / 22 split; the pointer to the query and key norms.

## Page code

- Fixed: both demos now open only after the prediction above them is committed.
- Fixed: every ledger number carries a hidden label.
- Fixed: lens rows are keyed and highlighted by token id.
- Fixed: the depth is clamped when the prompt changes.
- Fixed: parameter groups are looked up by name.
- Fixed: the unreachable branch in the norm demo is gone and the shift slider keeps an integer in state.
- Fixed: the script sets its output encoding, and counts its texts and positions.

## Small

All applied. The typed numbers that remain are properties of the architecture shown in the code excerpt beside them (6,400 rows, 768 columns, eight blocks). The display formula keeps one symbol for the norms, with a sentence saying so.

## Confirmed correct by the reviewer

All nine code notes; the learning-rate schedule; parameter counts and shares in closed form; the residual gradient identity and the depth-zero logit formula; all four prediction answers; the claims attributed to Xiong et al., Zhang and Sennrich, Press and Wolf, both He et al. papers, Mikolov et al., Ba et al. and Vaswani et al.

Not checked by the reviewer: the page in a browser.
