# Independent review: the figures of lessons 1 to 8 and 14

Reviewers: four fresh Fable 5.2 agents, read-only, 2026-12-11 (all four were interrupted by a usage limit and continued from where they had stopped). One read the figures of lessons 1 (tokenizer), 2 (data) and 3 (embeddings), one those of lessons 4 (attention) and 5 (feed-forward and MoE), one those of lessons 6 (decoding) and 7 (pretraining), and one those of lessons 8 (fine-tuning) and 14 (serving). Each followed every diagram label to the model, dataset and trainer code and every plotted value from the page through the figure component to the result JSON, recomputed samples with `node`, read the sentences that point at a figure, and checked that no figure visible when the page opens shows the answer to a prediction at or after it. None opened the page in a browser or ran anything on the GPU.
Each finding below was checked again before it was acted on. Status values: open, fixed, answered.

## Lessons 1 to 7

Outcome: no diagram contradicts the code and no chart plots the wrong field. One sentence quoted a wrong number, and four printed values were off in the last digit. 20 findings, all fixed.

| # | Lesson | Kind | Finding | Status |
|---|---|---|---|---|
| 1 | 7 | wrong | The sentence on the widest interval of the three context grids said 0.170. It left out the column of the shuffled test with no token left in order, which the grid draws, and whose interval at step 39,695 is 0.217 to either side. The column is now counted, and the page prints 0.217. This was so before the redraw. | fixed |
| 2 | 1 | wrong | Four printed values were rounded twice, once by the lab and once by the page: 1.68 and 2.75 characters per token, 4.25 bytes per token, and 39.6% of a model in the embedding table. The counts printed beside them give 1.67, 2.74, 4.26 and 39.5%. The charts now divide the counts themselves, and the sentence that quoted 1.68 says 1.67. | fixed |
| 3 | 5 | omission | The drawing of the gradient's paths gave the balance loss one route to the router. Later blocks' balance losses depend on what a block writes to the stream, so their gradient comes back along the paths drawn for the task loss. The box is now "balance loss, of this block", the key says so, and a note states the second route. | fixed |
| 4 | 2 | wrong | A panel was titled "The positions of these 16 examples: 5,424". Sixteen examples of 340 positions are 5,440 positions; 5,424 is the number of pairs of token and target after the shift (339 each). The panel and the sentence under it now say pairs. The pretraining bar named "real tokens, all of them graded" is now "all graded but the first of each text". | fixed |
| 5 | 4 | misleading | The drawing of one rotated pair marked entries 31 and 79 and said "drawn here: pair 1, the fastest". The mark stands for any pair; the text now says the point is drawn at the speed of pair 1. | fixed |
| 6 | 3 | misleading | The RMSNorm drawing prints ε = 10⁻⁶ under a code excerpt whose signature reads `eps: float = 1e-5`. The drawing is right: the config builds every norm with `rms_norm_eps = 1e-6`. A note on the excerpt's first line now says so. | fixed |
| 7 | 7 | misleading | "Up to step 64 the cells of a row stay within 0.05 of zero" sat beside the rule that a difference is only called smaller than a mark when its whole interval is, and one interval of the untrained row leaves ±0.05. The sentence now speaks of the means in a row. | fixed |
| 8 | 7 | misleading | The drawing of one step dimmed the learning rate on a step that is not the last of its group, where the trainer sets the rate at every step. Only the wire into the AdamW step is dimmed now, and the spoken label says the rate is set. | fixed |
| 9 | 4 | misleading | The cache panel counts all 8 blocks and sat beside a panel "of one block" without saying so. Its title now ends "in all 8 blocks". | fixed |
| 10 | 6 | misleading | "Three places in a reply" are places in two replies. Title and label now say so. | fixed |
| 11 | 4 | writing | The panel of the rotation checks was titled "over 500 random trials, with tokens moved later", which is true of four of its six rows. The title is now "Largest change found by each check" and a note says which rows are over trials. | fixed |
| 12 | 5 | omission | Four values the prose quotes from the line charts could only be read with the pointer (53% in block 1, the range of the strongest tenth, the two ranges of the token test, 7 of 8 blocks). They are now printed in the panel headings or the note, computed from the same rows. | fixed |
| 13 | 3 | omission | The new chart of the updates' directions shows attention in block 2 at −0.30, its lowest point, and the prose named only the feed-forward layers as clearly negative. The sentence now lists the attention layers below −0.1 as well. | fixed |
| 14 | 3 | presentation | The stream chart printed the embedding as 0.04 where the prose says the stream grows about 19 times; 0.86 / 0.04 is 21.5. Values under 0.1 are now printed to three decimals (0.045). | fixed |
| 15 | 4 | unsupported | "Highest probability of the end marker at any position" is, in the lab, the highest from position 200 on. The title and label of that panel now say so, and the label names the fifth run that the third chart draws. | fixed |
| 16 | 5 | omission | Three drawings of lesson 5 call the layer's input "the stream" where the block passes it through its second norm first. Each now has a note that says so. | fixed |
| 17 | 1 | writing | "The second chart of the experiment below" could be read as the second chart of the first figure. It now says "the second figure". The drawing of a wrapped turn sat between a sentence about "the lines shown" and those lines; it now follows the code. | fixed |
| 18 | 6 | writing | "The second chart says whether a reply stops" pointed past a figure of two charts. It now says "the second figure". | fixed |
| 19 | 7 | writing | Four sentences pointed at the figure of the run as if it were on the page, and it opens only after a prediction. They now name it as the figure of the run that follows the prediction. This was so before the redraw. | fixed |
| 20 | 4, 5 | writing | Two sentences pointed at "the chart above" and "that figure" where the figure opens only after a prediction. Both now say so. This was so before the redraw. | fixed |

What the reviewers found sound: every diagram of lessons 1 to 7 against the code (the merge replay, the shift and the labels, the block and its norms, the attention layer and the cache, the gated layer, the mixture and its balance loss, the order of the sampling rules in `generate()`, the training step and what a save holds); every chart traced to its JSON field, with printed values recomputed; and the predictions, where the redraw added `hold` to experiments and moved answer-bearing figures behind the prediction, and exposed no answer.

What could not be checked without a browser or a rerun: rendering (overlaps, colours, narrow screens), pointer reading on the line charts, and whether the JSON files are what the current lab scripts would produce. Rendering was checked separately in a browser at 1280 px and 400 px.

## Lessons 8 and 14

Outcome: every value the reviewer recomputed from the two JSON files matched what the figures print, and every diagram matches the code on its normal path. 14 findings: 13 fixed, 1 answered.

| # | Lesson | Kind | Finding | Status |
|---|---|---|---|---|
| 1 | 14 | misleading | "The model before fine-tuning" in the chart of the wrappers is the author's released `pretrain_768.pth`, and after lessons 7 and 8 a reader would take it for this machine's pretraining run. The panel, the label, the experiment's description and the sentence under the chart now say "the released pretrained model", and the sentence says it is not this machine's run. | fixed |
| 2 | 14 | order | A code note a section before the prediction about a client that leaves said "nothing can stop it", which is the answer. The note no longer says it; the prediction's own explanation does. | fixed |
| 3 | 8 | order | The interactive figure of the run opens at the pretrained model and prints the loss of the three kinds of token that the prediction just before it asks about. This was so before the redraw. The figure now opens once that prediction is answered. | fixed |
| 4 | 8 | order | The drawing of the two stages prints both starting rates and both update counts just above the prediction about the summed learning rates, from which the answer can be worked out. | answered: these are the inputs the prediction asks the reader to reason from, and the table the drawing replaced showed the same four numbers. The sums themselves open only after the answer. |
| 5 | 8 | omission | The snapshot at step 56,608 has trained once on the scored conversations, and three figures did not mark it: the grids of what is never graded, the chart of the empty thinking block, and five of the six charts beside the released weights. All three now say so. | fixed |
| 6 | 8 | misleading | The chart of the loss on pretraining text printed one starting loss, 2.007, for two series; the texts pretraining used last start at 2.049. Both are printed now, as nats per token. | fixed |
| 7 | 8 | misleading | The drawing of what stands before a reply coloured the empty block of the inference row with the key "graded markers and tags", and nothing is graded at inference. The key now reads "markers and tags that training grades", and the note says the boxes leave out the block's line breaks. | fixed |
| 8 | 8 | misleading | The 190 conversations whose first question was searched for in the pretraining file are drawn from the held-back conversations, and the page read as if they came from the sample of 4,000. The description, the label and the row name now say held-back. | fixed |
| 9 | 14 | misleading | The note of the chart of logit differences gave the positions and prompts for the first row only; all three rows use the same three prompts. "The largest logit" is the largest absolute value. Both are reworded. | fixed |
| 10 | 14 | omission | The drawing of the stream sorter left out two fallbacks of the server: a call whose text is not valid JSON, and a call still open when the reply ends, are sent as content. A note now says so. | fixed |
| 11 | 14 | misleading | In the chart of several clients the two lines are timed differently (a client's own generation, against the requests from start to finish), which is why they differ at one client. A note now says so. | fixed |
| 12 | 14 | misleading | The chart of when a reply arrives compares two separate requests, and the one answered in one piece was the first call to the model after loading. A note now says so. | fixed |
| 13 | 14 | minor | The chart by position speaks of four positions; 7 questions have three candidates and 4 have five, and a fifth is left out. A note now says so. | fixed |
| 14 | 14 | minor | The two charts of scores by length gave no unit. Their titles now say nats and nats per token. | fixed |

What the reviewer found sound: the two stages and their settings against both trainers and the commands of both local runs; which places the labels grade and the three openings of an assistant turn against the dataset class and the chat template; the 20% and 80% of the empty block; the request path, the two ways back and the sorter against the server; the scoring drawing and the wrappers against the lab; the converter against the script and the files it wrote; and every chart of both lessons traced to its JSON field with values recomputed.

What could not be checked without a browser or a rerun: rendering, whether the released chat model was fine-tuned from the released pretrained file, the README's figures and the harness records as the JSON gives them, and whether the JSON files reproduce from the lab scripts. Rendering was checked separately in a browser at 1280 px and 400 px.

## Found while closing

Two things the reviewers noted without listing them as findings were fixed as well. The first experiment of lesson 2 drew its 16 examples as one bar with "35%" printed on the padding, a few paragraphs before the prediction that asks for the share of padding in a batch; the bar is now two bars of counts, which is what the sentence it replaced gave. The sentence of lesson 1 that turned 1.67 characters per token into 5.02 bytes per token is now computed from the counts of the text it speaks of.
