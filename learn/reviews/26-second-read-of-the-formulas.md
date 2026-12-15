# Second read of the formulas of lessons 2, 4, 7, 12 and 13

Date: 2026-12-15, on `8375b44`. Two reviewers (fresh Claude agents, not people) read the pages without the earlier reviews. They derived every formula, compared it with MiniMind `5a183a6` and tested what could be tested on the CPU. No displayed formula was wrong. Each finding below was worked through again before the page changed.

## Lessons 2, 4 and 7

| Place | Finding | Kind | Change |
|---|---|---|---|
| Lesson 2, the loss with padding counted | "Padding is never a target, so the model gives it roughly chance probability." Where a position is graded, training pushes such a token far below chance: 22.8 nats on average over the graded positions of the same rows. The 7.61 nats come from positions that were never graded | Wrong | The reason is the missing grade, set beside the blind guess |
| Lesson 4, two words 1,000 positions later | "Every pair has turned by a large and different amount." Pair 48 turns by 0.0013 radians, and 23 of the 48 pairs by less than one | Wrong | The fastest turn many times, the slowest hardly at all |
| Lesson 7, the size of an Adam step | Agreement in sign is not enough for a move of one learning rate: the sizes must be similar. With positive gradients of log-normal size and a spread of 1, the mean move is 0.62 of the rate | Condition missing | Both conditions stated, and what drops out is a common scale |
| Lesson 2, the floor of the loss | The trainers log a batch's loss before they learn from it, so in a first epoch the floor of the language does apply to its average, as lesson 7 says | Condition missing | First and later epochs told apart |
| Lesson 2, entropy plus divergence | The identity is per text, the loss per token | Condition missing | The division by the mean number of counted tokens stated |
| Lesson 4, the start marker's part | 15% and 8% compare squared lengths of a part and of the whole. The two parts do not add up to the whole, because they partly cancel | Condition missing | Worded as that ratio |
| Lesson 7, index t | Steps in the schedule, updates in the Adam formula | Notation | Stated under the formula |
| Lesson 4, index i | A position, then a pair, beside the imaginary unit | Notation | Both stated where they change |
| Lesson 4, `inv_dim` | Counted from 0 and usually a fraction | Notation | Stated in the note |
| Lesson 4, L in the YaRN quotation | Not defined | Notation | Defined |
| Lesson 4, 0.55 squared | Printed as 0.31 | Rounding | Three decimals for the root |

## Lessons 12 and 13

| Place | Finding | Kind | Change |
|---|---|---|---|
| Lesson 13, the end token | "Raising a graded token lowers every other token at its place." For a softmax and a plain gradient step, the change of log p_k is proportional to the sum of squared probabilities minus p_j minus p_k, which can be positive | Wrong | The others lose probability taken together, and the end token can also rise |
| Lesson 12, unbiased gradient | The mean over a completion's tokens divides its gradient by its length, so temperature 1 without filters is needed and not enough, and the baseline no longer drops out | Condition missing | The sampler's conditions given as needed, and a paragraph on the mean in the section on the group's spread |
| Lesson 12, the clipped loss at other ratios | It removes the gradient only when the ratio left in the direction of the advantage | Condition missing | Stated in the answer |
| Lesson 12, CISPO's lower limit | The formula has one, the code has none | Left out | A fourth difference, as in the paper's own experiments |
| Lesson 12, the advantage of a far token | Normalising subtracts the batch's mean, which contains the rewards | Condition missing | Stated in the answer |
| Lesson 12, the split of the advantage | Holds with a prediction of 0 after the last token, and the case of lambda 1 needs gamma 1 | Condition missing | Both stated |
| Lesson 12, the critic of the collapsed run | Its values are poor predictions and still correlate with the reward | Too strong | "Taken as predictions, explain almost none of it" |
| Lesson 12, KL_t | Not defined, and it reads as the divergence whose gradient it is not | Notation | The penalty's gradient written out |
| Lesson 12, r_t | The ratio and the reward of a token | Notation | The reward is now rho_t |
| Lesson 12, the actor loss | Minus a covariance | Notation | Worded so |
| Lesson 12, standard deviation of 1 | Divides by the group's size, where the log divides by one less | Notation | Stated in both places |
| Lesson 13, limits of products and the length of a path | Open limits, and T used twice | Notation | Limits written, the path has n steps |

## Not checked

- Quotations other than those of YaRN, AdamW and MiniMax-M1.
- Measurements that need the graphics card, and weight files: taken from the result files.
- The rewritten sentences themselves have been checked by their author only.
