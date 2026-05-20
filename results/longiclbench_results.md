# LongICLBench GoEmotion Evaluation Results

**Model:** EleutherAI/pythia-160m
**Data source:** goemotion
**Round:** 1 (1 demo per class)
**Demonstrations:** 28
**Test examples:** 20
**Prompt tokens:** ~774

## Summary

| Mode | Correct | Accuracy |
|------|---------|----------|
| Vanilla (full prompt) | 1/20 | 5.00% |
| V1 (KG retrieval) | 0/20 | 0.00% |
| **Delta** | | **-5.00%** |

## Per-Class Breakdown

| Emotion | Count | Vanilla Acc | V1 Acc |
|---------|-------|------------|--------|
| admiration | 1 | 0.00% | 0.00% |
| annoyance | 4 | 0.00% | 0.00% |
| curiosity | 1 | 0.00% | 0.00% |
| desire | 1 | 0.00% | 0.00% |
| fear | 1 | 0.00% | 0.00% |
| gratitude | 1 | 0.00% | 0.00% |
| love | 2 | 50.00% | 0.00% |
| neutral | 6 | 0.00% | 0.00% |
| optimism | 1 | 0.00% | 0.00% |
| pride | 1 | 0.00% | 0.00% |
| remorse | 1 | 0.00% | 0.00% |

## Sample Predictions

| # | Comment | Gold | Vanilla | V1 |
|---|---------|------|---------|-----|
| 0 | They stole my joke, damn them! | annoyance | fear (N) | love (N) |
| 1 | She is during her week of taking sugar pills. Yea I do wish  | desire | sadness (N) | sadness (N) |
| 2 | Alllllllllmooooooooost got ittttttttt. | neutral | love (N) | happiness (N) |
| 3 | And no fall damage | neutral | fear (N) | grief (N) |
| 4 | Too easy. I’m selling at $18k on Jan 12, 2021 so I can be pi | annoyance | fear (N) | grief (N) |
| 5 | Is this a real thing? I'm a terrible stoner. | fear | disappointment (N) | desire (N) |
| 6 | Well I'm trying to improve, man  | optimism | surprise (N) | grief (N) |
| 7 | Also would like to point out to you that fighter is actually | neutral | fear (N) | desire (N) |
| 8 | Thanks!! | gratitude | love (N) |  (N) |
| 9 | Damn. I'm sorry. What misery. | remorse | fear (N) | grief (N) |
| 10 | Damn, sometimes I love people here.  | love | fear (N) | desire (N) |
| 11 | Street Samurai Koji and Ojiisan Koji are my personal favorit | love | love (Y) | sadness (N) |
| 12 | too damn often!! and i’m cute as hell! i’m mad!! | annoyance | fear (N) | love (N) |
| 13 | The thing to understand about [NAME] is that he's a complete | annoyance | fear (N) | the thing to understand about [name] is that he's a complete moron (N) |
| 14 | Holy no punctuation, [NAME]!  | neutral | surprise (N) | emotion (N) |
| 15 | That's nothing, before BSE we did horrible things with bone  | pride | fear (N) | grief (N) |
| 16 | Ours came today too :). We got 22 hbu? | neutral | love (N) | grief (N) |
| 17 | Shame ,your quite cute  | admiration | fear (N) | pride (N) |
| 18 | For unrelated reasons, school is another mess. But vaccine i | neutral | fear (N) | fear (N) |
| 19 | What is everybody obsession with trading away young players  | curiosity | fear (N) | realization (N) |

*Evaluation uses exact string match (lowercase, stripped) on first line of output.*