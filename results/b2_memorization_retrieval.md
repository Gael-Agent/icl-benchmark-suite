# B2 — One-Shot Memorization and Retrieval

**Model:** EleutherAI/pythia-1.4b
**Facts stored:** 100
**Total time:** 383.9s

## Metrics

| Metric | Embedding | BM25 (Jaccard) | Random |
|--------|-----------|----------------|--------|
| Hit@1 | **0.2000** | 0.4200 | 0.0100 |
| Hit@3 | **0.3500** | 0.5400 | 0.0300 |
| MRR   | **0.2667** | 0.5052 | 0.0519 |

**Avg retrieval latency:** 1.164 ms

## Interpretation

- **Hit@1**: fraction of queries where the correct fact is the top result.
- **Hit@3**: fraction of queries where the correct fact appears in the top 3.
- **MRR**: Mean Reciprocal Rank — average of 1/rank for the correct fact.
- **BM25 baseline**: Jaccard token overlap between question and stored fact texts.
- **Random baseline**: expected values for uniform random retrieval over 100 facts.

## Per-Entity Breakdown

| # | Subject | Rank | Hit@1 | RR | Latency (ms) |
|---|---------|------|-------|----|--------------|
| 1 | Princess Cristina of Bourbon-Two Sicilie | 1 | Y | 1.0000 | 70.741 |
| 2 | The Supplement | miss | N | 0.0000 | 3.670 |
| 3 | The Supplement | miss | N | 0.0000 | 0.258 |
| 4 | The Supplement | miss | N | 0.0000 | 0.316 |
| 5 | Brunei Barracudas | 1 | Y | 1.0000 | 0.471 |
| 6 | The Wyvern's Spur | 2 | N | 0.5000 | 0.281 |
| 7 | Louis Kasekende | miss | N | 0.0000 | 1.646 |
| 8 | The Wake | miss | N | 0.0000 | 0.567 |
| 9 | Me Agtsom | 2 | N | 0.5000 | 0.419 |
| 10 | Heart | miss | N | 0.0000 | 0.379 |
| 11 | The Mountain | miss | N | 0.0000 | 1.566 |
| 12 | The Heroes | miss | N | 0.0000 | 0.385 |
| 13 | The Best Man | miss | N | 0.0000 | 0.263 |
| 14 | The Knitting | miss | N | 0.0000 | 0.404 |
| 15 | Songs | miss | N | 0.0000 | 0.530 |
| 16 | Way Out | miss | N | 0.0000 | 0.527 |
| 17 | Desire | miss | N | 0.0000 | 0.383 |
| 18 | Heart | miss | N | 0.0000 | 0.330 |
| 19 | Peter Bircumshaw | 1 | Y | 1.0000 | 1.081 |
| 20 | Sketches New and Old | 2 | N | 0.5000 | 0.318 |
| 21 | Easter | miss | N | 0.0000 | 0.383 |
| 22 | Point of View | 1 | Y | 1.0000 | 0.314 |
| 23 | Decision | 1 | Y | 1.0000 | 0.232 |
| 24 | After | 3 | N | 0.3333 | 0.221 |
| 25 | Filming The Trial | miss | N | 0.0000 | 0.269 |
| 26 | Haircut | miss | N | 0.0000 | 0.479 |
| 27 | Jam Session | miss | N | 0.0000 | 0.280 |
| 28 | La Silvia | 1 | Y | 1.0000 | 0.335 |
| 29 | That's What Love Is Made Of | 3 | N | 0.3333 | 2.038 |
| 30 | Rowan and the Travellers | 2 | N | 0.5000 | 0.258 |
| 31 | Point of View | miss | N | 0.0000 | 0.340 |
| 32 | Shion | miss | N | 0.0000 | 0.328 |
| 33 | Muhammad Ibn Abi'l-Saj | 1 | Y | 1.0000 | 1.616 |
| 34 | Free Love | miss | N | 0.0000 | 0.350 |
| 35 | Højby | miss | N | 0.0000 | 0.279 |
| 36 | Yellow Cargo | miss | N | 0.0000 | 0.239 |
| 37 | All I Can Do | 1 | Y | 1.0000 | 0.547 |
| 38 | Get You | miss | N | 0.0000 | 0.334 |
| 39 | Gord Gallant | 1 | Y | 1.0000 | 0.271 |
| 40 | Home Free! | miss | N | 0.0000 | 0.248 |
| 41 | The Boat | miss | N | 0.0000 | 0.509 |
| 42 | K. | miss | N | 0.0000 | 0.402 |
| 43 | Martyn Liadov | 1 | Y | 1.0000 | 0.437 |
| 44 | Dick Arndt | 1 | Y | 1.0000 | 0.336 |
| 45 | Giancarlo Santi | 1 | Y | 1.0000 | 0.423 |
| 46 | Tomato | miss | N | 0.0000 | 0.385 |
| 47 | Bro | 1 | Y | 1.0000 | 0.386 |
| 48 | In the Mouth of the Whale | miss | N | 0.0000 | 0.326 |
| 49 | Balendukht | 2 | N | 0.5000 | 0.266 |
| 50 | Us Two | miss | N | 0.0000 | 0.312 |
| 51 | Cousin Bobby | miss | N | 0.0000 | 0.275 |
| 52 | Swamp Woman | miss | N | 0.0000 | 0.512 |
| 53 | Pan | miss | N | 0.0000 | 0.231 |
| 54 | Investment | miss | N | 0.0000 | 0.229 |
| 55 | Adam Bennett | 1 | Y | 1.0000 | 0.232 |
| 56 | Thiago Quirino | miss | N | 0.0000 | 0.417 |
| 57 | Lost | miss | N | 0.0000 | 0.183 |
| 58 | Match | 2 | N | 0.5000 | 0.318 |
| 59 | Jewel | miss | N | 0.0000 | 0.346 |
| 60 | Checkers | miss | N | 0.0000 | 0.303 |
| 61 | Naathan Phan | 2 | N | 0.5000 | 0.327 |
| 62 | Petru Stoianov | miss | N | 0.0000 | 0.384 |
| 63 | Huo Liang | 1 | Y | 1.0000 | 0.921 |
| 64 | Relax | 2 | N | 0.5000 | 0.317 |
| 65 | Anse | 2 | N | 0.5000 | 0.411 |
| 66 | Mas | 3 | N | 0.3333 | 0.426 |
| 67 | Hudson | miss | N | 0.0000 | 0.328 |
| 68 | The Old Lady | miss | N | 0.0000 | 0.407 |
| 69 | In Old Cheyenne | miss | N | 0.0000 | 0.334 |
| 70 | Home | miss | N | 0.0000 | 0.507 |
| 71 | Moneygall GAA | miss | N | 0.0000 | 0.302 |
| 72 | Tough, Tough Toys for Tough, Tough Boys | 2 | N | 0.5000 | 0.380 |
| 73 | Richard Faith | miss | N | 0.0000 | 0.351 |
| 74 | Sly | miss | N | 0.0000 | 0.323 |
| 75 | Howard University Jazz Ensemble | 1 | Y | 1.0000 | 0.576 |
| 76 | Arizona Theatre Company | 1 | Y | 1.0000 | 0.310 |
| 77 | The Railroad | miss | N | 0.0000 | 0.286 |
| 78 | The Tunnel | miss | N | 0.0000 | 0.429 |
| 79 | Colony | miss | N | 0.0000 | 0.393 |
| 80 | Manon | 1 | Y | 1.0000 | 0.331 |
| 81 | Georg Baumann | 1 | Y | 1.0000 | 0.431 |
| 82 | Madman at War | miss | N | 0.0000 | 0.605 |
| 83 | Grounds for Marriage | miss | N | 0.0000 | 0.354 |
| 84 | Not a Pretty Picture | miss | N | 0.0000 | 0.348 |
| 85 | The Little Ones | miss | N | 0.0000 | 0.376 |
| 86 | Love Letter | miss | N | 0.0000 | 0.538 |
| 87 | The Canadian | miss | N | 0.0000 | 0.357 |
| 88 | Five Days | miss | N | 0.0000 | 0.409 |
| 89 | Train d'enfer | miss | N | 0.0000 | 0.319 |
| 90 | The Tough | miss | N | 0.0000 | 0.376 |
| 91 | Like It Was | miss | N | 0.0000 | 0.470 |
| 92 | Like It Was | miss | N | 0.0000 | 0.340 |
| 93 | Mo Hamdaoui | miss | N | 0.0000 | 0.228 |
| 94 | The House | miss | N | 0.0000 | 0.410 |
| 95 | The Game | miss | N | 0.0000 | 0.216 |
| 96 | Sucha County | 3 | N | 0.3333 | 0.361 |
| 97 | Leslie Douglas Jackson | 3 | N | 0.3333 | 0.330 |
| 98 | Gintautas Umaras | miss | N | 0.0000 | 0.507 |
| 99 | Johnny | 1 | Y | 1.0000 | 0.299 |
| 100 | Here Is Always Somewhere Else | miss | N | 0.0000 | 0.324 |

## Summary Statistics

- Entities with correct fact in top-3: 35 / 100
- Entities with no match in top-3: 65 / 100
- Median rank (when found): 1.0
- Mean rank (when found): 1.57

---

*B2 tests pure one-shot memorization via hidden-state embeddings. No LoRA training is involved — facts are stored and retrieved purely through embedding similarity in the FAISS index.*