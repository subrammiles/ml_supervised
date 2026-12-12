# ridge_lasso.py

**Data:** 60 made-up examples with 40 features. Only features 0 to 4 really matter. The other 35 are noise. Half of the examples (30) are for training.

# 1. Plain vs. Ridge vs. Lasso

| Model | Train R² | Test R² | Features used |
|---|---|---|---|
| Plain linear | 1.000 | 0.545 | 40 |
| Ridge (alpha=10) | 0.943 | 0.563 | 40 |
| Lasso (alpha=0.2) | 0.962 | **0.691** | 15 |

Plain regression is perfect on the training data and poor on new data. It memorised. Lasso is best here because most features are useless, and Lasso can drop them.

# 2. Changing alpha in Lasso

| alpha | Features kept | Test R² |
|---|---|---|
| 0.01 | 28 | 0.736 |
| 0.1 | 21 | 0.717 |
| 0.3 | 13 | 0.664 |
| 1.0 | 5 | 0.344 |
| 3.0 | 1 | 0.126 |

# 3. Let the computer choose alpha

`LassoCV` tries many values using only the training data. It chose 0.025 and reached a test R² of 0.741.

It kept 26 features, not 5, because it looks for the best predictions and not the shortest list. But the 5 biggest weights were exactly the 5 real features.

# Try it yourself

With `alpha=1.0` Lasso keeps 5 features, the same number that really matter. Why is its score so low?

<details><summary>Answer</summary>

A strong penalty doesn't only remove features. It also makes the weights that stay much smaller than they should be, so the predictions are too weak.
</details>
