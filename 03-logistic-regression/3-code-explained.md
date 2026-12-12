# logistic_regression.py

**Data:** 200 made-up students.
**Features (X):** hours of study, hours of sleep.
**Label (y):** 1 = passed, 0 = failed.

# 1. What it learned

```
Test accuracy: 0.860
hours studied  coef=+0.70  -> each extra hour multiplies the odds by 2.01
hours slept    coef=+0.47  -> each extra hour multiplies the odds by 1.60
```

Both numbers are positive, so more study and more sleep both help.

**Odds** means the chance of passing compared with failing. Odds of 3 means 3 passes for every 1 fail. One more hour of study doubles the odds. It doesn't double the probability.

# 2. Predictions

| Study | Sleep | Chance of passing |
|---|---|---|
| 2 h | 6 h | 32% |
| 5 h | 7 h | 86% |
| 8 h | 8 h | 99% |

With 7 hours of sleep, a student needs about 2.4 hours of study for a 50% chance.

# 3. More than two categories

The same model also works for the 3 iris flowers, with 97.8% accuracy.

# 4. alpha: the penalty

| alpha | Accuracy |
|---|---|
| 100 | 0.822 (too simple) |
| 1 (default) | 0.978 |
| 0.01 | 1.000 |

A perfect score on only 45 test flowers can be luck. Don't choose settings from the test set like this in a real project. See `11-model-selection-and-tuning`.

Before scikit-learn 1.10 this setting was called `C`, where `C = 1 / alpha`. You will still see `C` in many tutorials.

# Try it yourself

What probability does the model give when the score is exactly 0, and what does that mean?

<details><summary>Answer</summary>

0.5. The model is completely unsure. This line between yes and no is called the decision boundary.
</details>
