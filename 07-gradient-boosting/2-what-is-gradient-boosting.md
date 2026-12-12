# What is gradient boosting?

It trains small trees **one after another**. Each new tree learns the mistakes that are left.

```
1. Start with a simple guess (the average)
2. Calculate the mistakes
3. Train a small tree to predict the mistakes
4. Add a small part of that tree to the guess
5. Repeat from step 2
```

# Random forest vs. boosting

| | Random forest | Gradient boosting |
|---|---|---|
| Trees are trained | Separately | One after another |
| Size of each tree | Large | Small |
| Too many trees | No harm, just slower | Can overfit |

# Words to know

| Word | Meaning |
|---|---|
| Learning rate | How big a part of each new tree is added. Smaller is more careful, but needs more trees |
| Early stopping | Stop when the score on held-back data no longer improves |

# When to use it

**Good for:** data in tables. It is often one of the most accurate choices. XGBoost, LightGBM and CatBoost are popular versions.
**Not good for:** very small datasets, or when the model must be easy to explain.
