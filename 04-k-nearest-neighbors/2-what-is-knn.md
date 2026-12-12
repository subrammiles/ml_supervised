# What is KNN?

To predict a new example:

1. Measure its distance to every known example.
2. Take the `k` nearest ones.
3. **Classification:** they vote. **Regression:** take their average.

`fit()` mostly just stores the examples. The work happens in `predict()`.

# Choosing k

| k | Result |
|---|---|
| Very small (1) | One strange neighbour can decide the answer (overfitting) |
| Very big | Far away examples get a vote too (underfitting) |

# When to use it

**Good for:** small datasets. It is easy to understand.
**Not good for:** big datasets, because it compares with every example. It also struggles with a lot of features.

**Always scale the features first.** Otherwise the feature with the biggest numbers decides everything.
