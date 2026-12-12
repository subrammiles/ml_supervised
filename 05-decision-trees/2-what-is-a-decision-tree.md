# What is a decision tree?

It is a set of yes/no questions learned from the examples. You follow the answers from the top until you reach a result.

# How does it choose a question?

It tries many questions and keeps the one that separates the groups best. To measure this it uses **Gini impurity**, which says how mixed a group is:

| Group | Gini |
|---|---|
| A, A, A, A | 0.0 (pure) |
| A, A, A, B | 0.375 |
| A, A, B, B | 0.5 (fully mixed) |

Lower is better. The tree looks for questions that make purer groups.

# Depth

Depth is how many questions it can ask in a row.

| Depth | Result |
|---|---|
| Too small | Too simple, misses the pattern (underfitting) |
| Too big | Memorises the examples, including mistakes (overfitting) |

# When to use it

**Good for:** explaining decisions. It doesn't need scaling.
**Not good for:** best accuracy. A single tree overfits easily. Many trees together do better: see `06-random-forest` and `07-gradient-boosting`.
