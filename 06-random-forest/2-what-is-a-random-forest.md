# What is a random forest?

It trains many decision trees and lets them vote. For numbers, it takes the average.

# Why are the trees different?

If all trees were the same, voting would be useless. Two things make them different:

1. Each tree gets its own random selection of the examples.
2. At each question, it may only choose from a few random features.

Each tree makes different mistakes. When they vote, many of the mistakes cancel out.

# Words to know

| Word | Meaning |
|---|---|
| `n_estimators` | The number of trees |
| Out-of-bag (OOB) score | A free test: each tree is checked on the examples it didn't get |
| Feature importance | How much each feature helped |

# When to use it

**Good for:** data in tables. It works well with little tuning and needs no scaling.
**Not good for:** explaining one decision, because hundreds of trees voted. Large forests are also slower and bigger.
