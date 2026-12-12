# What is logistic regression?

It predicts a **category**, and how likely it is. The name says "regression", but it is used for classification.

# How it works

1. Add up the features with weights, like linear regression. This gives a score.
2. Turn the score into a probability between 0 and 1 with the **sigmoid** function.
3. If the probability is 0.5 or more, answer yes. Otherwise no.

| Score | Probability |
|---|---|
| -5 | 0.007 |
| -1 | 0.269 |
| 0 | 0.500 |
| 1 | 0.731 |
| 5 | 0.993 |

# Linear vs. logistic

| | Linear regression | Logistic regression |
|---|---|---|
| Answer | Any number | A probability, then a category |
| Example | House price | Pass or fail |

# When to use it

**Good for:** a first try on any yes/no question, and when you must explain the result.
**Not good for:** groups that can't be separated by a straight line.
