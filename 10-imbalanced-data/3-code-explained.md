# imbalanced_classes.py

**Data:** 10,000 made-up cases. 3% are the rare kind. 3,000 cases are for testing, and 90 of them are rare.

# Results

| Method | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|
| Plain model | **0.63** | 0.59 | 0.61 | 0.58 |
| Class weights | 0.45 | **0.98** | 0.62 | 0.58 |
| Oversampling | 0.45 | 0.97 | 0.62 | 0.58 |
| Threshold 0.2 | 0.56 | 0.87 | **0.68** | 0.58 |

# What does it mean?

**Plain model:** finds about 59 of every 100 real cases. It misses the other 41.
**Class weights and oversampling:** find almost all of them, but more than half of the alarms are false.
**Lower threshold:** in between. It needs no new training.

# PR-AUC is always 0.58

None of the methods made the model better at telling the two kinds apart. They only changed how easily it raises the alarm. To improve PR-AUC, you need better features, more data or a different model.

# Which one is best?

It depends on the cost of each mistake:

| Situation | You want |
|---|---|
| Missing a case is very bad (a disease) | High recall |
| False alarms are very bad (blocking a customer's card) | High precision |

# Try it yourself

A model always answers "not rare" for these 3,000 cases. What are its accuracy and its recall?

<details><summary>Answer</summary>

Accuracy is 2,910 / 3,000 = 97%. Recall is 0, because it finds none of the 90 rare cases.
</details>
