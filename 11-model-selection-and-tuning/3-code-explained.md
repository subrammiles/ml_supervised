# compare_and_tune.py

**Data:** 569 tumours with 30 measurements. 455 for training and comparing, 114 kept for the final test.

# 1. Eight models, same data, same 5 parts

| Model | Accuracy | F1 |
|---|---|---|
| Baseline (most common answer) | 0.626 | 0.770 |
| **Logistic regression** | **0.974** | **0.979** |
| KNN | 0.963 | 0.971 |
| Naive Bayes | 0.943 | 0.955 |
| Decision tree | 0.914 | 0.931 |
| Random forest | 0.956 | 0.965 |
| Gradient boosting | 0.967 | 0.974 |
| **SVM** | **0.974** | **0.979** |

The program also prints the variation after `+/-`, about 0.01 to 0.02 for most models. The best models differ by no more than that, so there is no clear winner.

# 2. Tuning

| Model | F1 before | F1 after |
|---|---|---|
| Gradient boosting | 0.974 | 0.976 |
| Logistic regression | 0.979 | 0.986 |

# 3. Final check on the test set

| Model | Accuracy |
|---|---|
| Tuned gradient boosting | 0.965 |
| Tuned logistic regression | **0.974** |

On 114 tumours, this is a difference of only 1.

# What we learn

The simple model did as well as the complicated ones. When scores are this close, choose the one that is simpler and faster to train, and easier to explain.

# Try it yourself

The baseline knows nothing, but its F1 is 0.770. How is that possible?

<details><summary>Answer</summary>

It always answers "benign", and 62.6% of the tumours are benign. So it finds every benign case (recall 1.0) with a precision of 0.626, which gives F1 = 0.770. But it misses every cancer. This is why you need a baseline: 0.770 sounds good until you know that guessing gets the same.
</details>
