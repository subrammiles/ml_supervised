# random_forest.py

**Data:** 569 tumours with 30 measurements each, from scikit-learn.
**Label (y):** malignant (cancer) or benign (not cancer).

# 1. One tree vs. a forest

| Model | Accuracy |
|---|---|
| Single tree | 0.917 |
| Random forest | **0.965** |

# 2. How many trees?

| Trees | Accuracy |
|---|---|
| 1 | 0.910 |
| 5 | 0.949 |
| 25 | 0.967 |
| 100 | 0.965 |
| 300 | 0.965 |

It improves quickly and then stays the same. More trees after that only cost time.

# 3. The free test (OOB)

The OOB score is 0.962 and the score on the separate test set is 0.944. They are close, so OOB gives a fair idea of the quality without a test set.

# 4. Which measurements matter?

The program measures this in two ways. Both put "worst perimeter" first. ("Worst" means the largest values found in the sample.)

The numbers of the second way (permutation) are very small, only about 0.008. Many measurements say nearly the same thing, such as radius, perimeter and area. If one is shuffled, the forest uses the others. So a low number can mean "replaceable", not "useless".

# Try it yourself

Why is there almost no gain from 25 to 300 trees?

<details><summary>Answer</summary>

After enough trees, the vote is already stable. Extra trees mostly agree with it. The mistakes that are left come from the data, not from having too few trees.
</details>
