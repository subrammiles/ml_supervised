# What is imbalanced data?

One answer appears much more often than the other. The model can get a high accuracy by ignoring the rare one.

# Don't use accuracy. Use these:

| Measure | Question it answers |
|---|---|
| **Precision** | When the model raises an alarm, how often is it right? |
| **Recall** | Of all the real cases, how many did it find? |
| **F1** | One number that combines both |
| **PR-AUC** | How good is the model in general, over all thresholds? |

Precision and recall usually pull against each other. More alarms find more real cases, but also give more false alarms.

# Three ways to find more rare cases

1. **Class weights:** a mistake on a rare case counts more during training.
2. **Oversampling:** repeat the rare examples until both groups are the same size.
3. **Lower the threshold:** raise the alarm at 20% sure instead of 50%.

# Two important rules

1. Split into training and test data **before** oversampling. Otherwise copies of the same example end up in both, and the score looks too good.
2. Choose the threshold on separate validation data, not on the test data.
