# Step 1: turn text into numbers

**Bag of words** counts how often each word appears. The order of the words is lost.

| Message | free | lunch | now | prize |
|---|---|---|---|---|
| "free prize now" | 1 | 0 | 1 | 1 |
| "free lunch now now" | 1 | 1 | 2 | 0 |

# Step 2: Naive Bayes

For each word, it learns how common the word is in spam and in normal messages (called "ham"). For a new message, it combines what all the words say and picks the more likely answer.

# Why "naive"?

It pretends that the words have nothing to do with each other. That isn't true: "credit" and "card" often come together. But it works surprisingly well anyway.

# When to use it

**Good for:** a fast first try on text, such as spam, topics or reviews. It can learn from few examples.
**Not good for:** meaning that depends on word order, such as "not good".
