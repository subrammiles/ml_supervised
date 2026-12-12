# spam_classifier.py

**Data:** 30 short made-up messages: 15 spam and 15 ham. 21 for training and 9 for testing.

# The main line

```python
nb = make_pipeline(CountVectorizer(), MultinomialNB(alpha=1.0))
```

`CountVectorizer` counts the words and `MultinomialNB` does the predicting. The pipeline does both steps, so you can give it plain text.

# 1. How good is it?

```
Naive Bayes test accuracy: 0.778
```

That is 7 of 9 messages right. It found all 4 spam messages, but also marked 2 of the 5 normal messages as spam.

With only 9 test messages, one message more or less changes the score by 11%. Don't trust this number too much. Real filters learn from thousands of messages.

# 2. Words that point to spam

now, win, free, cheap, buy, prize, urgent, won

Nobody gave it this list. It learned it from the examples.

# 3. New messages

| Message | Chance of spam |
|---|---|
| claim your free prize today | 0.99 |
| can we move the meeting to friday | 0.22 |
| cheap tickets click now | 0.99 |

# 4. Another way

TF-IDF with logistic regression is another common choice for text. TF-IDF gives less importance to words that appear in many messages. Here it gets the same score, 0.778.

# Try it yourself

Which mistake is worse for an email user: spam in the inbox, or a normal message in the spam folder? Which one does this filter make?

<details><summary>Answer</summary>

Usually the second, because you can miss something important. This filter makes exactly that mistake, with 2 of 5 normal messages. A real filter should only mark a message as spam when it is very sure.
</details>
