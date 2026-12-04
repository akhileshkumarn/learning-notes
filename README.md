# learning-notes

My learning notes, built from first principles.

Each topic starts from the smallest piece I already understand and is built up one step at a time.
No idea is used before it has been derived or checked.

## How the notes are written

1. **Start small.** A tiny example with a few numbers comes before any general rule.
2. **Work it out by hand.** Every number is computed step by step before it's trusted.
3. **Check, don't assume.** A pattern seen in a few examples gets a proof; a claim about speed or memory gets a measurement.
4. **Learn from mistakes.** When I misunderstand an idea, I work out why and correct it.
5. **Then write code.** Code rebuilds the hand-worked examples, so its output can be checked against them.

## A work in progress

These notes are written **while** I'm learning, not after. Expect them to change: when I understand something
better later, I go back and correct or rewrite the earlier note. An older note can be less accurate than a newer one.

## File structure

```
learning-notes/
├── README.md
├── notes/        numbered notes, NN-topic.md, in the order I wrote them
├── revision/     quizzes to answer from memory, with worked answers
└── code/         small scripts that rebuild the examples from the notes
```

| Folder | What's inside |
|---|---|
| [`notes/`](notes/) | The main notes. Each is numbered in the order I wrote it and builds on the ones before it. |
| [`revision/`](revision/) | Quizzes to answer from memory, with worked answers |
| [`code/`](code/) | Small scripts that rebuild the examples from the notes. Run them from the repo root, e.g. `python3 code/01-….py` |
