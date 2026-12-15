# DAY 001 — Introduction to Deep Learning

**Level:** 1 — Foundations  
**Status:** Lesson material committed; learner practical and assessment pending.

## Learning objectives

By the end of this lesson, the learner should be able to:

- Explain intelligence as a broad scientific concept without treating one definition as universal.
- Distinguish Artificial Intelligence, Machine Learning, and Deep Learning.
- Describe a biological neuron at a high level and distinguish it from an artificial neuron.
- Explain input features, weights, bias, weighted sum, and a simple prediction rule.
- Run and modify the first Python numerical example.

## 1. Intelligence

Intelligence is studied across cognitive science, neuroscience, psychology, and AI. There is no single universally accepted definition. For this course, use the following working description:

> Intelligence concerns the capabilities of a system to acquire and use information, learn, solve problems, adapt, and act effectively in context.

Perception, learning, memory, reasoning, decision-making, and action are useful conceptual categories. They are not a claim that every intelligent system implements the same internal architecture.

## 2. Biological neurons

A biological neuron is a living cell. Dendrites receive many inputs, the soma integrates cellular activity, the axon carries electrical signals, and synapses participate in communication with other cells. Neural communication involves complex electrical, chemical, and cellular mechanisms.

Synaptic plasticity refers to activity- and experience-associated changes in synaptic efficacy. Biological learning is much richer than simply changing a single numerical weight.

Artificial neural networks are mathematical computational models inspired in part by nervous systems; they are not exact simulations or copies of the human brain.

## 3. AI, ML, and DL

- **Artificial Intelligence (AI):** a broad field concerned with systems performing tasks associated with intelligent behavior. It includes search, planning, rule-based systems, machine learning, and other approaches.
- **Machine Learning (ML):** methods that use data or interaction to improve task performance by learning patterns or policies.
- **Deep Learning (DL):** a family of ML methods based on neural networks with multiple layers that learn representations through parameter optimization.

The relationship is commonly summarized as DL ⊂ ML ⊂ AI, while remembering that AI includes many non-ML approaches.

## 4. Neural-network overview

A common feedforward network has:
- An input representation.
- One or more hidden layers that transform representations.
- An output layer that produces scores or predictions.

A layer computes numerical transformations. During training, an optimization procedure adjusts learnable parameters to reduce an objective measured on training examples. Generalization must be evaluated on data not used for fitting.

## 5. First mathematical building block

For two scalar inputs:

`z = w_1x_1 + w_2x_2 + b`

where:
- `x_1, x_2` are input features,
- `w_1, w_2` are weights,
- `b` is a bias,
- `z` is the pre-activation value.

A neuron may then apply an activation function `a = f(z)`. This simple equation is a starting abstraction; real networks use vector and tensor operations.

## 6. Practical

Run `practical_001.py` from this directory:

```bash
python practical_001.py
```

Expected output:

```text
House Size: 1000
Bedrooms: 2
Weighted Sum: 503.6
Prediction: High Value Category
```

This is **not a trained ML model**. The weights and decision threshold are manually specified. It demonstrates a weighted computation only.

## 7. Exercises

1. Change house size to 1500 and bedrooms to 3. Calculate the expected weighted sum by hand and compare it with the program.
2. Change each weight separately. Explain how the output changes.
3. Add a third feature and corresponding weight.
4. Explain the difference between a manually specified weight and a weight learned through training.
5. Explain why a high weighted sum does not automatically mean a house has a high market value; consider feature scales, units, training data, and model validation.

## 8. Research notebook prompt

**Question:** What does it mean for a computational model to learn a relationship from data?

Record:
- Hypothesis.
- Dataset or synthetic data used.
- Model equation.
- Parameters before and after training.
- Objective/loss.
- Experiment setup and results.
- Limitations and next question.

## 9. Resources

- [Deep Learning book — Goodfellow, Bengio, and Courville](https://www.deeplearningbook.org/)
- [Nature: Deep Learning review](https://www.nature.com/articles/nature14539)
- [PyTorch tutorials](https://pytorch.org/tutorials/)
- [NumPy quickstart](https://numpy.org/doc/stable/user/quickstart.html)
- [3Blue1Brown: Neural Networks](https://www.3blue1brown.com/topics/neural-networks)

Read selectively at this stage; mathematical derivations and implementation details will be developed in later lectures.

## Completion checklist

- [ ] Read the lesson.
- [ ] Run the Python practical.
- [ ] Complete all five exercises.
- [ ] Write the research notebook entry.
- [ ] Complete the DAY 001 assessment in the learning conversation.
