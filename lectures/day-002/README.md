# DAY 002 — History and Evolution of Deep Learning

**Level:** 1 — Foundations  
**Status:** Lesson content prepared; learner practical and assessment pending.

## Learning objectives

By the end of this lesson, the learner should be able to:
1. Explain why McCulloch–Pitts neurons were important and why they were not modern trainable networks.
2. Derive the perceptron prediction and learning rule.
3. Explain why a single linear perceptron cannot solve XOR.
4. Describe the roles of multilayer networks, backpropagation, data, compute, CNNs, GPUs and Transformers in the evolution of deep learning.
5. Distinguish historical milestones from simplified popular narratives.

## 1. From biological abstraction to mathematical neuron

Biological neurons communicate through electrochemical processes. An artificial neuron is a mathematical abstraction, not a faithful biological replica. A simple artificial neuron computes:

\[
z=\sum_{i=1}^{n}w_ix_i+b,\qquad a=f(z)
\]

Inputs are multiplied by weights, combined with a bias, and passed through an activation function.

## 2. McCulloch–Pitts model (1943)

Warren McCulloch and Walter Pitts published *A Logical Calculus of the Ideas Immanent in Nervous Activity* in 1943. Their idealized threshold units showed how networks of simplified neuron-like units could implement logical relations. The classic binary threshold form is:

\[
y=\begin{cases}1,&\sum_i w_ix_i\geq\theta\\0,&\text{otherwise.}\end{cases}
\]

This was a theoretical model of neural computation, not a modern gradient-trained model.

## 3. Rosenblatt's perceptron (1957–1958)

Frank Rosenblatt developed the perceptron in the late 1950s. For binary classification:

\[
z=\mathbf w^T\mathbf x+b,\quad \hat y=\begin{cases}1,&z\geq0\\0,&z<0.\end{cases}
\]

With target \(y\), prediction \(\hat y\), and learning rate \(\eta\):

\[
e=y-\hat y,\quad w_i\leftarrow w_i+\eta e x_i,\quad b\leftarrow b+\eta e.
\]

The perceptron convergence result applies when the training data are linearly separable (under the standard assumptions). It does not mean every dataset can be learned by one perceptron.

### Worked example

Let \(x=(1,1)\), \(w=(0.2,0.3)\), and \(b=-0.6\). Then \(z=-0.1\), so the prediction is 0. If the target is 1 and \(\eta=0.1\), then the updated parameters are \(w=(0.3,0.4)\) and \(b=-0.5\).

## 4. Why XOR matters

XOR has targets 0 for (0,0) and (1,1), and 1 for (0,1) and (1,0). No single straight line can separate the positive points from the negative points. Therefore a single linear threshold unit cannot represent XOR.

A network with a hidden layer and nonlinear activation can represent XOR. The key lesson is not simply “add more neurons”: depth without suitable nonlinearities remains equivalent to a linear transformation.

## 5. Minsky and Papert (1969): limitations and interpretation

Marvin Minsky and Seymour Papert's book *Perceptrons* analyzed important limitations of perceptron models, including the inability of single-layer perceptrons to represent certain functions such as parity/XOR. It is misleading to say that this book alone “ended neural networks.” Research continued in several communities; funding, compute, data, expectations and technical limitations all influenced the periods of reduced enthusiasm often called AI winters.

## 6. Multilayer networks and backpropagation

A multilayer network composes transformations:

\[
\mathbf h^{(1)}=f(W^{(1)}\mathbf x+\mathbf b^{(1)}),\qquad
\hat{\mathbf y}=g(W^{(2)}\mathbf h^{(1)}+\mathbf b^{(2)}).
\]

The chain rule lets us compute how a loss changes with each parameter. Backpropagation efficiently applies the chain rule through the computational graph. Rumelhart, Hinton and Williams' 1986 Nature paper helped popularize learning internal representations by propagating errors backward through multilayer networks. Backpropagation itself has earlier mathematical and historical roots; 1986 was a major revival and demonstration, not its first-ever appearance.

## 7. From specialized networks to modern deep learning

- **1980s–1990s:** convolutional ideas and practical neural systems developed; LeCun and colleagues demonstrated convolutional networks for handwritten digit recognition.
- **2006 onward:** renewed work on deep architectures and layer-wise pretraining helped revive interest in deeper networks.
- **2012:** AlexNet demonstrated a major ImageNet breakthrough using a deep CNN, large labelled data, GPUs, ReLU and regularization techniques.
- **2014–2016:** deeper CNNs, residual connections, sequence models and deep reinforcement learning expanded capabilities.
- **2017:** *Attention Is All You Need* introduced the Transformer architecture, based on attention rather than recurrence or convolution for its core sequence-transduction design.
- **2020s:** large-scale self-supervised pretraining, foundation models, multimodal systems, diffusion models and tool-using AI systems became major research and engineering areas.

No single milestone explains modern deep learning. Progress depended on algorithms, datasets, hardware, software frameworks, benchmarks and research communities.

## 8. The three interacting enablers

1. **Algorithms:** better architectures, optimization, initialization, normalization and regularization.
2. **Data:** larger and more diverse datasets, improved curation and self-supervised objectives.
3. **Compute and systems:** GPUs/accelerators, parallelism, distributed training, compilers and optimized numerical libraries.

These are coupled. More compute alone does not guarantee useful learning; data quality, objective design and evaluation matter.

## 9. Google / Google DeepMind connection

Google Research's 2017 Transformer paper is a direct milestone in this history. Google DeepMind also combined deep learning with reinforcement learning in systems such as DQN and AlphaGo. Study the original papers and official research descriptions rather than relying only on popular summaries.

## 10. Practical — implement a perceptron

The canonical learner code is in `practicals/day-002/perceptron_xor.py`; use the practical folder for all hands-on coding.

Run from the repository root:

```bash
python practicals/day-002/perceptron_xor.py
```

The script trains a single perceptron on AND (a linearly separable task), then demonstrates that the same single-layer model does not solve XOR. It uses only Python standard-library arithmetic; no ML framework is used.

## 11. Research notebook prompts

Record:
- Why is a biological neuron not equivalent to an artificial neuron?
- What assumptions are required for perceptron convergence?
- Why does XOR defeat a single linear decision boundary?
- What changed between a threshold network and a trainable multilayer network?
- Which contributed more to the 2012 deep-learning breakthrough: algorithm, data, or compute? Defend the answer with evidence, not a single-factor claim.

## 12. Assessment

1. Define a McCulloch–Pitts neuron.
2. Write the perceptron update equations.
3. Explain linear separability in your own words.
4. Explain why XOR cannot be represented by one linear threshold unit.
5. Explain backpropagation in one paragraph.
6. Name two reasons the 2012 AlexNet result mattered.
7. What is the key architectural idea in the 2017 Transformer paper?

## References and learning resources

- McCulloch & Pitts (1943), *A Logical Calculus of the Ideas Immanent in Nervous Activity*: https://doi.org/10.1007/BF02478259
- Rosenblatt (1958), *The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain*: https://doi.org/10.1037/h0042519
- Minsky & Papert (1969), *Perceptrons*: https://mitpress.mit.edu/9780262630221/perceptrons/
- Rumelhart, Hinton & Williams (1986), *Learning representations by back-propagating errors*: https://doi.org/10.1038/323533a0
- LeCun et al. (1998), *Gradient-Based Learning Applied to Document Recognition*: https://doi.org/10.1109/5.726791
- Krizhevsky, Sutskever & Hinton (2012), *ImageNet Classification with Deep Convolutional Neural Networks*: https://doi.org/10.1145/3065386
- Vaswani et al. (2017), *Attention Is All You Need*: https://research.google/pubs/attention-is-all-you-need/
- Google DeepMind — About and research history: https://deepmind.google/about/
- PyTorch tutorials (for later implementation): https://pytorch.org/tutorials/
- 3Blue1Brown neural-network series: https://www.3blue1brown.com/topics/neural-networks

**Integrity note:** the historical script is a teaching demonstration, not a reproduction of any paper's complete experimental setup.
