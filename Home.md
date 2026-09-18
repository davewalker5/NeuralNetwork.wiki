# Neural Network Exploration

Welcome to the Wiki for the **Neural Network Exploration** project.

This project is an investigation into how neural networks actually work, beginning with the smallest useful example — a single artificial neuron with one input — and gradually building towards a tiny GPT-style language model.

The objective is not to produce a powerful machine-learning system. It is to make the machinery visible.

Rather than starting with a framework that hides much of the underlying process, the project develops the ideas in small, inspectable stages so that weights, biases, activations, losses, gradients and parameter updates can be seen and understood directly.

## The central idea

Modern language models can appear enormously complicated, but many of their fundamental operations have surprisingly simple ancestors.

At the beginning of this project is a calculation as small as:

```text
input → weight → bias → activation → output
```

From there, the project progressively introduces:

```text
one input
    ↓
multiple inputs
    ↓
multiple neurons
    ↓
multiple layers
    ↓
backpropagation
    ↓
gradient descent
    ↓
embeddings and attention
    ↓
a tiny transformer
    ↓
next-token prediction
```

The intention is to preserve that connection throughout.

A transformer should ultimately feel like a continuation of the first neuron rather than an unrelated black box.

## What the project explores

The investigation is divided conceptually into six stages.

### 1. A single artificial neuron

Start with one input, one weight and one bias.

The aim is to make the basic neuron calculation tangible: how an input is scaled by a weight, shifted by a bias and passed through an activation function.

Simple examples make it possible to calculate the results by hand and compare them directly with the program.

### 2. Learning a weight and bias

The neuron is then allowed to learn from examples.

This introduces the fundamental training cycle:

```text
forward pass → calculate loss → calculate gradients → update parameters → repeat
```

The calculations are implemented explicitly so that training is something to inspect rather than simply something a library performs.

### 3. Multiple inputs and decision boundaries

Adding a second input turns the neuron's threshold into a geometric decision boundary.

This provides a visual way to explore what weights and biases actually do: the weights affect the orientation of the boundary while the bias moves its position.

### 4. A multilayer neural network

Individual neurons are combined into layers and then into a small network.

This introduces nonlinear problems such as XOR and provides the setting for implementing backpropagation through several layers.

Matrix operations begin to replace individual scalar calculations, but the underlying ideas remain the same.

### 5. Watching learning happen

Training should not be invisible.

The project therefore explores ways of observing:

* Loss during training
* Weights and biases
* Activations
* Gradients
* Decision boundaries
* Successful and unsuccessful learning

Deliberately poor configurations can also be useful experiments: for example, seeing what happens when a learning rate is unsuitable or gradients become extremely small.

### 6. A tiny GPT-style language model

The final stage applies the same learning ideas to a small transformer-based language model.

Text is converted into tokens, tokens into embeddings, and those representations are processed using causal self-attention and feed-forward layers.

The model produces probabilities for the next token and learns by reducing its next-token prediction loss.

Generation then becomes a visible cycle:

```text
predict → sample → append → repeat
```

The model is deliberately small enough to train and investigate locally.

## Guiding principles

The project follows a few principles throughout:

* **Start small.** Introduce one important idea at a time
* **Keep the machinery visible.** Important calculations should be inspectable
* **Prefer understanding over abstraction.** Framework convenience should not obscure the mathematics
* **Verify the mathematics.** Small examples should be capable of hand calculation and independent checking
* **Visualise learning.** Plots and diagnostic output should make changes in model behaviour observable
* **Keep it laptop-scale.** Large datasets, specialist infrastructure and enormous models are deliberately outside the scope
* **Preserve the progression.** Each stage should clearly connect to what came before it

## Technology

The foundational parts of the project use **Python** and **NumPy**, keeping forward propagation, loss calculations, gradients and parameter updates explicit.

**Matplotlib** can be used where visualisation helps explain learning.

For the transformer stage, **PyTorch** may be used to make tensor operations and automatic differentiation practical. Where it is introduced, the intention is to relate those facilities back to calculations already implemented manually in the earlier stages.

## What this project is not

This is not an attempt to create a production-quality neural network or compete with commercial language models.

It deliberately avoids:

* Large datasets
* Distributed or cloud training infrastructure
* Production model serving
* Hiding the foundational stages behind high-level training APIs
* Judging success primarily by the quality of generated text

A tiny language model producing distinctly imperfect prose can still be completely successful if its operation is understandable.

## Verification

A recurring theme of the project is that the computer's answer should not simply be trusted because it looks plausible.

Examples include:

* Calculating simple forward passes by hand
* Checking behaviour at threshold boundaries
* Comparing analytical gradients with numerical finite-difference approximations
* Checking tensor dimensions
* Confirming that training loss decreases
* Deliberately overfitting tiny datasets
* Saving and reloading model parameters and verifying repeatable behaviour

The aim is to develop confidence not only that something works, but **why** it works.

## The learning journey

The project ultimately aims to establish one continuous mental model:

> A neuron combines inputs using weights, adds a bias and applies a function. Multiple inputs create decision boundaries. Multiple neurons and layers form networks. Backpropagation determines how each parameter contributed to error, and gradient descent adjusts those parameters to reduce it. A transformer builds a specialised architecture from many of the same kinds of operations and trains its parameters using the same fundamental idea.

That connection — from a single weighted input to a language model — is the real purpose of the project.

## Wiki

The remainder of this Wiki records the concepts, experiments and observations encountered along that journey.

It is intended to complement the source code: not simply documenting **how to run the programs**, but recording **what they demonstrate and what was learned from building them**.
