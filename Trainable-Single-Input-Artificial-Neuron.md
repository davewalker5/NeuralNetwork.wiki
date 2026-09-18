# Trainable Single Input Artificial Neuron

## Overview

This implements a small artificial neuron and allows it to learn a weight and bias from labelled examples, then use the learned values to classify new inputs.

It builds on the [fixed single-input neuron](Single%20Neuron.md). There is still one input, one weight and one bias, but the step activation is replaced with **sigmoid**, and a loss function and gradient-descent loop provide learning.

---

## Training

### Workflow

<img src="https://github.com/davewalker5/NeuralNetwork/blob/main/diagrams/epoch-workflow.png" width="100%">

Training adjusts the neuron's **weight** and **bias** so that its predictions become closer to the expected answers. The diagram shows how the examples, predictions and parameter updates flow through this process.

An **epoch** is one complete pass through the training examples. Here, the neuron processes all examples together as a **batch**, then updates its weight and bias once per epoch.

#### 1. Read the examples

Each training example provides an **input**, `x`, and a **target**, `t`. The input is the value given to the neuron; the target is the answer we want it to produce.

The examples are read before training begins and reused in each epoch.

#### 2. Calculate logits and predictions

The neuron combines each input with its current **weight**, `w`, and **bias**, `b`, to produce a **logit**, `z`.

The weight controls how strongly the input affects the result. The bias shifts the result independently of the input.

The logit is the neuron's raw score. An **activation function** converts that score into a **prediction**, `p`, which can be compared with the target. This step produces a logit and a prediction for every example in the batch.

#### 3. Calculate loss and gradients

The batch evaluation calculates a loss for each example and their **mean loss**, `L`. It also uses the inputs, predictions and targets to calculate the **weight gradient**, `dw`, and **bias gradient**, `db`.

A gradient describes how the **loss** — a measure of how far the predictions are from the targets — would change if a parameter changed slightly. These gradients guide the adjustments to the weight and bias.

#### 4. Calculate the new weight and bias

The neuron uses the gradients and the **learning rate** to calculate a **new weight**, `wn`, and **new bias**, `bn`.

The learning rate controls the size of each adjustment. The updates move the parameters in the direction indicated to reduce the loss.

At this point, the new values have been calculated but have not yet replaced the current weight and bias.

#### 5. Record the update

The program retains a `TrainingStep` containing the current neuron, full batch evaluation, learning rate and newly calculated neuron.

The recorded mean loss summarises the prediction errors across all examples. It uses the current parameters, before the new weight and bias are applied.

After training finishes, the demonstration prints the first record and every 200th record as checkpoints. Selecting which records to print does not change the calculations performed during training.

#### 6. Apply the new weight and bias

The training loop uses the newly created neuron for the next evaluation. Neuron objects are immutable; the initial neuron supplied by the caller is unchanged.

If more epochs remain, training returns to the prediction step. The same examples are processed again, this time using the updated parameters.

#### 7. Recalculate the final predictions and loss

After the last update, the neuron calculates the predictions and loss once more using its final weight and bias.

This final calculation ensures that the reported results describe the trained neuron after its last parameter update.

---

## Trainable Neuron Deep-Dive

### Input, Weight, Bias and Pre-Activation

These retain their roles from the [single-input artificial neuron](Single%20Neuron.md).

For an input _x_, the neuron calculates the pre-activation value, or _logit_ as follows:

$$
z = wx + b
$$

The weight _w_ scales the input, and the bias _b_ shifts the result.

The difference between this implementation and the non-trainable neuron lies in how the weight and bias are chosen.

The non-trainable neuron uses values supplied by the caller throughout the demonstration. The demonstration starts with zero values and calculates updated values from the training examples. Callers can also supply other initial parameters.

### Target, Probability and Class

In contrast to the non-trainable neuron, the sigmoid neuron in this implementation outputs a _probability_ between 0.0 and 1.0 that is then turned into **on (1) or off (0)** using a threshold, set to 0.5 in this example.

Each training input has a _target label_ which is the desired output state, _t_, and must be either zero or one in this example. The neuron's prediction, _p_, is a probability of _class_ one.

| Term            | Meaning                                                                          |
| --------------- | -------------------------------------------------------------------------------- |
| Class           | One of the possible categories — off(0) or on(1)                                 |
| Target label, t | The correct class supplied with a training example                               |
| Prediction, p   | The neuron’s output between 0 and 1, interpreted as the probability of class one |
| Predicted class | The on/off decision obtained by checking whether `p > 0.5`                       |

For example, using the rounded predictions after the default 2,000 updates:

| Input | Target label      | Neuron’s prediction | Predicted class |
| ----- | ----------------- | ------------------- | --------------- |
| 4     | 1 — should be on  | 0.94                | 1 — on          |
| 2     | 0 — should be off | 0.12                | 0 — off         |

### Sigmoid Activation

The method used by the trainable neuron to guide updates to the weight and bias during training is called _gradient descent_ and, as the name suggests, it uses derivatives of the loss with respect to the weight and bias. The sigmoid’s derivative, the rate of change of _p_ with _z_, contributes to those gradients.

The step function used in the non-trainable neuron is either on or off, has zero derivative away from its threshold and is not differentiable at the threshold, so it is not suitable.

In contrast, the sigmoid activation function converts the _logit_ into a probability that changes smoothly as _z_ changes. For example:

| Pre-activation _z_ | Approximate probability _p_ |
| -----------------: | --------------------------: |
|                 -2 |                      0.1192 |
|                  0 |                      0.5000 |
|                  2 |                      0.8808 |

The sigmoid activation function is defined as:

$$
p = \sigma(z) = \frac{1}{1+e^{-z}}
$$

And its derivative with respect to _z_ is:

$$
\frac{dp}{dz}=p(1-p)
$$

This gives _gradient descent_ a usable signal.

### Loss: How Good Was the Prediction?

_Binary cross-entropy_ is the method used to measure how well a predicted probability matches a correct yes/no answer.

It produces a _loss_, with a smaller value indicating a better prediction.

In plain language, it asks the question ...

> “How much probability did the neuron give to the correct answer?”

... and penalises it when that probability is low.

The loss function defines what training aims to minimise. Its derivatives determine the gradients used to update the weight and bias.

In this implementation, the gradients can be calculated directly without first calculating the numerical loss.

The implementation calculates the loss and gradients together in every batch evaluation. The numerical loss is retained for inspection and reporting; the parameter updates use the gradients directly.

#### 1. Score the Probability Given to the Correct Answer

The neuron predicts _p_, the probability of class one (“on”).

- If the correct label is _1_, the probability assigned to the correct answer is _p_
- If the correct label is _0_, the probability assigned to the correct answer is _1 − p_

For example:

| Prediction p | Correct label | Probability Assigned to the Correct Answer |
| -----------: | ------------: | -----------------------------------------: |
|          0.9 |        1 — on |                                        0.9 |
|          0.9 |       0 — off |                                        0.1 |
|          0.2 |       0 — off |                                        0.8 |

That last column should be as close to **1** as possible.

#### 2. Turn the Probability Into a Loss

Binary cross-entropy uses:

$$
\text{loss} = -\ln(\text{probability assigned to the correct answer})
$$

Besides strongly penalising confidently wrong predictions, logarithms give a useful way to combine probabilities across examples.

- We want the model to assign high probabilities to all the correct labels
- Multiplying those probabilities expresses that objective
- Taking logarithms turns the product into a sum
- The minus sign turns _maximise the probability_ into _minimise the loss_

The natural logarithm is the conventional choice for binary cross-entropy and gives the loss derivative used below.

The effect is:

| Probability assigned to the correct answer |  Loss |
| -----------------------------------------: | ----: |
|                                   **0.99** | 0.010 |
|                                       0.90 | 0.105 |
|                                   **0.50** | 0.693 |
|                                       0.10 | 2.303 |
|                                       0.01 | 4.605 |

Notice the behaviour:

| Result  | Confidence | Loss     |
| ------- | ---------- | -------- |
| Correct | Confident  | Small    |
| -       | Uncertain  | Moderate |
| Wrong   | Confident  | Large    |

This is more informative than simply counting correct classifications.

If the target is one, predictions of **0.51** and **0.99** both classify it correctly, but the loss distinguishes them.

#### 3. Combine both Possible Labels Into One Formula

$$
\ell = -t\ln(p) - (1-t)\ln(1-p)
$$

The first term handles the case where the label is 1.0 and the second where it is 0.0. In practice since _t_ is always either _0_ or _1_, one term always drops out:

When the target is 1:

$$
\ell = -\ln(p)
$$

When the target is 0:

$$
\ell = -\ln(1-p)
$$

This is the calculation for a single example. The implementation averages it across all the training examples, i.e. the whole _batch_:

$$
L = \frac{1}{n}\sum_{i=1}^{n}\ell_i
$$

This mean loss is the objective the training loop attempts to minimise by adjusting the weight and bias.

#### 4. How Loss Guides the Updates

The updates use the _gradients_ of the mean loss, rather than the numerical loss itself. A gradient describes how the loss would change if a parameter changed slightly.

For sigmoid activation combined with binary cross-entropy, the derivative of a single example's loss with respect to its logit simplifies to:

$$
\frac{\partial \ell}{\partial z} = p-t
$$

Using this result, the gradients for the weight and bias across the whole batch are:

$$
dw = \frac{1}{n}\sum_{i=1}^{n}(p_i-t_i)x_i
$$

$$
db = \frac{1}{n}\sum_{i=1}^{n}(p_i-t_i)
$$

Here, _n_ is the number of training examples, and _i_ identifies each example. The weight gradient uses the inputs as well as the predictions and targets; the bias gradient uses just the predictions and targets.

The program calculates these gradients directly in every batch evaluation, alongside the numerical loss. `train()` evaluates the initial state and each updated state, giving `epochs + 1` batch evaluations. Each update uses the preceding evaluation, and the last evaluation becomes the final report.

These gradient formulas follow from the choice of sigmoid activation and binary cross-entropy. Choosing a different activation or loss function can change the formulas. The derivation can be considered separately from the calculation of the reported loss.

### Learning Rate and Parameter Updates

The **learning rate**, _η_, controls how far the weight and bias move in response to their gradients:

$$
w_{\text{next}} = w - \eta\frac{\partial L}{\partial w}
$$

$$
b_{\text{next}} = b - \eta\frac{\partial L}{\partial b}
$$

For either parameter, a negative gradient increases its value; a positive gradient decreases it. A zero gradient leaves it unchanged.

A small learning rate can make progress slow. A large one can overshoot and increase the loss.

Both gradients are calculated across the whole batch using the same current weight and bias. The program then creates an updated neuron with both new parameters calculated from that evaluation. This is a **full-batch gradient-descent update**: the parameters change once per epoch, rather than after each individual example.

### Interpreting the Learned Threshold

When the weight is non-zero, the input where the prediction reaches 0.5 is:

$$
x=-\frac{b}{w}
$$

This is the **decision boundary**. With a positive weight, inputs above it predict class 1; with a negative weight, inputs below it predict class 1. At exactly 0.5, the program chooses class 0.

The training data requires a boundary that separates inputs labelled zero from those labelled one, but does not determine a unique boundary. Its position can change as training continues.

With zero weight, the prediction depends only on the bias, so there is no input-dependent decision boundary.

### Worked Example: One Training Update

For this example, take two input/target pairs from the program’s training data:

| Input, x | Target, t |
| -------: | --------: |
|        2 |   0 — off |
|        4 |    1 — on |

Treat these as a small batch, so _n = 2_. The actual program trains on all six examples, so its updates differ from those calculated here.

Start with the program’s initial settings: weight _w = 0_, bias _b = 0_, and learning rate _η = 0.1_.

#### 1. Calculate the Logits and Predictions

Using the equation from **Input, Weight, Bias and Pre-Activation**:

$$
z = wx+b
$$

Both logits are zero because the weight and bias are zero. From **Sigmoid Activation**, a zero logit gives a prediction of 0.5:

$$
p = \sigma(0) = 0.5
$$

| Input, x | Target, t | Logit, z | Prediction, p | Predicted class |
| -------: | --------: | -------: | ------------: | --------------: |
|        2 |         0 |        0 |           0.5 |               0 |
|        4 |         1 |        0 |           0.5 |               0 |

As described in **Target, Probability and Class**, the program chooses class 1 only when _p > 0.5_. A tie therefore gives class 0.

#### 2. Calculate the Initial Loss

Using **Loss: How Good Was the Prediction?**, each example assigns probability 0.5 to its correct answer. Both sample losses are therefore:

$$
\ell = -\ln(0.5) \approx 0.693147
$$

Their mean is:

$$
L = \frac{0.693147+0.693147}{2} \approx 0.693147
$$

This value reports the initial performance. It is not an input to the parameter-update calculation.

#### 3. Calculate the Gradients

Using **How Loss Guides the Updates**, first calculate the prediction-minus-target value, _p − t_, for each example:

| Input, x | Target, t | Prediction, p | p − t | (p − t)x |
| -------: | --------: | ------------: | ----: | -------: |
|        2 |         0 |           0.5 |   0.5 |        1 |
|        4 |         1 |           0.5 |  −0.5 |       −2 |

The weight gradient is the average of the last column:

$$
dw = \frac{1+(-2)}{2} = -0.5
$$

The bias gradient is the average of _p − t_:

$$
db = \frac{0.5+(-0.5)}{2} = 0
$$

The bias contributions cancel. The weight contributions do not, because they are multiplied by different inputs.

#### 4. Update the Weight and Bias

Using **Learning Rate and Parameter Updates**:

$$
w_{\text{next}} = 0 - 0.1(-0.5) = 0.05
$$

$$
b_{\text{next}} = 0 - 0.1(0) = 0
$$

The negative weight gradient increases the weight. The zero bias gradient leaves the bias unchanged.

Both new values are calculated from the same pre-update state, then applied together.

#### 5. Evaluate the Updated Neuron

With _w = 0.05_ and _b = 0_, calculate the predictions and losses again:

| Input, x | Target, t | Logit, z | Prediction, p | Predicted class | Sample loss |
| -------: | --------: | -------: | ------------: | --------------: | ----------: |
|        2 |         0 |      0.1 |      0.524979 |               1 |    0.744397 |
|        4 |         1 |      0.2 |      0.549834 |               1 |    0.598139 |

The new mean loss is:

$$
L \approx \frac{0.744397+0.598139}{2} = 0.671268
$$

The mean loss has fallen from approximately **0.693147** to **0.671268**. The class-1 example improved enough to outweigh the worsening of the class-0 example.

The number of correct classifications is still one out of two. This illustrates why loss gives more information than simply counting correct classifications, and why an update need not improve every example individually.

#### 6. What Happens Next?

The updated predictions no longer produce cancelling bias contributions:

$$
db \approx \frac{0.524979+(0.549834-1)}{2} = 0.037407
$$

The next update therefore decreases the bias. It also recalculates the weight gradient using these new predictions.

Training repeats this process: calculate predictions, calculate batch gradients, and apply a parameter update. Every evaluation also calculates and retains the numerical loss.

---

## Training Behaviour and Expected Results

The worked example used two examples to illustrate an update. The actual program trains on all six input/target pairs:

| Input, x | Target, t |
| -------: | --------: |
|        0 |         0 |
|        1 |         0 |
|        2 |         0 |
|        4 |         1 |
|        5 |         1 |
|        6 |         1 |

Starting with weight and bias both zero, every prediction is initially 0.5 and the mean loss is approximately 0.693147.

Across this full batch, the first weight gradient is −1 and the first bias gradient is zero. With learning rate 0.1, the first update therefore sets the weight to 0.1 and leaves the bias at zero.

### Results After 2,000 Updates

Using the same initial parameters and learning rate, expect approximately:

| Result            | 2,000 updates |
| ----------------- | ------------: |
| Final mean loss   |      0.035555 |
| Learned weight    |      2.356745 |
| Learned bias      |     −6.692371 |
| Decision boundary |      2.839667 |

The resulting predictions are:

| Input | Target | Probability after 2,000 updates | Class |
| ----: | -----: | ------------------------------: | ----: |
|     0 |      0 |                          0.0012 |     0 |
|     1 |      0 |                          0.0129 |     0 |
|     2 |      0 |                          0.1214 |     0 |
|     4 |      1 |                          0.9390 |     1 |
|     5 |      1 |                          0.9939 |     1 |
|     6 |      1 |                          0.9994 |     1 |

Every training example is classified correctly and the decision boundary separates the training examples correctly. An input near the learned boundary can receive different classifications depending on how long training runs, because the boundary moves during training.

---

## Implementation

The implementation is in the _src/single_neuron_ folder:

| File                       | Contents                                                                                                      |
| -------------------------- | ------------------------------------------------------------------------------------------------------------- |
| `trainable_neuron.py`      | Contains sigmoid activation, the trainable neuron, batch evaluation, training records and gradient comparison |
| `trainable_neuron_demo.py` | Supplies the threshold dataset and prints the demonstration                                                   |
| `TRAINING.md`              | Provides a compact reference beside the source                                                                |

Import the new components directly from `trainable_neuron`; the original package exports remain unchanged.

### Stable Calculations

The equations above describe the mathematics. The Python implementation uses equivalent calculations that remain stable for large positive or negative logits.

For sigmoid, the scalar implementation uses `exp(-z)` when `z >= 0` and `exp(z)` when `z < 0`. Batch evaluation uses `exp(-abs(z))` with the corresponding branch, avoiding exponential overflow.

For binary cross-entropy, batch evaluation calculates each sample loss directly from its logit:

$$
\ell = \begin{cases}
\log(1+e^{-z}) & t=1 \\
\log(1+e^{z}) & t=0
\end{cases}
$$

It evaluates these expressions with `np.logaddexp(0.0, -z)` or `np.logaddexp(0.0, z)`, respectively. This avoids taking `log(0)` when floating-point sigmoid outputs round to exactly zero or one. For example, a logit of 1,000 with target zero gives probability 1.0 but a finite loss of 1,000.

Parameters and inputs must be finite, and targets must be zero or one. Batch calculations that overflow raise `ValueError`.

### Creating a neuron

```python
from src.single_neuron.trainable_neuron import TrainableSingleInputNeuron

neuron = TrainableSingleInputNeuron(weight=2.0, bias=-6.0)
```

Both parameters default to zero when omitted. The activation is always sigmoid because the implemented gradients depend on the sigmoid and binary-cross-entropy combination.

### Calculating an output

```python
probability = neuron.forward(4.0)
print(round(probability, 4))          # 0.8808
print(int(probability > 0.5))         # 1
```

### Inspecting a forward pass

The trainable implementation reuses the original neuron's `ForwardPass` record and scalar inspection calculation:

```python
forward_pass = neuron.inspect(4.0)

print(forward_pass.input_value)       # 4.0
print(forward_pass.weighted_input)    # 8.0
print(forward_pass.bias)              # -6.0
print(forward_pass.pre_activation)    # 2.0
print(round(forward_pass.output, 4))  # 0.8808
```

### Evaluating a labelled batch

```python
initial = TrainableSingleInputNeuron()
evaluation = initial.evaluate([0.0, 2.0], [0.0, 1.0])

print(evaluation.outputs)             # (0.5, 0.5)
print(round(evaluation.loss, 6))      # 0.693147
print(evaluation.logit_gradients)     # (0.25, -0.25)
print(evaluation.weight_gradient)     # -0.5
print(evaluation.bias_gradient)       # 0.0
```

`BatchEvaluation` also contains `inputs`, `targets`, `weighted_inputs`, `pre_activations` and `sample_losses`. Per-example tuples preserve the input order. `logit_gradients` already includes the factor _1/n_ from the mean loss.

Evaluating a batch does not change the parameters.

### Training and inspecting updates

```python
from src.single_neuron.trainable_neuron import train
from src.single_neuron.trainable_neuron_demo import TRAINING_INPUTS, TRAINING_TARGETS

result = train(
    initial,
    TRAINING_INPUTS,
    TRAINING_TARGETS,
    learning_rate=0.1,
    epochs=2000,
)

first = result.steps[0]
print(first.epoch)                             # 1
print(first.before.weight)                     # 0.0
print(first.evaluation.weight_gradient)        # -1.0
print(first.learning_rate)                     # 0.1
print(first.after.weight)                      # 0.1
print(round(result.final_evaluation.loss, 6))  # 0.035555
```

Each `TrainingStep` stores its epoch, neuron before the update, full batch evaluation, learning rate and neuron after the update. These records expose every value used to calculate the new weight and bias.

`result.neuron` is the final trained neuron. `result.steps` retains every update, while `result.final_evaluation` measures the state **after** the last update. A step's own evaluation measures the state **before** its update. With `epochs=0`, the result contains the initial neuron, an empty trace and its evaluation.

### Running the demonstration

From the project root, with the project's virtual environment available, install NumPy and run the new demonstration:

```bash
venv/bin/python -m pip install 'numpy>=2.3,<3'
venv/bin/python -m src.single_neuron.trainable_neuron_demo
```

The dataset is deliberately small and deterministic:

| Input _x_ | Target _y_ |
| --------: | ---------: |
|         0 |          0 |
|         1 |          0 |
|         2 |          0 |
|         4 |          1 |
|         5 |          1 |
|         6 |          1 |

The intended threshold is three. There is no example exactly at three.

The demo starts from zero weight and bias, prints analytical and finite-difference gradients for comparison, then runs 2,000 updates at learning rate 0.1. It prints the first update and every 200th update, including the pre-update loss, weight, bias, gradients and next parameter values. The full trace is retained in the training result.

The final part of the output is:

```text
Final loss: 0.035555
Learned threshold (-b/w): 2.8397
Class one when probability > 0.5; at 0.5 choose class zero.
x=0.0 target=0 probability=0.0012 class=0
x=1.0 target=0 probability=0.0129 class=0
x=2.0 target=0 probability=0.1214 class=0
x=4.0 target=1 probability=0.9390 class=1
x=5.0 target=1 probability=0.9939 class=1
x=6.0 target=1 probability=0.9994 class=1
```

Loss decreases from approximately 0.693147 to 0.035555, and all six examples are classified correctly.

## Experiments to try

1. Reduce the epoch count to 20 or 200 and compare the final loss and threshold with the default run
2. Reduce the learning rate to 0.01 while keeping the same epoch count - observe how far the parameters move and how much loss decreases
3. Increase the learning rate and inspect successive losses - larger steps need not improve learning
4. Reverse the training labels - observe the neuron learning a negative weight and assigning class one to smaller inputs
5. Change the initial weight and bias - compare the first gradients and the path taken through training
6. Add a labelled example near three - observe how the extra evidence affects the learned threshold
7. Change the finite-difference perturbation and compare the numerical gradients - very small values eventually make subtraction less accurate

---

## Limitations

This is a single-input binary classifier with a sigmoid activation and binary-cross-entropy loss. It can learn a single threshold, but cannot classify a middle interval as class one with class zero on both sides.

Training retains every per-example evaluation for every update, so memory usage grows with dataset size and epoch count. This is suitable for the small educational examples used here. Diagnostic output is provided through the console and inspection records.

On perfectly separable data, loss can continue falling as parameter magnitudes grow. This example uses a fixed update count and does not claim to find a finite optimal weight.

Correct predictions on the training examples alone do not establish performance on unseen data.

---

## References

- [Fixed Single Neuron](Single%20Neuron.md)
