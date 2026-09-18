# Fixed Single Input Artificial Neuron

## Overview

This implements the smallest useful artificial neuron: one numeric input, one weight, one bias and one activation function.

The neuron is deliberately simple. Its purpose is to make every part of a forward pass visible before progressing to multiple inputs, training and multilayer networks. It does not learn yet; its weight and bias are chosen when the neuron is created.

The calculation has two distinct steps:

1. Calculate a weighted input and add the bias to produce the pre-activation value, _z_
2. Pass _z_ to an activation function to produce the neuron's output, _y_

In mathematical notation:

$$
z = wx + b
$$

$$
y = f(z)
$$

## Parts of the Neuron

### Input

The input, _x_, is the value presented to the neuron. This implementation accepts one finite floating-point value at a time.

### Weight

The weight, _w_, controls how strongly the input affects the result:

$$
\text{weighted input} = wx
$$

The magnitude of the weight controls the scale of the input's effect. Its sign controls the direction:

- A positive weight makes _z_ increase as _x_ increases.
- A negative weight makes _z_ decrease as _x_ increases.
- A zero weight means the input has no effect and the result depends entirely on the bias.

### Bias

The bias, _b_, is added after the input has been weighted:

$$
z = wx + b
$$

It shifts the calculation independently of the input. With a step activation, this has the useful interpretation of moving the point at which the neuron switches on or off.

When _w_ is not zero, the switching point is found by setting _z_ to zero:

$$
wx + b = 0
$$

$$
x = -\frac{b}{w}
$$

The weight and bias therefore work together: the weight determines the scale and direction of the response, while the bias moves its threshold.

### Pre-activation Value

The value _z_ is the result of the linear calculation before an activation function is applied:

$$
z = wx + b
$$

Calculating _z_ is not the activation function. Keeping these operations separate becomes important when different activation functions are introduced later.

### Activation Function

An activation function takes _z_ and converts it into the neuron's output:

$$
y = f(z)
$$

The default activation in this implementation is a step function:

$$
f(z) =
\begin{cases}
1 & \text{if } z > 0 \\
0 & \text{if } z \le 0
\end{cases}
$$

This gives the neuron binary on-or-off behaviour. A pre-activation value of exactly zero produces an output of zero in this implementation.

The activation is configurable, so the neuron is not tied permanently to the step function.

## Worked Example

The demonstration creates a neuron with:

$$
w = 2
$$

$$
b = -6
$$

Its linear calculation is therefore:

$$
z = 2x - 6
$$

The step activation changes from zero to one when _z_ becomes positive:

$$
2x - 6 > 0
$$

$$
x > 3
$$

The neuron is consequently off for inputs up to and including 3, and on for inputs greater than 3.

| Input _x_ | Weighted input _wx_ | Bias _x_ | Pre-activation _z_ | Output _y_ |
| --------: | ------------------: | -------: | -----------------: | ---------: |
|         0 |                   0 |       -6 |                 -6 |          0 |
|         2 |                   4 |       -6 |                 -2 |          0 |
|         3 |                   6 |       -6 |                  0 |          0 |
|         4 |                   8 |       -6 |                  2 |          1 |
|         6 |                  12 |       -6 |                  6 |          1 |

For example, when _x = 4_:

$$
z = (2 \times 4) - 6 = 2
$$

Since 2 is greater than zero, the step activation returns 1.

## Forward-pass Behaviour

A forward pass moves information in one direction, from input to output:

<img src="https://github.com/davewalker5/NeuralNetwork/blob/main/diagrams/single-neuron-forward.png" width="100%">

No values are adjusted during this process. Training is introduced in a separate implementation; in this implementation, a forward pass only evaluates the neuron using its fixed parameters.

## Implementation

The implementation is in [`src/single_neuron`](../../src/single_neuron/):

- [`neuron.py`](../../src/single_neuron/neuron.py) contains the neuron, activation function and inspection result.
- [`neuron_demo.py`](../../src/single_neuron/demo.py) runs the worked example.
- [`__init__.py`](../../src/single_neuron/__init__.py) exposes the public components of the package.

### Creating a Neuron

```python
from src.single_neuron import SingleInputNeuron

neuron = SingleInputNeuron(weight=2.0, bias=-6.0)
```

If no activation is supplied, the neuron uses `step_activation`.

The neuron is immutable: its configuration cannot be changed after creation.

### Calculating an Output

The `forward()` method performs the complete neuron calculation:

```python
output = neuron.forward(4.0)
print(output)  # 1.0
```

The neuron can also be called directly:

```python
output = neuron(4.0)
```

Both forms calculate _z = 2_ and return the activated output `1.0`.

### Calculating Only _z_

The linear part of the calculation can be inspected independently:

```python
pre_activation = neuron.calculate_pre_activation(4.0)
print(pre_activation)  # 2.0
```

This is useful for reinforcing the distinction between the pre-activation calculation and the activation function.

### Inspecting Every Value

The `inspect()` method returns a `ForwardPass` record containing all the important values:

```python
result = neuron.inspect(4.0)

print(result.input_value)     # 4.0
print(result.weighted_input)  # 8.0
print(result.bias)            # -6.0
print(result.pre_activation)  # 2.0
print(result.output)          # 1.0
```

This inspection interface exists for learning and experimentation. It avoids hiding the weighted input or _z_ behind a method that exposes only the final answer.

### Supplying a Different Activation

Any callable that accepts and returns a floating-point value can be supplied as the activation function. An identity activation, for example, returns _z_ unchanged:

```python
def identity(value: float) -> float:
    return value


linear_neuron = SingleInputNeuron(
    weight=2.0,
    bias=-6.0,
    activation=identity
)

print(linear_neuron(4.0))  # 2.0
```

This produces a linear unit rather than an on-or-off classifier.

## Running the Demonstration

From the project root, run:

```bash
python3 -m src.single_neuron.neuron_demo
```

The demonstration prints the complete calculation for several inputs:

```text
Single-input artificial neuron
z = (2.0 * x) + (-6.0)
activation = 1 when z > 0, otherwise 0

x= 0.0  w*x=  0.0  b= -6.0  z= -6.0  step(z)=0
x= 2.0  w*x=  4.0  b= -6.0  z= -2.0  step(z)=0
x= 3.0  w*x=  6.0  b= -6.0  z=  0.0  step(z)=0
x= 4.0  w*x=  8.0  b= -6.0  z=  2.0  step(z)=1
x= 6.0  w*x= 12.0  b= -6.0  z=  6.0  step(z)=1
```

## Validation and Tests

The neuron accepts only finite values for its input, weight and bias. Positive or negative infinity and `NaN` are rejected because they would make the example misleading or unusable. The activation must be callable.

The automated tests cover:

- Step activation below, at and above zero
- Neuron behaviour below, at and above the input threshold
- Every value returned by `inspect()`
- Use of a custom activation function
- Rejection of non-finite parameters and inputs

Run the tests from the project root with:

```bash
python3 -m unittest discover -v
```

## Experiments to Try

The following changes help make the behaviour intuitive:

1. Change the bias from `-6.0` to `-4.0`. The activation threshold moves from \(x>3\) to \(x>2\)
2. Keep the bias at `-6.0` and change the weight from `2.0` to `3.0`. The threshold moves to \(x>2\)
3. Use a negative weight and observe that increasing the input eventually switches the neuron off rather than on
4. Set the weight to zero. Every input then produces the same \(z=b\), demonstrating that the input has no influence
5. Replace the step activation with the identity example and observe the raw linear output

## Limitations

- This neuron has only one input and fixed parameters
- It does not calculate a loss, derive gradients or update itself from examples
- The step activation is helpful for demonstrating a threshold, but its lack of a useful derivative makes it unsuitable for gradient-based training
