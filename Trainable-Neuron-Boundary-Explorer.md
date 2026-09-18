# Trainable Neuron Boundary Explorer

## Overview

<img src="https://github.com/davewalker5/NeuralNetwork/blob/main/diagrams/boundary-explorer.png" width="100%">

The boundary explorer is an interactive Matplotlib demonstration of the existing trainable single-input neuron. It shows how additional labelled examples influence the input at which the neuron switches from **off (0)** to **on (1)**.

The original demonstration leaves a gap between inputs 2 and 4. The explorer keeps those original examples and optionally adds two examples inside the gap. Moving the added pair encourages the learned boundary to move towards a selected position; bringing the examples closer together narrows the interval in which a correctly classifying boundary can lie.

Three linked plots show the probability curve and on/off decision, the boundary's movement during training, and the loss. A replay slider lets you inspect any recorded epoch, including the initial state.

The explorer uses the project's existing neuron and training functions. The mathematical explanation in the trainable-neuron page applies here too.

## Running the explorer

Use the project's Python 3.14 or later virtual environment. From the project root, install the optional exploration dependencies:

```bash
venv/bin/python -m pip install '.[exploration]'
```

Then launch the explorer:

```bash
venv/bin/python -m src.single_neuron.trainable_neuron_explorer
```

A desktop plotting window opens and trains the default experiment in the background. An orange **Training…** message appears while the experiment controls are dimmed and disabled. A green **Ready** message confirms that training has finished and the controls are available. No notebook or web server is required. The original console demonstration remains available:

```bash
venv/bin/python -m src.single_neuron.trainable_neuron_demo
```

### Desktop backend on macOS

Matplotlib needs an interactive desktop backend to display working controls. If the program reports that a non-interactive backend is selected, try:

```bash
MPLBACKEND=MacOSX venv/bin/python -m src.single_neuron.trainable_neuron_explorer
```

The macOS backend requires a Python installation with working Cocoa GUI support. Other Matplotlib desktop backends can be selected with `MPLBACKEND` if their GUI dependencies are installed. The `Agg` backend can render image files but does not provide the interactive window required by this explorer.

If Matplotlib is missing, the program reports the optional-dependency installation command. If the macOS backend cannot load, check the Python installation's GUI support or use another installed desktop backend.

## The training examples

Every experiment retains the original six examples:

| Input | Target |
| ----: | -----: |
|     0 |      0 |
|     1 |      0 |
|     2 |      0 |
|     4 |      1 |
|     5 |      1 |
|     6 |      1 |

For an increasing sigmoid, a boundary that classifies all six correctly must be at least 2 and below 4. The originals alone do not identify a unique location inside this interval.

When **Add generated pair** is checked, the explorer appends:

| Additional input   | Target |
| ------------------ | -----: |
| `centre - spacing` |      0 |
| `centre + spacing` |      1 |

Here, `spacing` is the **half-spacing**: the distance from the centre to either example. The full distance between the added examples is twice this value.

For example, centre 3 and half-spacing 0.1 produce `(2.9, 0)` and `(3.1, 1)`. If every example is classified correctly, the boundary must now lie in the narrower interval `[2.9, 3.1)`.

Changing the settings replaces this generated pair for the next run. Examples from previous slider positions do not accumulate. An augmented run always has eight examples; an original-only run has six.

## First experiment

1. Launch the explorer and inspect the default result. The added examples are 2.9 and 3.1, the learning rate is 0.1, and training performs 2,000 updates
2. Move **Replay epoch** to zero. Every probability is 0.5, every binary prediction is zero, and the boundary is undefined
3. Move replay through the early epochs and towards the final epoch. Observe the curve, boundary and loss together
4. Move **Requested boundary** towards 2.25. The status text now identifies pending changes; the plots still describe the previous run
5. Press **Train** to apply the new dataset. Training starts again from zero weight and bias, and replay moves to the final epoch of the new run
6. Compare the learned boundary with the orange requested-centre line and the shaded interval. The result may need more training to classify both added examples correctly

The controls propose an experiment. Pressing **Train** creates the recorded run that the plots display.

## Controls

| Control            | Purpose                                                    | Default / range                                                  |
| ------------------ | ---------------------------------------------------------- | ---------------------------------------------------------------- |
| Requested boundary | Centre of the generated example pair                       | Default 3; slider range 2.02–3.98, further restricted by spacing |
| Pair half-spacing  | Distance from the centre to each added example             | Default 0.1; range 0.01–0.5                                      |
| Learning rate      | Size multiplier for each gradient-descent update           | Default 0.1; range 0.001–1                                       |
| Training updates   | Number of full-batch updates in the next run               | Default 2,000; range 1–20,000                                    |
| Add generated pair | Include or omit the additional examples                    | Checked by default                                               |
| Train              | Apply the pending settings and train from zero parameters  | Updates all three plots                                          |
| Reset              | Restore default settings and train their corresponding run | Also restores the generated pair                                 |
| Replay epoch       | Select a recorded state without retraining                 | Zero through the displayed run's final epoch                     |

### Keeping the pair inside the gap

Both generated inputs must stay strictly between 2 and 4. The interface automatically adjusts the centre when necessary, leaving a margin of 0.01 between either added example and the corresponding endpoint.

For half-spacing 0.05, the effective centre range is 2.06–3.94. For half-spacing 0.5, it is 2.51–3.49. The smallest half-spacing is 0.01, making the smallest full separation 0.02 and allowing centre positions from 2.02 to 3.98.

Read the proposed example values in the status text after changing the sliders. A spacing change can move the centre as well.

### Pending settings and the displayed run

Moving the data or training controls does not retrain. The status text says **Pending changes — press Train** when the proposed settings differ from the displayed run.

The diagnostics above the controls identify the dataset, learning rate and update count actually used by the displayed run. Replay continues to inspect that run until another training run succeeds.

When the generated pair is disabled, the requested centre is still shown as a visual reference, but it supplies no training evidence. Changing that centre cannot steer an original-only run.

## Reading the plots

### Probability and on/off point

The large plot shows the selected epoch's input-output relationship:

| Display element             | Meaning                                                                  |
| --------------------------- | ------------------------------------------------------------------------ |
| Blue curve                  | Sigmoid probability of class one                                         |
| Purple step                 | Binary classification obtained from `probability > 0.5`                  |
| Black circles               | Original examples, plotted at their target values                        |
| Orange diamonds             | Added examples, when included                                            |
| Horizontal dotted line      | Probability 0.5, the classification threshold                            |
| Orange dashed vertical line | Requested centre of the pair                                             |
| Red vertical line           | Actual learned boundary at the selected epoch                            |
| Green shaded interval       | Interval between the highest class-zero input and lowest class-one input |

The probability axis stays fixed, making changes in confidence and curve steepness comparable across epochs and experiments. The horizontal range includes all six original inputs.

The red line can be outside the visible input range early in training. In that case the diagnostics label the boundary as outside the probability plot. Its numerical value and history remain available.

### Boundary movement

The upper-right plot records the boundary across all epochs of the displayed run. The green band shows the interval constrained by its examples, and the orange dashed line shows the requested centre.

A dotted vertical line marks the replay epoch. A red dot marks its boundary when defined. Excursions outside the data interval remain visible: the plot does not force the result into the band.

The initial undefined boundary leaves a gap in the history. Early boundary positions can also make the vertical scale wider than the final interval; this reflects the actual training path.

### Training loss

The lower-right plot records mean binary cross-entropy, including the initial evaluation and the evaluation after the final update. The replay marker selects the loss associated with the same parameters shown in the probability plot.

A lower loss means the neuron assigns more probability to the correct labels overall. It does not imply that every example improved in that update, or that the boundary reached the requested centre. Large learning rates can produce increases in loss.

### Numerical diagnostics

The text below the probability plot shows the selected epoch, weight, bias, boundary, mean loss and number of correctly classified examples. It also identifies the displayed run's additional pair or original-only dataset.

Read the classification count alongside the plots. A boundary close to the requested centre can still fall outside a very narrow added-example interval.

## How examples constrain the boundary

The model calculates:

$$
p(x)=\sigma(wx+b)
$$

For nonzero weight, probability 0.5 occurs at:

$$
x_{boundary}=-\frac{b}{w}
$$

With positive weight, inputs above this boundary predict one. At probability exactly 0.5, the project chooses zero. Therefore, if the highest zero-labelled input is `lower` and the lowest one-labelled input is `upper`, correct classification requires:

$$
lower \leq x_{boundary} < upper
$$

The interval includes its lower endpoint and excludes its upper endpoint. For a negative weight, class one is on the lower-input side; that direction cannot classify all examples in this explorer correctly.

Adding an opposing pair narrows the permissible interval, but does not directly set the weight or bias. Gradient descent still adjusts those parameters using all examples. The requested centre is a useful reference, not a target value explicitly enforced by the loss function.

### Why the result may lag behind the requested position

The final result depends on the learning rate, training budget and all example positions. A short run can leave the boundary outside the added pair even though loss has fallen substantially.

A closer opposing pair makes confident separation harder: the sigmoid must change from low to high probability across a shorter distance. This generally calls for a steeper curve and larger parameter magnitudes. Moving towards the original endpoints can also require longer training.

Adding examples changes the batch size from six to eight. Because the implementation uses mean loss, this changes the averaging of the gradients as well as introducing new evidence.

### Undefined boundary at the start

At weight zero and bias zero, every probability is 0.5. There is no unique input-dependent crossing point, so the explorer displays an undefined boundary.

For display purposes, weights with magnitude at most `1e-12` also have an undefined boundary. A non-finite calculated threshold is treated similarly. This handling affects the visual diagnostics; it does not change the training calculations.

## Experiments to try

### 1. Reproduce the original-only baseline

Uncheck **Add generated pair**, select learning rate 0.1 and 2,000 updates, and press **Train**.

Expect a final boundary near **2.839667**, mean loss near **0.035555**, and six correct classifications. The green interval is `[2, 4)`. Moving the requested-centre control while keeping the pair disabled leaves training unchanged.

This establishes the reference result before introducing new evidence.

### 2. Steer towards either end of the gap

Enable the pair and compare these settings:

| Requested centre | Half-spacing | Additional examples      | Learning rate | Updates | Approximate final boundary |
| ---------------: | -----------: | ------------------------ | ------------: | ------: | -------------------------: |
|             2.25 |         0.05 | `(2.20, 0)`, `(2.30, 1)` |             1 |  20,000 |                    2.24937 |
|             3.75 |         0.05 | `(3.70, 0)`, `(3.80, 1)` |             1 |  20,000 |                    3.74240 |

Both runs classify all eight examples correctly. Their learned boundaries enter the respective pair intervals, while neither is required to equal the centre exactly.

These are verified settings for this dataset and implementation. Learning rate 1 is an experimental choice here, rather than a general recommendation for other datasets.

### 3. Compare a shorter training budget

Repeat the same pairs with learning rate 0.1 and 20,000 updates. Approximate final boundaries are **2.28700** for centre 2.25 and **3.63748** for centre 3.75.

The second boundary is still below its interval `[3.70, 3.80)`. Inspect the probability at input 3.70 and the classification count. This shows why a plausible-looking curve and decreasing loss do not establish that the boundary has reached the required interval.

Compare the histories with the longer effective training progress at learning rate 1. Keep the data fixed when comparing training settings.

### 4. Narrow the pair

Fix the centre at 3 and compare half-spacings 0.2, 0.1, 0.05 and 0.01 with the same learning rate and update count.

Observe the width of the shaded band, the final boundary, the sigmoid's steepness and the classification count. If the narrowest pair is not separated correctly, increase the training budget and inspect the remaining error.

Do not assume the boundary must lie at the centre just because the added pair is symmetric around it: the entire dataset and finite training path still matter.

### 5. Approach 2 and 4

Use half-spacing 0.01 and move the centre towards 2.02 or 3.98. The generated pairs become `(2.01, 0)`, `(2.03, 1)` and `(3.97, 0)`, `(3.99, 1)` respectively.

These settings explore the interface's closest permitted centre positions to the endpoints. Whether a run enters the corresponding narrow interval depends on training. Record the actual boundary and classifications rather than treating the slider setting as a successful result.

The controls do not support centres exactly at 2 or 4. The original labels also rule out a correctly classifying increasing boundary at 4 under the strict class-one convention.

### 6. Explore learning rate

Hold the centre, spacing and update count fixed, then compare learning rates such as 0.01, 0.1 and 1.

Replay the early epochs and compare loss with boundary movement. Smaller steps may make slower progress; larger steps can overshoot or increase loss. The interface keeps these changes visible.

### 7. Separate boundary position from confidence

Choose a run whose boundary enters the added-example interval before its final epoch. Replay from that point towards the end.

Observe whether loss continues to fall and probabilities become more confident while the boundary moves relatively little. Correct binary classifications are only part of what training measures.

## Reproducibility and implementation

Every run starts with weight and bias both zero. There is no random initialisation, and training does not continue from a previous result. Identical settings reproduce identical results in the same numerical environment.

Training uses the existing full-batch gradient descent with manually calculated gradients. Every update is retained. Replay epoch zero selects the initial state; replay epoch `k` selects the state after `k` updates and its matching evaluation. Moving replay never calls training again.

| Module                                           | Responsibility                                                                              |
| ------------------------------------------------ | ------------------------------------------------------------------------------------------- |
| `src/single_neuron/trainable_neuron_explorer.py` | Matplotlib figure, widgets, pending settings and linked plots                               |
| `src/single_neuron/boundary_experiment.py`       | Validated experiment settings, example generation, boundary calculation and trace selection |
| `src/single_neuron/trainable_neuron.py`          | Existing neuron, loss, gradients and training records                                       |
| `src/single_neuron/trainable_neuron_demo.py`     | Original dataset constants and console demonstration                                        |

Focused tests check preservation of the original examples, invalid settings, replay alignment, undefined boundaries, the original-only baseline and the two steering experiments. Run the project tests from the root:

```bash
venv/bin/python -m unittest discover -v
```

## Limitations

The explorer deliberately uses a single ordered pair of additional examples. It does not accumulate pairs, edit arbitrary labels, introduce contradictory examples, or support multiple decision boundaries.

The training budget is capped at 20,000 updates, and the learning rate is bounded between 0.001 and 1. These controls allow useful small experiments but cannot guarantee that every permitted pair will be separated within the available budget.

Training runs in a background worker when **Train** is pressed. The window can repaint while training, but experiment controls stay disabled until the new trace and plots are ready. Replay uses the completed trace and is independent of the training budget's computational cost.

The trace retains per-example evaluations for every update, so memory usage grows with epochs and batch size. A successful run replaces the previous trace; the small datasets and bounded budget keep this suitable for educational use on a laptop.

On perfectly separable data, unregularised binary cross-entropy has no finite optimal parameter pair: loss can keep falling as parameters grow. The explorer reports finite-budget results and does not claim convergence to a unique optimal neuron.

Correct classification of these examples does not establish performance on unseen data. The experiment demonstrates how evidence and training interact to position a boundary.
