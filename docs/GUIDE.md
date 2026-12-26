# Guide to the lab

What each part of the page does, for reference. The quickest way in is the [guided tour](https://peter-hu12138.github.io/neural-net-vis/#tour-1);
the [README](../README.md) says what the project is about.

## The front page

The picture is printed by a small network that learns two spirals while you watch: each dot is as
large as the network is sure of red. Click anywhere to add a point, and it changes its mind.

## The tour

**Take the tour** on the front page opens it, and `#tour-1` … `#tour-7` at the end of the address link
to its steps. The arrow keys and Page Up / Page Down (a presenter’s
remote) turn the pages, and Escape goes back to the lab, where your own network waits as you left it.
`#lab` leads straight to the lab, and `#draw` to the drawing pad, with a network that reads digits.

| Step | What it shows | What to try |
| --- | --- | --- |
| 1 Draw a line | A network without hidden layers is one straight line, with its formula in live numbers | Start from another line |
| 2 No line will do | XOR: the best of all straight lines gets about 71% | Show the best line |
| 3 Bend it | Six tanh units solve it. Without the bend, two layers are one line again | Take out the bend |
| 4 Walk downhill | One weight’s loss curve, its slope, and the steps down | Walk down, a step ten times as big, check the slopes |
| 5 Don’t memorise | 354 weights and biases, and 60 noisy examples: overfitting | Show the new points, ten times the examples |
| 6 Look for strokes | Convolution, on a network that reads handwritten digits | Draw a digit, or let the page draw one |
| 7 That is the whole idea | The way into the lab | |

Every plot in the tour is the lab’s own section on a stage. The networks of steps 1 to 5 are trained
and measured while you watch; step 6 uses one trained beforehand with the same engine.
`tests/tour.test.ts` checks what steps 1, 2, 3 and 5 claim, from 16 random starts each, and
`tests/valley.test.ts` what step 4 does.

## Datasets

| Dataset | What it is | Shipped with the page |
| --- | --- | --- |
| **MNIST** | Handwritten digits, 28×28 grey | 20,000 training / 2,000 test images |
| **Fashion-MNIST** | Photos of clothing in 10 classes, 28×28 grey. Same format as MNIST, much harder | 10,000 / 2,000 |
| **CIFAR-10** | Colour photos of 10 kinds of object (airplane … truck), 32×32×3 | 10,000 / 2,000 |
| **Points in 2-D** | Circle, XOR, two blobs, spiral, moons, three blobs, checkerboard | generated in the browser |
| **Points in 3-D** | Shells (a ball in a shell), double helix, XOR cube, four blobs | generated in the browser |

The strip under the training bar switches dataset. For point data it also sets the noise, the
number of points, the share used for training and a fresh draw. The network's input features are
chosen under Input in Architecture. As in the TensorFlow Playground, these can be the raw coordinates or also squares, products
and sines of them (x₁², x₁x₂, sin πx₁, …). With the right features even a network with no hidden
layer separates the circle. **Train on** limits any dataset to its first few examples (for MNIST,
200, 1,000 or 5,000), which shows overfitting and why transfer learning helps.

## What it does

| Section | What you can do |
| --- | --- |
| **Architecture** | Stack conv and dense layers. Conv layers take 1–64 filters, a 3×3 or 5×5 kernel, an activation (ReLU, Leaky ReLU, Tanh, Sigmoid, Linear) and optional 2×2 max-pooling (images only). Dense layers take 2–256 units. The output layer has one unit per class with softmax. Presets per kind of data. Shapes and parameter counts update as you edit, with a warning when a network gets too big to train comfortably in a tab. **Freeze** any layer (training then leaves its weights alone), and **keep trained weights** while you edit the layers above. |
| **Pretrained models** | Four networks trained in advance on the full original datasets with this app's own engine. **Load** puts one on the page exactly as trained; **Transfer** copies its hidden layers into a network for the current dataset, frozen, under a new output layer. Save your own network to a file or in the browser, and open it again. Measured transfer results are shown in the panel and in [models.md](models.md). |
| **Control bar** | Play/pause, **Step** one batch, **+1 epoch**, Reset. Learning rate, batch size, optimizer (SGD, Momentum, Adam) and speed: **Slow** caps training at 300 samples a second, **Normal** at 3,000, so a small network can be watched learning; **Max** removes the cap. |
| **Network** | A live diagram of the network for the current input. For images: feature maps for every conv filter (in colour for CIFAR-10), unit activations and output probabilities by class name. For point data, as in the TensorFlow Playground: every input feature, hidden unit and output drawn as a heatmap over the input plane, with lines whose width and colour show the weights. |
| **Draw / Try a photo / Decision boundary** | MNIST and Fashion-MNIST: draw with a mouse, pen or finger and see the classification update live. CIFAR-10: drop, paste or upload a photo; it is cropped and averaged down to 32×32, and you can flip it or change its brightness and contrast to watch the prediction move. 2-D points: the predicted class over the whole plane, shaded by confidence, with the decision boundary as a line, the training and test points, click-to-try and click-to-add points. 3-D points: a cube you can turn, the boundary surface between the classes, and a movable slice through it. |
| **Weights** | A **heatmap**, a **Hinton diagram**, **raw numbers**, a **histogram** against the initial weights, or a **Q–Q plot**, for any layer. Colour conv filters show each 3×3×3 kernel as a colour patch beside its R, G and B weights; dense layers fed by images show each unit's weights as a template. Point networks label each input with its feature. Frozen layers are marked. |
| **Training** | Loss and accuracy curves, training vs. test. A confusion matrix with class names and the most confused pairs. |
| **Backpropagation** | **Step by step.** One example, one step at a time: the forward pass layer by layer, softmax, cross-entropy, then every gradient on the way back, including max-pool routing, activation slopes and kernel gradients. Each step shows the formula, worked numbers for one unit and the tensors involved. Colour images and point features have their own input steps. The final SGD step leaves frozen layers alone and can be applied to the real network. Where a gradient stops (every ReLU in a layer off), the lab says why. **One weight’s loss curve.** The loss for every value of one weight, all others fixed, with the slope from backpropagation beside the slope measured on the curve. Drag the weight, take steps down at a chosen learning rate, or check many slopes at once by nudging each weight and measuring the loss again. |
| **Data** | Images: browse test images and mark mistakes; upload, drop or paste your own (made MNIST-style, Fashion-style or as a 32×32 colour photo) and mix them into training. Points: the training and test points, the current point's coordinates and the feature values the network actually receives, and the points you added. |
| **Distributions** | Q–Q plots of every layer's weights, pre-activations, activations or weight gradients against a normal distribution or against the initial weights, with a histogram, skew, excess kurtosis and dead-unit counts over the whole test set. |
| **Units** | What each filter and unit responds to: the test images that excite it most (with the patch a conv filter sees) and an input synthesised to excite it, in colour for CIFAR-10. For point data, each unit's response over the input plane and its strongest test points. Dead units are named as such. |
| **Attribution** | Which inputs drive the prediction for the current input and any target class: saliency, gradient × input, integrated gradients with a completeness check, and occlusion. On colour photos each map sums the three channels (and occlusion paints with the dataset's mean colour). On point data, each input feature gets a bar for gradient × input and integrated gradients, with a sentence that reads them, and a map shows the direction that raises the chosen class fastest. |
| **Embedding** | How a layer arranges up to 1,000 test examples (every test point for point data) in two dimensions, by PCA (with the current input projected live) or t-SNE (animated), drawn as class glyphs in class colours with a legend of class names. Hover previews show the image, or for points where they lie in the input plane. Click any sample to make it the input. |

Training runs in a Web Worker, the analyses in a second one and the network that prints the front page in a
third, so the page stays responsive; if workers are blocked, they fall back to the main thread. Analysis sections compute when they come
into view and refresh when the weights change while training is paused. While training runs, a
section holds its result and says which step it belongs to.

## How it is built, in detail

- **No ML library.** `src/nn/` is a small engine written for this app: conv (im2col), max-pool, dense, five activations, softmax cross-entropy, and SGD/Momentum/Adam. A network is an architecture (input shape, layers, number of classes), so the same code trains on grey images, colour images and feature vectors. Each layer keeps its activations and gradients, so the visualizations read them directly. Frozen layers get no updates, and backpropagation stops below the lowest trainable layer. Gradients are checked against finite differences in the tests.
- **Training** (`src/train/`). A `Trainer` class speaks a small message protocol and runs inside a worker. It streams status, metrics and weight snapshots to the page several times per second (ten times for small networks, so decision boundaries animate). Test-set evaluation runs in slices, so pausing is instant.
- **Analyses** (`src/analysis/`). Each analysis is a generator job run in time slices by an `Analyzer` in its own worker, on a private copy of the network with the weights it was asked about. A newer request on the same channel cancels the older one; while training, a running job finishes before a section holds its result.
- **Data** (`src/data/`, `public/data/`). Sprite sheets of MNIST (20,000 / 2,000), Fashion-MNIST (10,000 / 2,000) and CIFAR-10 (10,000 / 2,000 as JPEG), packed by `scripts/build-datasets.py` from the original files. The point datasets and their features are generated in the browser (`synthetic.ts`, `features.ts`); `grid.ts` evaluates a network over a grid of points for the boundary and unit maps.
- **Models** (`src/models/`, `public/models/`, `scripts/pretrain.ts`). A small JSON format with base64 float32 weights; the zoo is trained by `scripts/pretrain.ts` with the same engine, in Node.
- **UI** (`src/ui/`). Plain TypeScript and canvas, with no framework. Colours come from CSS tokens, so every canvas follows the light or dark theme.

```
src/
  nn/        network.ts (layers, forward/backward, freezing, copying layers), optim.ts, activations.ts, rng.ts, types.ts
  train/     trainer.ts (worker body), worker.ts, client.ts (worker + fallback), protocol.ts
  analysis/  analyzer.ts (job scheduler), client.ts, stats.ts, layerStats.ts, units.ts, receptive.ts, attribution.ts, embed.ts
  data/      datasets.ts (registry), images.ts (sprite loader), synthetic.ts, features.ts, grid.ts, preprocess.ts
  models/    format.ts (model files), zoo.ts
  ui/        one module per section, plus datasetPicker, modelPanel, boundary2d/3d, draw.ts, qq.ts, snapshot.ts, theme.ts
scripts/     build-datasets.py (sprite sheets), pretrain.ts (model zoo and transfer experiment)
tests/       Vitest unit tests
e2e/         Playwright browser tests
```
