# Raster

**See how a neural network learns.** Seven live steps lead from one straight line to a network that
reads your handwriting. Behind them is a full lab: build a network, train it, and look at every
weight, gradient and decision boundary. Everything runs in your browser, on an engine written from
scratch in TypeScript.

### [Take the tour](https://peter-hu12138.github.io/neural-net-vis/#tour) &nbsp;·&nbsp; [Draw a digit](https://peter-hu12138.github.io/neural-net-vis/#draw) &nbsp;·&nbsp; [Open the lab](https://peter-hu12138.github.io/neural-net-vis/#lab)

[![The guided tour, filmed on the running page: the poster printed by a small network as it learns two spirals, XOR with and without a hidden layer, one weight walking down its loss curve, and a drawn digit being read](docs/demo.gif)](https://peter-hu12138.github.io/neural-net-vis/#tour)

## What is in it

- **A tour of the basics**: a line, XOR, a hidden layer, gradient descent, overfitting, convolution.
  The networks of the first five steps train while you watch. The digit reader of the
  sixth was trained beforehand with the same engine, and reads your drawing live. Each step shows the
  lines of code behind it.
- **An engine without a machine-learning library**: convolution, max-pooling, dense layers, five
  activations, softmax cross-entropy, backpropagation, and SGD, momentum and Adam. About 950 lines, in
  [`src/nn/`](src/nn).
- **A lab with eleven sections**: walk through backpropagation with the real numbers, see what each
  unit responds to, which pixels decide, and how a layer arranges the digits. The
  [guide](docs/GUIDE.md) describes them all.
- **Data to learn from**: MNIST, Fashion-MNIST, CIFAR-10, eleven point sets in two and three
  dimensions, and your own drawings and photos.

| | |
| --- | --- |
| ![Backpropagation through a convolution, with formulas and worked numbers](docs/screenshots/07-backprop-conv-gradients.png) | ![What each filter of a convolutional layer responds to](docs/screenshots/11-units-light.png) |
| Backpropagation, one step at a time | What each filter looks for |
| ![A t-SNE map of 1,000 digits as a layer sees them](docs/screenshots/13-embedding-tsne.png) | ![Q–Q plots of the activations of every layer](docs/screenshots/10-distributions-activations.png) |
| 1,000 digits as one layer arranges them | How every layer’s values are distributed |

## Does it learn?

Trained with this engine on the full official training sets, tested on all 10,000 official test
images ([how](docs/models.md)):

| Network | Parameters | Test accuracy |
| --- | ---: | ---: |
| MNIST, LeNet-style | 53,462 | **98.9%** |
| MNIST, small CNN | 26,698 | **98.7%** |
| Fashion-MNIST, small CNN | 26,698 | **90.1%** |
| CIFAR-10, three convolutions | 89,834 | **70.0%** |

## Are the gradients right?

Backpropagation written by hand is easy to get subtly wrong, so it is measured. Nudge a weight up and
down, see how much the loss changes, and compare that slope with the one backpropagation reports.
The unit tests do this for every kind of layer. The page does it live, for the network you just
trained (Backpropagation, *Check the slopes*).

The live check paid off. On a very confident network, 56 of 189 slopes disagreed. The gradients were
right and the loss was wrong: it cut probabilities off at 10⁻¹² before taking the logarithm, so it
went flat where training still saw a slope. Computed from the scores instead (log-sum-exp), all
of them agree.

## Three things it taught

- **Copied filters were not what helped.** With 1,000 pictures of clothing to learn from, a network
  that starts from filters learnt on digits does as well as one trained from scratch, in half the
  time. But so does a control whose frozen filters are random: the time comes from freezing, not from
  what was copied. ([The experiment](docs/models.md#transfer-learning-measured): 60 runs, five
  conditions, three seeds. [Repeat it on the page](docs/models.md#repeat-it-on-the-page) in two
  minutes.)
- **ReLUs die.** On CIFAR-10, two runs of the same network ended at 33% and 48%. In the first, 28 of
  its 32 dense units had stopped firing; in the second, 18. With leaky ReLU only one or two did, and
  both runs reached 49%. ([The runs](docs/TESTING.md#7-the-datasets-release).)
- **Slow machines find other bugs.** On GitHub's test machine, a trained network finished downloading
  late and replaced the data of the tour step the reader had gone back to. Holding the download back
  made it happen every time, and that became the test.
  ([More of these](docs/TESTING.md#86-what-went-wrong-and-the-fix).)

## How it is checked

418 unit tests and 175 browser tests run on every push. They compare gradients with finite
differences, train every scene of the tour from 16 random starts to see that it keeps its word, and
use every feature in a real browser. [docs/TESTING.md](docs/TESTING.md) lists what each test verifies
and the bugs they found.

## Run it

```bash
npm install
npm run dev        # http://localhost:5173
npm test           # unit tests
npm run test:e2e   # browser tests, against the production build
npm run build      # static site in dist/, works from any folder
```

## How it is built

- **Training runs in a Web Worker**, the analyses in a second one, so the page stays responsive.
  Weights stream to the page up to ten times a second. (A third prints the poster on the front page, which is a network too.)
- **Each layer keeps its activations and gradients**, so the views read the real thing instead of
  computing it again.
- **Every analysis is a generator**, run in slices of a few milliseconds. A newer question cancels
  an older one.
- **Plain TypeScript and canvas**, no framework. The page loads nothing from other servers.

```
src/nn/        the engine: layers, forward and backward pass, optimisers
src/train/     the training worker and its messages
src/analysis/  statistics, unit views, attribution, PCA and t-SNE
src/tour/      the guided tour
src/ui/        one module per section of the lab
src/data/      datasets, point generators, features
src/models/    saved and pretrained networks
src/poster/    the network that prints the front page
tests/  e2e/   unit tests and browser tests
scripts/       data packing, pretraining, pictures
```

## How it was made

The requirements and the design direction came from the author. Most of the code was written with
[Claude Code](https://claude.com/claude-code), an AI coding agent, and checked as described above.

## Credits

MNIST by Yann LeCun, Corinna Cortes and Christopher J.C. Burges (CC BY-SA 3.0). Fashion-MNIST by
Zalando Research (MIT licence). CIFAR-10 by Alex Krizhevsky, Vinod Nair and Geoffrey Hinton. The
synthetic point datasets follow the TensorFlow Playground. Type: Archivo and IBM Plex Mono
(SIL Open Font Licence), served with the page.
