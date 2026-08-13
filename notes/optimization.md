# Optimisation — study notes

## Gradient descent

Gradient descent minimises a loss function by repeatedly stepping in the direction of steepest descent, the negative gradient. The step size is controlled by the learning rate. Too large and the updates overshoot and diverge; too small and training crawls or stalls in a flat region. The learning rate is typically chosen by a search over a log-spaced grid, then decayed on a schedule as training progresses.

## Variants

Batch gradient descent computes the gradient over the entire dataset per step — accurate but slow. Stochastic gradient descent uses one example at a time, which is noisy but fast and can escape shallow local minima. Mini-batch gradient descent is the practical compromise, computing gradients over batches of 32 to 512 examples, which also maps well onto GPU parallelism.

## Adaptive methods

Momentum accumulates a running average of past gradients, damping oscillation across narrow valleys. Adam combines momentum with per-parameter learning rates scaled by a running estimate of gradient magnitude, which makes it robust to poor initial learning rate choices. Adam converges quickly but sometimes generalises slightly worse than well-tuned SGD with momentum.

## Regularisation

L2 regularisation (ridge) penalises the sum of squared weights, shrinking them toward zero and reducing variance. L1 (lasso) penalises absolute weights and drives some exactly to zero, performing feature selection. Dropout randomly deactivates units during training, forcing redundant representations. Early stopping halts training when validation loss stops improving, which is regularisation by budget rather than by penalty.
