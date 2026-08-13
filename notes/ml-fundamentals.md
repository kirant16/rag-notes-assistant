# ML Fundamentals — study notes

## Bias-variance tradeoff

Prediction error decomposes into bias, variance, and irreducible noise. Bias is error from wrong assumptions — a model too simple to capture the real pattern, which underfits. Variance is sensitivity to the particular training sample — a model so flexible it memorises noise, which overfits. Reducing one usually increases the other, so model selection is the search for the balance point where total error is lowest. Regularisation, more training data, and ensembling are the standard levers.

## Train/test discipline

Evaluating on the training set measures memorisation, not generalisation. A sufficiently flexible model can score perfectly on data it has already seen while being useless on anything new. The test set must be held out and touched exactly once, at the very end. Any decision made by looking at test performance — choosing a model, tuning a threshold, picking features — leaks information and makes the reported score optimistic.

## Cross-validation

K-fold cross-validation splits the training data into k parts, trains on k-1 and validates on the remainder, rotating through all folds. It gives a more stable performance estimate than a single validation split and uses all the data for both roles. Stratified k-fold preserves the class distribution in each fold, which matters for imbalanced problems. Crucially, any preprocessing that learns parameters from data must be refit inside each fold, not once beforehand.

## Data leakage

Leakage is when information unavailable at prediction time reaches the model during training. Common sources: scaling or imputing before splitting, including a feature that is a proxy for the target, or using future data in a time series. Leakage produces excellent validation scores and terrible production performance, which makes it the most expensive bug in applied ML.
