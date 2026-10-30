import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.metrics import roc_auc_score
from sklearn.exceptions import NotFittedError

class D3Detector(BaseEstimator, ClassifierMixin):
    """
    Unsupervised Concept Drift Detection with a Discriminative Classifier (D3).
    """

    def __init__(self, predictor, discriminator, auc_threshold=0.7, max_window_size: int = 100,
                 use_index: bool = False):
        self.predictor = predictor
        self.discriminator = discriminator
        self.auc_threshold = auc_threshold

        # Internal buffer state
        self.X_buffer_ = None
        self.y_buffer_ = None
        self.classes_ = None

        self.max_window_size = max_window_size

    def partial_fit(self, X, y, classes=None):
        """
        Fits the predictor incrementally, checking for drift using the discriminator.
        """
        if classes is not None:
            self.classes_ = classes

        X_arr = np.array(X)
        y_arr = np.array(y)

        # Step 1: Accept new batch of data into buffer.
        # If the buffer is empty, initialize it and fit the predictor.
        if self.X_buffer_ is None:
            self.X_buffer_ = X_arr
            self.y_buffer_ = y_arr
            self.predictor.fit(self.X_buffer_, self.y_buffer_)
            return self

        # Extract old and new data
        if len(self.X_buffer_) > self.max_window_size:
            old_X = self.X_buffer_[-self.max_window_size:]
        else:
            old_X = self.X_buffer_

        new_X = X_arr

        # Step 2: Fit discriminator on new and old data labelling them appropriately.
        # Assign label 0 to old data and label 1 to new data.
        X_disc = np.vstack((old_X, new_X))
        y_disc = np.concatenate((np.zeros(len(old_X)), np.ones(len(new_X))))

        self.discriminator.fit(X_disc, y_disc)

        # Step 3: Measure AUC score.
        # Extract probabilities for the positive class (new data = 1)
        if hasattr(self.discriminator, "predict_proba"):
            probs = self.discriminator.predict_proba(X_disc)[:, 1]
        else:
            # Fallback for classifiers without predict_proba (e.g., LinearSVC)
            probs = self.discriminator.decision_function(X_disc)

        auc_score = roc_auc_score(y_disc, probs)

        if auc_score >= self.auc_threshold:
            # Drift detected: The distributions are separable.
            # Remove all old data from buffer keeping only the new batch.
            self.X_buffer_ = new_X
            self.y_buffer_ = y_arr

        else:
            # No drift: Distributions overlap. Accumulate data in the buffer.
            self.X_buffer_ = np.vstack((self.X_buffer_, X_arr))
            self.y_buffer_ = np.concatenate((self.y_buffer_, y_arr))

        # Step 4: Fit predictor on all data in the buffer.
        self.predictor.fit(self.X_buffer_, self.y_buffer_)

        return self

    def predict(self, X):
        """
        Delegates the prediction to the underlying predictor.
        """
        # Ensure the predictor has been fitted
        if self.X_buffer_ is None:
            raise NotFittedError("This D3Detector instance is not fitted yet. Call 'partial_fit' first.")

        return self.predictor.predict(X)

    def predict_proba(self, X):
        """
        Delegates probability prediction to the underlying predictor, if supported.
        """
        if self.X_buffer_ is None:
            raise NotFittedError("This D3Detector instance is not fitted yet. Call 'partial_fit' first.")

        if hasattr(self.predictor, "predict_proba"):
            return self.predictor.predict_proba(X)
        raise AttributeError("The underlying predictor does not support predict_proba.")