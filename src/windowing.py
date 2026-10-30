from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.tree import DecisionTreeClassifier
from sklearn.exceptions import NotFittedError

class SlidingWindowClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, window_size: int = 50, clf = DecisionTreeClassifier,
                 random_state: int = None, **kwargs):
        self.window_size = window_size
        self.clf = clf
        self.random_state = random_state
        self.clf_kwargs = kwargs

        if 'random_state' not in self.clf_kwargs:
            self.clf_kwargs['random_state'] = self.random_state

        self.model_ = None

    def fit(self, X, y):
        # Instantiate Model
        if self.model_ is None:
            self.model_ = self.clf(**self.clf_kwargs)

        # Get window of instances
        start_index = max(0, X.shape[0] - self.window_size)
        X_sub = X.iloc[start_index:start_index + self.window_size]
        Y_sub = y[start_index:start_index + self.window_size]
        # Fit model
        self.model_.fit(X_sub, Y_sub)

    def predict(self, X):
        if self.model_ is None:
            raise NotFittedError('Model has not been fitted yet.')
        return self.model_.predict(X)
