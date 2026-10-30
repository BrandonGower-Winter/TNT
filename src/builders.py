r
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from src.tree import VeryFastStableDecisionTree
from src.windowing import SlidingWindowClassifier

def get_LogisticRegression(max_iter: int = 1000):
    return LogisticRegression, {'max_iter': max_iter}

def get_DecisionTree():
  return DecisionTreeClassifier, {'min_samples_leaf': 10}

def get_SlidingWindowTree(window_size: int):
    clf, clf_kwargs = get_DecisionTree()
    config = {
        'window_size': window_size,
        'clf': clf,
    }
    config.update(clf_kwargs)

    return SlidingWindowClassifier, config

def get_FastStableDecisionTreeMajorityClass():
  config = {
            'time_penalty': 0.2,
            'mwu_alpha': 1.96,
            'min_samples_split': 20,
            'min_ig': 0.05,
            'max_thresholds': 15
        }
  return VeryFastStableDecisionTree, config

def get_FastStableDecisionTreeNB():
  config = {
            'time_penalty': 0.2,
            'mwu_alpha': 1.96,
            'min_samples_split': 20,
            'min_ig': 0.05,
            'max_thresholds': 15,
            'leaf_model': GaussianNB()

        }
  return VeryFastStableDecisionTree, config

def get_FastStableDecisionTreeLogReg(time_penalty: float = 0.2):
  config = {
            'time_penalty': time_penalty,
            'mwu_alpha': 1.96,  # Z score of p=0.05
            'min_samples_split': 20,
            'min_ig': 0.05,
            'max_thresholds': 15,
            'leaf_model': LogisticRegression(random_state=42, max_iter=200)
        }
  return VeryFastStableDecisionTree, config

def get_SlidingWindowTNT(window_size: int, time_penalty: float = 0.2):
    clf, clf_kwargs = get_FastStableDecisionTreeLogReg(time_penalty=time_penalty)
    config = {
        'window_size': window_size,
        'clf': clf,
    }
    config.update(clf_kwargs)

    return SlidingWindowClassifier, config