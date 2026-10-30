from alive_progress import alive_it

from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score
from sklearn.exceptions import NotFittedError
from scipy.stats import qmc # Quasi-Monte Carlo for LHS
from src.tree import VeryFastStableDecisionTree

import numpy as np
import pandas as pd
from typing import Tuple


def save(results: pd.DataFrame, filename: str):
    if filename is not None:
        if filename.endswith('.csv'):
            results.to_csv(filename, index=False)
        elif filename.endswith('.json'):
            results.to_json(filename, orient='records', indent=4)

def stratified_sample(
        X: pd.DataFrame,
        Y: pd.Series,
        N: int,
        rng
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Performs stratified sampling to downsample data while maintaining label proportions.

    Args:
        X: The batch of data features.
        Y: The labels to stratify against.
        N: The target sample size.

    Returns:
        A tuple containing the downsampled (X, Y, T).
    """
    total_size = len(Y)

    if total_size <= N:
        return X.copy(), Y.copy()

    # Calculate the exact proportion of each class in the overall dataset
    class_counts = Y.value_counts()
    class_proportions = class_counts / total_size

    # Calculate the target number of samples per class
    exact_targets = class_proportions * N
    target_counts = np.ceil(exact_targets).astype(int)

    # Distribute the remainder to hit exactly N samples
    # We allocate the remaining slots to the classes with the largest fractional parts
    remainder = N - target_counts.sum()
    if remainder > 0:
        fractional_parts = exact_targets - target_counts
        largest_fractions_idx = fractional_parts.nlargest(remainder).index
        target_counts[largest_fractions_idx] += remainder

    sampled_indices = []

    Y_arr = Y.values

    for cls, count in target_counts.items():
        if count == 0:
            continue

        # Get positional indices for this specific class
        cls_indices = np.where(Y_arr == cls)[0]

        # Randomly choose 'count' indices without replacement
        chosen_idx = rng.choice(cls_indices, size=count, replace=False)
        sampled_indices.extend(chosen_idx)

    # Sort the final indices so the output is in stream order
    sampled_indices.sort()

    # Extract the data using the final shuffled indices
    sampled_X = X.iloc[sampled_indices].copy()
    sampled_Y = Y.iloc[sampled_indices].copy()

    return sampled_X, sampled_Y


def run_stream_experiment(clf_class, X, y, clf_kwargs, batch_size, seeds, flag, filename,
                          logging: bool = False, downsample: int = None,
                          save_per_file: bool = False):
    all_results = []
    num_instances = len(X)

    # Validation for the flag
    valid_flags = ['incremental', 'reset', 'base']
    if flag not in valid_flags:
        raise ValueError(f"Flag must be one of {valid_flags}")

    for seed in seeds:
        if logging:
          print('---------------------------')
          print(f'Training on seed: {seed}.')
          print('---------------------------')
        # Instantiate fresh classifier for each seed
        # Note: We assume the classifier accepts 'random_state'
        if 'random_state' in clf_class().get_params():
            clf_kwargs['random_state'] = seed

        model = clf_class(**clf_kwargs)

        if downsample is not None:
            rng = np.random.RandomState(seed=seed)

        for start in alive_it(range(0, num_instances, batch_size), force_tty=True):
            end = min(start + batch_size, num_instances)
            X_batch = X.iloc[start:end]
            y_batch = y.iloc[start:end]

            # Metrics for this specific batch
            metrics = {
                'seed': seed,
                'batch_start': start,
                'batch_end': end,
                'accuracy': 0.0,
                'balanced_accuracy': 0.0,
                'kappa': 0.0
            }

            if flag == 'base':
                # Paradigm: Train on Batch N -> Predict on Batch N
                model.fit(X_batch, y_batch)
                y_pred = model.predict(X_batch)
                metrics.update(_calculate_scores(y_batch, y_pred))

            else:
                # Paradigm: Test-then-Train (Predict on N, then update)
                try:
                    y_pred = model.predict(X_batch)
                    metrics.update(_calculate_scores(y_batch, y_pred))
                except (NotFittedError, AttributeError):
                    # For the very first batch in a stream, we can't predict yet
                    metrics.update({'accuracy': np.nan, 'balanced_accuracy': np.nan, 'kappa': np.nan})

                # Training Phase
                if flag == 'incremental':
                    if downsample is None or end < downsample:
                        X_accumulated = X.iloc[0:end]
                        y_accumulated = y.iloc[0:end]
                    else:  # If using downsampling, get stratified samples without replacement
                        X_accumulated, y_accumulated = stratified_sample(X, y, downsample, rng)

                    model.fit(X_accumulated, y_accumulated)
                elif flag == 'reset':
                    model.fit(X_batch, y_batch)

            all_results.append(metrics)

        if save_per_file:
            df_results = pd.DataFrame(all_results)
            temp_name = str(seed) + '_' + filename
            save(df_results, temp_name)
            all_results.clear()
            print(f"Run complete. Results saved to {temp_name}")

    # Output Management
    if not save_per_file:
        df_results = pd.DataFrame(all_results)
        save(df_results, filename)
        print(f"Experiment complete. Results saved to {filename}")
        return df_results

    return None


def _calculate_scores(y_true, y_pred):
    labels = np.unique(np.concat([y_true, y_pred]))
    if len(labels) > 1:
      return {
          'accuracy': accuracy_score(y_true, y_pred),
          'balanced_accuracy': balanced_accuracy_score(y_true, y_pred),
          'kappa': cohen_kappa_score(y_true, y_pred, labels=labels)
      }
    else:
      return {
          'accuracy': 1.0,
          'balanced_accuracy': 1.0,
          'kappa': 1.0
      }


def conduct_sensitivity_analysis(X, y, n_samples=50):

    sampler = qmc.LatinHypercube(d=5)
    sample_points = sampler.random(n=n_samples)

    # Rescale to meaningful ranges
    params = qmc.scale(sample_points,
        [0.01, 0.0001, 10,  0.01, 5], # Min values
        [0.5,   0.1,   50, 0.1,  25]  # Max values
    )

    results = []

    for p in params:
        config = {
            'time_penalty': p[0],
            'mwu_alpha': p[1],
            'min_samples_split': int(p[2]),
            'min_ig': p[3],
            'max_thresholds': int(p[4])
        }

        # We only need one seed because the decision tree is derterministic at this scale.
        metrics = run_stream_experiment(VeryFastStableDecisionTree,
                                        X, y, config,
                                        50, [42], 'incremental', None,
                                        logging = False)

        results.append({**config, 'accuracy': metrics['accuracy'].mean()})

    return pd.DataFrame(results)