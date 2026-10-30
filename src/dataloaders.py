import numpy as np
import pandas as pd
import math

from river.datasets.base import SyntheticDataset

global_loc = None

# Datasets
def read_csv_as_dataset(filename, target, has_header: bool = True, **kwargs):
    if global_loc is not None:
        filename = f'{global_loc}/{filename}'
    if has_header:
        df = pd.read_csv(filename, **kwargs)
    else:
        df = pd.read_csv(filename, header = None, **kwargs)

    labels = df.pop(target) if target is not None else None
    return df, labels

def normalize_columns(df, columns):
  # Normalize Data
  for col in columns:
    lo, hi = df[col].min(), df[col].max()
    df[col] = (df[col] - lo) / (hi - lo)

  return df

def standardize_columns(df, columns):
  # Standardize Data
  for col in columns:
    df[col] = (df[col] - df[col].mean()) / df[col].std()

  return df

def replace_str_vals(arr):
  keys = set(arr)
  print(keys)
  values = np.arange(len(keys))

  return arr.replace(keys, values)

def dict_to_df(stream: SyntheticDataset, n_samples: int):
  data = []
  for x, y in stream.take(n_samples):
      data.append({**x, 'target': y})

  df = pd.DataFrame(data)
  labels = df.pop('target')
  return df, labels

###### Synthetic Data Streams ######
from river.datasets import synth
from sklearn.datasets import make_moons

def read_Hyperplane(n_samples: int, n_features: int = 10, n_drift_features: int = 2,
                   mag_change : float = 0.1, noise_percentage: float = 0.0,
                   sigma: float = 0.1, seed: int = 42):

  dataset = synth.Hyperplane(seed=seed, n_features=n_features,
                             n_drift_features=n_drift_features,
                             mag_change=mag_change,
                             noise_percentage=noise_percentage,
                             sigma=sigma)

  return dict_to_df(dataset, n_samples)


def read_Moons(n_samples_per_phase: int = 1000, rotation_degree : float = 90,
               n_rotations: int = 1, noise: float = 0.0, random_state: int = None):

  num_rots = 360 // rotation_degree * n_rotations if rotation_degree != 0 else 1
  rotation = 0

  xs ,ys = [], []
  for i in range(num_rots):
    x, y = make_moons(n_samples=n_samples_per_phase, noise=noise, random_state=random_state)
    theta = (rotation + rotation_degree * i) * (3.14159 / 180.0)
    c, s = math.cos(theta), math.sin(theta)
    R = np.array([[c, -s], [s, c]])
    x_rot = x @ R.T
    xs.append(x_rot)
    ys.append(y)

  X, Y = np.vstack(xs), np.hstack(ys)
  return pd.DataFrame(X), pd.Series(Y)


def read_RandomRBF(n_samples, n_classes: int = 2, n_features: int = 10,
                   change_speed: float = 0.87, n_centroids: int = 20,
                   n_drift_centroids: int = 10, seed: int = 42):

  dataset = synth.RandomRBFDrift(seed_model=seed, seed_sample=seed,
                                n_classes=n_classes, n_features=n_features,
                                n_centroids=n_centroids,
                                change_speed=change_speed,
                                n_drift_centroids=n_drift_centroids)

  return dict_to_df(dataset, n_samples)


def read_SEA(n_samples_per_variant: int = 1000, noise: float = 0.0, seed: int = 42):
  # Create a stream with concept drift (SEA dataset)
  df, Y = [], []

  for variant in [0, 1, 2, 3]:
    dataset = synth.SEA(variant=variant, seed=seed+variant, noise=noise)
    dfv, yv = dict_to_df(dataset, n_samples_per_variant)
    df.append(dfv)
    yv = yv.replace([False, True], [0, 1])
    Y.append(yv)

  return pd.concat(df), pd.concat(Y)


def read_STAGGER(n_samples_per_variant: int = 1000, seed: int = 42,
                 balance_classes: bool = False):

  df, Y = [], []

  for variant in [0, 1, 2]:
    dataset = synth.STAGGER(classification_function = variant, seed = seed + variant,
                     balance_classes = balance_classes)
    dfv, yv = dict_to_df(dataset, n_samples_per_variant)
    df.append(dfv)
    Y.append(yv)

  return pd.concat(df), pd.concat(Y)

###### Binary Data Streams ######

def read_Elec2():
  df, labels = read_csv_as_dataset('Electricity.csv', 8, False)
  labels[labels == -1] = 0
  df.pop(0) # Removes the date from the stream
  #df.pop(1) # Removes the day from the stream
  df[1] /= 7 # Normalizes day of the week.
  return df, labels

def read_EEGEyeState():  # Not used in this work
  df, labels = read_csv_as_dataset('EEG Eye State.csv', 15, False)

  # Remove Line Number Indices
  df.pop(0)
  df = standardize_columns(df, df.columns)

  return df, labels

def read_NOAA():
  df, labels = read_csv_as_dataset('NOAA.csv', 8,  False)
  labels = labels - 1

  df = standardize_columns(df, df.columns)

  return df, labels

# Read data for Luxembourg
# Data Should Already be normalized
def read_Luxembourg():
  df, labels = read_csv_as_dataset('Luxembourg.csv', 'label')
  # If you want to remove the overly informative at3 feature
  df.pop('at3')
  df.pop('at31')
  return df, labels

def read_Ozone():
  df, labels = read_csv_as_dataset('Ozone.csv', 72, False)
  labels = labels - 1

  df = standardize_columns(df, df.columns)

  return df, labels

def read_Yoga():
  df, labels = read_csv_as_dataset('Yoga.csv', 426, False)
  labels = labels - 1

  df = standardize_columns(df, df.columns)

  return df, labels

def read_MIRS():
  df, labels = read_csv_as_dataset('MIRS.csv', 3600, False)
  labels = labels - 1

  df = standardize_columns(df, df.columns)

  return df, labels


###### Multiclass Data Streams ######
def read_Asfault():
  df, labels = read_csv_as_dataset('Asfault.csv', 64, False)
  labels = replace_str_vals(labels)
  df = standardize_columns(df, df.columns)

  return df, labels

def read_Cancer():
  df, labels = read_csv_as_dataset('Cancer.csv', 2352, False)

  df = standardize_columns(df, df.columns)

  return df, labels

def read_CovType():
  df, labels = read_csv_as_dataset('ForestCoverType.csv', 54, False)
  labels = labels - 1

  return df, labels

def read_Chess():
  df, labels = read_csv_as_dataset('Chess.csv', 'label')

  df = standardize_columns(df, df.columns)

  return df, labels

def read_GasSensorArray():
  df, labels = read_csv_as_dataset('GasSensorArray.csv', 128, False)
  labels = labels - 1

  df = standardize_columns(df, df.columns)

  return df, labels

def read_HeartBeats():
  df, labels = read_csv_as_dataset('HeartBeats.csv', 280, False)
  labels = labels - 1

  df = standardize_columns(df, df.columns)

  return df, labels

def read_KeyStroke():
  df, labels = read_csv_as_dataset('Keystroke.csv', 10, False)
  labels = labels - 1

  df = standardize_columns(df, df.columns)

  return df, labels

def read_Outdoor():
  df, labels = read_csv_as_dataset('Outdoor.csv', 21, False)

  df = standardize_columns(df, df.columns)

  return df, labels

def read_Posture():
  df, labels = read_csv_as_dataset('Posture.csv', 3, False)
  labels = replace_str_vals(labels)
  df = standardize_columns(df, df.columns)
  return df, labels

def read_Rialto():
  df, labels = read_csv_as_dataset('Rialto.csv', 27, False)
  df = df.drop(columns=[6,7,11,20]) # These columns are always 0
  df = standardize_columns(df, df.columns)

  return df, labels

def read_SensorStream():
  df, labels = read_csv_as_dataset('SensorStream.csv', 5, False)
  labels = labels - 1

  df = standardize_columns(df, df.columns)

  return df, labels

def read_SmartMeter():
  df, labels = read_csv_as_dataset('SmartMeter_LADPU.csv', 96, False)
  labels = labels - 1

  df = standardize_columns(df, df.columns)

  return df, labels

def read_StarLightCurves():
  df, labels = read_csv_as_dataset('StarLightCurves.csv', 1024, False)
  labels = labels - 1

  df = standardize_columns(df, df.columns)

  return df, labels

def read_UWave():
  df, labels = read_csv_as_dataset('UWave.csv', 315, False)
  labels = labels - 1

  df = standardize_columns(df, df.columns)

  return df, labels

def read_InsectsIncremental():
  df, labels = read_csv_as_dataset('INSECTS incremental_balanced.csv', 33, False)
  labels = labels.replace([2,3,4,5,11,12], [0, 1, 2, 3, 4, 5])

  df = standardize_columns(df, df.columns)

  return df, labels

def read_InsectsAbrupt():
  df, labels = read_csv_as_dataset('INSECTS abrupt_balanced.csv', 33, False)
  labels = labels.replace([2,3,4,5,11,12], [0, 1, 2, 3, 4, 5])

  df = standardize_columns(df, df.columns)

  return df, labels

def read_InsectsGradual():
  df, labels = read_csv_as_dataset('INSECTS gradual_balanced.csv', 33, False)
  labels = labels.replace([2,3,4,5,11,12], [0, 1, 2, 3, 4, 5])

  df = standardize_columns(df, df.columns)

  return df, labels

def read_InsectsIncrementalReoccurring():
  df, labels = read_csv_as_dataset('INSECTS incremental-reoccurring_balanced.csv', 33, False)
  labels = labels.replace([2,3,4,5,11,12], [0, 1, 2, 3, 4, 5])

  df = standardize_columns(df, df.columns)

  return df, labels

def read_PowerSupply():
  df, labels = read_csv_as_dataset('Powersupply.csv', 2, False)

  df = standardize_columns(df, df.columns)

  return df, labels

def read_Twitter():  # Not used in this work. Not classification task.
  df, labels = read_csv_as_dataset('Twitter-USelection.csv', None, False, usecols=range(1, 2000))
  df = df.fillna(0.0)
  df = standardize_columns(df, df.columns)

  return df, labels

def get_all_classification_loaders():
  return [
    read_Asfault,
    read_Cancer,
    read_Chess,
    read_Elec2,
    read_CovType,
    read_GasSensorArray,
    read_HeartBeats,
    read_InsectsAbrupt,
    read_InsectsGradual,
    read_InsectsIncremental,
    read_InsectsIncrementalReoccurring,
    read_KeyStroke,
    read_Luxembourg,
    read_MIRS,
    read_NOAA,
    read_Outdoor,
    read_Ozone,
    read_Posture,
    read_PowerSupply,
    read_Rialto,
    read_SmartMeter,
    read_StarLightCurves,
    read_UWave,
    read_Yoga,
  ]