import src.dataloaders as dataloaders
import src.builders as builders
import src.experiments as experiments

import numpy as np
import time

def main():
    start_experiment = time.time()
    dataloaders.global_loc = './datastreams'

    # how frequently methods are retrained.
    BATCH_SIZE = 50

    SEEDS = [5588, 3676, 1341, 3485, 8172, 7079, 3258, 2414, 1967, 5616] #[42]

    # Only relevant when using sliding window models
    WINDOW_SIZE = 500

    # If you want to downsample the data using stratified sampling
    # specify an integer size (e.g., 10 000).
    DOWNSAMPLE = None

    # If experiments take long, this will save after each
    # will need to use merge_csv.py to group data together.
    SAVE_PER_FILE = False

    # For the Synthetic Data Streams
    # read_STAGGER(n_samples_per_variant=150)
    # read_RandomRBF(n_samples=1000, change_speed=1.0)
    # read_SEA(n_samples_per_variant=200)
    # read_Moons(n_samples_per_phase=100, n_rotations=4)
    # read_Hyperplane(n_samples=5000, mag_change=0.2)

    # Load Data Stream
    df, Y = dataloaders.read_Elec2()  # Choose one of the options
    datastream_name = 'Electricity'   # Give appropriate name

    # Get Model (Pick One)
    # get_FastStableDecisionTreeLogReg() # For TNT
    # get_DecisionTree()  # For DT_inf
    # get_SlidingWindowTree(WINDOW_SIZE) # For DT_n
    # get_SlidingWindowTNT(WINDOW_SIZE)  # For TNT_n

    clf_class, clf_kwargs = builders.get_DecisionTree()

    # Legacy stuff, leave alone.
    # Set Mode ('reset', 'incremental', or 'base')
    mode = 'incremental'

    # Add suffix
    suffix = f'_{WINDOW_SIZE}.csv' if WINDOW_SIZE is not None else '.csv'
    filename = f'{datastream_name}_{clf_class.__name__}_{mode}{suffix}'

    # Run the experiment
    results = experiments.run_stream_experiment(
        clf_class=clf_class,
        X=df,
        y=Y,
        clf_kwargs=clf_kwargs,
        batch_size=BATCH_SIZE,
        seeds=SEEDS,
        flag=mode,
        filename=filename,
        logging=True,
        downsample=DOWNSAMPLE,
        save_per_file=SAVE_PER_FILE
    )

    if not SAVE_PER_FILE:
        #  Summarize results
        summary = results.groupby('seed')[['accuracy', 'kappa']].mean()
        print("\nMean Performance over the stream:")
        print(summary)
    print(f'Experiment Complete in: {np.round(time.time() - start_experiment, 2)} seconds')

if __name__ == '__main__':
    main()