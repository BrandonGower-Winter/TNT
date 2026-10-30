# Time Neutralising Tree (TNT)

This code contains the implementation for TNT and
all relevant experimental code used in the paper titled:
"Robust Stream Classification using Time Neutralising Decision Trees"

# Installation:

To install the code, you must first install the python virtual environment
using the provided makefile. In the terminal, type:

```terminaloutput
> make
```

Once the setup is complete, activate the virtual environment using:

```terminaloutput
> source ./venv/bin/activate
```

Then you can compile the Cython code for TNT my navigating to the `src`
directory and typing:

```terminaloutput
> python setup.py build_ext --inplace
```

# USP Data Stream Repository

For this code to work on the streams evaluated. It is expected that all of 
the [USP DS repository](https://sites.google.com/view/uspdsrepository) streams are stored in a directory
called `datastreams/`. Note that some of the datastreams are
malformed, and will need to be edited in order to be read in by
`pandas`. We explain this process in the appendix of the main paper.

# Running Main Experiments:

Inside `main.py`, you will find the code necessary to run
the main experiments for the batch learners. If you want to run the
stream learning experiments, consult `stream.ipynb`.

## Processing Results

Each evaluation done will produce a csv file that contains
the recorded kappa, accuracy and balanced accuracy scores
of the model across the stream evaluated. To get the mean scores for these results, 
you can use the code in `stream.ipynb` under the section `results parser`.

To rank the methods, you are required to create a folder with the following structure:

```
data:
    stream1:
        method1.csv
        method2.csv
    stream2:
        method1.csv
        method2.csv
    stream3:
        method1.csv
        method2.csv
... etc.
```

where `data` is the main directory, and `streamN` is a subdirectory
for each stream evaluated. It is mandatory that each method has the same
name across each stream or they won't be grouped together correctly.

You can then run `stats_ranker.py path/to/data/` to process and rank all
methods across all streams. Following that, you can run `cd_diagram.py` to
create a Critical Difference diagram for you.

## Storing experiments per seed.

If it is not feasible to run an entire evaluation of a method
on a stream. You can store the results per seed by specifying `SAVE_PER_FILE`
flag in `main.py`. You will then need to use `merge_csvs.py` to merge
the seed runs before running `stats_ranker.py`.

# Running Timing Benchmarks

To run the timing benchmarks, consult `benchmark_TNT.py`

# Generating Visualisations:

To generate the appropriate visualisations, consult:
`cd_diagram.py`, `mi_decay.py`, `TNT_filter_visualisations.py`,
`src/parameter_tuning_visualisations` and `src/RotatingMoonsVisualisation`
