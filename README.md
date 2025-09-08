# APRIL

Welcome to APRIL benchmark repo!

Paper reference:

Here you can find:
- APRIL.py :  The main APRIL code, all set for a long run spanning all \{D,B,train_seed\}.
- APRIL_singlerun.ipynb :  The same APRIL code, set for a single run with custom hyperparameters.
- functions.py :  A summary of all useful functions.
- read_losses.ipynb :  A simple notebook to perform loss plots.
- test_O3.ipynb :  A notebook to test saved models on the O3 distribution test dataset.
- models_and_plots :  The folder where models, run and test results are saved. Inside the subdivision is done as
    - multirep_long :  The folder containing models and run results (data\{D\}\_batch\{B\}/repdata1\_reptrain\{train seed\}/factors)
    - test :  Test results on O3 distribution.