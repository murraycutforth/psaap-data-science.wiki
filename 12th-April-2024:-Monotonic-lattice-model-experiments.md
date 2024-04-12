# Motivation

To investigate lattice models on the ignition prediction task, which enable the imposition of monotonicity constraints. How important are these constraints?

# Dataset and methods

We use a dataset of 155 low fidelity simulations, centered around a single set of nominal parameters. I use an existing implementation of lattice models, `pytorch-lattice`. I simply evaluate a different monotonicity constraint on each feature. As a baseline, a number of unconstrained sklearn classifiers are also evaluated.

# Results

## 1. Data distribution

These distributions are important to see how the monotonicity constraints are expected to affect results.

Training dataset:
![lf_ignition_train](https://github.com/murraycutforth/psaap-data-science/assets/11088372/ec2f2486-72b6-4ca1-a4bb-c1088b87633b)

Test dataset:
![lf_ignition_test](https://github.com/murraycutforth/psaap-data-science/assets/11088372/60f47f9d-d51c-4b8a-ac6e-f0cff299d837)


## 2. Lattice models results

|Trial|constraint_col|monotonicity|train_accuracy    |test_accuracy     |
|------|--------------|------------|------------------|------------------|
|0     |xi0           |increasing  |0.9537037037037037|0.7021276595744681|
|1     |xi0           |decreasing  |1.0               |0.7021276595744681|
|2     |xi1           |increasing  |1.0               |0.7872340425531915|
|3     |xi1           |decreasing  |0.9166666666666666|0.6170212765957447|
|4     |xi2           |increasing  |1.0               |0.7021276595744681|
|5     |xi2           |decreasing  |0.9814814814814815|0.7659574468085106|
|6     |xi3           |increasing  |1.0               |0.8297872340425532|
|7     |xi3           |decreasing  |0.9814814814814815|0.6595744680851063|
|8     |xi4           |increasing  |1.0               |0.8297872340425532|
|9     |xi4           |decreasing  |0.9722222222222222|0.6170212765957447|
|10    |None              |increasing  |1.0               |0.7659574468085106|
|11    |None              |decreasing  |1.0               |0.7659574468085106|

In general this makes sense. Xi4 (the delay time) is positively correlated with ignition, and imposing a monotonic increasing relationship improves test accuracy compared to having no constraints, while imposing a monotonic decreasing relationship degrades the model. The xi2 and xi3 results are a bit suprising, as that variable appears to have very little predictive power.


## 3. Baseline comparison

All methods use default parameters.

|Method|Train accuracy|Test accuracy|
|------|--------------|------------|
|Logistic regression    |0.90          |0.77 |
|Random Forest |1.0       |0.81 |
|Gradient boosting    |1.0          |0.81|
|SVC    |0.90         |0.78|
|MLP    |0.94         |0.85|


# Conclusions

On this type of small-data problem, lattice models perform similarly to baselines, with the additional benefit of monotonicity constraints. Can we translate the flexibility benefits of NNs into lattice models? 

The HLL variation (https://proceedings.neurips.cc/paper_files/paper/2022/file/47ed62021460f2e9bba7be3e74260090-Paper-Conference.pdf) is one such approach, in which the functional form of the lattice keypoints is adjusted so that they can be estimated using any model with outputs in (0, 1). The UMNN method (https://proceedings.neurips.cc/paper_files/paper/2019/file/2a084e55c87b1ebcdaad1f62fdbbac8e-Paper.pdf) is another, in which monotonicity is obtained by predicted the derivative of the function, and imposing that the derivative is always positive, although in this case the drawback is a numerical integration for every forward pass.


