# census-election-results
CSE150A Project

## PEAS/Agent Analysis
P: The most important metric would be predictive accuracy, whether or not my model accurately predicts the candidate party. Some way to quantify the quality of outputted probabilities (NLL, cross-entropy)
E: My agent operates in a static county-year dataset between the years 2000-2020. Missing values are possible
A: My agent outputs probabilities conditioned on some evidence.
S: The data entries from the Kaggle dataset, the agent would perceive selected features from the columns (year, age, income, etc.)

## Agent Setup, Data Preprocessing, Training Setup
In this project, we will be predicting winner (0 for democratic candidate winning, and 1 for republucan candidate winning). The main features we will be using as evidence in our CPTs is:
- avrg_age: age
  - different ages correlate with different voting tendencies
- year: year
  - can influence political sentiment 
- inctot: average annual individual income
  - economic conditions of counties can affect political affiliations, lower income counties may prioritize wage growth and job security
- ctz_stat_1_freq: percentage of US citizens
  - citizenship composition can correlate with political affiliations (immigration, border policies, etc.)
- educ_attain_3.0_freq: percentage of masters or professional certificate
  - education is associated with issue priority and media consumption, which can influence poltical affiliation
- empstat_1.0_freq: percentage of employed
  - counties with more unemployment/more economic instablility may lean towards one way or another

These are the following direct edges:
- year -> inctot
- year -> educ_attain_3.0_freq
- year -> empstat_1.0_freq
- year -> avrg_age
- year -> winner
- educ_attain_3.0_freq -> empstat_1.0_freq
- educ_attain_3.0_freq -> inctot
- empstat_1.0_freq -> inctot
- ctz_stat_1_freq -> winner
- educ_attain_3.0_freq -> winner
- empstat_1.0_freq -> winner
- inctot -> winner
- avrg_age -> winner

Predictions are done by computing: P(winner | E), where E is the observed feature values.
I used maximum likelihood estimation for the CPT entires. Let X_i be a variable in the network and let pi_i be its parent variables. The following is the Bayesian network factorization: 
P(X1, ..., Xn) = ∏_{i=1..n} P(Xi | πi)

The following is used to esimate the conditional probability tables (CPTs):
P(Xi = x | πi = u) = count(Xi = x AND πi = u) / count(πi = u)

I also used 'pgmpy' to compute CPTs and inference. It is a Python library used for probabilistic models, calculating P(winner | E). See the [pgmpy BayesianNetwork documentation](https://pgmpy.org/models/bayesiannetwork.html?utm_source=chatgpt.com)

```python
training_data, testing_data = train_test_split(df1, test_size = .2, random_state = 50)
target = 'winner'
predictors = ['inctot', 'year', 'avrg_age', 'educ_attain_3.0_freq', 'ctz_stat_1_freq', 'empstat_1.0_freq']

for c in predictors:
    training_data[c] = training_data[c].astype(str).str.strip().astype("category")
    testing_data[c] = testing_data[c].astype(str).str.strip().astype("category")

training_data[target] = training_data[target].astype(float).astype(int).astype("category")
testing_data[target]  = testing_data[target].astype(float).astype(int).astype("category")

edges = [(p, target) for p in predictors]
model1 = DiscreteBayesianNetwork(edges)

model1.fit(training_data[[target] + predictors], estimator = MaximumLikelihoodEstimator)
