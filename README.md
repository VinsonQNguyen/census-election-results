# census-election-results
CSE150A Project

## Motivation and Problem Statement
2000, 2004, 2008, 2012, and 2016 -- these years should sound familiar, as they are all presidential election years. Every 4 years, when the election comes around again, we ask the same age old question: "Who did you vote for?" There are demographic and socioeconomic factors that influence what candidate party is chosen at a county-level. These features include: age, income, citizenship composition, education, and related county characteristics are all associated with which party wins in a county. This project aims to learn the dependency structure among many different variables and tries to make predictions about county-level winners. 
Uncertainty modeling is important because demographic and socioeconomic variables can't predict election outcomes in a perfect way. If 2 different counties showcase similar incomes, education levels, and other census-type data, they could still vote for different political parties. There are many unobserved influences, noisy data, and real-world context that goes into an intricate task such as this. A probablistic model like a Baesian network is helpful in this case because the results are interpretable and expresses uncertainty through probabilities. BNs express how confident it is in a county outcome and how likely different outcomes are under different observed conditions.
Non probablistic approaches have rigid predictions and don't describe how certain or uncertain a prediction is. We also aren't able to see how certain features support predictions and the conditional dependencies variables can have. Bayesian networks give a more interpretable framework under uncertainty and doesn't force a binary answer. 

## PEAS/Agent Analysis
P: The most important metric would be predictive accuracy, whether or not my model accurately predicts the candidate party. Some way to quantify the quality of outputted probabilities (NLL, cross-entropy)
E: My agent operates in a static county-year dataset between the years 2000-2020. Missing values are possible
A: My agent outputs probabilities conditioned on some evidence.
S: The data entries from the Kaggle dataset, the agent would perceive selected features from the columns (year, age, income, etc.)

## Dataset & Preprocessing
We will be using a Kaggle dataset with demographic information scraped from the US Census website with numerous county-level features (linked below).
[US Census and Election Results (2000-2020)](https://www.kaggle.com/datasets/minhbtnguyen/us-census-for-election-predictions-20002020)

This dataframe has 7526 rows and 45 different columns, including one named "winner". In this project, we will be predicting winner (0 for democratic candidate winning, and 1 for republucan candidate winning) given county level demographic and socioeconomic features from U.S. census data. This model learns probabilistic relationships among varaibles then uses these relationships to estimate the probability that a county is won by a particular party.

The main features we will be using as evidence in our CPTs is:
- avrg_age: age (continuous)
  - different ages correlate with different voting tendencies
- year: year (categorical)
  - can influence political sentiment 
- inctot: average annual individual income (continuous)
  - economic conditions of counties can affect political affiliations, lower income counties may prioritize wage growth and job security
- ctz_stat_1_freq: percentage of US citizens (continuous)
  - citizenship composition can correlate with political affiliations (immigration, border policies, etc.)
- educ_attain_3.0_freq: percentage of masters or professional certificate (continuous)
  - education is associated with issue priority and media consumption, which can influence poltical affiliation
- empstat_1.0_freq: percentage of employed (continuous)
  - counties with more unemployment/more economic instablility may lean towards one way or another
 
I chose these key features from domain knowledge and to reduce some redundancy. I chose a smaller subset of features that are widely recognized to be associated with political behavior and electoral outcomes. Some variables also have overlapping information such as percentages of a certain citizenship status.

Taking a look at the full dataframe, we see that 5856 of the rows are missing a county name and winner. It appears that these rows are missing these columns by design, so we will opt to just drop these rows using the following code snippet
```python
df[df['winner'].notna()
```
We are still left with over 1000 rows to work with, so the dataset remains large enough to support meaningful learning and probability estimation.

With the exception of year (2000, 2004, 2008, etc.), all of our variables are continuous. We need to convert these into categorical bins because our model requires discrete variables and discrete CPTs. If we didn't there would theoretically be an infinite number of probabilities.
```python
for feature in cont_variables:
    full_df[feature] = pd.qcut(full_df[feature], q = 3, duplicates = 'drop')
```

## Model Choice & Methodology
In this project, we will be deploying a Bayesian Network. We used accuracy as the evaluation metrtic for both of our models so we could compare them. Between the Hidden Markov Model and the Bayesian Network previous implemented, we see that the accuracy of the BN was higher than the HMM (67.1% vs. 57.1%).

Specifically, the model is a discrete Bayesian Network, which we will use to represent the joint distribution ofa  set of county-level variables using a directed acyclic graph (DAG). Each node corresponds to a feature in the dataset. Each directed edge encodes a conditional dependence between two variables. Below linked is an example diagram of a discrete BN network

![Example Bayesian Network](bn_diagram.png)

For example: The feature/node Grade has parents Intelligence and Difficulty. Simply put, Grade in this model is a feature that is affected by Intelligence and Difficulty (course difficulty).

Predictions are done by computing: P(winner | E), where E is the observed feature values.
I used maximum likelihood estimation for the CPT entires. Let X_i be a variable in the network and let pi_i be its parent variables. The following is the Bayesian network factorization: 
P(X1, ..., Xn) = ∏_{i=1..n} P(Xi | πi)

We do CPT estimation in Bayesian networks using maximum likelihood estimation (MLE), choosing CPT values that makes the observed dataset most likely. In a dataset with no missing variables, we can use the observed relative frequencies. 

The following is used to esimate the conditional probability tables (CPTs):
P(Xi = x | πi = u) = count(Xi = x AND πi = u) / count(πi = u)

I also used 'pgmpy' to compute CPTs and inference. It is a Python library used for probabilistic models, calculating P(winner | E). See the [pgmpy BayesianNetwork documentation](https://pgmpy.org/models/bayesiannetwork.html?utm_source=chatgpt.com)

### Assumptions
- We are assuming that the joint distribution can be represented by a DAG. In other words, we assume that our data's distribution to factor as a product of conditional probabilities.
- We assume that the rows of data from each county (observations) are independentally and identically distributed, and that this distribution is stable across all samples and reasonably representative of the population
- We assume conditional independence between certain features are valid.
- Local Markov assumption: each varaible depends only on its parents

### Inference Procedure
For each county, we treat the subset of features we chose above as the observed evidence. 

### Evaluation Strategy

### Model Improvements
Predicting election outcomes at a county-level is a intricate task that a model with only a handful of features will be able to fully emulate. Election outcomes depend on more than just census features (political history, religion, media, modern trends, local issues, etc.). 

Many of the variables were discretized for the purposes of the Bayesian Network. Although this process makes the model less computationally expensive and interpretable, it simplifies features such as income and age. We can do feature-specific bins, where we choose the number of bins separately for each feature. Previously, we chose a bin count of 3 for all features.

We manually chose the features that would go into this model from the 40+ different features from the original Kaggle dataset. We did this through domain knowledge and tried to pick features that would reduce redundancy. However, different feature and edge choices could lead to different conclusions. The final network is partly shaped by our own modeling decisions rather than all of the data. A better, more robust version of this project could be to compare many feature subsets to test the best features. 
Like previously mentioned, many census variables measure similar ideas. Instead of manually getting rid of features we saw as redundant, we can actually test this be checking correlations or mutual information between candidate features. 

We are using one Bayesian Network across multiple election years. We are assuming the same dependency structure across all years (2000-2020). However, the relationship between census features and county winners may not be constant throughout time. We could separate our model into different years. This would allow the structure and probabilities to adapt to each year’s political context.
