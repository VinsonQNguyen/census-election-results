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

Linked below is the directed acyclic graph created:
![DAG](my_dag.png)

Predictions are done by computing: P(winner | E), where E is the observed feature values.
I used maximum likelihood estimation for the CPT entires. Let X_i be a variable in the network and let pi_i be its parent variables. The following is the Bayesian network factorization: 
P(X1, ..., Xn) = ∏_{i=1..n} P(Xi | πi)

The following is used to esimate the conditional probability tables (CPTs):
P(Xi = x | πi = u) = count(Xi = x AND πi = u) / count(πi = u)

I also used 'pgmpy' to compute CPTs and inference. It is a Python library used for probabilistic models, calculating P(winner | E). See the [pgmpy BayesianNetwork documentation](https://pgmpy.org/models/bayesiannetwork.html?utm_source=chatgpt.com)

## Training Model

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
```
Above is a code snippet of how I trained the model. Using sklearn's train_test_split function, I used an 80/20 split to split the data for training and testing, respectively. 
The feature "winner" is the feature we are trying to predict. The predictors is an array of features that we are using to predict "winner". 
Predictors are converted to categorical (discrete) values that so CPTs can be calculated.
I defined the model as a DiscreteBaysesianNetwork from pgmpy and then we "train" by fitting the training data to the model.

## Conclusion/Results
```python
inference = VariableElimination(model1)
winner_states = model1.get_cpds(target).state_names[target]
print("Winner states:", winner_states)
positive_label = max(winner_states) # republican
print(positive_label)
# P(winner = positive label | evidence)
def predict_positive(row):
    evidence = {p: row[p] for p in predictors}
    q = inference.query([target], evidence = evidence)
    states = q.state_names[target]
    return float(q.values[states.index(positive_label)])
test_eval = testing_data[[target] + predictors]
test_eval["predict_pos"] = test_eval.apply(predict_positive, axis=1)
test_eval["predicted_winner"] = (test_eval["predict_pos"] >= .50).astype(float)
```
After we have trained our bayesian network, we do inference using pgmpy's VariableElimination that answers queries like P(winner | evidence). We label the republican party as the "positive" party, or 1 = Republican. The custom function, predict_positive, does inference row by row of our testing dataset. We create two new columns, "predict_pos" and "predicted_winner". "predict_pos" is the estimated probability the winner is our positive class, Republican. Predicted winner is that probability converted to a predicted label, 0 or 1. If P(Republican | evidence) >= .50, then we predict Republican (1), else Democrat (0).

We achieve an accuracy of 67.07% on the testing data set, which is a lot better than the baseline accuracy we see below when we just taking the majority winning political party in the training set and apply it to the testing set (achieves an accuracy of around 50.60%).
```python
majority_winner = int(training_data['winner'].astype(float).mean() >= .50)
if majority_winner == 0:
    print("0 / Democrat")
elif majority_winner == 1:
    print("1 / Republican")

baseline_accuracy = (testing_data['winner'].astype(int) == majority_winner).mean()
print("Baseline Accuracy is:", baseline_accuracy)
```
In short, we do a lot better than our baseline model.
We see that the baseline model performs around 50%, meaning that data is fairly balanced.

## Potential Improvements
The first potential improvement is how I utilized year as a feature in this Bayseian Model. Because I incorporated year into the training and testing split, there can be some leakage across time periods. In the future, I can create time-series data and split up the data on earlier and later years. Year can be highly informative of trends happening that year and forces the model to learn trends that will not generalize to other years.

Although logistic loss isn't super interpretive, especially in this scenario, I used it as a loss function while I was developing this model. I saw when I binned the continuous variables into 4/5 bins, logistic loss would blow up. I suspect the model would predict very confident probabilites in one direction or the other, and log loss penalizes this very heavily. So outside of using fewer bins, which causes some loss of information, I could use fewer predictors for winners or use smoothing to prevent loss from "blowing up".

## Latent Variable
The latent variable here is the county's unerlying poltiical affiliation/leaning. There is no column in the Kaggle dataset that direclty says how conservative or liberal a certain county is. Let's call this variable Z. Z helps explain how some of these features in our BN such as inctot, educ_attain_3.0_freq, and empstat_1.0_freq have consistent patterns when they are paired with winner. For example, a more democratic-leaning county will likely show higher educational attainment and a different citizen composition than a more Republican leaning one. In my BN, Z would act as a hidden node that directly influences most predictors, specifically educ_attain_3.0_Freq, inctot, empstat_1.0_freq, and ctz_stat_1_freq. We can infer Z probabilistically from the observed feature values.

## Temporal Data Construction
I cancelled the o
