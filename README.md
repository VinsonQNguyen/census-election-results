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
- Local Markov assumption: each variable depends only on its parents

### Inference Procedure
For each county, we treat the subset of features we chose above as the observed evidence. We will be using variable elimination to compute the posterior distribution of winner. Variable elimination is an inference algorithm for Bayesian networks that takes evidence, sums out variables that aren't relevant, and computes the resulting probability distribution. We define winner_states as the target variable, winner.
```python
inference = VariableElimination(model1)
winner_states = model1.get_cpds(target).state_names[target]
```
There should be a negative and positive class for this. Since the winner states are 0.0 and 1.0, we will definite the positive class as 1.0, which is the "Republican" party, as defined in the Census data.

We will then use the function below, predict_positive, to take each observation and based on the features, what is the likely outcome.
```python
def predict_positive(row, inference):
    evidence = {p: row[p] for p in predictors}
    q = inference.query([target], evidence = evidence)
    states = q.state_names[target]
    return float(q.values[states.index(positive_label)])
```

### Evaluation Strategy
We will use a held-out test set to test the classifcation accuracy. Variable Elimination was used to compute the posterior probability of the positive class for winner. We convert this posterior to a binary prediction using .5 as a threshold (>= .5, we predict 1.0/Republican, otherwise we preduct 0.0/Democrat). We compare these predicted labels to the ground truth labels and compute the accuracy (correctly classified county winners / total counties). We will also be looking at log loss, which looks at the accuracy of the predicted probabilities.

```python
test_eval = testing_data[[target] + predictors]
test_eval["predict_pos"] = test_eval.apply(predict_positive, axis=1)
test_eval["predicted_winner"] = (test_eval["predict_pos"] >= .50).astype(float)
true = (test_eval["winner"] == positive_label).astype(int).to_numpy()
predicted = test_eval["predicted_winner"].astype(int).to_numpy()

accuracy = (true == predicted).mean()
accuracy

true = (test_eval["winner"] == positive_label).astype(int).to_numpy()
predicted = test_eval["predict_pos"].to_numpy()
ll = log_loss(true, predicted)
ll
```

### Model Improvements
Predicting election outcomes at a county-level is a intricate task that a model with only a handful of features will be able to fully emulate. Election outcomes depend on more than just census features (political history, religion, media, modern trends, local issues, etc.). 

Many of the variables were discretized for the purposes of the Bayesian Network. Although this process makes the model less computationally expensive and interpretable, it simplifies features such as income and age. Previously, we chose a bin count of 3 for all features. We can do feature-specific bins, where we choose the number of bins separately for each feature. 

We manually chose the features that would go into this model from the 40+ different features from the original Kaggle dataset. We did this through domain knowledge and tried to pick features that would reduce redundancy. However, different feature and edge choices could lead to different conclusions. The final network is partly shaped by our own modeling decisions rather than all of the data. A better, more robust version of this project could be to compare many feature subsets to test the best features. 
Like previously mentioned, many census variables measure similar ideas. Instead of manually getting rid of features we saw as redundant, we can actually test this be checking correlations or mutual information between candidate features. 
Also, we are assuming that each variable depends only on its parents, or the local markov assumption. This can be overly restrictive at times and not capture the true relationship between certain features.

We are using one Bayesian Network across multiple election years. We are assuming the same dependency structure across all years (2000-2020). However, the relationship between Census features and county winners may not be constant throughout time. We could separate our model into different years. This would allow the structure and probabilities to adapt to each year’s political context.

In this project, we will be conducting a more systematic approach to look at relevant features to improve on the intial accuracy

**NOTE: I tried working on improving binning, but it seemed that using just 3 bins across all features resulted in the best predictive accuracy. I will talk more about this in the conclusion.**

**NOTE: I also tried working on adding some more relevant features, but found that none showed any statistically significant improvement. I will talk more about this in the conclusion.**

## Training and Implementation
We use sklearn's train_test_split function to split the dataframe into training and testing data, with a testing size of 20%.
```python
training_data, testing_data = train_test_split(df1, test_size = .2, random_state = 50)
```
The feature "winner" is the feature we are trying to predict. The predictors is an array of features that we are using to predict "winner". 
Predictors are converted to categorical (discrete) values that so CPTs can be calculated.
I defined the model as a DiscreteBaysesianNetwork from pgmpy and then we "train" by fitting the training data to the model.

```python
edges = [(p, target) for p in predictors]
model1 = DiscreteBayesianNetwork(edges)
model1.fit(training_data[[target] + predictors], estimator = MaximumLikelihoodEstimator)
inference1 = VariableElimination(model1)
winner_states = model1.get_cpds(target).state_names[target]
```

We will also look at Bayesian parameter estimation in pgmpy instead of using MLE. We will see if accuracy and or log loss improves with this over MLE.
The estimator adds a prior, which smooths learned CPTs to avoid overly extreme estimates. The prior_type, "BDeu", is the specific prior we are using, Bayesian Dirichlet. This spreads the prior mass uniformly across the states of the CPTs. Finally, equivalent_sample_size controls how strong the prior is. A larger value means stronger smoothing, while a smaller value means the model stays closer to empirical counts. 
See the [pgmpy Bayesian Estimator documentation](https://pgmpy.org/param_estimator/bayesian_est.html?utm_source=chatgpt.com)
```python
edges = [(p, target) for p in predictors]
model2 = DiscreteBayesianNetwork(edges)
model2.fit(
    training_data,
    estimator=BayesianEstimator,
    prior_type="BDeu",
    equivalent_sample_size=5
)
inference2 = VariableElimination(model2)
winner_states = model2.get_cpds(target).state_names[target]
```
Inference is performed similarly with VariableElimination.

### Hyperparameters
There are many hyperparamaters/modeling choices to be considered
- Feature subset: we looked into adding other features to improve model accuracy, however none of them added any significant improvements.
- Discretization: we used 3 bins for each of the continuous variables. Adding extra bins seemed to discrete the predictive accuracy of our models, so we stuck with 3.
- Training-testing split: 80/20 training and testing split is conventional for training models.
- Network Structure: this is the parent-child relationships in the network. Using chi_square test from pgmpy, see the [pgmpy ci documentation](https://pgmpy.org/structure_estimator/pc.html?utm_source=chatgpt.com), we tested conditional independence tests on our chosen features.
```python
alpha = .05

vars_bn = ["year"] + cont_variables + ["winner"]
df_ci = full_df[vars_bn].copy()

# Make year/winner categorical
df_ci["year"] = df_ci["year"].astype("category")
df_ci["winner"] = df_ci["winner"].astype("category")

rows = []
cols = list(df_ci.columns)
n = len(cols)

for i in range(n):
    X = cols[i]
    for j in range(i + 1, n):
        Y = cols[j]
        stat, p, dof = chi_square(X, Y, Z=[], data=df_ci, boolean = False)
        rows.append({
            "X": X, "Y": Y, "Z": "",
            "p_value": float(p),
            "independent": bool(p > alpha)
        })

        if X != "year" and Y != "year":
            stat, p, dof = chi_square(X, Y, Z=["year"], data=df_ci, boolean = False)
            rows.append({
                "X": X, "Y": Y, "Z": "year",
                "p_value": float(p),
                "independent": bool(p > alpha)
            })
ci_results = pd.DataFrame(rows)
```
- We found the following: year and ctz_stat_1_freq are marginally independent, inctot and avrg_age are conditionally independent given year, and avrg_age and educ_attain_3.0_freq are marginally independent. Using this information, we were able to create a DAG that was able to model these dependencies.
- Linked below is the directed acyclic graph created:
![DAG](my_dag.png)
  
- Parameter Estimation: In this project, we will be looking at two different ways to learn CPTs, MLE counts and Bayesian estimation.

## Results and Conclusion 
The two main quantitative measures we looked at were accuracy and logistic loss.
The following is the results for our first Discrete Bayesian Network using MLE.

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

We use the same code snippet above to test the performance of the second Discrete Bayesian Network, but instead using Bayesian estimation. Surprisingly, we get the exact same accuracy, of 67.07%

However, when looking at log loss, we see the models perform differently.
```python
true = (test_eval["winner"] == positive_label).astype(int).to_numpy()
predicted = test_eval["predict_pos"].to_numpy()
ll = log_loss(true, predicted)
ll
```
The log loss of the first model was 4.17, while the log loss of the second model was 1.05.
Why is this? Accuracy only looks at the final predicted class. However, the confidence of each outcome can differ greatly.
For example: if Model 1 had given a probability of .51 while Model 2 had given a probability of .99, these both would have been classified as a positive class (Republican). Model 2, however, is clearly more confident in its prediction. 
Log loss punishes a model when it assigns low probabilities to the true label, and it punishes overconfidence in wrong answers.
In short, the first model was likely making overconfident mistakes, which can happen when CPTs are learned from MLEs with sparse/limited data.

Both models still fail on a significant portion of the data. This likely reflects the limitations we discussed above and how our model wasn't able to fully emulate the complexity of election outcomes. County-level voting is influenced by many factors not captured in our dataset.
When trying out different number of bins for each features, we failed to get anything that outperformed the uniform 3 bins across all continuous features. However, there still may be a better way for variables to get binned, and this can be revisited in a future time.
We mentioned above that we are trying to capture multiple election years into one network, simplifying the dependency strucuture across all years. We could fit separate models for different election years in the future.
We can also look into different models such as gradient boosting or random forests to see if these perform better along numerous metrics. 

Overall, Bayesian networks perform well by improving over the baseline, but still have clear limitations in its predictive accuracy. The demographic and socioeconomic variables in the dataset capture a useful predictive signal, but it doesn't tell the full story.

Comparing to the Hidden Markov Model we deployed in the previous milestone, we see that both our Bayesian Networks do significantly better (67.07% vs. 57.1%). HMMs seem to be the wrong shape of model for this dataset. HMMs work better when your data is a true sequence over time with underlying hidden states that evolve from one step to the next. A HMM assumes a present hidden state depends only on the previous, but county voting behavior in reality doesn't work like this. 

### Best Model + Implications
Our strongest overall model was the Discrete Bayesian Network using Bayesian parameter estimation. This model tied for the highest accuracy, 67.07%, while also achieving a much lower log loss of 1.05 compared with 4.17 for the MLE-based Bayesian network. The Bayesian-estimated model produced stronger and better-calibrated probability estimates. Conceptually, a Bayesian network works well to model dependencies among variables rather than treating all features as independent. Adding on Bayesian estimation also improves the stability of the learned CPTs by smoothing sparse counts. This especially helps with our discretization, which easily produces low-count CPT entries that would create overconfident mistakes in MLE, leading to lower log loss.

Our results show that county-level election outcomes are not random, and there are variables that contain predictive signals. However, the improved but moderate accuracy shows that election outcomes are influenced by factors beyond what Census variables alone. 
This is why a probabilistic approach is valuable. A Bayesian Network attaches a probability to each outcome and lets us see "borderline" counties. This is important because in problems such as elections, it is better to have more than just a simple yes/no prediction. A probabilistic approach struggles when CPTs are very sparse, relationships change over time, and true relationships are much more complex than what a Bayesian Network can model. 

## Citations and AI Disclosure
Libaries
- pandas
- numpy
- scikit-learn
- pgmpy
- matplotlib

External Resources
- Kaggle
- [US Census and Election Results (2000-2020)](https://www.kaggle.com/datasets/minhbtnguyen/us-census-for-election-predictions-20002020)
- pgmpy documentation
- Lecture slides

Generative AI
- ChatGPT (OpenAI) for debugging and concept clarification (Bayesian networks, HMMs, etc.)
