# census-election-results
CSE150A Project

## Motivation and Problem Statement
2000, 2004, 2008, 2012, and 2016 -- these years should sound familiar, as they are all presidential election years. Every 4 years, when the election comes around again, we ask the same age old question: "Who did you vote for?" There are demographic and socioeconomic factors that influence what candidate party is chosen at a county-level. These features include: age, income, citizenship composition, education, and related county characteristics are all associated with which party wins in a county. This project aims to learn the dependency structure among many different variables and tries to make predictions about county-level winners. 
Uncertainty modeling is important because ddemographic and socioeconomic variables can't predict election outcomes in a perfect way. If 2 different counties showcase similar incomes, education levels, and other census-type data, they could still vote for different political parties. There are many unobserved influences, noisy data, and real-world context that goes into an intricate task such as this. A probablistic model like a Baesian network is helpful in this case because the results are interpretable and expresses uncertainty through probabilities. BNs express how confident it is in a county outcome and how likely different outcomes are under different observed conditions.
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

## Latent Variable
The latent variable here is the county's underlying poltiical affiliation/leaning. There is no column in the Kaggle dataset that directly says how conservative or liberal a certain county is. Let's call this variable Z. Z helps explain how some of these features in our BN such as inctot, educ_attain_3.0_freq, and empstat_1.0_freq have consistent patterns when they are paired with winner. For example, a more democratic-leaning county will likely show higher educational attainment and a different citizen composition than a more Republican leaning one. In my BN, Z would act as a hidden node that directly influences most predictors, specifically educ_attain_3.0_Freq, inctot, empstat_1.0_freq, and ctz_stat_1_freq. We can infer Z probabilistically from the observed feature values.

## Temporal Data Construction
I converted the original tabular dataset into a sequential format by treating each county as a separate sequence over time. I used county_fips as the sequence identifier then sorted all rows within each county by year in ascending order (2000 -> 2004 -> 2008 -> 2012 -> 2016 -> 2020). Demographic and political composition evolves over time within a county, so adjacent election cycles can be dependent rather than looking at them as independent samples. In terms of discretization, my features are represented as 3 separate interval bins. This conversion preserves the information between lower and higher values while allowing us to do categorical emissions.

## HMM Implementation
I employed a Hidden Markov Model and estimate its paramter using EM. Each county is treated as a sequence over time.
There is an initial state distribution, transition matrix, and emission matrix that needs to be computed. The initial state distribution, pi, here is the probability that a county begins in a hidden state i at the first observed year. The transition matrix, which we will call A here, is how likely the county's latent political affiliation stays the same or switches from one election cycle to the next. The emission matrix, which we call B here, is how likely a hidden state is generation some observation.

## Inference
After estimating the HMM parameters, pi, A, B, I implemented Viterbi's to performance inference on the model. Viterbi computes the most likely hidden-state sequence, which here would output some label for each county-year. For example, something like [0, 0, 0, 0] would show that a county's latent political regime is stable across political cycles.

## Evaluation and Reflection
I compared the Viterbi-decoded states to the ground-truth election outcome, the feature "winner". I mapped the decoded state first to party labels. I computed the accuracy by comparing the "winner" labels to the predicted labels (0 = Democrat, 1 = Republican). In words, this comparison would be equivalent to something like "Does the political state inferred from demographic sequences correspond to the actual political party that wins the election in said county-year?"
We get to see some meaningful improvement.
```python
state_means = decoded_df.groupby("decoded_state")["winner"].mean()
rep_state = state_means.idxmax() 

decoded_df["pred_winner"] = (decoded_df["decoded_state"] == rep_state).astype(int)

accuracy = (decoded_df["pred_winner"] == decoded_df["winner"]).mean()

majority = int(decoded_df["winner"].mean() >= 0.5)   
baseline_accuracy = (decoded_df["winner"] == majority).mean()
```
I observed that the accuracy of the HMM was 57.13% and the baseline accuracy was 51.14%. We see a meaningful improvement of around 6 percent!
The hidden markov model captures temporal dependence across election years. My previous Bayesian Network assumes that each election year per county was independent of each other, even though in reality we know that this is not the case. HMM introduces a hidden state Z and a transition matrix A, which models how a county being more blue or red changes from one election cycle to the next.
There are somme additional assumptions that we need for a model such as HMM. The first is that the next hidden state only depends on the current hidden state (Markov assumption). Another is conditional independence of observations given the hidden state. The BN does not require these assumptions.
