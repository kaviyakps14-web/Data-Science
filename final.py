#1st Program

# Importing the lobabries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
# loading the datasets
data1=pd.read_csv('Assignment2/dataset1(1).csv')
data2=pd.read_csv('Assignment2/dataset2(1).csv')
print(data1.shape)
print(data2.shape)

#2nd Program

# Converting data/time fields into dattime format
time_cols=['start_time','start_time','rat_period_end','sunset_time']
# using for loop to convert to datetime
for col in time_cols:
  data1[col]=pd.to_datetime(data1[col])
# date set2
data2['time']=pd.to_datetime(data2['time'])
# cehking the missing values in each column in all the data
print("Missing values in data1")
print(data1.isnull().sum())
print("Missing values in data2\n")
print(data2.isnull().sum())
# remove  the missing values
data1.dropna(inplace=True)
data2.dropna(inplace=True)

#3rd Program

# Data preprocesing
# converting some feature to categorical
for i in ['risk','reward','month','season','habit']:
  if i in data1.columns:
    data1[i]=data1[i].astype('category')
  if i in data2.columns:
    data2[i]=data2[i].astype('category')

# data informations
print(data1.info())
print(data2.info())

#4th Program

# summary for data set one
data1.describe()


#5th Program

# frequency tabes for categorical featiures in data1
for i in ['risk','reward','month','season','habit']:
  print(data1[i].value_counts())

#6th Program

# data set 2
data2.describe()

#7th Program

# frequency tables for categorical features in data2
for i in ['month']:
  print(data2[i].value_counts())

#8th program
data2.columns

#9th program

# proportion ze test to  test the claim
# Null hypothesis: avoidant bats make up 50% (p0 = 0.5)
from statsmodels.stats.proportion import proportions_ztest

# Count number of risk-avoidant bats (risk = 0)
n_avoid = sum(data1['risk'] == 0)
n_total = data1['risk'].notna().sum()  # Total number of valid risk entries

# Null hypothesis: avoidant bats make up 50% (p0 = 0.5)
count = n_avoid
nobs = n_total
value_null = 0.5

# One-sided z-test (alternative: proportion > 0.5)
stat, pval = proportions_ztest(count, nobs, value_null, alternative='larger')

print(f"Z-statistic: {stat:.4f}")
print(f"One-sided p-value: {pval:.4f}")

#10th program

#print frequency table for the risk column
risk_counts=data1['risk'].value_counts()
print(risk_counts)
# plot the results in acomparative bar plot
sns.countplot(x='risk', data=data1)
plt.title("Frequency of Risk-Avoiding vs Risk-Taking Bats")
plt.xlabel("Risk Behaviour (0 = Avoid, 1 = Take Risk)")
plt.ylabel("Number of Observations")
plt.show()

#11th program

from scipy.stats import t


group_means = data1.groupby('risk')['bat_landing_to_food'].mean()
print(group_means)
group_stds = data1.groupby('risk')['bat_landing_to_food'].std()
group_ns = data1.groupby('risk')['bat_landing_to_food'].count()

ci_bounds = t.ppf(0.975, group_ns - 1) * (group_stds / np.sqrt(group_ns))

plt.bar(['Avoid (0)', 'Take Risk (1)'], group_means, yerr=ci_bounds, capsize=5)
plt.title("Mean Time to Food by Risk Group (95% CI)")
plt.ylabel("Seconds")
plt.show()

#12th program
# chi-square test to test assocation between risk and reward
from scipy.stats import chi2_contingency

# Create a contingency table
contingency_table = pd.crosstab(data1['reward'],data1['risk'])
# contingency_table
# Perform the Chi-square test
chi2, p, dof, expected = chi2_contingency(contingency_table)

print("Chi-square statistic:", chi2)
print("P-value:", p)


# Visualisation - Reward vs Risk
sns.countplot(data=data1, x='risk', hue='reward')
plt.title("Reward Outcome by Risk-Taking Behaviour")
plt.xlabel("Risk (0 = Avoidance, 1 = Risk-Taking)")
plt.ylabel("Count")
plt.legend(title="Reward (0 = No, 1 = Yes)")
plt.show()

#13th program

#columns in data 2
data2.columns
#

#14th program

# Scatter plot of rat_arrival_number against bat_landing_number
plt.figure(figsize=(10, 6))
sns.scatterplot(y='bat_landing_number', x='rat_arrival_number', data=data2)
plt.title('Bat Landing Number vs Rat Arrival Number')
plt.ylabel('Bat Landing Number')
plt.xlabel('Rat Arrival Number')
plt.show()

#15th program

# Bat landing number againsts hours after sunsets
plt.figure(figsize=(10, 6))
sns.scatterplot(y='hours_after_sunset', x='bat_landing_number', data=data2)
plt.title('Hours After Sunset vs Bat Landing Number')
plt.ylabel('Hours After Sunset')
plt.xlabel('Bat Landing Number')
plt.show()

