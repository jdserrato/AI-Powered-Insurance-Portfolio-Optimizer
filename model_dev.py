import pandas as pd
import numpy as np
import math



# load historical customer data
customer_data = pd.read_csv('./data/customer_data.csv', index_col=None)
customer_claims = pd.read_csv('./data/customer_claims.csv', index_col=None)


# write your code to develop your agent program here.
# you can, of course, add additional .py files as needed.

data = customer_data.join(customer_claims) #combining the customers data with wether or not they made a claim (index 21)

Y = data['claim'].values
X = data.drop(['claim', 'coverage_amount'], axis = 1).values #drops the column of claim (holds metrics) coverage amount was causing overflow

def logistic_function(X, weights, bias):

    weighted_sum = np.dot(X, weights) + bias
    prediction = 1 / (1 + np.exp(-weighted_sum))     #slide 30 supervised learning
    return prediction #number between 0 and 1 which is the probability a customer will make a claim

def train_logistic_regression(X, Y, learning_rate=0.01, repeats=2000):

    num_samples, num_features = X.shape #returns (rows,columnes)

    # w & b initialized to zero
    weights = np.zeros(num_features)
    bias = 0.0

    for step in range(repeats):
        predictions = logistic_function(X, weights, bias) #making predictions for each cusromer
        errors = predictions - Y # this is the difference in our guesses for each clients probability of making a claim vs if they actually made one 
                                 # if positive we guessed too high and vis versa
        weight_changes = np.dot(X.T, errors) / num_samples #transpose to get the shape the same ie x is rows,column and errors is row so we need X rows to match with errors 
        bias_change = np.mean(errors) #will tell us how high or how low we are guessing on average
        # update weights and bias 
        weights -= learning_rate * weight_changes #gradient descent also numpy is overpowered what the hell
        bias -= learning_rate * bias_change
      
    return weights, bias

print("Starting training to become flithy rich")
trained_weights, trained_bias = train_logistic_regression(X, Y)

print("Trained Weights:")
print(trained_weights)
print("Trained Bias:")
print(trained_bias)


print("Finished training time to capitalize")
#save model here



#//////////info about metrics below


# print("\n--- Customer Data Info Summary ---")
# customer_data.info()

# print("\n--- Customer Claims Info Summary ---")
# customer_claims.info()

# print("\n--- Customer data Info Summary ---")
# data.info()



# --- Customer Data Info Summary ---
# <class 'pandas.core.frame.DataFrame'>
# RangeIndex: 100000 entries, 0 to 99999
# Data columns (total 21 columns):
#  #   Column                                          Non-Null Count   Dtype  
# ---  ------                                          --------------   -----  
#  0   Age of policyholder                             100000 non-null  float64
#  1   Annual income                                   100000 non-null  float64
#  2   Annual mileage driven                           100000 non-null  float64
#  3   Body mass index                                 100000 non-null  float64
#  4   Credit score                                    100000 non-null  float64
#  5   Daily cigarette consumption                     100000 non-null  float64
#  6   Exercise frequency                              100000 non-null  float64
#  7   Home age                                        100000 non-null  float64
#  8   Home size                                       100000 non-null  float64
#  9   Mean salary in customer's postal code           100000 non-null  float64
#  10  Number of dependents                            100000 non-null  float64
#  11  Past claim frequency in customer's postal code  100000 non-null  float64
#  12  Peak traffic levels in customer's city          100000 non-null  float64
#  13  Proximity to emergency services                 100000 non-null  float64
#  14  Time at current job                             100000 non-null  float64
#  15  Vehicle age                                     100000 non-null  float64
#  16  Vehicle engine size or horsepower               100000 non-null  float64
#  17  Weekly alcohol consumption                      100000 non-null  float64
#  18  Years of driving/ownership experience           100000 non-null  float64
#  19  Years with current insurer                      100000 non-null  float64
#  20  coverage_amount                                 100000 non-null  int64    ***************************was causing overflow error in logistic function so i dropped it