import pandas as pd
import numpy as np
import math
from sklearn.model_selection import KFold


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

def train_logistic_regression(X, Y, learning_rate=0.1, repeats=2000):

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


#*** maybe use this to improve model accuracy during fidgeting by removing features?
        # #checking accuracy every once in a while
        # if step % 100 == 0:
        #     predicted_classes = (predictions >= 0.5).astype(int)
        #     accuracy = np.mean(predicted_classes == Y)  #(TP + TN)/(P+N)
        #     print(f"Step {step}: Accuracy = {accuracy:.4f}")

      
    return weights, bias



print("Starting training to become flithy rich\n")
print("Starting Cross Validation")

k = 5  # number of folds
kf = KFold(n_splits=k, shuffle=True, random_state=1) # Set a random_state for reproducible results ??????????????????????????????????????????????
#https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.KFold.html#sklearn.model_selection.KFold
# shufflebool, default=False
# Whether to shuffle the data before splitting into batches. Note that the samples within each split will not be shuffled.
# random_stateint, RandomState instance or None, default=None
# When shuffle is True, random_state affects the ordering of the indices, which controls the randomness of each fold. Otherwise, this parameter has no effect. Pass an int for reproducible output across multiple function calls. See Glossary.

###below is from chatgpt explaining the random state 
# It fixes the random shuffling pattern.
# So every time you run your code, the shuffle order (and therefore the train/test folds) will be exactly the same.

# Without random_state, every run would reshuffle differently, meaning:

# Different folds

# Slightly different accuracies each run

# You wouldn’t be able to exactly reproduce your results
###
accuracies = []
sensitivities = []
specificities = []

fold = 1

for train_index, test_index in kf.split(X):
    # Split into training and test
    X_train, X_test = X[train_index], X[test_index]
    Y_train, Y_test = Y[train_index], Y[test_index]

    # Let the training beginning
    weights, bias = train_logistic_regression(X_train, Y_train)

    # Predict on the test part
    predictions = logistic_function(X_test, weights, bias)
    predicted_classes = (predictions >= 0.5).astype(int) #idk if we should change threshold from 0.5? kinda sketch for our benjamins

    #Confusion matrix 
    TP = np.sum((predicted_classes == 1) & (Y_test == 1))
    TN = np.sum((predicted_classes == 0) & (Y_test == 0))
    P = np.sum(Y_test == 1)
    N = np.sum(Y_test == 0)
    
    accuracy = (TP + TN) / (P + N) if (P + N) > 0 else 0
    sensitivity = TP / P if P > 0 else 0
    specificity = TN / N if N > 0 else 0

    accuracies.append(accuracy)
    sensitivities.append(sensitivity)
    specificities.append(specificity)

    print(f"Fold {fold}: Accuracy={accuracy:.4f}, Sensitivity={sensitivity:.4f}, Specificity={specificity:.4f}")
    fold += 1

    print("\n--- Cross-Validation Results ---")
    print(f"Average Accuracy:    {np.mean(accuracies):.4f}")
    print(f"Average Sensitivity: {np.mean(sensitivities):.4f}")
    print(f"Average Specificity: {np.mean(specificities):.4f}")

#****IMPORTANT need to add some sort of wrapper or manually fidget to feed in learning rate and repetitions to train the model well
final_weights, final_bias = train_logistic_regression(X, Y, learning_rate =0.5, repeats = 2000) #not sure what metric we wanna optimize

print("FINAL MODEL TRAINED")
print("FINAL Weights:")
print(final_weights)
print("Final Bias:")
print(final_bias)

#save model here

print("Finished training time to capitalize")
#below is to get accuracy,sensitivity,and specificity of final predictions
final_predictions = logistic_function(X, final_weights, final_bias)
predicted_classes = (final_predictions >= 0.5).astype(int)

print(f"Accuracy:    {accuracy:.4f}")
print(f"Sensitivity: {sensitivity:.4f}")
print(f"Specificity: {specificity:.4f}")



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