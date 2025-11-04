"""
model_dev.py

This Ai program trains a logisting regression model by performing the following:
1.  Loads customer and claim data.
2.  Performs feature selection by removing 8 known weak features which was manually tested.
3.  Runs a 5-Fold Cross Validation.
4.  Trains a final logistic regression model on the entire dataset.
5.  Calculates and prints the final model's metrics.
6.  Saves the final model (weights, bias, and feature list) to 'jokes_labs_insurance_ltd.pkl'.

Property of Jokes Labs Insurance Ltd 
"""

import pandas as pd
import numpy as np
import math
from sklearn.model_selection import KFold
import pickle 
from log_reg_model import logistic_function, train_logistic_regression


def load_customer_data():

    # load historical customer data
    customer_data = pd.read_csv('./data/customer_data.csv', index_col=None)
    customer_claims = pd.read_csv('./data/customer_claims.csv', index_col=None)


    data = customer_data.join(customer_claims) #combining the customers data with wether or not they made a claim (index 21)

    #The features to drop were chosen manually by inspecting the weights of all the features
    #and dropping what the model considered irrelivant (close to 0 weight)
    features_to_drop = [
        'Vehicle engine size or horsepower', 
        'Years of driving/ownership experience', 
        'Years with current insurer',
        'Vehicle age', 
        'Weekly alcohol consumption', 
        'Past claim frequency in customer\'s postal code',
        'Body mass index', 
        'Home size' 
    ]

    all_features_to_drop = ['claim', 'coverage_amount'] + features_to_drop #drops the column of claim (holds metrics) coverage amount was causing overflow
    Y = data['claim'].values

    X_dataframe = data.drop(all_features_to_drop, axis = 1)
    kept_feature_names = X_dataframe.columns.tolist()
    X = X_dataframe.values #convert to array after saving the labels from dataframe

    return X, Y, kept_feature_names


def cross_validation(X,Y):
    """
    Performs 5-fold cross-validation and prints the average results.
    :param X (np.array): The feature array
    :param Y (np.array): The target
    """
    print("\n\tStarting Cross Validation")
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
        predicted_classes = (predictions >= 0.5).astype(int) 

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

    print("\n\tCross Validation Results:")
    print(f"Average Accuracy:    {np.mean(accuracies):.4f}")
    print(f"Average Sensitivity: {np.mean(sensitivities):.4f}")
    print(f"Average Specificity: {np.mean(specificities):.4f}")


def train_final_model_and_evaluate(X,Y, kept_feature_names ):
    """
    Trains the final model on all data, and evaluates it

    :param X (np.array): The feature array
    :param Y (np.array): The target
    :param kept_feature_names list: List of the features we kept from the data
    
    """
    final_weights, final_bias = train_logistic_regression(X, Y, learning_rate =1.3, repeats = 2800) #manually tuned with kfold

    print("\n\tFINAL MODEL TRAINED")
    print("Final Weights:")
    print(final_weights)
    print("Final Bias:")
    print(final_bias)

    print("\n\tFinal Features and Their Weights:\n")
    feature_weights = pd.Series(final_weights, index=kept_feature_names) #make a user friendly print for seeing weights and associated features
    print(feature_weights)

    #below is to get accuracy,sensitivity,and specificity of final predictions
    final_predictions = logistic_function(X, final_weights, final_bias)
    predicted_classes = (final_predictions >= 0.5).astype(int)

    print("\n\tFinal Metrics Are:\n")
    TP = np.sum((predicted_classes == 1) & (Y == 1))
    TN = np.sum((predicted_classes == 0) & (Y == 0))
    P = np.sum(Y == 1)
    N = np.sum(Y == 0)

    final_accuracy = (TP + TN) / (P + N) if (P + N) > 0 else 0
    final_sensitivity = TP / P if P > 0 else 0
    final_specificity = TN / N if N > 0 else 0

    print(f"Final Accuracy:    {final_accuracy:.4f}")
    print(f"Final Sensitivity: {final_sensitivity:.4f}")
    print(f"Final Specificity: {final_specificity:.4f}")

    return final_weights, final_bias


def save_model(final_weights, final_bias, kept_feature_names):
    """
    Saves the model we trained

    :param final_weights (np.array): The trained weights
    :param final_bias (float): The trained bias term
    :param kept_feature_names (list): List of the features we kept from the data
    """
    print("\nSaving model...")
    # package
    model_data = {
        'weights': final_weights,
        'bias': final_bias,
        'features': kept_feature_names 
    }
    #save
    with open('logistic_model.pkl', 'wb') as f:
        pickle.dump(model_data, f) #f means to file that is open
    print("Model saved to 'jokes_labs_insurance_ltd.pkl'")


def main():
    """
    Main function to run supervised learning Ai
    """

    X, Y, kept_feature_names = load_customer_data()
    cross_validation(X, Y)
    final_weights, final_bias = train_final_model_and_evaluate(X, Y, kept_feature_names)
    save_model(final_weights, final_bias, kept_feature_names)


if __name__ == "__main__":
    main()










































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