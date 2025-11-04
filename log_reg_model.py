import numpy as np
import math

def logistic_function(X, weights, bias):
    """
    Calculates the probability a client will make a claim using the logistic regression function

    :param X (np.array): The feauture array
    :param weights (np.array): The learned weights for each feature
    :param bias (float): The learned bias 
    :return (np.array): An array of probabilities (0 - 1) of making a claim for each customer 
    """


    weighted_sum = np.dot(X, weights) + bias
    prediction = 1 / (1 + np.exp(-weighted_sum))     #slide 30 supervised learning
    return prediction #number between 0 and 1 which is the probability a customer will make a claim

def train_logistic_regression(X, Y, learning_rate=1.3, repeats=2800):
    """
    Trains the logistic regression model using gradient descent by
    iterating a 'repeats' number of times, adjusting the
    weights and bias to minimize the error between the model's
    predictions and the actual outcomes (Y).

    :param X (np.array): The training feauture array
    :param Y (np.array): The training target
    :param learning_rate (float): The alpha or step size for each change
    :param repeats (int): The number of training iterations
    :return (tuple): A tuple containig the trained weights and bias  
    """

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
