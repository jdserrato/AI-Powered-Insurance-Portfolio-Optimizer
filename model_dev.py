import pandas as pd
import numpy as np
import math



# load historical customer data
customer_data = pd.read_csv('./data/customer_data.csv', index_col=None)
customer_claims = pd.read_csv('./data/customer_claims.csv', index_col=None)


# write your code to develop your agent program here.
# you can, of course, add additional .py files as needed.



# Metrics are:
#  0   Age of policyholder                             
#  1   Annual income                                 
#  2   Annual mileage driven                          
#  3   Body mass index                                 
#  4   Credit score                                   
#  5   Daily cigarette consumption                   
#  6   Exercise frequency                             
#  7   Home age                                       
#  8   Home size                                     
#  9   Mean salary in customer's postal code          
#  10  Number of dependents                       
#  11  Past claim frequency in customer's postal code  
#  12  Peak traffic levels in customer's city          
#  13  Proximity to emergency services                 
#  14  Time at current job                           
#  15  Vehicle age                                     
#  16  Vehicle engine size or horsepower              
#  17  Weekly alcohol consumption                     
#  18  Years of driving/ownership experience          
#  19  Years with current insurer                      
#  20  coverage_amount   

data = customer_data.join(customer_claims) #combining the customers data with wether or not they made a claim (index 21)

Y = data['claim'].values
X = data.drop('claim', axis = 1).values #drops the column of claim (holds metrics)



def logistic_function(weights, X, bias):

    weighted_sum = np.dot(weights, X) + bias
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
        weight_changes = 
        bias_change = 

    
        # update weights and bias 
        weight -= learning_rate * weight_changes #gradient descent
        bias -= learning_rate * bias_change
      


    return weights, bias







#Scrapping everything below



def threshold_function(w: np.array) -> np.array:
    """
    The idea here is that we do the lab 3 stuff to determine 
    if the weights we have assigned correctly predict whether 
    the customer made a claim or not. Then based on the weights once
    entropy is minimized we pass that into predicting the probability 
    that a customer with their respective weights would make a claim.

    """

    weights = w[0:]
    bias = 4 #idk what bias should start at for now 

    scores = np.dot(X.values, weights) + bias
#i think we have to use the one below

#Logistic regression
#Logistic(z) = 1/(1 + e ^-z)
#so instead of h(x) = w*x , we have
#h(x) = Logistic (w * x) = 1/(1 + e ^(-w*x))


    predictions = (scores > 0).astype(int)

    return predictions


def entropy(group_mask):

    subset = Y[group_mask]
    if len(subset) == 0:
        return 0
    p_pos = np.mean(subset == 1) 
    p_neg = 1 - p_pos
    if p_pos in [0, 1]:
        return 0 #because they are pure groups aka zero chaos
    return -(p_pos * math.log2(p_pos) + p_neg * math.log2(p_neg))

def decision_entropy(w: np.array) -> float:
    """
    idea here is we minimize the entropy and once it is minimized we then shove those weights 
    into calculating the probabilities for each customer
    """

    predictions = threshold_function(w)

    makes_claim = (predictions == 1)
    does_not_claim = (predictions == 0)

    size_makes_claim = np.sum(makes_claim)
    size_does_not_claim = np.sum(does_not_claim)
    total_size = len(Y)

    H_makes_claim = entropy(makes_claim)
    H_does_not_claim = entropy(does_not_claim)

    weighted_entropy = ( (size_makes_claim / total_size) * H_makes_claim + (size_does_not_claim / total_size) * H_does_not_claim)

    return weighted_entropy
    



def predict_probability(weights, X)->float:






# print("\n--- Customer Data Info Summary ---")
# customer_data.info()

# print("\n--- Customer Claims Info Summary ---")
# customer_claims.info()

# print("\n--- Customer data Info Summary ---")
# data.info()
