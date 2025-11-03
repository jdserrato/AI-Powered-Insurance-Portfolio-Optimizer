import numpy as np
import pandas as pd
#from model_dev import logistic_function

def set_premiums(customer_data, probabilities):
    """
    Calculates the the highest premium charge that gives a better utility than being uninsured
    for each client.
    """
    claim_amounts = customer_data['coverage_amount']

    utilities_making_claim = probabilities * client_perceived_utility(-claim_amounts) +\
                            (1 - probabilities) * client_perceived_utility(0)
    
    premiums = -inverse_utility(utilities_making_claim)
    return np.floor(premiums)

def utilities(customer_data, probabilities, premiums):
    """
    Calculates expected utility of each client which can be used to determine if selecting that client
    is favourable for the company.
    """
    claim_amounts = customer_data['coverage_amount']
    actual_utilities = probabilities * (premiums - claim_amounts) +\
                        (1 - probabilities) * premiums
    
    return actual_utilities


def client_perceived_utility(dollars):
    return -263.31 + 22.09 * np.log(dollars + 150_000)

def inverse_utility(utility):
    return np.exp((utility + 263.31) / 22.09) - 150_000