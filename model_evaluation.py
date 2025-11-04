import pandas as pd
import numpy as np
from log_reg_model import logistic_function
from utility import client_perceived_utility, inverse_utility, utilities
import pickle


def set_premium(customer_data: pd.DataFrame) -> pd.DataFrame:
    """
    Accepts a dataframe of data on potential customers, identifies which customers to take on, and sets premiums for them.
    This function may load a saved model (previously trained using supervised learning) to save time.
    :param customer_data: a dataframe with the same columns as customer_data.csv
    :return: a DataFrame of the same lenght as customer_data, with the following columns:
            p_claim:  your estimated probability that each customer in customer_data will make a claim
            desired_customer:  a boolean column indicating which customers you want to take on
            premium:    the amount of the premium to charge each customer
    """

    with open('jokes_labs_insurance_ltd.pkl', 'rb') as f:
        model_data = pickle.load(f)
    
    weights = model_data['weights']
    bias = model_data['bias']
    kept_features = model_data['features'] # The list of 12 feature names we didnt drop

    X_processed = customer_data[kept_features].values
    p_claim = logistic_function(X_processed, weights, bias)

    claim_amounts = customer_data['coverage_amount']

    # Utilities of the client opting out of getting insurance
    utilities_no_insurance = p_claim * client_perceived_utility(-claim_amounts) +\
                            (1 - p_claim) * client_perceived_utility(0)
    
    # The maximum premium charge that makes choosing to have insurance more favourable for each client
    # (Maximize profits)
    premium = -inverse_utility(utilities_no_insurance)

    # Flooring the charge ensures the client's choice to ensure it is favourable instead of equal utility
    premium = np.floor(premium)
    
    # Utilities for the company when comparing clients to choose from
    actual_utilities = utilities(customer_data, p_claim, premium)

    # Masks any clients that have a higher chance of costing the company
    viable_clients_idx = actual_utilities > 0

    # Needed to be done - search based on clients' utilities while staying below 100M threshold