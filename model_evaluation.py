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
    results = pd.DataFrame(index=customer_data.index)
    results['p_claim'] = p_claim
    results['premium'] = premium
    results['desired_customer'] = False # Default to False
    results['expected_profit'] = actual_utilities
    results['coverage_amount'] = customer_data['coverage_amount']

    CAPITAL_LIMIT = 100000000

    #checking if this customer is profitable and is it possible to cover customer's coverage amount.
    viable_clients_mask = (results['expected_profit'] > 0) & (results['coverage_amount'] <= CAPITAL_LIMIT)
    
    viable_data = results[viable_clients_mask].copy()

    # No one is profitable or eligible, so we're done.
    if len(viable_data) == 0:  
        results['premium'] = np.nan # Charge no one
        return results[['p_claim', 'desired_customer', 'premium']]
    
    # Calculate the "value-to-weight" ratio (profit per dollar of coverage)
    viable_data['profit_per_coverage'] = viable_data['expected_profit'] / (viable_data['coverage_amount'] + 1e-6) # Add a small epsilon to avoid division by zero if coverage is 0
    
    # Sort by this ratio in descending order (best "bang for your buck" first)
    viable_data_sorted = viable_data.sort_values(by='profit_per_coverage', ascending=False)
    
    # --- The Greedy Search Loop ---
    current_coverage = 0
    selected_indices = []
    
    for idx, customer in viable_data_sorted.iterrows():
        if (current_coverage + customer['coverage_amount']) <= CAPITAL_LIMIT:
            # Add this customer
            selected_indices.append(idx)
            current_coverage += customer['coverage_amount']
            
    # Mark the ones selected by our search as True
    results.loc[selected_indices, 'desired_customer'] = True
    
    # We only charge a premium to customers we actually take on
    results.loc[results['desired_customer'] == False, 'premium'] = np.nan
    
    return results[['p_claim', 'desired_customer', 'premium']]


def main():
    print("--- Starting Test ---")

    try:
        test_data = pd.read_csv('./data/customer_data.csv', index_col=None)
    except FileNotFoundError:
        print("Error: customer_data.csv not found. Make sure it's in the /data/ folder.")
        exit()
    
    print(f"\nLoaded {len(test_data)} customers for testing")


    results_df = set_premium(test_data)

    full_results = test_data.join(results_df)

    selected_customers = full_results[full_results['desired_customer'] == True].copy()

    if len(selected_customers) == 0:
        print("\nNo customers were selected.")
    else:
        print(f"\nYour Search selected {len(selected_customers)} customers.")

        
        # Check 1: $100M Capital Limit
        total_coverage = selected_customers['coverage_amount'].sum()
        print(f"\nTotal Coverage Amount: ${total_coverage:,.2f}")
        if total_coverage > 100_000_000:
            print("\nFAILED: Total coverage is > $100,000,000")
        else:
            print("\nPASSED: Total coverage is within the $100,000,000 limit.")

        # Check 2: Total Expected Profit
        # We can recalculate expected profit from the returned columns
        selected_customers['expected_cost'] = selected_customers['p_claim'] * selected_customers['coverage_amount']
        selected_customers['expected_profit'] = selected_customers['premium'] - selected_customers['expected_cost']
        
        total_profit = selected_customers['expected_profit'].sum()
        print(f"\nTotal Expected Profit: ${total_profit:,.2f}")


main()
