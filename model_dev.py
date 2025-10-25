import pandas as pd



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





print("\n--- Customer Data Info Summary ---")
customer_data.info()

print("\n--- Customer Claims Info Summary ---")
customer_claims.info()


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
#  20  coverage_amount                                 100000 non-null  int64  
# dtypes: float64(20), int64(1)
# memory usage: 16.0 MB

# --- Customer Claims Info Summary ---
# <class 'pandas.core.frame.DataFrame'>
# RangeIndex: 100000 entries, 0 to 99999
# Data columns (total 1 columns):
#  #   Column  Non-Null Count   Dtype
# ---  ------  --------------   -----
#  0   claim   100000 non-null  int64
# dtypes: int64(1)
# memory usage: 781.4 KB

print("\n--- Customer Claims array ---")
print(customer_claims.head())