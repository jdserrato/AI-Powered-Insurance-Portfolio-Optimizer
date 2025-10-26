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

data = customer_data.join(customer_claims) #combining the customers data with wether or not they made a claim (index 21)

Y = data['claim']
X = data.drop('claim', axis = 1) #drops the column of claim (holds metrics)




# print("\n--- Customer Data Info Summary ---")
# customer_data.info()

# print("\n--- Customer Claims Info Summary ---")
# customer_claims.info()

# print("\n--- Customer data Info Summary ---")
# data.info()

