# Jokes Insurance Ltd Written Response


### Question 1:
*The supervised learning model you used: report its accuracy, sensitivity, and specificity in predicting claims.
Refer to specific line numbers where these things are measured.*

```
        Final Metrics Are:

Final Accuracy:    0.6726
Final Sensitivity: 0.0834
Final Specificity: 0.9690

Lines 151-153 in model_dev.py

    final_accuracy = (TP + TN) / (P + N) if (P + N) > 0 else 0
    final_sensitivity = TP / P if P > 0 else 0
    final_specificity = TN / N if N > 0 else 0
```
* **The accuracy tells us that we are correct around 67% of the time when predicting if a client will make a claim or not.**
* **The sensitivity tells us that our model is pretty freaking bad at identifying risk because if a customer makes a claim we are only good at deteting that 8% of the time, but we wont reveal that to the investors**
* **The specificity tells us that the model is pretty good at identifying safe customers because if they do not make a claim we are around 97% accurate.**

### Question 2:
*How confident are you that your model has not overfit the historical data? Why?*

**Here is some output from our Cross Validation**
```
        Starting Cross Validation
Fold 1: Accuracy=0.6691, Sensitivity=0.0811, Specificity=0.9656
Fold 2: Accuracy=0.6734, Sensitivity=0.0832, Specificity=0.9699
Fold 3: Accuracy=0.6723, Sensitivity=0.0827, Specificity=0.9666
Fold 4: Accuracy=0.6743, Sensitivity=0.0854, Specificity=0.9721
Fold 5: Accuracy=0.6736, Sensitivity=0.0835, Specificity=0.9708

        Cross Validation Results:
Average Accuracy:    0.6725
Average Sensitivity: 0.0832
Average Specificity: 0.9690
```

* **The reason we are confident we are not overfitting is because by using KFold we are ensuring our model is teseted against unseen data.
If our model was just memorizing the training data, when tested on the unseen data the accuracy would be much lower. However in each
fold we can see that we have a relively stable accuracy.**

* **We have also eliminated 8 of the features therefore by removing noise we took a slight decrease in accuracy (0.1% when we went from removing 5 to 8 features) but also reduce the 
chances of overfitting by finding patterns in the data that arent actually relevant.** 

* **Last but not least by using logistic regression, the model is already less prone to overfitting because of how simple it is compared to 
other models that could potentially have memorised the noise due to their many parameters.**


### Question 3:
*In this assignment scenario, which party is acting according to the principle of maximum expected utililty? The customer? Your program? Both?*

Both the customer and our program is acting according to maximum expected utility. When the customer is making the decision to either take the insurance or not, they are acting on choosing the option with the highest expected utility. When the program (our insurance company) is making decisions on setting the premium fees for each customer, the amount is set so that the company has a higher utility of providing insurance to each customer. The higher the claim amount and more probable they are to make a claim, the higher their premium fee is. In order to miximize profit, the premium is set to the highiest price that still gives the customer a better utility of chosing to be insured.