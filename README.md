# EXNO:4-DS
# AIM:
To read the given data and perform Feature Scaling and Feature Selection process and save the
data to a file.

# ALGORITHM:
STEP 1:Read the given Data.
STEP 2:Clean the Data Set using Data Cleaning Process.
STEP 3:Apply Feature Scaling for the feature in the data set.
STEP 4:Apply Feature Selection for the feature in the data set.
STEP 5:Save the data to the file.

# FEATURE SCALING:
1. Standard Scaler: It is also called Z-score normalization. It calculates the z-score of each value and replaces the value with the calculated Z-score. The features are then rescaled with x̄ =0 and σ=1
2. MinMaxScaler: It is also referred to as Normalization. The features are scaled between 0 and 1. Here, the mean value remains same as in Standardization, that is,0.
3. Maximum absolute scaling: Maximum absolute scaling scales the data to its maximum value; that is,it divides every observation by the maximum value of the variable.The result of the preceding transformation is a distribution in which the values vary approximately within the range of -1 to 1.
4. RobustScaler: RobustScaler transforms the feature vector by subtracting the median and then dividing by the interquartile range (75% value — 25% value).

# FEATURE SELECTION:
Feature selection is to find the best set of features that allows one to build useful models. Selecting the best features helps the model to perform well.
The feature selection techniques used are:
1.Filter Method
2.Wrapper Method
3.Embedded Method

# CODING AND OUTPUT:

# Cell 1 – Upload BMI dataset and perform Feature Scaling
```
import pandas as pd
from google.colab import files
from sklearn.preprocessing import StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler

uploaded = files.upload()
bmi = pd.read_csv('bmi.csv')

print("Original Dataset")
display(bmi.head())

X = bmi.select_dtypes(include='number').dropna()

for name, scaler in {
    'Standard': StandardScaler(),
    'MinMax': MinMaxScaler(),
    'MaxAbs': MaxAbsScaler(),
    'Robust': RobustScaler()
}.items():
    print(name, "Scaling")
    display(pd.DataFrame(scaler.fit_transform(X), columns=X.columns).head())
```

# OUT PUT

<img width="737" height="768" alt="image" src="https://github.com/user-attachments/assets/20625e48-81a4-43d8-9db6-5185a15af3f7" />

# Cell 2 – Upload Income dataset
```
uploaded = files.upload()
income = pd.read_csv(list(uploaded.keys())[0])

income = income.dropna().drop_duplicates()
print("Income Dataset")
display(income.head())

print(income.info()
```
# OUTPUT

<img width="1708" height="693" alt="image" src="https://github.com/user-attachments/assets/84a8a7cb-15fb-445a-bdc0-d57397bd0d06" />

# Cell 3 – Feature Selection (Filter, Wrapper, Embedded)
```
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_selection import SelectKBest, chi2, RFE, SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

for col in income.select_dtypes(include='object').columns:
    income[col] = LabelEncoder().fit_transform(income[col].astype(str))

X = income.iloc[:, :-1]
y = income.iloc[:, -1]

print("Filter Method")
filter_model = SelectKBest(chi2, k=min(5, X.shape[1]))
filter_model.fit(X, y)
print(X.columns[filter_model.get_support()].tolist())

print("Wrapper Method")
wrapper = RFE(LogisticRegression(max_iter=1000), n_features_to_select=min(5, X.shape[1]))
wrapper.fit(X, y)
print(X.columns[wrapper.support_].tolist())

print("Embedded Method")
embedded = RandomForestClassifier(random_state=42)
embedded.fit(X, y)
selector = SelectFromModel(embedded, prefit=True, threshold=-float('inf'), max_features=5)
print(X.columns[selector.get_support()].tolist())
```
# OUTPUT
<img width="758" height="252" alt="image" src="https://github.com/user-attachments/assets/05feb070-7e2d-42b2-bcfb-b125ea876e38" />

# RESULT:

Feature Scaling techniques (Standard, MinMax, MaxAbs, and Robust) were successfully performed on the BMI dataset.

Feature Selection techniques (Filter, Wrapper, and Embedded) were successfully performed on the Income dataset.


## Summary – EX:04 Feature Scaling and Selection
1. Library Comparison
- Pandas: Used for loading and handling datasets. Alternative: NumPy.
- Scikit-learn: Used for scaling and feature selection. Alternative: Statsmodels.
- NumPy: Used for numerical operations. Alternative: SciPy.
2. Method Comparison
- Standard Scaler: Converts data to mean 0 and standard deviation 1.
- MinMax Scaler: Scales values between 0 and 1.
- MaxAbs Scaler: Scales values based on maximum absolute value.
- Robust Scaler: Uses median and interquartile range.
- Filter Method: Selects features using statistical scores (Chi-square).
- Wrapper Method: Selects features using RFE and Logistic Regression.
- Embedded Method: Selects important features using Random Forest.
3. Function Comparison
Used Function	Alternative Function
read_csv()	read_excel()
StandardScaler()	MinMaxScaler()
MaxAbsScaler()	RobustScaler()
SelectKBest()	SelectPercentile()
RFE()	SequentialFeatureSelector()
SelectFromModel()	feature_importances_
fit_transform()	transform()
Conclusion: Feature scaling brings numerical data to a common scale, while feature selection identifies the most important features and reduces unnecessary data.
