import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df=pd.read_csv('Titanic Dataset.csv')
print(df.head(5))

minimum_age=df['Age'].min()
print("Minimum Age:", minimum_age)

maximum_age=df['Age'].max()
print("Maximum Age:", maximum_age)

bins=[0,15,30,45,60,75]

df['binned_age']=pd.cut(df['Age'], bins)

print(df[['binned_age','Age']].head())

age_labels=['Young','Young Adult','Adult','Middle Aged','Senior']

df['age_group']=pd.cut(df['Age'], bins, labels=age_labels)

df['age_group'].value_counts().plot(kind='bar')
plt.xlabel('Age Group')
plt.ylabel('Count')
plt.title('Distribution of Age Groups')
plt.show()

labels=['PassengerId','Survived','Pclass','Age','SibSp','Parch','Fare'  ]
for label in labels:
    print('Distribution of', label)
    sns.distplot(df[label])
    plt.show()
    print('Skewness of', label, ':', df[label].skew())

df['log_Sibsp']=np.log(df['SibSp'])
df['log_Parch']=np.log(df['Parch'])
df['log_Fare']=np.log(df['Fare'])