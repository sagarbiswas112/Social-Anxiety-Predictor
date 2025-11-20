#import all necessary libraries
import pandas as pd
import pickle
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression

#read the dataset
df = pd.read_csv("enhanced_anxiety_dataset.csv")
#print(df.head())

#converting categorical values to numerical values using label encoder
le = LabelEncoder()
categorical_columns = ["Gender","Smoking","Family History of Anxiety","Dizziness","Medication","Recent Major Life Event"]
for col in categorical_columns:
    df[col] = le.fit_transform(df[col])

# extract features X
X = df[["Age","Gender","Sleep Hours","Physical Activity (hrs/week)","Caffeine Intake (mg/day)","Alcohol Consumption (drinks/week)","Smoking","Family History of Anxiety","Stress Level (1-10)","Heart Rate (bpm)","Breathing Rate (breaths/min)","Sweating Level (1-5)","Dizziness","Medication","Therapy Sessions (per month)","Recent Major Life Event","Diet Quality (1-10)"]]

# extract y
y = df["Anxiety Level (1-10)"]

#craete an instance of the model

model = LinearRegression()
model.fit(X, y)

#pred = model.predict([[29,0,7.1,3.5,360,8,1,0,5,86,21,4,1,0,1,0,8]])
#print(pred)

fh = open("trained_model.pkl", "wb")
pickle.dump(model, fh)
fh.close()

