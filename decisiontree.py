import pandas as pd
import numpy as np
data = pd.read_csv("Lesson 5 - Decision Tree Classifier\car.csv")
data.columns = ["buying","maint","doors","persons","lug_boot","safety","class"]


data["doors"] = data["doors"].replace("5more","5")
data["persons"] = data["persons"].replace("more","5")
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
data["buying"] = le.fit_transform(data["buying"])
data["maint"] = le.fit_transform(data["maint"])
data["doors"] = le.fit_transform(data["doors"])
data["persons"] = le.fit_transform(data["persons"])
data["lug_boot"] = le.fit_transform(data["lug_boot"])
data["safety"] = le.fit_transform(data["safety"])
data["class"] = le.fit_transform(data["class"])

x_data = data[["maint","doors","persons","lug_boot","safety","class"]]
from sklearn.preprocessing import StandardScaler
ss = StandardScaler()
xscaled = ss.fit_transform(x_data)

from sklearn.decomposition import PCA
pca = PCA(n_components=3)
pca.fit(xscaled)
x = pca.transform(xscaled)
y = data["buying"]


from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split

dtc = DecisionTreeClassifier()
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=5)

model = DecisionTreeClassifier(max_depth=5,random_state=50,criterion="entropy")
model.fit(x_train,y_train)
y_pred = model.predict(x_test)

from sklearn.metrics import classification_report
from matplotlib import pyplot as plt

report = classification_report(y_test,y_pred)
print(report)


