from sklearn.datasets import load_iris
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
iris = load_iris()

df = pd.DataFrame(iris.data, columns=iris.feature_names)
df["species"] = iris.target

# Line Plot
plt.figure(figsize=(6,4))
plt.plot(df["sepal length (cm)"])
plt.title("Sepal Length Line Plot")
plt.show()

# Bar Plot
plt.figure(figsize=(6,4))
df["species"].value_counts().plot(kind="bar")
plt.title("Species Count")
plt.show()

# Scatter Plot
plt.figure(figsize=(6,4))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="species", data=df)
plt.title("Scatter Plot")
plt.show()

# Histogram
plt.figure(figsize=(6,4))
plt.hist(df["sepal length (cm)"])
plt.title("Histogram")
plt.show()