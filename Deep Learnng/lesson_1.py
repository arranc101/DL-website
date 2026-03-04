try:
  import tensorflow as tf
  from tensorflow.keras.models import Sequential
  from tensorflow.keras.layers import Dense

  from sklearn.datasets import load_iris
  from sklearn.model_selection import train_test_split

  from sklearn.preprocessing import OneHotEncoder
  from sklearn.tree import DecisionTreeClassifier
  from sklearn.metrics import accuracy_score
except ImportError:
  print("Error importing libarys")

iris = load_iris()
X = iris.data
y = iris.target.reshape(-1,1)

encoder = OneHotEncoder(sparse_output=False)
y_encoded = encoder.fit_transform(y)

#print(y_encoded)

#train test split ML
X_train , X_test , y_train , y_test = train_test_split(X,y_encoded , test_size=0.2 , random_state=42)

#using descicion tree classifier

classifier = DecisionTreeClassifier()

classifier.fit(X_train , y_train)

y_pred = classifier.predict(X_test)

#testing accuracy
accuracy = accuracy_score(y_test,y_pred)


print(f"Decision Tree Accuracy (ML): {accuracy}")

#train test split
X_train_n , X_test_n , y_train_n , y_test_n = train_test_split(X,y_encoded , test_size=0.2 , random_state=42)

#Simple DL Model
model = Sequential([
    #input layer#
    #16 nuerons (nodes)
    #avtivation (later)
    #input_shape (since input nodes we say there a 4 diff inputs given (4 columns of iris.data))
    Dense(16 , activation='relu' , input_shape = (4,)),

    #hidden layer
    #16 nodes
    Dense(16,activation='relu'),

    #output layer
    #3 nodes (3 diff outputs possible)
    Dense(3 , activation='softmax'),
])

#compiling model

model.compile(optimizer='adam',
              loss = 'categorical_crossentropy',
              metrics = ['accuracy'])

#training model

model.fit(X_train_n , y_train_n , epochs = 50 , batch_size=5,validation_split=0.1,verbose = 1)


#epochs = iterations

#batch_size = for every data is split into 5 (quicker)

#validation_split = 10% of training data will be used to check how well iteration performed

#verbose = how much the data changed


#accuracy

loss,accuracy = model.evaluate(X_test_n,y_test_n , verbose = 0)

print(accuracy)