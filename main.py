from sklearn.datasets import load_iris 

iris = load_iris()


X=iris.data
y=iris.target

#train ,test ,  Split
from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=10)


#model selection ,model fit, model predict
from sklearn.neighbors import KNeighborsClassifier
model=KNeighborsClassifier(n_neighbors=5)
model.fit(X_train,y_train)
y_predict=model.predict(X_test)

#Model evaluation
from sklearn.metrics import f1_score,r2_score
Model_F1_Score=f1_score(y_test,y_predict,average='weighted')
print("Model_F1_Score:",Model_F1_Score)
