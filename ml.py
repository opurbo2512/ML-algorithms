#--------import librarys---------------
import numpy as np
from collections import Counter

#-------train test split-------------
class train_test_split:
  def __init__(self , X , y,test_size =0.25,random_state = None):
    if random_state is not None:
      np.random.seed(random_state)
    X = np.array(X)
    y = np.array(y)
    size = int(len(y)*(1-test_size))
    idx = np.random.choice(X.shape[0],size,replace = False)
    self.X_train = X[idx]
    self.X_test = np.delete(X,idx,axis = 0)
    self.y_train = y[idx]
    self.y_test = np.delete(y,idx,axis = 0)
    return self.X_train , self.X_test , self.y_train , self.y_test

#------k nearest neighbors--------------
class KNN:
  def __init__(self , k = 3):
    self.k = k

  def fit(self,X,y):
    self.X = X
    self.y = y

  def predict(self,X):
    self.prediction = np.array([self._predict(i) for i in X])
    return self.prediction

  def _predict(self,x):
    distance = [np.sqrt(np.sum((x-i)**2)) for i in self.X]
    idx = np.argsort(distance)[:self.k]
    pred = [self.y[ix] for ix in idx]
    most_common = Counter(pred).most_common(1)
    return most_common[0][0]

  def score(self,x,y):
    x1 = self.predict(x)
    ans = np.mean(x1 == y)
    return ans

#-------Naive Bayes Classifier---------
class KNC:
  def __init__(self,df):
    self.df = df
    self.df1 = df[df["Yes"]==1]
    self.df2 = df[df["Yes"]==0]

    self.columns = list(df.columns)
    self.columns.remove("Yes")

  def fit(self,inp):
    self.inp = inp

  def yesP(self):
    u = []
    d = []

    for ind,col in enumerate(self.columns):
      t1 = (self.df1[col] == self.inp[ind]).sum()/(len(self.df1))
      t2 = (self.df[col] == self.inp[ind]).sum()/len(self.df)
      u.append(t1)
      d.append(t2)

    upper = 1
    down = 1
    py = len(self.df1)/len(self.df)

    for i in u:
      upper *= i

    for i in d:
      down *= i

    if down != 0:
      self.pyes = (upper*py)/down
    else:
      self.pyes = 0

  def noP(self):
    u = []
    d = []

    for ind,col in enumerate(self.columns):
      t1 = (self.df2[col] == self.inp[ind]).sum()/(len(self.df2))
      t2 = (self.df[col] == self.inp[ind]).sum()/len(self.df)
      u.append(t1)
      d.append(t2)

    upper = 1
    down = 1
    pn = len(self.df2)/len(self.df)

    for i in u:
      upper *= i

    for i in d:
      down *= i

    if down != 0:
      self.pno = (upper*pn)/down
    else:
      self.pno = 0

  def predict(self):
    self.yesP()
    self.noP()
    
    if self.pyes >= self.pno:
      return "Yes"
    return "No"

model = KNC(df)
model.fit([1,0,0])
print(model.predict())  