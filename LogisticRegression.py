class LogisticRegression:

  def __init__(self,lr=0.01,epochs=1000):
    self.lr = lr
    self.epochs = epochs

  def _sigmoid(self,x):
    return 1 / (1+np.exp(-x))

  def fit(self,X,y):
    X = X if isinstance(X,np.ndarray) else np.array(X)
    y = y if isinstance(y,np.ndarray) else np.array(y)
    if X.ndim == 1:
      X = X.reshape(-1,1)
    m ,n = X.shape

    self.w = np.zeros(n)
    self.b = 0
    self.losses = []

    for _ in range(self.epochs):
      y_logits = np.dot(X,self.w) + self.b
      y_pred = self._sigmoid(y_logits)
      eps = 1e-15
      loss = -np.mean(y * np.log(y_pred+eps) +  (1-y) * np.log(1-y_pred+eps)) 
      self.losses.append(loss)

      error = (y_pred - y)
      dw = (1/m) * np.dot((X.T),error)
      db = (1/m) * np.sum(error)

      self.w -= self.lr * dw
      self.b -= self.lr* db

  def predict(self,x):
    y_logits = np.dot(x,self.w) + self.b
    y_pred = self._sigmoid(y_logits)
    return (y_pred > 0.5).astype(int)
  
