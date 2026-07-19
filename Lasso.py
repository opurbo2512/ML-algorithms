class Lasso:

  def __init__(self,alpha = 1,lr=0.01,epochs=1000):
    self.alpha = alpha
    self.lr = lr
    self.epochs = epochs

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
      y_pred = np.dot(X,self.w) + self.b
      data_loss = (1 / (2*m)) * np.sum((y_pred - y) ** 2)
      regu_loss = self.alpha * np.mean(abs(self.w))
      loss = data_loss + regu_loss
      self.losses.append(loss)

      dw = (1/m) * np.dot((X.T),(y_pred - y))
      dw += (self.alpha / n) * np.sign(self.w)
      db = (1/m) * np.sum(y_pred - y)
      db += (self.alpha / n) * np.sign(self.w)

      self.w -= self.lr * dw

  def predict(self,x):
    return np.dot(x,self.w) + self.b
