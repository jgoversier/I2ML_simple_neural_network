import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
#%matplotlib inline

class Model(nn.Module):
    def __init__(self, input_features = 11, h1 = 20, h2 =20, output_features = 6):
        super().__init__()
        self.layer1 = nn.Linear(input_features, h1)
        self.layer2 = nn.Linear(h1, h2)
        self.output_layer = nn.Linear(h2, output_features)
    
    def forward(self, x):
        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        x = self.output_layer(x)

        return x

torch.manual_seed(18)
model = Model()

#import the data
url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv'
my_df = pd.read_csv(url, sep=';')

#Feature label split
X = my_df.drop("quality", axis = 1)
y = my_df["quality"] - 3  #Make labels start at 0

X = X.values
y = y.values
#Train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=18)

#Normalize the data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


#Convert to tensors
X_train = torch.FloatTensor(X_train)
X_test = torch.FloatTensor(X_test)
y_train = torch.LongTensor(y_train)
y_test = torch.LongTensor(y_test)

#Set the criterion of the model to measure the error, how far predictions are from the truth
criterion = nn.CrossEntropyLoss()

#Set the rates for l1 and l2 regularization
l1_lambda = 1e-6
l2_lambda = 1e-5


#l1 regularization function
decay= []
no_decay = []

for name, param in model.named_parameters():
    if param.requires_grad:
        if "bias" in name or "bn" in name:
            no_decay.append(param)
        else:
            decay.append(param)

optimizer = torch.optim.AdamW(
    [
        {'params': decay, 'weight_decay': l2_lambda},
        {'params': no_decay, 'weight_decay': 0.0}
    ],
    lr=1e-3
)

#Train our Model!
#Epochs
epochs = 1000
losses = []
for i in range(epochs):
    #Go forward and get a prediction
    y_pred = model.forward(X_train)

    #Measure the loss error
    loss = criterion(y_pred, y_train)

    #Keep Track of our Losses
    losses.append(loss.detach().numpy())

    #Print every 10 epochs
    if i%100 == 0:
        print(f'Epochs: {i}, Loss: {loss}')
    
    #Run back propagation: take the error rate and use it to adjust the parameters
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

plt.plot(range(epochs), losses)
plt.ylabel("Loss/Error")
plt.xlabel("Epochs")
#plt.show()

#Evaluate Model

#Turn off back propagation
with torch.no_grad():
    y_eval = model.forward(X_test) #Forward Propagate test set
    loss = criterion(y_eval, y_test)

correct = 0
with torch.no_grad():
    for i, data in enumerate(X_test):
        y_val = model.forward(data)

        #print(f"{i + 1}.) {str(y_val)} \t {y_test[i]} \t {y_val.argmax().item()}")

        if y_val.argmax().item() == y_test[i]:
            correct += 1
    
    
print(f'We got {correct} correct, with a loss of {loss} on the test set!')