"""Ideas:
A single piece of training data is going to be a passenger
We first will need to clean up our data (with NaNs for instance)
Next we want to figure out how to use features to train our model, relevant features
include sex, age, class which will have to be converted into numbers
"""

import pandas as pd
import random
import numpy as np


class Network(object):
    def __init__(self, sizes):
        self.num_layers = len(sizes)
        self.sizes = sizes
        self.biases = [np.random.randn(y, 1) for y in sizes[1:]]
        self.weights = [np.random.randn(y, x) for x, y in zip(sizes[:-1], sizes[1:])]

    def feedforward(self, a):
        for b, w in zip(self.biases, self.weights):
            a = w @ a + b
        return a

    def SGD(self, train_data, epochs, mini_batch_size, eta, test_data=None):
        if test_data is not None:
            n_test = len(test_data)
        n = len(train_data)
        for j in range(epochs):
            random.shuffle(train_data)
            mini_batches = [
                train_data[k : k + mini_batch_size]
                for k in range(0, n, mini_batch_size)
            ]
            for mini_batch in mini_batches:
                self.update_mini_batch(mini_batch, eta)
            if test_data is not None:
                results.append([sigmoid(self.feedforward(y)) for y in test_data])
                print(f"Epoch {j} complete!")
            else:
                print(f"Epoch {j} complete")

    def update_mini_batch(self, mini_batch, eta):
        nabla_b = [np.zeros(b.shape) for b in self.biases]
        nabla_w = [np.zeros(w.shape) for w in self.weights]
        for x, y in mini_batch:
            delta_nabla_b, delta_nabla_w = self.backprop(x, y)
        nabla_b = [nb + dnb for nb, dnb in zip(nabla_b, delta_nabla_b)]
        nabla_w = [nw + dnw for nw, dnw in zip(nabla_w, delta_nabla_w)]
        self.biases = [
            b - (eta / len(mini_batch)) * nb for b, nb in zip(self.biases, nabla_b)
        ]
        self.weights = [
            w - (eta / len(mini_batch)) * nw for w, nw in zip(self.weights, nabla_w)
        ]

    def backprop(self, x, y):
        nabla_b = [np.zeros(b.shape) for b in self.biases]
        nabla_w = [np.zeros(w.shape) for w in self.weights]
        activation = x
        activations = [x]
        zs = []
        for b, w in zip(self.biases, self.weights):
            z = np.dot(w, activation) + b
            zs.append(z)
            activation = sigmoid(z)
            activations.append(activation)
        delta = self.cost_derivative(activations[-1], y) * sigmoid_prime(zs[-1])
        nabla_b[-1] = delta
        nabla_w[-1] = np.dot(delta, activations[-2].T)
        for k in range(2, self.num_layers):
            z = zs[-k]
            sp = sigmoid_prime(z)
            delta = np.dot(self.weights[-k + 1].T, delta) * sp
            nabla_b[-k] = delta
            nabla_w[-k] = np.dot(delta, activations[-k - 1].T)
        return nabla_b, nabla_w

    def evaluate(self, test_data):
        """Return the number of test inputs for which the neural
        network outputs the correct result. Note that the neural
        network's output is assumed to be the index of whichever
        neuron in the final layer has the highest activation."""
        test_results = [(np.argmax(self.feedforward(x)), y) for (x, y) in test_data]
        return sum(int(x == y) for (x, y) in test_results)

    def cost_derivative(self, output_activations, y):
        return output_activations - y


#### Miscellaneous functions
def sigmoid(z):
    """The sigmoid function."""
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_prime(z):
    """Derivative of the sigmoid function."""
    return sigmoid(z) * (1 - sigmoid(z))


### Main code

train_data = pd.read_csv(
    r"C:\Users\jacob\Coding\Projects\Kaggle\titanic_data\train.csv", index_col=0
)
pd.set_option("display.max_columns", None)
test_data = pd.read_csv(
    r"C:\Users\jacob\Coding\Projects\Kaggle\titanic_data\test.csv", index_col=0
)


"""Training Data which has gaps: Age, Cabin, Embarked
    Test Data that has gaps: Age, Cabin, Fare
    We will drop Cabin since it has such a high proportion of missing values"""
fill_values = {
    "Age": train_data["Age"].mean(),
    "Embarked": "S",  # S is most common value (mode)
    "Fare": train_data["Fare"].median(),
}
train_data.fillna(fill_values, inplace=True)
test_data.fillna(fill_values, inplace=True)

"""Next thing that I will do is transform useful data such as Sex and Embarked
into numbers which are needed to train our model"""
train_data = pd.get_dummies(train_data, columns=["Sex", "Embarked"], dtype=int)
test_data = pd.get_dummies(test_data, columns=["Sex", "Embarked"], dtype=int)

"""The next thing to do is scale data so it's all of similarish size
this applies to: Age, Fare which we standardise (z normalization) """
train_data["Age"] = (train_data["Age"] - train_data["Age"].mean()) / train_data[
    "Age"
].std()
test_data["Age"] = (test_data["Age"] - train_data["Age"].mean()) / train_data[
    "Age"
].std()  # Note the use of training mean and std

train_data["Fare"] = (train_data["Fare"] - train_data["Fare"].mean()) / train_data[
    "Fare"
].std()
test_data["Fare"] = (test_data["Fare"] - train_data["Fare"].mean()) / train_data[
    "Fare"
].std()


"""Now we combine data such as siblings and parents since this might add relevant info"""
train_data["Relatives"] = train_data["SibSp"] + train_data["Parch"]
test_data["Relatives"] = test_data["SibSp"] + test_data["Parch"]

"""Now we convert our data frame into a useful numpy array"""
columns_in_use = [
    "Pclass",
    "Age",
    "Fare",
    "Sex_female",
    "Embarked_C",
    "Embarked_Q",
    "Embarked_S",
    "SibSp",
    "Parch",
    "Relatives",
]
x_train = train_data[columns_in_use].values
y_train = train_data["Survived"].values
x_test = test_data[columns_in_use].values

"""Now we need to reshape for our neural net which expects column vectors"""
x_train_reshaped = x_train.reshape(x_train.shape[0], -1, 1)
training_data = list(zip(x_train_reshaped, y_train))
x_test_reshaped = x_test.reshape(x_test.shape[0], x_test.shape[1], 1)

# Now that our data has been created, we can create a model and train it
"""We start with 10 input layers, 10 hidden layers and 2 output layers"""
net = Network([10, 50, 1])
results = []
net.SGD(training_data, 10, 10, 3.0, test_data=x_test)

"""We now need to convert our probabilities into 0 and 1 using threshold"""
results = [1 if y[0, 0] > 0.5 else 0 for y in results[-1]]

"""Finally create a csv file with our results"""
original_test = pd.read_csv(
    r"C:\Users\jacob\Coding\Projects\Kaggle\titanic_data\test.csv", index_col=0
)
passenger_ids = original_test.index.values
submission = pd.DataFrame({"PassengerId": passenger_ids, "Survived": results})
submission.to_csv(r"C:/Users/jacob/Coding/Projects/Kaggle/submission.csv", index=False)
