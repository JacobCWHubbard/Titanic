"""Ideas:
A single piece of training data is going to be a passenger
We first will need to clean up our data (with NaNs for instance)
Next we want to figure out how to use features to train our model, relevant features
include sex, age, class which will have to be converted into numbers
"""

"""Update for Titanic 2, added an improved cost function, fixed some naming things, debugged a little more
and added regularisation"""

"""Titanic 3 adds some more feature engineering extracting titles from names and
also trying to make use of cabin data (such as deck information)"""
import pandas as pd
import random
import numpy as np


class CrossEntropyCost(object):

    @staticmethod
    def fn(a, y):
        """Return the cost associated with an output ``a`` and desired output
        ``y``.  Note that np.nan_to_num is used to ensure numerical
        stability.  In particular, if both ``a`` and ``y`` have a 1.0
        in the same slot, then the expression (1-y)*np.log(1-a)
        returns nan.  The np.nan_to_num ensures that that is converted
        to the correct value (0.0).

        """
        return np.sum(np.nan_to_num(-y * np.log(a) - (1 - y) * np.log(1 - a)))

    @staticmethod
    def delta(z, a, y):
        """Return the error delta from the output layer.  Note that the
        parameter ``z`` is not used by the method.  It is included in
        the method's parameters in order to make the interface
        consistent with the delta method for other cost classes.

        """
        return a - y


class Network(object):
    def __init__(self, sizes, cost=CrossEntropyCost):
        self.num_layers = len(sizes)
        self.sizes = sizes
        self.biases = [np.random.randn(y, 1) for y in self.sizes[1:]]
        self.weights = [
            np.random.randn(y, x) / np.sqrt(x)
            for x, y in zip(self.sizes[:-1], self.sizes[1:])
        ]
        self.cost = cost

    def feedforward(self, a):
        for b, w in zip(self.biases, self.weights):
            a = sigmoid(w @ a + b)
        return a

    def SGD(
        self,
        train_data,
        epochs,
        mini_batch_size,
        eta,
        lmbda=0,
    ):
        n = len(train_data)
        for j in range(epochs):
            random.shuffle(train_data)
            mini_batches = [
                train_data[k : k + mini_batch_size]
                for k in range(0, n, mini_batch_size)
            ]
            for mini_batch in mini_batches:
                self.update_mini_batch(mini_batch, eta, lmbda, n)
            print(f"Epoch {j} complete")
            if j % 5 == 0:  # Print every 5 epochs
                print(
                    f"Epoch {j}: Max weight = {max([np.max(np.abs(w)) for w in self.weights]):.3f}"
                )

    def update_mini_batch(self, mini_batch, eta, lmbda, n):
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
            (1 - eta * (lmbda / n)) * w - (eta / len(mini_batch)) * nw
            for w, nw in zip(self.weights, nabla_w)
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
        delta = (self.cost).delta(zs[-1], activations[-1], y)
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


#### Miscellaneous functions
def sigmoid(z):
    """The sigmoid function."""
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_prime(z):
    """Derivative of the sigmoid function."""
    return sigmoid(z) * (1 - sigmoid(z))


### Main code

train_data = pd.read_csv(
    r"C:\Users\jacob\Coding\Projects\Titanic\titanic_data\train.csv", index_col=0
)
pd.set_option("display.max_columns", None)
test_data = pd.read_csv(
    r"C:\Users\jacob\Coding\Projects\Titanic\titanic_data\test.csv", index_col=0
)


train_data["Title"] = train_data["Name"].str.extract(r", ([A-Za-z]+)\.", expand=False)
test_data["Title"] = test_data["Name"].str.extract(r", ([A-Za-z]+)\.", expand=False)
title_mapping = {"Mr": "Mr", "Mrs": "Mrs", "Miss": "Miss", "Master": "Master"}
train_data["Title"] = train_data["Title"].map(title_mapping).fillna("Other")
test_data["Title"] = test_data["Title"].map(title_mapping).fillna("Other")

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
train_data = pd.get_dummies(train_data, columns=["Sex", "Embarked", "Title"], dtype=int)
test_data = pd.get_dummies(test_data, columns=["Sex", "Embarked", "Title"], dtype=int)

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
    "Title_Master",
    "Title_Miss",
    "Title_Mr",
    "Title_Mrs",
    "Title_Other",
]
x_train = train_data[columns_in_use].values
y_train = train_data["Survived"].values
x_test = test_data[columns_in_use].values

"""Now we need to reshape for our neural net which expects column vectors"""
x_train_reshaped = x_train.reshape(x_train.shape[0], -1, 1)
y_train_reshaped = y_train.reshape(y_train.shape[0], 1, 1)
training_data = list(zip(x_train_reshaped, y_train_reshaped))
x_test_reshaped = x_test.reshape(x_test.shape[0], x_test.shape[1], 1)

# Now that our data has been created, we can create a model and train it
"""We start with 10 input layers, 15, 15 hidden layers and 1 output layer"""
net = Network([len(columns_in_use), 20, 20, 1])
net.SGD(training_data, epochs=30, mini_batch_size=10, eta=0.05, lmbda=0.0)

# After training, generate probabilities for test set cleanly
test_probs = [float(net.feedforward(x)[0, 0]) for x in x_test_reshaped]
print("Min prob:", min(test_probs), "Max prob:", max(test_probs))

# Convert to 0 or 1
test_predictions = [1 if p > 0.5 else 0 for p in test_probs]


"""Finally create a csv file with our results"""
original_test = pd.read_csv(
    r"C:\Users\jacob\Coding\Projects\Titanic\titanic_data\test.csv", index_col=0
)
passenger_ids = original_test.index.values
submission = pd.DataFrame({"PassengerId": passenger_ids, "Survived": test_predictions})
submission.to_csv(r"C:/Users/jacob/Coding/Projects/Titanic/submission.csv", index=False)
