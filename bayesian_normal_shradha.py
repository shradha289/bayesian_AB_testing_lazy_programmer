"""
In this notbook we will implement bayesian bandit with real rewards distribution
If
The rewards follow Normal distribution where variance is known
And the true probability of winning for each bandit follows a Normal Distribution
Then the posterior distribution of true probability will be Normal
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

NUM_TRIALS = 10000
BANDIT_PROBABILITIES = [5, 10, 20]

class Bandit():
    def __init__(self,p):
        self.mu = p
        self.tau = 1.0
        self.m = 0
        self.lambda0 = 0.05
        self.sum_x = 0.0
        self.N = 0

    def pull(self):
        return np.random.randn() / np.sqrt(self.tau) + self.mu

    def update(self,x):
        self.N += 1
        self.sum_x += x
        self.m = 1 / (self.tau + self.lambda0)*(self.tau*x + self.m*self.lambda0)
        self.lambda0 = self.tau + self.lambda0
    
    def sample(self):
        return np.random.randn() / np.sqrt(self.lambda0) + self.m

def plot_curve(bandits,n):
    x_axis = np.linspace(-20,30,1000)
    for bandit in bandits:
        loc = bandit.m
        scale = 1 / np.sqrt(bandit.lambda0)
        p = bandit.mu
        y_axis = norm.pdf(x_axis, loc, scale)
        plt.plot(x_axis, y_axis, label = f"p={p},mean={np.round(loc,2)},sigma={np.round(scale,2)}")
    plt.title(f"Trials:{n}")
    plt.legend()
    plt.show()


def experiment():
    bandits = [Bandit(p) for p in BANDIT_PROBABILITIES]

    optimal_j = np.argmax([bandit.mu for bandit in bandits])
    print("Optimal j:",optimal_j)

    for i in range(NUM_TRIALS):
        j = np.argmax([bandit.sample() for bandit in bandits])

        x = bandits[j].pull()
        bandits[j].update(x)

        if i in [0,1,2,3,10,100,1000,10000,100000-1]:
            plot_curve(bandits,i)

    for b in bandits:
        print("True mean:",b.mu)
        print("Estimated mean:",b.m)
        print("Num times selected:",b.N)
        if b.N > 0:
            print("Rewards earned:",b.sum_x/b.N)

if __name__ == "__main__":
    experiment()








