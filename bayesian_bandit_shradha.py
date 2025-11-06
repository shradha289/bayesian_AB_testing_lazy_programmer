"""
This is a code for bayesian bandit using conjugate pairs
where if 
the rewards follow bernoulli distribution 
and the probability of winning follows beta distribution
then the posterior distribution of probability of winning follows beta distribution
"""

import numpy as np
import matplotlib.pyplot as plt
import scipy.special as sps
from scipy.stats import beta

BANDIT_PROBABILITIES = [0.2, 0.5, 0.75]
NUM_TRIALS = 2000
    
class Bandit():
    def __init__(self,p):
        self.p = p
        self.p_estimate = 0.0
        self.a = 1.0
        self.b = 1.0
        self.N = 0

    def pull(self):
        return np.random.random() < self.p

    def update(self,x):
        self.N += 1
        self.a = self.a + x
        self.b = self.b + 1 - x
        self.p_estimate = self.p_estimate + (1/self.N)*(x - self.p_estimate)

    def beta_sample(self):
        return np.random.beta(self.a, self.b)

def beta_curve(x,a,b):
    c = sps.gamma(a)*sps.gamma(b)/(sps.gamma(a+b))
    return (x**(a-1))*((1-x)**(b-1))*(1/c)

def plot_beta_curve(bandits):
    x_values = np.linspace(0,1,200)
    for j in range(len(bandits)):
        a = bandits[j].a
        b = bandits[j].b
        n = bandits[j].N
        y_values = beta.pdf(x_values,a,b)
        plt.plot(x_values,y_values, label=f'a={a},b={b},n={n}')
    plt.legend()
    plt.show()
    return

def run_experiment():
    bandits = [Bandit(p) for p in BANDIT_PROBABILITIES]
    optimal_j = np.argmax(BANDIT_PROBABILITIES)

    rewards = np.zeros(NUM_TRIALS)

    for i in range(NUM_TRIALS):
        j = np.argmax([bandit.beta_sample() for bandit in bandits])
        x = bandits[j].pull()
        rewards[i] = x
        bandits[j].update(x)

        if i in [1,2,10,100,1000,10000]:
            plot_beta_curve(bandits)

    plot_beta_curve(bandits)
    print("Optimal j:", optimal_j)

    for bn in bandits:
        print("True win rate:", bn.p)
        print("MLE:",bn.p_estimate)
        print("Beta expectation:", bn.a/(bn.a + bn.b))
        print("Num times selected:",bn.N)
        print("\n")

if __name__ == "__main__":
    run_experiment()    