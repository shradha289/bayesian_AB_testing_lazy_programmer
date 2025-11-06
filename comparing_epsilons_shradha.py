"""
In this script we will be comparing different epsilons and how they impact choosing the optimal bandit.
NOTE: We will consider rewards to be Normally distributed with mean m.
"""

import numpy as np
import matplotlib.pyplot as plt

#define global parameters
NUM_TRIALS = 100000
EPSS = [0.01, 0.05, 0.10]
BANDIT_WIN_RATE = [1.5, 2.5, 3.5]

## PART 1: Bandit Class
"""
    In this class we will initialize the true win rate of the bandit, the estimated win rate, number of trials performed till now.
    We will create 2 functions, 
    1. pull, equivalent to pulling the arm of the casino machine and obtaining the result/reward
    2. update, updating the estimated_win_rate of the machine based on the result/reward obtained from the pull function
"""
class Bandit:
    
    def __init__(self,m):
        self.m = m
        self.m_estimate = 0.0
        self.N = 0

    def pull(self):
        return np.random.randn() + self.m

    def update(self, x):
        self.N += 1
        self.m_estimate = self.m_estimate + 1/self.N*(x - self.m_estimate)

    
## PART 2: run experiment

def run_experiment(EPS):

    bandits = [Bandit(m) for m in BANDIT_WIN_RATE]
    optimal_j = np.argmax([b.m for b in bandits])
    print("optimal j:", optimal_j)

    num_explored = 0
    num_exploited = 0
    sum_reward = 0
    num_suboptimal = 0
    data = np.zeros((NUM_TRIALS,1))

    for n in range(NUM_TRIALS):
        if np.random.random() < EPS:
            j = np.random.choice(len(bandits))
            num_explored += 1

        else:
            j = np.argmax([b.m_estimate for b in bandits])
            #num_exploited += 1

        if j != optimal_j:
            num_suboptimal += 1

        reward = bandits[j].pull()
        bandits[j].update(reward)

        data[n] = reward
    cumulative_average = np.cumsum(data)/(np.arange(NUM_TRIALS)+1)

    print("For EPS: ", EPS)
    
    for b in bandits:
        print("Estimated mean:", b.m_estimate, "True mean:", b.m)

    print("Mean reward:", data[-1]/NUM_TRIALS)
    print("Number of times explored:", num_explored)
    print("Percent selected suboptimal bandit:", float(num_suboptimal)/NUM_TRIALS)

    plt.plot(cumulative_average)
    plt.plot(np.ones(NUM_TRIALS)*BANDIT_WIN_RATE[0])
    plt.plot(np.ones(NUM_TRIALS)*BANDIT_WIN_RATE[1])
    plt.plot(np.ones(NUM_TRIALS)*BANDIT_WIN_RATE[2])
    plt.xscale('log')
    plt.title(f"cumulative average for eps {EPS}")
    plt.show()

    return cumulative_average


## PART 3: Plot results

if __name__ == "__main__":
  c_01 = run_experiment(0.01)
  c_05 = run_experiment(0.05)
  c_1 = run_experiment(0.10)

  # log scale
  plt.plot(c_1, label = 'eps = 0.1')
  plt.plot(c_05, label = 'eps = 0.05')
  plt.plot(c_01, label = 'eps = 0.01')
  plt.legend()
  plt.xscale('log')
  plt.show()

  # linear scale
  plt.plot(c_1, label = 'eps = 0.1')
  plt.plot(c_05, label = 'eps = 0.05')
  plt.plot(c_01, label = 'eps = 0.01')
  plt.legend()
  plt.show()

