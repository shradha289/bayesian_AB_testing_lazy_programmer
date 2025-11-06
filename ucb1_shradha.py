import numpy as np
import matplotlib.pyplot as plt

NUM_TRIALS = 100000
BANDIT_PROBABILITIES = [0.25, 0.6, 0.75]

class Bandit():
    def __init__(self,p):
        self.p = p
        self.p_estimate = 0.
        self.N = 0

    def pull(self):
        return np.random.random() < self.p

    def update(self,x):
        self.N += 1
        self.p_estimate = self.p_estimate + (1/self.N)*(x - self.p_estimate)


def run_experiment():
    bandits = [Bandit(p) for p in BANDIT_PROBABILITIES]
    rewards = np.zeros(NUM_TRIALS)
    num_optimal = 0
    optimal_j = np.argmax([b.p for b in bandits])
    print("Optimal j:",optimal_j)
    # run each bandit once so that n = 1
    for b in bandits:
        x = b.pull()
        b.update(x)

    for n in range(NUM_TRIALS):
        j = np.argmax([b.p_estimate + np.sqrt(2*np.log10(NUM_TRIALS)/b.N) for b in bandits])
        x = bandits[j].pull()
        rewards[n] = x
        bandits[j].update(x)

        if j == optimal_j:
            num_optimal += 1

    for b in bandits:
        print("True mean:",b.p,"\tEstimated mean:",b.p_estimate,"\tNum times chosen:",b.N)

    print("Total reward earned:",np.sum(rewards))
    print("Overall win rate:", np.sum(rewards)/NUM_TRIALS)
    print("Num times selected optimal j:",num_optimal)

    cumulative_rewards = np.cumsum(rewards)
    win_rate = cumulative_rewards/(np.arange(NUM_TRIALS)+1)

    plt.plot(win_rate)
    plt.plot(np.ones(NUM_TRIALS)*max(BANDIT_PROBABILITIES))
    plt.xscale('log')
    plt.show()

if __name__ == "__main__":
    run_experiment()

        

    