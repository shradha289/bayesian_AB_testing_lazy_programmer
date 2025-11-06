import numpy as np
import matplotlib.pyplot as plt

BANDIT_PROBABILITIES = [0.25, 0.6, 0.75]
NUM_TRIALS = 10000

class Bandit():
    def __init__(self,p):
        self.p = p
        self.p_estimate = 1  #estimated prob of success for each bandit
        self.N = 1

    def pull(self):
        return np.random.random() < self.p #draw 1 with probability p

    def update(self,x):
        self.N += 1
        self.p_estimate = self.p_estimate + (1/self.N)*(x - self.p_estimate)

    
def run_experiment():

    bandits = [Bandit(p) for p in BANDIT_PROBABILITIES]

    reward = np.zeros(NUM_TRIALS)

    for i in range(NUM_TRIALS):
        # choose which bandit to play
        j = np.argmax([b.p_estimate for b in bandits])
        # pull the arm and generate reward
        x = bandits[j].pull()
        bandits[j].update(x)
        reward[i] = x
    cumulative_rewards = np.cumsum(reward)
    win_rate = cumulative_rewards/(np.arange(NUM_TRIALS)+1)

    for b in bandits:
        print("p=",b.p,"p_estimate=",b.p_estimate)

    print("Total reward earned:",cumulative_rewards[-1])
    print("Num times selected each bandit:",[b.N for b in bandits])

    plt.plot(win_rate)
    plt.ylim([0,1])
    plt.plot(np.ones(NUM_TRIALS)*np.max(BANDIT_PROBABILITIES))
    plt.show()

if __name__ == "__main__":
    run_experiment()


