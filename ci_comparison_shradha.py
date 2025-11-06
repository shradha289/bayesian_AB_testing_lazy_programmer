"""
In this code we want to understand how 'bayesian beta posterior' and 'gaussian approximation'
compare over a number of trials when fitted to binary rewards.

x = binary reward (1 or 0) follows bernouilli given p(estimate of true ctr)

Following bayesian, p is a random variable. we assume, 
        p follows beta distribution

Following CLT, as num trials increase,
        x, binary reward will converge to Gaussian with MLE estimates of mean, variance.
        For bernoulli, E(x) = p, V(x) = p(1-p)
        And we know, if    
                x follows N(m,var) 
            then 
                E(x) follows N(m, var/num trials)
"""

import matplotlib.pyplot as plt 
import numpy as np 
from scipy.stats import beta, norm

NUM_TRIALS = 500
true_ctr = 0.5
data = np.zeros(NUM_TRIALS)
# beta parameters for prior
a = 1
b = 1

def plot_values(n,a,b,p,scale):

    x_values = np.linspace(0,1,200)
    y_values_beta = beta.pdf(x_values,a,b)
    plt.plot(x_values,y_values_beta,label = 'Beta Posterior')

    normal_values = norm.pdf(x_values,loc = p, scale = scale)
    plt.plot(x_values,normal_values,label = "Gaussian approximation")

    plt.legend()
    plt.title(f"After {n} trials")
    plt.show()

    return

for i in range(NUM_TRIALS):
    
    x = 1 if np.random.random() < true_ctr else 0
    data[i] = x
    a += x
    b += 1 - x

    if i in [9, 49, 99, 199, 299, 499]:
        p = data[:i+1].mean()
        scale = np.sqrt(p*(1-p)/(i+1))
        plot_values(i+1,a,b,p,scale)



