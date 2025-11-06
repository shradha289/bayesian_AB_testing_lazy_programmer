#Bias of a coin

import numpy as np
import matplotlib.pyplot as plt

bias_heads = 0.3  # The bias of the coin
n = 15000  # Number of coin flips

bias_range = np.arange(0, 1.01, 0.01)  # The range of possible biases

# Start with a uniform prior distribution:
p_bias_heads = np.ones(len(bias_range)) / len(bias_range)

# Generate a vector of random coin flips (1 = Heads; 0 = Tails):
flip_series = (np.random.rand(n) < bias_heads).astype(float)

for k in range(n):
    # Calculate prior, likelihood, and evidence
    prior = p_bias_heads
    likelihood = bias_range ** flip_series[k] * (1 - bias_range) ** (1 - flip_series[k])
    evidence = np.sum(likelihood * prior)
    
    # Calculate the posterior distribution
    posterior = likelihood * prior / evidence
    
    # Dynamically plot the posterior distribution
    plt.figure(1)
    plt.plot(bias_range, p_bias_heads)
    plt.title(f'Flip {k + 1} out of {n}')
    plt.xlabel('Heads Bias')
    plt.ylabel('P(Heads Bias | Flips)')
    plt.ylim([0, 1])
    plt.xticks(np.arange(0, 1.1, 0.1))
    plt.draw()
    plt.pause(0.001)

    # Make the posterior distribution the next prior distribution
    p_bias_heads = posterior