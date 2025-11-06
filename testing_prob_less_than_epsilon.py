import numpy as np

epss = [0.05, 0.1]
N = 1000
c = 0

for eps in epss:
    for i in range(N):
        prob = np.random.random()
        if prob < eps:
            c += 1
    print("eps:",eps)
    print(c/N,"\n")
