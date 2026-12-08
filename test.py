import glob
import numpy as np
import main

main.ga_only = True #fixed weights with learning disabled
repeats = 10 #100 lives

def unlearned_score(weights):
    total = 0
    for i in range(repeats):
        score, i = main.avg_score(weights, main.num_steps)
        total += score
    return total / repeats
# take the first and last generation's weights, see how they compare in a run
for f in sorted(glob.glob("savedresults/learn_start*.txt")):
    start = np.loadtxt(f)
    first = unlearned_score(start[0])
    last = unlearned_score(start[-1])
    #for each file of learning+GA start, it reads the 1st/last gen weights
    print(f, "First Gen:", round(first, 1), " Last Gen:", round(last, 1))
# take the first and last gen's weights from a GA only
for f in sorted(glob.glob("savedresults/start*.txt")):
    start = np.loadtxt(f)
    first = unlearned_score(start[0])
    last = unlearned_score(start[-1])
    print(f, "GA ONLY: First Gen:", round(first, 1), " Last Gen:", round(last, 1))