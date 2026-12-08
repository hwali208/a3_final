import glob
import numpy as np
import matplotlib.pyplot as plt

all_files = glob.glob("savedresults/*fitness*.txt")
learn_files = [f for f in all_files if "learn_" in f]
ga_files = [f for f in all_files if "learn_" not in f]

def average_of_runs(files):
    runs = []
    for name in files:
        runs.append(np.loadtxt(name))
    return np.mean(runs, axis=0)

generations = range(1, 31)

plt.plot(generations, average_of_runs(learn_files), label="GA + learning")
plt.plot(generations, average_of_runs(ga_files), label="GA Only")
plt.xlabel("Generation")
plt.ylabel("Average fitness")
plt.title("Average fitness per generation (mean of 5 runs)")
plt.legend()
plt.savefig("fitness_plot.png")
plt.show()

plt.figure()
for i in range(len(learn_files)):
    run = np.loadtxt(learn_files[i])
    if i == 0:
        plt.plot(generations, run, color="teal", alpha=0.6, label="GA + learning")
    else:
        plt.plot(generations, run, color="teal", alpha=0.6)
for i in range(len(ga_files)):
    run = np.loadtxt(ga_files[i])
    if i == 0:
        plt.plot(generations, run, color="red", alpha=0.6, label="GA Only")
    else:
        plt.plot(generations, run, color="red", alpha=0.6)
plt.xlabel("Generation")
plt.ylabel("Average fitness")
plt.title("Average fitness per generation (each run)")
plt.legend()
plt.savefig("fitness_runs_plot.png")

plt.show()