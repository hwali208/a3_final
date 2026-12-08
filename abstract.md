# Abstract

The goal was to try and get evidence of the
Baldwin effect in this program, which is basically
seeing "proof" of how learning during an individual's
lifetime making it so the behaviour which
is acquired through learning gradually becomes inherited,
meaning that we see that behaviour from the
beginning of future generations without learning provided.
This project has an agent that chooses actions over 13 sensory features
(walls, hazards, goal in each 4 directions + bias/intercept) which
gives a total of 52 weights which are the "brain" of this agent.
These are improved using Q-learning similar to our lab 3.
A PyGAD (20 agents, 30 generations) algorithm which
uses tournament selection, simple average crossover function, 
10% mutation and elitism to keep the best agent. I tried
other changes such as roulette selection, higher/lower mutation rates,
higher/lower initial ranges but the final selection
seemed to be the best performing. Only the starting weights
are evolved, so the learned weights are discarded since
we are trying to see the Baldwin effect show up in this program.
As suggested by the assignment, I tried both versions: GA only
and GA+learning. After comparing their performances of 5 runs each, I noticed that
with learning, the average fitness over the last 10 generations was
approximately +1.3, compared with GA alone's -25.8 (Figure 1). Individual runs showed the same gap,
where GA only runs fluctuated a lot (Figure 2). Learning clearly helped
the GA find the better agents. Overall, these things are consistent with a Baldwin
effect but the evidence is still limited. There could be even more runs
with even more hyperparameter combinations for a clearer result.
I did a small test for the inheritance with learning disabled which
showed that the final gen's starting weights evolved
with learning (approx -4) were better than without learning (about -18).

Figure 1: Average fitness per generation, averaged over 5 runs, for GA with learning and GA alone.

Figure 2: Average fitness per generation for each individual run (5 runs per condition). Runs with learning stay near zero with little spread. Runs without learning stay strongly negative and fluctuate widely.