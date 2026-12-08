# Name: Hardeep Walia
from gridworld import GridWorld
import random
import numpy as np
import pygad

# instantiate the gridworld object
world = GridWorld(size=5,
                  state_includes_location=False, 
                  state_includes_sensory=True,  # this agent has features describing the state
                  randomize_each_trial=True # as specified
                  )

# Write an agent that uses function approximation to solve this world
learn_rate = 0.01
discount_factor = 0.95
exploration_rate = 0.05
num_steps = 1000
ga_only = False #learn + ga or only ga
actions = world.get_actions()
weights = np.zeros((4,13))
lives = 10 #per genome for avg score for fitness
average_fitness_history = []
feature_names = []
for obstacle in ["wall", "hazard", "goal"]:
    for direction in actions:
        feature_names.append(obstacle + "_" + direction)
num_features = len(feature_names) + 1 #intercept
num_weights = len(actions) * num_features




def get_features(state):
    feature_list = []
    for name in feature_names:
        feature_list.append(state[name])
    feature_list.append(1.0)
    return feature_list


def q_value(state, action):
    feature_list = get_features(state)
    row = actions.index(action)
    total = 0.0
    for i in range(num_features):
        total = total + weights[row][i] * feature_list[i]
    return total


def highest_q_value(state):
    best_value = -np.inf
    for action in actions:
        if q_value(state, action) > best_value:
            best_value = q_value(state, action)
    return best_value


def choose_best_action(state):
    best_value = highest_q_value(state)
    best_actions = []
    for action in actions:
        if q_value(state, action) == best_value:
            best_actions.append(action)

    return random.choice(best_actions)


def approx_learn(world, num_steps):
    cumulative_rewards = []
    total_reward = 0
    state = world.reset()

    for step in range(num_steps):
        if random.random() < exploration_rate:
            action = random.choice(actions)
        else:
            action = choose_best_action(state)
        new_state, reward = world.step(action)

        if not ga_only: #goal reached, world resets, so target = reward
            if reward == 1:
                target = reward
            else:
                target = reward + discount_factor * highest_q_value(new_state)

            error = target - q_value(state, action)
            feature_list = get_features(state)
            row = actions.index(action)
            for i in range(num_features):
                weights[row][i] = weights[row][i] + learn_rate * error * feature_list[i]
        total_reward = total_reward + reward
        cumulative_rewards.append(total_reward)
        state = new_state

    return cumulative_rewards
def set_weights(genome):
    global weights #updating zeroes array at start
    weights = np.array(genome).reshape(4,13)

def get_weights():
    return weights.flatten()

def one_life(starting_weights, num_steps):
    set_weights(starting_weights)
    rewards = approx_learn(world, num_steps)
    final_score = rewards[-1]
    new_weights = get_weights()
    return final_score, new_weights

def avg_score(starting_weights, num_steps):
    total_score = 0
    for life in range(lives):
        score, new_weights = one_life(starting_weights, num_steps)
        total_score = total_score + score
    return total_score/lives, new_weights
#start/learned weights comparison track
def average_change(start_weights, learned_weights):
    total = 0
    for i in range(num_weights):
        total = total + abs(learned_weights[i] - start_weights[i])
    return total / num_weights

starting_weights_list = []
learned_weights_list = []
changed_list = []
average_start_history = []
average_learned_history = []
change_history = []

def fitness_func(ga_instance, solution, solution_idx):
    fitness, learned_weights = avg_score(solution, num_steps)
    starting_weights_list.append(list(solution))
    learned_weights_list.append(list(learned_weights))
    changed_list.append(average_change(solution, learned_weights))
    return fitness

def xover_func(parents, offspring_size, ga_instance):
    '''
    Implement your crossover function here.
    A good crossover should combine information from two (or more) parents in some way.
    :param parents: an array containing all the parents to use in this round of crossovers (the number of parents selected is controlled by the GA params)
    :param offspring_size: the number of new (crossed-over) solutions this function should produce
    :param ga_instance: a reference to the GA object - this param is just to comply with PyGad's required function signature; you wont need it
    :return: array of new solutions
    '''
    offspring = []
    for i in range(offspring_size[0]):
        mother = parents[np.random.randint(len(parents))]
        father = parents[np.random.randint(len(parents))]
        child = 0.5 * mother + 0.5 * father
        offspring.append(child)

    return np.array(offspring)
def on_generation(ga_instance):
    fitness_values = ga_instance.last_generation_fitness
    best = max(fitness_values)
    average = sum(fitness_values) / len(fitness_values)
    average_fitness_history.append(average)

    average_of_changes = sum(changed_list) / len(changed_list)
    change_history.append(average_of_changes)
    average_start_history.append(np.mean(starting_weights_list, axis=0))
    average_learned_history.append(np.mean(learned_weights_list, axis=0))
    starting_weights_list.clear()
    learned_weights_list.clear()
    changed_list.clear()

    print("Generation", ga_instance.generations_completed, "Best", round(best, 1),
          "Average", round(average, 1),
          "Changed by learning", round(average_of_changes, 3))

if __name__ == "__main__":
    ga_instance = pygad.GA(num_generations=30,
                           num_parents_mating=6,
                           fitness_func=fitness_func,
                           sol_per_pop=20,
                           num_genes=num_weights,
                           init_range_low=-0.50,
                           init_range_high=0.50,
                           parent_selection_type='tournament',
                           crossover_type=xover_func,
                           mutation_type='random',
                           mutation_by_replacement=True,
                           random_mutation_min_val=-0.50,
                           random_mutation_max_val=0.50,
                           mutation_percent_genes=10,
                           keep_elitism=1, # keep best performing agent
                           on_generation=on_generation)

    ga_instance.run()
    best_solution, best_fitness, best_index = ga_instance.best_solution()
    print("Best Fitness:", best_fitness)
    np.savetxt("fitness.txt", np.array(average_fitness_history))
    np.savetxt("change.txt", np.array(change_history))
    np.savetxt("start.txt", np.array(average_start_history))
    np.savetxt("learned.txt", np.array(average_learned_history))
    # only used fitness for plots, but good to keep all data for future research