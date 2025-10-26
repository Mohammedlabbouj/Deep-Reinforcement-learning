#value iteration algorithm
import numpy as np
import gymnasium as gym

gamma = 0.9 
thetha = 1*pow(10,-4)
reward_step = -1

# now we diffine our environment

# GRID 4x4
rows , cols = 4 , 4

# value function initialization 

V = np.zeros((rows,cols))

goal ,trap = (0,3) , (3,3)
V[goal] , V[trap] = 10 , -10

# now time for our actions for evry r from rows and c from cols to move we should add 1 or -1 to r and c 
actions = {
   "up":  (-1,0) ,"down":(1,0), "left" :(0,-1),"right": (0,1)
} # up , down , left , right

# define the probability of each action
P = {
    "up" : {"up" : 0.7 , "left":0.1 , "right":0.1 , "down":0.1},
    "down" : {"down" : 0.7 , "left":0.1 , "right":0.1 , "up":0.1},
    "left" : { "left" : 0.7 , "up":0.1 , "down":0.1 , "right":0.1},
    "right" : { "right" : 0.7 , "up":0.1 , "down":0.1 , "left":0.1},
}

# but befor we should check if the new position is valid or not
def is_valid(r,c):
    return 0<=r<rows and 0<=c<cols

# next move function 
def next_move (r,c,action):
    dr , dc = actions[action]
    new_r , new_c = r+dr , c+dc
    if not is_valid(new_r,new_c):
        new_r,new_c = r , c
    return new_r , new_c

iteration = 0

while True:
    delta = 0
    V_new = np.copy(V)
    for r in range(rows):
        for c in range(cols):
            if (r,c) == goal or (r,c) == trap:
                continue
            values = []
            for a in actions:
                q=0
                for move , prob in P[a].items():
                    new_r,new_c = next_move(r,c,move)
                    if (new_r,new_c) == goal:
                        reward = 0
                    elif (new_r,new_c) == trap:
                        reward = 0
                    else:
                        reward = reward_step
                    q += prob * (reward + gamma * V[new_r,new_c]) 
                values.append(q)
            V_new[r,c] = max(values)
            delta = max(delta, abs(V_new[r,c] - V[r,c]))
    V = V_new
    print("Iteration {}: \n{}".format(iteration,V))
    iteration += 1
    if delta < thetha:
        break
print("Converged in {} iterations".format(iteration))
print("Optimal Value Function:")
print(V)

                

def extract_policy(V, gamma, actions, P, rows, cols, goal, trap, reward_step):

    policy = np.zeros((rows, cols), dtype=int)

    action_map = {0: "left", 1: "down", 2: "right", 3: "up"}
    

    action_to_idx = {"left": 0, "down": 1, "right": 2, "up": 3}
    
    
    for r in range(rows):
        for c in range(cols):
            if (r, c) == goal or (r, c) == trap:
                policy[r, c] = 0 
                continue

            max_q = -np.inf
            best_action = 0 

            # Check all possible actions
            for a_name in actions:
                q = 0
                
                for move_name, prob in P[a_name].items():
                    new_r, new_c = next_move(r, c, move_name)
                    
                    if (new_r, new_c) == goal:
                        reward = 0 
                    elif (new_r, new_c) == trap:
                        reward = 0 
                    else:
                        reward = reward_step
                    q += prob * (reward + gamma * V[new_r, new_c]) 
                
                if q > max_q:
                    max_q = q
                    best_action = action_to_idx[a_name]

            policy[r, c] = best_action
            

    policy_symbols = np.array([["<", "v", ">", "^"][a] for a in policy.flatten()]).reshape(rows, cols)
    
    policy_symbols[goal] = "G"
    policy_symbols[trap] = "H"
    
    print("\nOptimal Policy Symbols (0:L, 1:D, 2:R, 3:U):")
    print(policy_symbols)
    
    return policy


optimal_policy = extract_policy(V, gamma, actions, P, rows, cols, goal, trap, reward_step)

print("\nOptimal Policy (as action indices):")
print(optimal_policy)



custom_map = [
    "FFFG", 
    "FFFF", 
    "FFFF", 
    "SFFH"   
]



map_desc = custom_map


env = gym.make(
    "FrozenLake-v1", 
    is_slippery=True, 
    desc=map_desc, 
    render_mode="human"
) 

def run_episode(env, optimal_policy, max_steps=100):

    n_cols = env.unwrapped.ncol 
    
    observation, info = env.reset()
    
    total_reward = 0
    terminated = False
    truncated = False
    step = 0
    
    

    
    while not (terminated or truncated) and step < max_steps:
        r = observation // n_cols 
        c = observation % n_cols
        
        action = optimal_policy[r, c]
        
        new_observation, reward, terminated, truncated, info = env.step(action)
        
        total_reward += reward
        step += 1

        observation = new_observation
        
    print("\n--- Episode Finished ---")
    if terminated and reward == 1.0:
        print(f"Success! Reached the Goal in {step} steps. Total Reward: {total_reward}")
    elif terminated:
        print(f"Failed! Fell into a Hole in {step} steps. Total Reward: {total_reward}")
    elif truncated:
        print(f"Truncated! Max steps reached ({max_steps}). Total Reward: {total_reward}")
    
    return total_reward


run_episode(env, optimal_policy)


env.close()

