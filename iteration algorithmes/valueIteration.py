#value iteration algorithm
import numpy as np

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
