import numpy as np
import random as rand
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import time, os
import matplotlib.pyplot as plt
import pandas as pd


grid_size = 15
num_traps = 15
lr = 0.0001
discount = 0.99
episodes = 10000
epsilon = 1.0
epsilon_min = 0.05
epsilon_decay = 0.99995
buffer_limit = 1000
batch_size = 64
target_update_freq = 100
max_steps = 100

class DQN(nn.Module):
    def __init__(self):
        super(DQN, self).__init__()
        self.layer1 = nn.Linear(4, 128)
        self.layer2 = nn.Linear(128, 128)
        self.layer3 = nn.Linear(128, 4)
    def forward(self, x):
        self.dropout = nn.Dropout(p=0.2)
        x = F.relu(self.layer1(x))
        x = self.dropout(x)
        x = F.relu(self.layer2(x))
        x = self.dropout(x)
        return self.layer3(x)


def create_env():
    env = np.zeros((grid_size, grid_size), dtype=int)
    for _ in range(num_traps):
        x, y = rand.randrange(grid_size), rand.randrange(grid_size)
        while env[x, y] != 0:
            x, y = rand.randrange(grid_size), rand.randrange(grid_size)
        env[x, y] = -4
    gx, gy = rand.randrange(grid_size), rand.randrange(grid_size)
    while env[gx, gy] != 0:
        gx, gy = rand.randrange(grid_size), rand.randrange(grid_size)
    env[gx, gy] = 1
    return env, (gx, gy)

model = DQN()
target_model = DQN()
target_model.load_state_dict(model.state_dict())
target_model.eval()
model2 = DQN() 
model2.load_state_dict(torch.load("dqn_weights.pth"))
model2.eval() 


optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
loss_fn = nn.HuberLoss(delta=2.0)
replay = []


def train_from_replay():
    if len(replay) < batch_size:
        return None
    batch = rand.sample(replay, batch_size)
    states = torch.tensor([b[0] for b in batch], dtype=torch.float)
    actions = torch.tensor([b[1] for b in batch], dtype=torch.long)
    rewards = torch.tensor([b[2] for b in batch], dtype=torch.float)
    next_states = torch.tensor([b[3] for b in batch], dtype=torch.float)
    dones = torch.tensor([b[4] for b in batch], dtype=torch.float)
    q_values = model(states).gather(1, actions.unsqueeze(1)).squeeze(1)
    next_q = target_model(next_states).max(1)[0]
    target = rewards + discount * next_q * (1-dones)
    loss = loss_fn(q_values, target.detach())
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return loss.item()


loss_history = []

for ep in range(episodes):
    env, goal = create_env()
    visit_counts = np.zeros((grid_size, grid_size))
    agent_pos = [0,0]
    done = False
    steps = 0
    while not done and steps < max_steps:
        steps += 1
       
        if rand.random() < epsilon:
            action = rand.randrange(4)
        else:
            state_tensor = torch.tensor([[agent_pos[0], agent_pos[1], goal[0], goal[1]]], dtype=torch.float)
            action = torch.argmax(model(state_tensor)).item()
        
        if action == 0: new_pos = [agent_pos[0]+1, agent_pos[1]]
        elif action == 1: new_pos = [agent_pos[0], agent_pos[1]+1]
        elif action == 2: new_pos = [agent_pos[0]-1, agent_pos[1]]
        else: new_pos = [agent_pos[0], agent_pos[1]-1]
        new_pos[0] = max(0, min(grid_size-1, new_pos[0]))
        new_pos[1] = max(0, min(grid_size-1, new_pos[1]))
        
        reward = env[new_pos[0], new_pos[1]]
        done_flag = False
        reward = env[new_pos[0], new_pos[1]] 
        dist_prev = abs(agent_pos[0]-goal[0]) + abs(agent_pos[1]-goal[1]) 
        dist_new = abs(new_pos[0]-goal[0]) + abs(new_pos[1]-goal[1]) 
        if reward == 0: 
            if dist_new > 2: 
                reward += 0.01 * (dist_prev - dist_new) 
            reward -= 0.1 
            done_flag = False 
        if env[new_pos[0], new_pos[1]]  != 0: 
            done_flag = True

        
        replay.append(([agent_pos[0], agent_pos[1], goal[0], goal[1]], action, reward, 
                       [new_pos[0], new_pos[1], goal[0], goal[1]], done_flag))
        if len(replay) > buffer_limit: replay.pop(0)
        agent_pos = new_pos
        visit_counts[agent_pos[0], agent_pos[1]] += 1
        loss_val = train_from_replay()
        if loss_val is not None:
            loss_history.append(loss_val)
        if done_flag: break
    
    if epsilon > epsilon_min: epsilon *= epsilon_decay
    
    if ep % target_update_freq == 0: target_model.load_state_dict(model.state_dict())
    if ep % 10 == 0: print(f"Episode {ep}, epsilon={epsilon:.3f}, steps={steps}")

if 2 is 2:
    print("hi")
test_episodes = 5
for ep in range(test_episodes):
    env, goal = create_env()
    agent_pos = [0,0]
    steps = 0
    done = False
    while not done and steps < max_steps:
        steps += 1
        state_tensor = torch.tensor([[agent_pos[0], agent_pos[1], goal[0], goal[1]]], dtype=torch.float)
        action = torch.argmax(model(state_tensor)).item()
        if action == 0: agent_pos = [agent_pos[0]+1, agent_pos[1]]
        elif action == 1: agent_pos = [agent_pos[0], agent_pos[1]+1]
        elif action == 2: agent_pos = [agent_pos[0]-1, agent_pos[1]]
        else: agent_pos = [agent_pos[0], agent_pos[1]-1]
        agent_pos[0] = max(0, min(grid_size-1, agent_pos[0]))
        agent_pos[1] = max(0, min(grid_size-1, agent_pos[1]))
        if env[agent_pos[0], agent_pos[1]] != 0: done = True


smoothed_loss = pd.Series(loss_history).rolling(50).mean()
plt.plot(smoothed_loss)
plt.xlabel("Training step")
plt.ylabel("Loss (smoothed)")
plt.title("DQN Loss over Time (Smoothed)")
plt.show()

import time
import os

def visualize_run(model, grid_size=15, delay=0.5):
    env, goal = create_env()
    agent_pos = [0, 0]
    steps = 0
    done = False

    while not done and steps < max_steps:
        os.system("cls" if os.name == "nt" else "clear") 
        grid = np.copy(env)

       
        grid[agent_pos[0], agent_pos[1]] = 5  

        
        for i in range(grid_size):
            row = ""
            for j in range(grid_size):
                if [i, j] == agent_pos:
                    row += " A "   
                elif [i, j] == list(goal):
                    row += " G "   
                elif env[i, j] == -4:
                    row += " X "   
                else:
                    row += " . "
            print(row)
        
        time.sleep(delay)

        
        state_tensor = torch.tensor([[agent_pos[0], agent_pos[1], goal[0], goal[1]]], dtype=torch.float)
        action = torch.argmax(model2(state_tensor)).item()

        
        if action == 0: agent_pos = [agent_pos[0]+1, agent_pos[1]]
        elif action == 1: agent_pos = [agent_pos[0], agent_pos[1]+1]
        elif action == 2: agent_pos = [agent_pos[0]-1, agent_pos[1]]
        else: agent_pos = [agent_pos[0], agent_pos[1]-1]

        agent_pos[0] = max(0, min(grid_size-1, agent_pos[0]))
        agent_pos[1] = max(0, min(grid_size-1, agent_pos[1]))

        steps += 1
        if env[agent_pos[0], agent_pos[1]] == 1:  
            
            done = True
        elif env[agent_pos[0], agent_pos[1]] == -4:
            done = True

    print("Run finished in", steps, "steps")
time.sleep(10)
visualize_run(model2)
#torch.save(model.state_dict(), "dqn_weights.pth")
