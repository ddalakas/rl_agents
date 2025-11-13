import torch
import gymnasium as gym
import numpy as np
import random
from collections import deque
from torch import nn
import torch.nn.functional as F
import sys

class DQN(nn.Module):
    """Standard Deep Q-Network."""
    def __init__(self,state_size, action_size, hidden_size=128):
        super().__init__()
        self.hidden_layer1 = nn.Linear(state_size,hidden_size)
        self.hidden_layer2 = nn.Linear(hidden_size,hidden_size)
        self.output_layer = nn.Linear(hidden_size,action_size)

    def forward(self,x):
        x = F.relu(self.hidden_layer1(x))
        x = F.relu(self.hidden_layer2(x))
        return self.output_layer(x)
    
class DuelingDQN(nn.Module):
    """Dueling Deep Q-Network."""
    def __init__(self,state_size,action_size,hidden_size=128):
        super().__init__()
        
        # Shared Layers
        self.hidden_layer1 = nn.Linear(state_size,hidden_size)
        self.hidden_layer2 = nn.Linear(hidden_size,hidden_size)

        # Value stream
        self.value_layer = nn.Linear(hidden_size,1)
        # Advantage stream
        self.advantage_layer = nn.Linear(hidden_size,action_size)

    def forward(self,x):
        x = F.relu(self.hidden_layer1(x))
        x = F.relu(self.hidden_layer2(x))
        
        # Calculate value and advantage
        value = self.value_layer(x)
        advantage = self.advantage_layer(x)
        
        # Combine value and advantage: Q(s,a) = V(s) + (A(s,a) - mean(A(s,a')))
        q_values = value + (advantage - advantage.mean(dim=1, keepdim=True))
        return q_values

# Memory for Experience Replay 
class ReplayMemory():
    def __init__(self,mem_size):
        self.memory = deque([],mem_size)
    def append(self, transition):
        self.memory.append(transition)
    def sample(self,sample_size):
        return random.sample(self.memory,sample_size)
    def __len__(self):
        return len(self.memory)
    
class DQNAgent():

    def __init__(self,double_dqn,dueling_dqn):
        self.double_dqn = double_dqn # Boolean Flag for controlling DoubleDQN
        self.dueling_dqn = dueling_dqn # Boolean Flag for controlling DuelingDQN

        # Hyperparameters
        self.learning_rate = 5e-4
        self.discount_factor = 0.99
        self.sync_rate = 100      # Steps before syncing policy and target networks
        self.replay_memory_size = 10000
        self.mini_batch_size = 128
        self.epsilon = 1.0        # Starting epsilon
        self.epsilon_decay = 0.995 # Epsilon decay factor (made slightly slower)
        self.epsilon_min = 0.01

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy_dqn = None
        self.target_dqn = None
        self.mse_loss = nn.MSELoss()
        self.optimizer = None
        self.memory = ReplayMemory(self.replay_memory_size)
        
    def _evaluate_agent(self, policy_dqn, eval_episodes=5):
        """
        Helper function to evaluate the current policy's performance.
        """
        # Use a non-rendering env for faster evaluation
        eval_env = gym.make("CartPole-v1")
        
        rewards = []
        for ep in range(eval_episodes):
            state, _ = eval_env.reset()
            done = False
            total_reward = 0.0
            while not done:
                state_tensor = self.state_to_dqn_input(state)
                with torch.no_grad():
                    action_probs = policy_dqn(state_tensor)
                    action = torch.argmax(action_probs, dim=-1).item() # Deterministic

                state, reward, terminated, truncated, _ = eval_env.step(action)
                done = terminated or truncated
                total_reward += reward
            rewards.append(total_reward)

        eval_env.close()
        return np.mean(rewards)

    # Train the CartPole environment
    def train(self, num_episodes, render=False):
        # Create CartPole instance
        env = gym.make('CartPole-v1', render_mode='human' if render else None)
        num_states = env.observation_space.shape[0]
        num_actions = env.action_space.n

        # Create policy and target networks
        if self.dueling_dqn:
            self.policy_dqn = DuelingDQN(state_size=num_states, action_size=num_actions).to(self.device)
            self.target_dqn = DuelingDQN(state_size=num_states, action_size=num_actions).to(self.device)
        else:
            self.policy_dqn = DQN(state_size=num_states, action_size=num_actions).to(self.device)
            self.target_dqn = DQN(state_size=num_states, action_size=num_actions).to(self.device)

        self.target_dqn.load_state_dict(self.policy_dqn.state_dict())
        self.policy_dqn.train() # Set to training mode

        self.optimizer = torch.optim.Adam(self.policy_dqn.parameters(), lr=self.learning_rate)

        global_step_count = 0  # global counter for target sync
        total_reward = 0
        
        best_avg_reward = -np.inf  # Initialize to -inf
        policy_save_path = "cart_pole_dqn.pt" # File to save the best policy

        for episode in range(num_episodes):
            state, _ = env.reset()
            done = False
            episode_reward = 0
            while not (done):
                # Epsilon-greedy action selection
                if random.random() < self.epsilon:
                    action = env.action_space.sample()
                else:
                    with torch.no_grad():
                        action = torch.argmax(self.policy_dqn(self.state_to_dqn_input(state))).item()

                # Take action
                new_state, reward, terminated, truncated, _ = env.step(action)
                episode_reward += reward
                done = terminated or truncated

                # Store experience
                self.memory.append((state, action, new_state, reward, done))
                # Update state
                state = new_state

                # Train only once we have gathered a sufficient amount of experience
                if len(self.memory) >= 1000:
                    mini_batch = self.memory.sample(self.mini_batch_size)
                    self.optimize(mini_batch, self.policy_dqn, self.target_dqn)

                    # Sync target network periodically
                    if global_step_count > 0 and global_step_count % self.sync_rate == 0:
                        self.target_dqn.load_state_dict(self.policy_dqn.state_dict())

                global_step_count += 1
        
            # Decay epsilon per episode
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
            total_reward += episode_reward 

            if (episode + 1) % 100 == 0:
                # Evaluate the current policy
                current_avg_reward = self._evaluate_agent(self.policy_dqn, eval_episodes=5)
                print(f"Episode {episode+1}/{num_episodes}")

                # If it's the best so far, save it
                if current_avg_reward > best_avg_reward:
                    best_avg_reward = current_avg_reward
                    torch.save(self.policy_dqn.state_dict(), policy_save_path)

        env.close()

        average_reward = total_reward / num_episodes
        print(f"\nTraining complete.")

    def state_to_dqn_input(self,state):
        return torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
    
    def optimize(self, mini_batch, policy_dqn, target_dqn):
        states, actions, next_states, rewards, dones = zip(*mini_batch)

        # Convert to tensors and send to device
        states = torch.tensor(np.array(states), dtype=torch.float32).to(self.device)
        actions = torch.tensor(actions, dtype=torch.long).unsqueeze(1).to(self.device)
        next_states = torch.tensor(np.array(next_states), dtype=torch.float32).to(self.device)
        rewards = torch.tensor(np.array(rewards), dtype=torch.float32).unsqueeze(1).to(self.device)
        dones = torch.tensor(np.array(dones), dtype=torch.float32).unsqueeze(1).to(self.device)

        # Current Q-values
        q_values = policy_dqn(states).gather(1, actions) # Select Q-values of actions taken

        # Target Q-values
        with torch.no_grad():
            if (self.double_dqn): # If using DoubleDQN
                next_actions = policy_dqn(next_states).argmax(1, keepdim=True)  # selection of best action using policy network
                max_next_q = target_dqn(next_states).gather(1, next_actions)    # evaluation of selected action using target network
            else:
                max_next_q = target_dqn(next_states).max(1, keepdim=True)[0] # standard DQN
            
            target_q_values = rewards + self.discount_factor * max_next_q * (1 - dones) # Compute target

        # Compute MSE loss
        loss = self.mse_loss(q_values, target_q_values)

        # Optimize
        self.optimizer.zero_grad()
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(policy_dqn.parameters(), 1.0)
        self.optimizer.step()

    def test(self, num_episodes, render=False):
        env = gym.make('CartPole-v1', render_mode='human' if render else None)
        num_states = env.observation_space.shape[0]
        num_actions = env.action_space.n
        policy_save_path = "cart_pole_dqn.pt"

        # Load policy network
        policy_dqn = DuelingDQN(state_size=num_states, action_size=num_actions) if self.dueling_dqn else DQN(state_size=num_states, action_size=num_actions)
        
        try:
            policy_dqn.load_state_dict(torch.load(policy_save_path))
        except FileNotFoundError:
            print(f"Error: No policy found at {policy_save_path}.")
            print("Please run the training function first.")
            env.close()
            return
            
        policy_dqn = policy_dqn.to(self.device)
        policy_dqn.eval() # Eval mode

        total_reward = 0
        with torch.no_grad():
            for ep in range(num_episodes):
                state = env.reset()[0] # Reset env
                done = False
                episode_reward = 0
                while not (done):
                    action = torch.argmax(policy_dqn(self.state_to_dqn_input(state))).item() # Act greedily
                    new_state, reward, terminated, truncated, _ = env.step(action)
                    done = terminated or truncated
                    episode_reward += reward
                    state = new_state
                
                print(f"Test Episode {ep+1}: reward = {episode_reward}")
                total_reward += episode_reward

        average_reward = total_reward / num_episodes
        print(f"\nAverage Reward over {num_episodes} episodes: {average_reward:.2f}")
        env.close() # Close env

if __name__ == "__main__":
    double_dqn = True
    dueling_dqn = True
    
    print(f"Training with DoubleDQN: {double_dqn}, DuelingDQN: {dueling_dqn}")
    
    dqn_agent= DQNAgent(double_dqn,dueling_dqn)
    if (len(sys.argv) > 1 and sys.argv[1] == "test"):
        dqn_agent.test(4,render=True)
    else:
        dqn_agent.train(num_episodes=500,render=False)
        dqn_agent.test(4,render=True)