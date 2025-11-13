import torch
import gymnasium as gym
import numpy as np
from torch import nn
import torch.nn.functional as F
import sys

class PolicyNetwork(nn.Module):
    """Defines the policy network (Actor)."""
    def __init__(self,state_size, action_size, hidden_size=128):
        super().__init__()
        # Define Neural Net layers
        self.hidden_layer1 = nn.Linear(state_size,hidden_size)
        self.hidden_layer2 = nn.Linear(hidden_size,hidden_size)
        self.output_layer = nn.Linear(hidden_size,action_size)

    def forward(self,x):
        x = F.relu(self.hidden_layer1(x)) # Apply ReLU activation for first hidden layer
        x = F.relu(self.hidden_layer2(x)) # Apply ReLU activation for second hidden layer
        x = self.output_layer(x) # Output logits
        return x

class ValueNetwork(nn.Module):
    """Defines the value network (Baseline)."""
    def __init__(self,state_size,hidden_size=128):
        super().__init__()
        # Define Neural Net layers
        self.hidden_layer = nn.Linear(state_size,hidden_size)
        self.output_layer = nn.Linear(hidden_size,1)

    def forward(self,x):
        x = F.relu(self.hidden_layer(x)) # Apply ReLU activation for hidden layer
        x = self.output_layer(x)
        return x

def state_to_network_input(state):
    """Helper function to convert a state to a tensor."""
    return torch.tensor(state,dtype=torch.float32).unsqueeze(0)

def evaluate_agent(actor_network, eval_episodes=5):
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
            state_tensor = state_to_network_input(state)
            with torch.no_grad():
                action_probs = actor_network(state_tensor)
                action = torch.argmax(action_probs, dim=-1).item() # Deterministic action

            state, reward, terminated, truncated, _ = eval_env.step(action)
            done = terminated or truncated
            total_reward += reward
        rewards.append(total_reward)

    eval_env.close()
    return np.mean(rewards)
    
class CartPoleAgent():

    # Hyperparameters
    learning_rate = 0.001  # learning rate
    discount_factor = 0.99  # discount rate 

    def compute_returns(self,rewards):
        """Computes the discounted returns for an episode."""
        returns = np.zeros_like(rewards, dtype=np.float32)
        running_return = 0
        for t in reversed(range(len(rewards))):
            running_return = rewards[t] + self.discount_factor * running_return # Rt = rt + γRt+1
            returns[t] = running_return
        return returns

    # Train the CartPole environment
    def train(self, num_episodes, render=False):
        # Create CartPole instance
        env = gym.make('CartPole-v1', render_mode='human' if render else None)
        num_states = env.observation_space.shape[0]
        num_actions = env.action_space.n

        policy_network = PolicyNetwork(state_size=num_states, action_size=num_actions)
        value_network = ValueNetwork(state_size=num_states)

        # Policy network optimizer
        self.policy_optimizer = torch.optim.Adam(policy_network.parameters(), lr=self.learning_rate)
        # Value network optimizer
        self.value_optimizer = torch.optim.Adam(value_network.parameters(), lr=self.learning_rate)

        # Stores total reward across all episodes
        total_reward = 0

        policy_network.train()
        
        best_avg_reward = -np.inf  # Initialize to -inf
        policy_save_path = "cart_pole_reinforce_baseline.pt"

        for episode in range(num_episodes):
            state = env.reset()[0]  # Initialize to state 0
            done = False

            states = []
            actions = []
            rewards = []
            episode_reward = 0
            
            while (not done):
                logits = policy_network(state_to_network_input(state))
                dist = torch.distributions.Categorical(logits=logits)
                action = dist.sample().item() # Sample an action

                new_state, reward, truncated, terminated,_ = env.step(action)
                done = terminated or truncated
                episode_reward += reward

                states.append(state_to_network_input(state).squeeze(0))
                actions.append(action)
                rewards.append(reward)

                state = new_state

            returns = torch.tensor(self.compute_returns(rewards),dtype=torch.float32)
            
            state_batch = torch.stack(states) # Convert state array to batch of states
            values = value_network(state_batch).squeeze(1) # Compute value network's estimated state values
            action_tensor = torch.tensor(actions,dtype=torch.long) # Convert actions array to tensor

            self.optimize(policy_network,state_batch,action_tensor,values,returns)
            
            total_reward += episode_reward

            if (episode + 1) % 100 == 0:
                # Evaluate the current policy
                current_avg_reward = evaluate_agent(policy_network, eval_episodes=5)
                print(f"Episode {episode+1}/{num_episodes}")

                # If it's the best so far, save it
                if current_avg_reward > best_avg_reward:
                    best_avg_reward = current_avg_reward
                    torch.save(policy_network.state_dict(), policy_save_path)

        # Close environment
        env.close()
        print(f"\nTraining complete.")
    
    def optimize(self,policy_network,states_batch,actions_tensor,values,returns):
        logits = policy_network(states_batch) # Get probability distribution of actions
        dist = torch.distributions.Categorical(logits=logits)  # Create categorical distribution
        log_probs = dist.log_prob(actions_tensor)  # Compute log probs for taken actions

        advantages = returns-values.detach() # baseline subtraction (A = R - V(s))

        # Compute policy loss
        policy_loss = -(log_probs * advantages).mean()

        # Value loss
        value_loss = nn.functional.mse_loss(values, returns)

        # Update Policy Network
        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        self.policy_optimizer.step()

        # Update Value Network
        self.value_optimizer.zero_grad()
        value_loss.backward()
        self.value_optimizer.step()

        return policy_loss.item(),value_loss.item()

    def test(self, num_episodes):
        env = gym.make('CartPole-v1', render_mode='human')
        num_states = env.observation_space.shape[0]
        num_actions = env.action_space.n
        policy_save_path = "cart_pole_reinforce_baseline.pt"

        # Load policy network
        policy_network = PolicyNetwork(state_size=num_states, action_size=num_actions)
        try:
            policy_network.load_state_dict(torch.load(policy_save_path))
        except FileNotFoundError:
            print(f"Error: No policy found at {policy_save_path}.")
            print("Please run the training function first.")
            env.close()
            return

        # Eval mode
        policy_network.eval()

        total_reward = 0
        with torch.no_grad():
            for ep in range(num_episodes):
                state = env.reset()[0] # Reset env
                done = False
                episode_reward = 0
                while not done:
                    action = torch.argmax(policy_network(state_to_network_input(state))).item() # Take greedy action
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
    cart_pole_agent = CartPoleAgent()
    if (len(sys.argv) > 1 and sys.argv[1] == "test"):
        cart_pole_agent.test(4) # Test for 4 episodes
    else:
        cart_pole_agent.train(num_episodes=500,render=False)
        cart_pole_agent.test(4) # Test after training for 4 episodes