import torch
import gymnasium as gym
import numpy as np
from torch import nn
import torch.nn.functional as F
import sys

class ActorNetwork(nn.Module):
    """Defines the policy network, which decides what action to take."""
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

class CriticNetwork(nn.Module):
    """Defines the value network, which estimates the quality (expected return) of a state."""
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

class ActorCriticAgent():

    # Hyperparameters
    learning_rate = 5e-4  # learning rate
    discount_factor = 0.99  # discount rate  

    # Train the CartPole environment
    def train(self, num_episodes, render=False):
        # Create CartPole instance
        env = gym.make('CartPole-v1', render_mode='human' if render else None)
        num_states = env.observation_space.shape[0]
        num_actions = env.action_space.n

        actor_network = ActorNetwork(state_size=num_states, action_size=num_actions)
        critic_network = CriticNetwork(state_size=num_states)

        # Actor network optimizer
        self.actor_optimizer = torch.optim.Adam(actor_network.parameters(), lr=self.learning_rate)
        # Critic network optimizer
        self.critic_optimizer = torch.optim.Adam(critic_network.parameters(), lr=self.learning_rate)

        # Stores total reward across all episodes
        total_reward = 0

        actor_network.train()
        critic_network.train()

        best_avg_reward = -np.inf  # Initialize with -inf
        policy_save_path = "cart_pole_ac.pt" # File to save the best policy

        for episode in range(num_episodes):
            state,_info = env.reset() # Reset state
            done = False
            episode_reward = 0
            
            while (not done):
                logits = actor_network(state_to_network_input(state))
                dist = torch.distributions.Categorical(logits=logits)
                action = dist.sample().item() # Sample an action

                new_state, reward, truncated, terminated,_ = env.step(action) # Take action
                done = terminated or truncated
                episode_reward += reward

                # For Actor Network (log probs for policy gradient)
                action_tensor = torch.tensor([action])
                log_probs = dist.log_prob(action_tensor) # Compute log probs for taken action

                # For Critic Network
                # Calculate the 1-step target (TD Target)
                with torch.no_grad():
                    q_value = reward + (1-done) * self.discount_factor * critic_network(state_to_network_input(new_state)) # Q(si,ai) ≈ r + γV(si+1)
                
                state_value = critic_network(state_to_network_input(state)) # V(si)

                advantage = (q_value - state_value) # Advantage: A(s,a) = Q(s,a) - V(s)

                # Compute actor network loss
                actor_loss = -(log_probs * advantage.detach())

                # Critic network loss (MSE between state_value V(s) and target q_value)
                critic_loss = nn.functional.mse_loss(state_value, q_value)

                # Update both networks
                self.actor_optimizer.zero_grad()
                self.critic_optimizer.zero_grad()

                actor_loss.backward() 
                critic_loss.backward()

                self.actor_optimizer.step()
                self.critic_optimizer.step()

                # Update state
                state = new_state
            
            total_reward += episode_reward

            if (episode + 1) % 100 == 0:
                # Evaluate the current policy
                current_avg_reward = evaluate_agent(actor_network, eval_episodes=5)
                print(f"Episode {episode+1}/{num_episodes}")

                # If it's the best so far, save it
                if current_avg_reward > best_avg_reward:
                    best_avg_reward = current_avg_reward
                    torch.save(actor_network.state_dict(), policy_save_path)

        # Close environment
        env.close()

        average_reward = total_reward/num_episodes
        print(f"\nTraining complete.")

    def test(self, num_episodes):
        env = gym.make('CartPole-v1', render_mode='human')
        num_states = env.observation_space.shape[0]
        num_actions = env.action_space.n
        policy_save_path = "cart_pole_ac.pt"

        # Load policy network
        policy_network = ActorNetwork(state_size=num_states, action_size=num_actions)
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
    ac_agent = ActorCriticAgent()
    if (len(sys.argv) > 1 and sys.argv[1] == "test"):
        ac_agent.test(4) # Test for 4 episodes
    else:
        ac_agent.train(num_episodes=700,render=False)
        ac_agent.test(4) # Test after training