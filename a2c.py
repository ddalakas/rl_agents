import torch
import gymnasium as gym
import numpy as np
from torch import nn
import torch.nn.functional as F

class ActorNetwork(nn.Module):
    """Defines the policy network, which decides what action to take."""
    def __init__(self, state_size, action_size, hidden_size=128):
        super().__init__()
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.policy_logits = nn.Linear(hidden_size, action_size)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.policy_logits(x)

class CriticNetwork(nn.Module):
    """Defines the value network, which estimates the quality (expected return) of a state."""
    def __init__(self, state_size, hidden_size=128):
        super().__init__()
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.value(x)
    
class A2CAgent:
    """The main agent class that holds the actor and critic and manages learning."""
    def __init__(self, state_size, action_size, n_envs=8, n_steps=5, gamma=0.99, gae_lambda=0.95, entropy_coef=0.01, critic_coef=0.5, lr=1e-3):
        self.n_envs = n_envs
        self.n_steps = n_steps
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.entropy_coef = entropy_coef
        self.critic_coef = critic_coef

        self.actor = ActorNetwork(state_size, action_size)
        self.critic = CriticNetwork(state_size)
        self.optimizer = torch.optim.Adam(list(self.actor.parameters()) + list(self.critic.parameters()), lr=lr)

    def compute_returns_and_advantages(self, last_value, values, rewards, dones):
        """Computes returns and GAE advantages."""
        advantages = torch.zeros_like(rewards)
        returns = torch.zeros_like(rewards)

        gae = torch.zeros(self.n_envs)
        for step in reversed(range(self.n_steps)):
            mask = 1.0 - dones[step]
            delta = rewards[step] + self.gamma * last_value * mask - values[step]
            gae = delta + self.gamma * self.gae_lambda * mask * gae
            advantages[step] = gae
            returns[step] = advantages[step] + values[step]
            last_value = values[step]
        return returns, advantages

    def update(self, last_value, logprob_batch, value_batch, rewards, dones, dist_batch):
        """Performs a single learning update."""
        # Compute Returns and Advantages
        returns, advantages = self.compute_returns_and_advantages(last_value, value_batch, rewards, dones)

        # Flatten (n_steps * n_envs)
        logprobs = logprob_batch.flatten()
        values = value_batch.flatten()
        returns = returns.flatten()
        advantages = advantages.flatten()

        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8) # Normalize advantages

        actor_loss = -(logprobs * advantages.detach()).mean() # Compute Actor loss
        critic_loss = F.mse_loss(returns, values) # Compute Critic loss

        # Compute entropy for all timesteps
        entropy = torch.stack([d.entropy() for d in dist_batch]).mean()

        loss = actor_loss + self.critic_coef * critic_loss - self.entropy_coef * entropy

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

def evaluate_agent(actor_network, num_states, num_actions, eval_episodes=5):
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
            state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                action_probs = actor_network(state_tensor)
                action = torch.argmax(action_probs, dim=-1).item() # Deterministic action

            state, reward, terminated, truncated, _ = eval_env.step(action)
            done = terminated or truncated
            total_reward += reward
        rewards.append(total_reward)

    eval_env.close()
    return np.mean(rewards)

# Train the CartPole environment
def train(num_updates=5000, num_envs=8, num_steps=5):
    """Main training loop."""
    
    # Create CartPole instances
    envs = gym.vector.SyncVectorEnv([
        lambda: gym.make("CartPole-v1") for _ in range(num_envs) # Make num_envs environments 
    ])
    
    obs, _ = envs.reset() # Reset the environments

    num_states = envs.single_observation_space.shape[0] # Get observation space size
    num_actions = envs.single_action_space.n # Get action space size

    agent = A2CAgent(num_states, num_actions, n_envs=num_envs, n_steps=num_steps, gamma=0.99, entropy_coef=0.01, critic_coef=0.5, lr=1e-3)

    best_avg_reward = -np.inf  # Initialize with -inf
    policy_save_path = "cart_pole_a2c.pt" # File to save the best policy

    for update in range(num_updates):

        obs_batch, log_prob_batch, reward_batch, value_batch, next_obs_batch, done_batch = [], [], [], [], [] , []
        dist_batch = []

        for step in range(num_steps):
            obs_tensor = torch.tensor(obs,dtype=torch.float32)
            logits = agent.actor(obs_tensor)
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample() # Sample an action to take according to the current policy (probability distribution)

            next_obs, reward, truncated, terminated,_ = envs.step(action.numpy()) # Take action
            done = np.logical_or(terminated, truncated)

            value = agent.critic(obs_tensor).squeeze(-1) # Value of state
            
            obs_batch.append(obs_tensor)
            log_prob_batch.append(dist.log_prob(action))
            reward_batch.append((torch.tensor(reward,dtype=torch.float32)))
            value_batch.append(value)
            next_obs_batch.append(torch.tensor(next_obs,dtype=torch.float32))
            done_batch.append(torch.tensor(done,dtype=torch.float32))

            dist_batch.append(dist)
            
            # Update state
            obs = next_obs

        next_obs_tensor = torch.tensor(obs, dtype=torch.float32)
        with torch.no_grad():
            next_value = agent.critic(next_obs_tensor).squeeze(-1)

        agent.update(
            next_value,
            torch.stack(log_prob_batch),
            torch.stack(value_batch),
            torch.stack(reward_batch),
            torch.stack(done_batch),
            dist_batch
        )

        if (update + 1) % 100 == 0:
            print(f"Update {update+1}/{num_updates}")
            # Evaluate the current policy
            current_avg_reward = evaluate_agent(agent.actor, num_states, num_actions)

            # If it's the best so far, save it
            if current_avg_reward > best_avg_reward:
                best_avg_reward = current_avg_reward
                torch.save(agent.actor.state_dict(), policy_save_path)

    # Close environment
    envs.close()
    print("Training complete.")

def test(num_episodes=5, render=True):
    """Tests the saved policy over a small number of episodes."""
    
    env = gym.make("CartPole-v1", render_mode="human" if render else None) # Renders to show agent playing
    policy_save_path = "cart_pole_a2c.pt" # Path to the saved best policy

    num_states = env.observation_space.shape[0]
    num_actions = env.action_space.n
    
    actor_network = ActorNetwork(state_size=num_states,action_size=num_actions)
    
    # Load the policy
    try:
        actor_network.load_state_dict(torch.load(policy_save_path))
    except FileNotFoundError:
        print(f"Error: No policy found at {policy_save_path}.")
        print("Please run the training function first.")
        env.close()
        return

    rewards = []

    for ep in range(num_episodes): 
        state, _ = env.reset()
        done = False
        total_reward = 0.0

        while not done:
            state_tensor = torch.tensor(state, dtype=torch.float32, device="cpu").unsqueeze(0)
            with torch.no_grad():
                action_probs = actor_network(state_tensor)
                action = torch.argmax(action_probs, dim=-1).item()

            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward

        rewards.append(total_reward)
        print(f"Test Episode {ep+1}: reward = {total_reward}")

    env.close()
    avg_reward = np.mean(rewards)
    print(f"\nAverage reward over {num_episodes} episodes: {avg_reward:.2f}")

if __name__ == "__main__":
    train(num_updates=2000, num_envs=8, num_steps=5)
    test(num_episodes=4)