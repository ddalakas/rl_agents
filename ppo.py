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
    
class PPOAgent:
    """PPO agent class."""
    def __init__(self, state_size, action_size, n_envs=8, n_steps=5, gamma=0.99, gae_lambda=0.95, 
                 entropy_coef=0.01, critic_coef=0.5, lr=1e-3, epsilon=0.2, 
                 num_epochs=4, num_minibatches=4):
        
        self.n_envs = n_envs
        self.n_steps = n_steps
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.entropy_coef = entropy_coef
        self.critic_coef = critic_coef
        self.epsilon = epsilon # PPO clip range
        
        # Mini-batching hyperparameters (mini-batching is used for improving data efficiency)
        self.num_epochs = num_epochs
        self.num_minibatches = num_minibatches

        # Calculate the total batch size
        self.batch_size = self.n_envs * self.n_steps

        # Calculate the mini-batch size
        self.minibatch_size = self.batch_size // self.num_minibatches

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

    def update(self, last_value, obs_batch, action_batch, old_log_probs_batch, value_batch, rewards, dones):
        """Performs PPO learning updates for multiple epochs on mini-batches."""
        
        # Compute Returns and Advantages (once for the whole batch)
        returns, advantages = self.compute_returns_and_advantages(last_value, value_batch, rewards, dones)

        # Flatten all data
        obs_flat = torch.vstack(obs_batch) 
        actions_flat = action_batch.flatten()
        old_log_probs_flat = old_log_probs_batch.flatten().detach()
        advantages_flat = advantages.flatten()
        returns_flat = returns.flatten()

        # Normalize advantages
        advantages_flat = (advantages_flat - advantages_flat.mean()) / (advantages_flat.std() + 1e-8)

        # Mini-batch update loop
        for _ in range(self.num_epochs):
            # Shuffle data indices
            indices = torch.randperm(self.batch_size)
            
            # Process each mini-batch
            for start in range(0, self.batch_size, self.minibatch_size):
                end = start + self.minibatch_size
                mb_indices = indices[start:end]

                # Get mini-batch data
                mb_obs = obs_flat[mb_indices]
                mb_actions = actions_flat[mb_indices]
                mb_old_log_probs = old_log_probs_flat[mb_indices]
                mb_advantages = advantages_flat[mb_indices]
                mb_returns = returns_flat[mb_indices]
                
                # Recompute policy and value for the current mini-batch
                logits = self.actor(mb_obs)
                new_dist = torch.distributions.Categorical(logits=logits)
                new_log_probs = new_dist.log_prob(mb_actions)
                values_pred = self.critic(mb_obs).squeeze(-1)

                # Compute the ratio (r)
                ratio = torch.exp(new_log_probs - mb_old_log_probs)
                
                # PPO Clip calculation
                clipped_ratio = torch.clamp(ratio, 1 - self.epsilon, 1 + self.epsilon)

                # Actor loss (PPO-Clip objective)
                actor_loss = (-torch.min(ratio * mb_advantages, clipped_ratio * mb_advantages)).mean()
                
                # Critic Loss (MSE)
                critic_loss = F.mse_loss(mb_returns, values_pred)

                # Entropy Loss
                entropy = new_dist.entropy().mean()

                # Compute combined PPO loss
                loss = actor_loss + self.critic_coef * critic_loss - self.entropy_coef * entropy

                # Backprop
                self.optimizer.zero_grad()
                loss.backward()
                
                # Clip gradients
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=0.5)
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=0.5)
                
                self.optimizer.step()

def evaluate_agent(actor_network, num_states, num_actions, eval_episodes=5):
    """
    Helper function to evaluate the current policy's performance.
    """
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
                action = torch.argmax(action_probs, dim=-1).item() # Deterministic

            state, reward, terminated, truncated, _ = eval_env.step(action)
            done = terminated or truncated
            total_reward += reward
        rewards.append(total_reward)
    eval_env.close()
    return np.mean(rewards)
    
# Train the CartPole environment
def train(num_updates=500, num_envs=8, num_steps=128, num_epochs=4, num_minibatches=4):
    """Main training loop."""

    envs = gym.vector.SyncVectorEnv([
        lambda: gym.make("CartPole-v1") for _ in range(num_envs)
    ])
    
    obs, _ = envs.reset()

    num_states = envs.single_observation_space.shape[0]
    num_actions = envs.single_action_space.n

    agent = PPOAgent(
        state_size=num_states, 
        action_size=num_actions, 
        n_envs=num_envs, 
        n_steps=num_steps, 
        gamma=0.99, 
        entropy_coef=0.01, 
        critic_coef=0.5, 
        lr=2.5e-4,
        epsilon=0.2,
        num_epochs=num_epochs,
        num_minibatches=num_minibatches
    )
    
    best_avg_reward = -np.inf 
    policy_save_path = "cart_pole_ppo.pt"

    for update in range(num_updates):

        obs_batch, action_batch, reward_batch, value_batch, done_batch = [], [], [], [], []
        log_probs_batch = []

        for step in range(num_steps):
            obs_tensor = torch.tensor(obs,dtype=torch.float32)
            
            with torch.no_grad():
                logits = agent.actor(obs_tensor)
                dist = torch.distributions.Categorical(logits=logits)
                action = dist.sample()
                log_prob = dist.log_prob(action)
                value = agent.critic(obs_tensor).squeeze(-1)

            next_obs, reward, truncated, terminated,_ = envs.step(action.numpy())
            done = np.logical_or(terminated, truncated)
            
            obs_batch.append(obs_tensor)
            action_batch.append(action)
            reward_batch.append(torch.tensor(reward,dtype=torch.float32))
            value_batch.append(value)
            done_batch.append(torch.tensor(done,dtype=torch.float32))
            log_probs_batch.append(log_prob) 
            
            obs = next_obs

        # Bootstrap the final value
        next_obs_tensor = torch.tensor(obs, dtype=torch.float32)
        with torch.no_grad():
            next_value = agent.critic(next_obs_tensor).squeeze(-1)

        agent.update(
            last_value=next_value,
            obs_batch=obs_batch,
            action_batch=torch.stack(action_batch),
            old_log_probs_batch=torch.stack(log_probs_batch),
            value_batch=torch.stack(value_batch),  
            rewards=torch.stack(reward_batch),     
            dones=torch.stack(done_batch)          
        )

        if (update + 1) % 10 == 0: # Log every 10 updates
            current_avg_reward = evaluate_agent(agent.actor, num_states, num_actions)
            print(f"Update {update+1}/{num_updates}")

            if current_avg_reward > best_avg_reward:
                best_avg_reward = current_avg_reward
                torch.save(agent.actor.state_dict(), policy_save_path)

    envs.close()
    print("Training complete.")

def test(num_episodes=5, render=True):
    """Tests the BEST saved policy."""
    
    env = gym.make("CartPole-v1", render_mode="human" if render else None)
    policy_save_path = "cart_pole_ppo.pt"

    num_states = env.observation_space.shape[0]
    num_actions = env.action_space.n
    
    actor_network = ActorNetwork(state_size=num_states,action_size=num_actions)
    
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
    train(num_updates=200, num_envs=8, num_steps=128, num_epochs=4, num_minibatches=4)
    test(num_episodes=4)