import torch
import numpy as np

import torch.nn as nn
import torch.optim as optim

# Advanced RL: Proximal Policy Optimization (PPO) with Role-based Prompt Enhancement

class RoleBasedPromptEnhancer:
    def __init__(self, roles):
        self.roles = roles

    def enhance(self, prompt, role):
        if role in self.roles:
            return f"[{role.upper()}] {self.roles[role]}: {prompt}"
        return prompt

class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(ActorCritic, self).__init__()
        self.actor = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
            nn.Softmax(dim=-1)
        )
        self.critic = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, state):
        action_probs = self.actor(state)
        state_value = self.critic(state)
        return action_probs, state_value

class PPOAgent:
    def __init__(self, state_dim, action_dim, lr=3e-4, gamma=0.99, eps_clip=0.2):
        self.model = ActorCritic(state_dim, action_dim)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.gamma = gamma
        self.eps_clip = eps_clip

    def select_action(self, state):
        state = torch.FloatTensor(state)
        action_probs, _ = self.model(state)
        action = np.random.choice(len(action_probs.detach().numpy()), p=action_probs.detach().numpy())
        return action, action_probs[action]

    def compute_advantage(self, rewards, values, next_value, dones):
        advantage = []
        gae = 0
        for i in reversed(range(len(rewards))):
            delta = rewards[i] + self.gamma * next_value * (1 - dones[i]) - values[i]
            gae = delta + self.gamma * 0.95 * (1 - dones[i]) * gae
            advantage.insert(0, gae)
            next_value = values[i]
        return advantage

    def update(self, states, actions, old_probs, rewards, dones):
        states = torch.FloatTensor(states)
        actions = torch.LongTensor(actions)
        old_probs = torch.FloatTensor(old_probs)
        rewards = torch.FloatTensor(rewards)
        dones = torch.FloatTensor(dones)

        _, values = self.model(states)
        values = values.squeeze().detach().numpy()
        next_value = 0
        advantages = self.compute_advantage(rewards.numpy(), values, next_value, dones.numpy())
        advantages = torch.FloatTensor(advantages)

        for _ in range(4):  # PPO epochs
            action_probs, state_values = self.model(states)
            dist = action_probs.gather(1, actions.unsqueeze(1)).squeeze()
            ratios = dist / old_probs
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
            actor_loss = -torch.min(surr1, surr2).mean()
            critic_loss = nn.MSELoss()(state_values.squeeze(), rewards)
            loss = actor_loss + 0.5 * critic_loss

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

# Example usage
if __name__ == "__main__":
    roles = {
        "admin": "You have full access to system controls.",
        "user": "You can interact with the system.",
        "guest": "Limited access granted."
    }
    enhancer = RoleBasedPromptEnhancer(roles)
    prompt = "Access the dashboard."
    role = "admin"
    enhanced_prompt = enhancer.enhance(prompt, role)
    print("Enhanced Prompt:", enhanced_prompt)

    # Dummy RL environment interaction
    state_dim = 4
    action_dim = 2
    agent = PPOAgent(state_dim, action_dim)
    state = np.random.rand(state_dim)
    action, prob = agent.select_action(state)
    print(f"Selected action: {action}, Probability: {prob.item():.4f}")