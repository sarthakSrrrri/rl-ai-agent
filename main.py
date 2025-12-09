import pygame
import random
import time
import pickle
import os
from agent.ai_agent import choose_action, update_q_table, log_episode, q_table
from enviorment.maze import MazeEnv

EPISODES = 200
ACTION_SPACE = 4
ALPHA = 0.1
GAMMA = 0.99
EPSILON_START = 0.3  # Less random, more exploitation from start
EPSILON_END = 0.05
EPSILON_DECAY = 0.995

def main():
    # Load Q-table if it exists
    if os.path.exists("q_table.pkl"):
        with open("q_table.pkl", "rb") as f:
            q_table.update(pickle.load(f))
        print("Loaded existing Q-table from q_table.pkl")
    else:
        print("No existing Q-table found, starting fresh.")

    env = MazeEnv()
    epsilon = EPSILON_START
    rewards_window = []
    best_reward = float('-inf')
    prev_finish_time = None
    prev_finish_steps = None
    episode = 0

    # Success tracking
    success_window = []

    # For random agent stats
    random_rewards_window = []
    random_best_reward = float('-inf')
    random_total_reward = 0
    random_steps = 0
    random_done = False
    random_state = None

    # Start first random agent episode
    _, random_state = env.reset()
    random_done = False
    random_total_reward = 0
    random_steps = 0

    while episode < EPISODES:
        # Start new learning agent episode
        learning_state, _ = env.reset()
        learning_done = False
        total_reward1 = 0
        steps1 = 0
        start_time = time.time()

        while not learning_done:
            # Learning agent action
            action1 = choose_action(q_table, tuple(learning_state), ACTION_SPACE, epsilon)
            # Random agent action (if not done)
            if not random_done:
                action2 = random.randint(0, ACTION_SPACE - 1)
            else:
                action2 = 0
            next_state1, reward1, learning_done, next_state2, reward2, random_done = env.step(action1, action2)

            # Q-learning update for agent 1
            update_q_table(q_table, tuple(learning_state), action1, reward1, tuple(next_state1), ACTION_SPACE, ALPHA, GAMMA)
            total_reward1 += reward1
            steps1 += 1
            learning_state = next_state1
            random_state = next_state2
            if not random_done:
                random_total_reward += reward2
                random_steps += 1

            success_rate = sum(success_window) / len(success_window) if success_window else 0
            env.render(episode+1, epsilon,
                       sum(rewards_window)/len(rewards_window) if rewards_window else None,
                       sum(random_rewards_window)/len(random_rewards_window) if random_rewards_window else None,
                       best_reward, random_best_reward)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return

        # Learning agent finished episode
        finish_time = time.time() - start_time
        rewards_window.append(total_reward1)
        if len(rewards_window) > 100:
            rewards_window.pop(0)
        best_reward = max(best_reward, total_reward1)

        # ✅ Track success
        success = 1 if total_reward1 > 0 else 0
        success_window.append(success)
        if len(success_window) > 100:
            success_window.pop(0)
        success_rate = sum(success_window) / len(success_window)

        episode += 1
        log_episode(episode, steps1, total_reward1, epsilon, rewards_window, best_reward, success_rate)
        print("--------------------")
        print(f"[LearningAgent] Episode: {episode:4d} | Steps: {steps1:3d} | Time: {finish_time:.2f}s | Reward: {total_reward1:7.2f}")
        if prev_finish_time is not None and prev_finish_steps is not None:
            print(f"Previous: Steps: {prev_finish_steps:3d} | Time: {prev_finish_time:.2f}s")
        print("--------------------")
        prev_finish_time = finish_time
        prev_finish_steps = steps1

        # Decay epsilon
        epsilon = max(EPSILON_END, epsilon * EPSILON_DECAY)

        # Save Q-table after each episode
        with open("q_table.pkl", "wb") as f:
            pickle.dump(q_table, f)

        # If random agent finished, print its stats and reset
        if random_done:
            random_rewards_window.append(random_total_reward)
            if len(random_rewards_window) > 100:
                random_rewards_window.pop(0)
            random_best_reward = max(random_best_reward, random_total_reward)
            print("--------------------")
            print(f"[RandomAgent] Steps: {random_steps:3d} | Reward: {random_total_reward:7.2f}")
            print("--------------------")
            _, random_state = env.reset()
            random_done = False
            random_total_reward = 0
            random_steps = 0

    pygame.quit()

if __name__ == '__main__':
    main()
