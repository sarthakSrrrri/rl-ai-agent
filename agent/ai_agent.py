import random 
import logging

q_table = {}

# Set up logger for agent
logger = logging.getLogger("ai_agent")
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
formatter = logging.Formatter('[%(asctime)s][%(levelname)s] %(message)s', datefmt='%H:%M:%S')
handler.setFormatter(formatter)
if not logger.hasHandlers():
    logger.addHandler(handler)

def choose_action(q_table, state, action_space, epsilon):
    if state not in q_table:
        q_table[state] = [0.0] * action_space
    if random.random() < epsilon:
        return random.randint(0, action_space - 1)
    return q_table[state].index(max(q_table[state]))

def update_q_table(q_table, state, action, reward, next_state, action_space, alpha, gamma):
    if state not in q_table:
        q_table[state] = [0.0] * action_space
    if next_state not in q_table:
        q_table[next_state] = [0.0] * action_space

    best_next_q = max(q_table[next_state])
    td_target = reward + gamma * best_next_q
    td_error = td_target - q_table[state][action]
    q_table[state][action] += alpha * td_error




def log_episode(episode, steps, total_reward, epsilon, rewards_window, best_reward, success_rate=None):
    avg_reward = sum(rewards_window) / len(rewards_window) if rewards_window else total_reward
    msg = (
        f"Episode: {episode:4d} | Steps: {steps:3d} | Reward: {total_reward:7.2f} | "
        f"Avg(100): {avg_reward:7.2f} | Epsilon: {epsilon:.3f} | Best: {best_reward:7.2f}"
    )
    if success_rate is not None:
        msg += f" | SuccessRate(100): {success_rate * 100:.1f}%"
    logger.info(msg)
