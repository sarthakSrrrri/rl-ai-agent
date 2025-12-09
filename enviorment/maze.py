import os
import pygame
import sys
import time

CELL_SIZE = 40  # Increased for better visuals
GRID_WIDTH = 20  # Wider maze for better display
GRID_HEIGHT = 15
WINDOW_WIDTH = CELL_SIZE * GRID_WIDTH
WINDOW_HEIGHT = CELL_SIZE * GRID_HEIGHT + 100  # Extra space for status bar (increased)

WALL = 1
FREE = 0
GOAL = 2

WALL_COLOR = (30, 30, 60)
FREE_COLOR = (255, 255, 255)  # Pure white for free space
GOAL_COLOR = (0, 200, 0)
GOAL_BORDER_COLOR = (255, 215, 0)
AGENT_COLOR = (255, 50, 50)
GRID_LINE_COLOR = (180, 180, 180)
STATUS_BAR_COLOR = (40, 40, 40)
STATUS_TEXT_COLOR = (255, 255, 255)

ANIMATION_INTERVAL = 30  # ms between animation frames (very fast)

class MazeEnv:
    def __init__(self, fullscreen=False):
        pygame.init()
        self.fullscreen = fullscreen
        flags = pygame.FULLSCREEN if fullscreen else 0
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT), flags)
        pygame.display.set_caption("RL Maze - Enhanced UI")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("consolas", 24)

        # More complex maze layout (20x15)
        self.maze = [
            [0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0],
            [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
            [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0],
            [1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1],
            [0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0],
            [0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 0],
            [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0],
            [1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1],
            [0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0],
            [0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 0],
            [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0],
            [1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1],
            [0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0],
            [0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 0],
            [0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 2, 0, 1, 0, 0, 0, 0],
        ]

        self.agent_pos = [0, 0]  # Learning agent
        self.agent2_pos = [0, 0] # Random agent
        self.agent_frames = []
        self.agent2_frames = []
        frame_folder = "assets/frames1"
        for filename in sorted(os.listdir(frame_folder)):
            if filename.endswith(".png"):
                path = os.path.join(frame_folder, filename)
                img = pygame.image.load(path).convert_alpha()
                img = pygame.transform.scale(img, (CELL_SIZE, CELL_SIZE))
                self.agent_frames.append(img)
        # For agent2, tint the frames blue for distinction
        for filename in sorted(os.listdir(frame_folder)):
            if filename.endswith(".png"):
                path = os.path.join(frame_folder, filename)
                img = pygame.image.load(path).convert_alpha()
                img = pygame.transform.scale(img, (CELL_SIZE, CELL_SIZE))
                # Tint blue
                blue_img = img.copy()
                blue_img.fill((50, 100, 255, 120), special_flags=pygame.BLEND_RGBA_MULT)
                self.agent2_frames.append(blue_img)

        wall_tile_path = os.path.join("assets", "Tiles", "tile_0065.png")
        self.wall_tile = pygame.image.load(wall_tile_path).convert_alpha()
        self.wall_tile = pygame.transform.scale(self.wall_tile, (CELL_SIZE, CELL_SIZE))

        self.current_frame = 0
        self.current_frame2 = 0
        self.last_anim_time = pygame.time.get_ticks()
        self.steps = 0
        self.steps2 = 0
        self.total_reward = 0
        self.total_reward2 = 0
        self.agent_path = []
        self.agent2_path = []

    def reset(self):
        self.agent_pos = [0, 0]
        self.agent2_pos = [0, 0]
        self.steps = 0
        self.steps2 = 0
        self.total_reward = 0
        self.total_reward2 = 0
        self.agent_path = [tuple(self.agent_pos)]
        self.agent2_path = [tuple(self.agent2_pos)]
        return self.agent_pos, self.agent2_pos

    def get_state(self):
        return tuple(self.agent_pos)
    def get_state2(self):
        return tuple(self.agent2_pos)

    def step(self, action, action2):
        # Learning agent
        moves = {
            0: (0, -1),  # Up
            1: (0, 1),   # Down
            2: (-1, 0),  # Left
            3: (1, 0)    # Right
        }
        move = moves.get(action, (0, 0))
        new_pos = [self.agent_pos[0] + move[0], self.agent_pos[1] + move[1]]
        if 0 <= new_pos[0] < GRID_WIDTH and 0 <= new_pos[1] < GRID_HEIGHT:
            if self.maze[new_pos[1]][new_pos[0]] != WALL:
                self.agent_pos = new_pos
        self.agent_path.append(tuple(self.agent_pos))
        cell = self.maze[self.agent_pos[1]][self.agent_pos[0]]
        done = cell == GOAL
        reward = 1 if done else -0.01
        self.steps += 1
        self.total_reward += reward

        # Random agent
        move2 = moves.get(action2, (0, 0))
        new_pos2 = [self.agent2_pos[0] + move2[0], self.agent2_pos[1] + move2[1]]
        if 0 <= new_pos2[0] < GRID_WIDTH and 0 <= new_pos2[1] < GRID_HEIGHT:
            if self.maze[new_pos2[1]][new_pos2[0]] != WALL:
                self.agent2_pos = new_pos2
        self.agent2_path.append(tuple(self.agent2_pos))
        cell2 = self.maze[self.agent2_pos[1]][self.agent2_pos[0]]
        done2 = cell2 == GOAL
        reward2 = 1 if done2 else -0.01
        self.steps2 += 1
        self.total_reward2 += reward2

        return self.agent_pos, reward, done, self.agent2_pos, reward2, done2

    def render(self, episode=None, epsilon=None, avg1=None, avg2=None, best1=None, best2=None):
        # Handle fullscreen toggle (F11)
        for event in pygame.event.get(pygame.KEYDOWN):
            if event.key == pygame.K_F11:
                self.fullscreen = not self.fullscreen
                if self.fullscreen:
                    self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.FULLSCREEN)
                else:
                    self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        self.screen.fill(FREE_COLOR)
        # Draw maze cells
        for y in range(GRID_HEIGHT):
            for x in range(GRID_WIDTH):
                rect = pygame.Rect(x * CELL_SIZE, y * CELL_SIZE, CELL_SIZE, CELL_SIZE)
                if self.maze[y][x] == WALL:
                    self.screen.blit(self.wall_tile, rect)
                elif self.maze[y][x] == GOAL:
                    pygame.draw.rect(self.screen, GOAL_COLOR, rect)
                    pygame.draw.rect(self.screen, GOAL_BORDER_COLOR, rect, 4)
        # Draw agent path trails (before agents)
        trail_surf = pygame.Surface((CELL_SIZE, CELL_SIZE), pygame.SRCALPHA)
        # Learning agent trail
        for pos in self.agent_path:
            trail_surf.fill((255, 50, 50, 60))
            self.screen.blit(trail_surf, (pos[0]*CELL_SIZE, pos[1]*CELL_SIZE))
        # Random agent trail
        for pos in self.agent2_path:
            trail_surf.fill((50, 100, 255, 60))
            self.screen.blit(trail_surf, (pos[0]*CELL_SIZE, pos[1]*CELL_SIZE))
        # Draw grid lines
        for x in range(GRID_WIDTH + 1):
            pygame.draw.line(self.screen, GRID_LINE_COLOR, (x * CELL_SIZE, 0), (x * CELL_SIZE, GRID_HEIGHT * CELL_SIZE), 1)
        for y in range(GRID_HEIGHT + 1):
            pygame.draw.line(self.screen, GRID_LINE_COLOR, (0, y * CELL_SIZE), (GRID_WIDTH * CELL_SIZE, y * CELL_SIZE), 1)
        # Animate agents
        now = pygame.time.get_ticks()
        if now - self.last_anim_time > ANIMATION_INTERVAL:
            self.current_frame = (self.current_frame + 1) % len(self.agent_frames)
            self.current_frame2 = (self.current_frame2 + 1) % len(self.agent2_frames)
            self.last_anim_time = now
        agent_image = self.agent_frames[self.current_frame]
        agent2_image = self.agent2_frames[self.current_frame2]
        agent_x = self.agent_pos[0] * CELL_SIZE
        agent_y = self.agent_pos[1] * CELL_SIZE
        agent2_x = self.agent2_pos[0] * CELL_SIZE
        agent2_y = self.agent2_pos[1] * CELL_SIZE
        # Draw agent 1 (learning)
        self.screen.blit(agent_image, (agent_x, agent_y))
        # Draw agent 2 (random)
        self.screen.blit(agent2_image, (agent2_x, agent2_y))
        # Draw agent labels above each agent
        label_font = pygame.font.SysFont("consolas", 16, bold=True)
        label1 = label_font.render("Learning Agent", True, (255, 50, 50))
        label2 = label_font.render("Random Agent", True, (50, 100, 255))
        self.screen.blit(label1, (agent_x, agent_y - 18))
        self.screen.blit(label2, (agent2_x, agent2_y - 18))
        # Draw status bar background (expanded)
        pygame.draw.rect(self.screen, STATUS_BAR_COLOR, (0, WINDOW_HEIGHT - 90, WINDOW_WIDTH, 90))
        # Draw episode and epsilon
        info_font = pygame.font.SysFont("consolas", 20, bold=True)
        if episode is not None:
            ep_text = info_font.render(f"Episode: {episode}", True, (255,255,255))
            self.screen.blit(ep_text, (10, WINDOW_HEIGHT - 85))
        if epsilon is not None:
            eps_text = info_font.render(f"Epsilon: {epsilon:.3f}", True, (255,255,255))
            self.screen.blit(eps_text, (200, WINDOW_HEIGHT - 85))
        # Draw per-agent stats
        stat_font = pygame.font.SysFont("consolas", 18)
        # Learning agent stats
        stat1 = f"Learning Agent: Steps: {self.steps}  Reward: {self.total_reward:.2f}"
        if avg1 is not None:
            stat1 += f"  Avg(100): {avg1:.2f}"
        if best1 is not None:
            stat1 += f"  Best: {best1:.2f}"
        stat1_text = stat_font.render(stat1, True, (255, 50, 50))
        self.screen.blit(stat1_text, (10, WINDOW_HEIGHT - 60))
        # Random agent stats
        stat2 = f"Random Agent: Steps: {self.steps2}  Reward: {self.total_reward2:.2f}"
        if avg2 is not None:
            stat2 += f"  Avg(100): {avg2:.2f}"
        if best2 is not None:
            stat2 += f"  Best: {best2:.2f}"
        stat2_text = stat_font.render(stat2, True, (50, 100, 255))
        self.screen.blit(stat2_text, (10, WINDOW_HEIGHT - 35))
        # Draw legend
        legend_font = pygame.font.SysFont("consolas", 16)
        pygame.draw.rect(self.screen, (255, 50, 50), (WINDOW_WIDTH - 180, WINDOW_HEIGHT - 80, 18, 18))
        pygame.draw.rect(self.screen, (50, 100, 255), (WINDOW_WIDTH - 180, WINDOW_HEIGHT - 55, 18, 18))
        legend1 = legend_font.render("Learning Agent", True, (255,255,255))
        legend2 = legend_font.render("Random Agent", True, (255,255,255))
        self.screen.blit(legend1, (WINDOW_WIDTH - 155, WINDOW_HEIGHT - 80))
        self.screen.blit(legend2, (WINDOW_WIDTH - 155, WINDOW_HEIGHT - 55))
        pygame.display.flip()
        self.clock.tick(60)
