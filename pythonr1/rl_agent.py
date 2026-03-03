import numpy as np
import random
import time
import pygame
from collections import deque
import pandas as pd

# --- ΠΑΡΑΜΕΤΡΟΙ ΠΕΡΙΒΑΛΛΟΝΤΟΣ ---
GRID_SIZE = 9           # Μέγεθος πλέγματος (9x9)
MAX_MOVES = 31          # Μέγιστες κινήσεις ανά επεισόδιο
MOVE_COST = 0.01        # Κόστος ανά κίνηση (για βελτιστοποίηση διαδρομής)
OBSTACLE_COUNT = 4      # Αριθμός στατικών εμποδίων
EPISODES = 30000        # Συνολικά επεισόδια εκπαίδευσης

# Σύστημα Ανταμοιβών (Goals)
REWARDS = {'green': 0.8, 'blue': 0.6, 'yellow': 0.3, 'purple': 0.2}

# Χρωματική Παλέτα (RGB)
COLORS = {
    'white': (255, 255, 255), 'black': (0, 0, 0), 'grid': (200, 200, 200),
    'red': (220, 60, 50), 'green': (40, 170, 80), 'blue': (70, 120, 220),
    'yellow': (220, 190, 40), 'purple': (150, 70, 190)
}

class GoalEnv:
    """
    Περιβάλλον GridWorld προσομοίωσης.
    Διαχειρίζεται τη φυσική, τις συγκρούσεις και το σύστημα ανταμοιβών.
    """
    def __init__(self):
        self.width = GRID_SIZE
        self.height = GRID_SIZE
        self.action_space = [0, 1, 2, 3] # Κινήσεις: Πάνω, Δεξιά, Κάτω, Αριστερά
        self.cell_size = 60
        self.screen = None
        self.reset()

    def reset(self):
        """Επαναφορά του περιβάλλοντος για την αρχή νέου επεισοδίου."""
        self.time = 0
        self.total_reward = 0.0 # Real Score: Η "καθαρή" απόδοση για την αξιολόγηση της πτυχιακής
        
        # Τοποθέτηση Πράκτορα
        self.agent_pos = self._random_free_cell([])
        
        # Short-term Memory: Αποθηκεύει τις 4 τελευταίες θέσεις.
        # Χρησιμεύει για να τιμωρούμε τον πράκτορα αν κάνει κύκλους (Oscillation fix).
        self.path_history = deque(maxlen=4)
        self.path_history.append(self.agent_pos)

        # Τοποθέτηση Εμποδίων & Στόχων
        self.obstacles = []
        for _ in range(OBSTACLE_COUNT):
            self.obstacles.append(self._random_free_cell(self.obstacles + [self.agent_pos]))
        
        self.goals = {}
        used_pos = self.obstacles + [self.agent_pos]
        for color, value in REWARDS.items():
            pos = self._random_free_cell(used_pos)
            self.goals[color] = {'pos': pos, 'value': value}
            used_pos.append(pos)
        
        # Αρχικοποίηση Reward Shaping (απόσταση από τον βέλτιστο στόχο)
        self.current_target_pos = self._find_best_target()
        self.prev_dist = self._dist_to(self.current_target_pos)
        
        return self._get_state()

    def _random_free_cell(self, occupied):
        """Επιστρέφει μια τυχαία συντεταγμένη που δεν είναι κατειλημμένη."""
        while True:
            pos = (random.randint(0, GRID_SIZE-1), random.randint(0, GRID_SIZE-1))
            if pos not in occupied:
                if hasattr(self, 'goals'):
                    goal_positions = [g['pos'] for g in self.goals.values()]
                    if pos in goal_positions: continue
                return pos

    def _dist_to(self, target_pos):
        """Manhattan Distance heuristic."""
        if target_pos is None: return 0
        tx, ty = target_pos
        ax, ay = self.agent_pos
        return abs(tx - ax) + abs(ty - ay)

    def _find_best_target(self):
        """Επιλέγει δυναμικά τον στόχο με τον καλύτερο λόγο Αξίας/Απόστασης."""
        best_target = None
        max_score = -1
        for color, data in self.goals.items():
            gx, gy = data['pos']
            ax, ay = self.agent_pos
            dist = abs(gx - ax) + abs(gy - ay) + 1
            score = data['value'] / dist
            if score > max_score:
                max_score = score
                best_target = (gx, gy)
        return best_target

    def _get_state(self):
        """
        Κατασκευή του State Vector.
        Αντί για συντεταγμένες (x,y), δίνουμε σχετική απόσταση (dx, dy) 
        και τοπική αντίληψη εμποδίων. Αυτό μειώνει τον χώρο καταστάσεων.
        """
        best_target = self._find_best_target()
        if best_target:
            target_x, target_y = best_target
            agent_x, agent_y = self.agent_pos
            dx = target_x - agent_x
            dy = target_y - agent_y
        else:
            dx, dy = 0, 0

        # Αισθητήρες εμποδίων (Wall Sensors) στις 4 κατευθύνσεις
        walls = []
        x, y = self.agent_pos
        check_dirs = [(0, -1), (1, 0), (0, 1), (-1, 0)]
        for cx, cy in check_dirs:
            nx, ny = x + cx, y + cy
            if not (0 <= nx < GRID_SIZE and 0 <= ny < GRID_SIZE) or (nx, ny) in self.obstacles:
                walls.append(1) # Υπάρχει εμπόδιο
            else:
                walls.append(0) # Ελεύθερο

        return (dx, dy, tuple(walls))

    def step(self, action):
        """Εκτελεί μια κίνηση και επιστρέφει: Next State, Reward, Done."""
        self.time += 1
        
        # --- ΔΙΑΧΩΡΙΣΜΟΣ REWARD SIGNALS ---
        # 1. step_score: Η πραγματική βαθμολογία (για το Excel).
        # 2. step_training_reward: Η βαθμολογία "εκπαίδευσης" (για το Q-Table).
        
        step_score = -MOVE_COST
        step_training_reward = -MOVE_COST
        
        x, y = self.agent_pos
        hit_wall = False
        
        # Υπολογισμός νέας θέσης
        if action == 0: y -= 1
        elif action == 1: x += 1
        elif action == 2: y += 1
        elif action == 3: x -= 1
        
        new_pos = (x, y)
        
        # Έλεγχος ορίων και εμποδίων
        if 0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE and (x, y) not in self.obstacles:
            self.agent_pos = new_pos
        else:
            hit_wall = True
            new_pos = self.agent_pos # Αν χτυπήσει, μένει ακίνητος

        # Έλεγχος επίτευξης στόχου
        collected_color = None
        for color, data in self.goals.items():
            if self.agent_pos == data['pos']:
                # Ενημέρωση Σκορ Χρήστη (Αυστηρά: Value - Cost)
                step_score += data['value'] 
                
                # Ενημέρωση Εκπαίδευσης (Με τεχνητό Bonus)
                step_training_reward += data['value']
                step_training_reward += 1.0 # Extra κίνητρο ολοκλήρωσης
                
                collected_color = color
                break
        
        # Αποθήκευση στο Real Score
        self.total_reward += step_score 

        # --- ΕΠΕΞΕΡΓΑΣΙΑ TRAINING REWARD (Shaping) ---
        
        # Ποινή σύγκρουσης (Wall Penalty)
        if hit_wall:
            step_training_reward -= 0.2

        # Ποινή επανάληψης (Loop Penalty) - Αποτρέπει το "κόλλημα" μπρος-πίσω
        if not collected_color and new_pos in self.path_history:
            step_training_reward -= 0.5
        
        self.path_history.append(new_pos)

        # Reward Shaping: Επιβράβευση αν πλησιάζει, ποινή αν απομακρύνεται
        if self.current_target_pos is None:
             self.current_target_pos = self._find_best_target()
        
        curr_dist = self._dist_to(self.current_target_pos)
        shaping = (self.prev_dist - curr_dist) * 0.005
        step_training_reward += shaping 
        self.prev_dist = curr_dist

        # Respawn Logic (Μετακίνηση στόχου αν συλλέχθηκε)
        if collected_color:
            occupied = self.obstacles + [self.agent_pos] + [g['pos'] for g in self.goals.values()]
            self.goals[collected_color]['pos'] = self._random_free_cell(occupied)
            self.current_target_pos = self._find_best_target()
            self.prev_dist = self._dist_to(self.current_target_pos)
            self.path_history.clear()
            self.path_history.append(self.agent_pos)
        else:
            # Αν άλλαξε ο βέλτιστος στόχος λόγω κίνησης, ενημέρωσε το shaping
            new_best = self._find_best_target()
            if new_best != self.current_target_pos:
                self.current_target_pos = new_best
                self.prev_dist = self._dist_to(new_best)

        done = self.time >= MAX_MOVES
        return self._get_state(), step_training_reward, done

    def render(self):
        """Οπτικοποίηση με Pygame."""
        if self.screen is None:
            pygame.init()
            self.screen = pygame.display.set_mode((self.width * self.cell_size, self.height * self.cell_size + 50))
            pygame.display.set_caption("Optimized Q-Learning Demo")
        
        self.screen.fill(COLORS['white'])
        # Σχεδίαση Grid
        for x in range(0, self.width * self.cell_size, self.cell_size):
            for y in range(0, self.height * self.cell_size, self.cell_size):
                pygame.draw.rect(self.screen, COLORS['grid'], pygame.Rect(x, y, self.cell_size, self.cell_size), 1)
        # Σχεδίαση Εμποδίων
        for (ox, oy) in self.obstacles:
            pygame.draw.rect(self.screen, COLORS['black'], (ox*self.cell_size, oy*self.cell_size, self.cell_size, self.cell_size))
        # Σχεδίαση Στόχων
        for color, data in self.goals.items():
            gx, gy = data['pos']
            pygame.draw.circle(self.screen, COLORS[color], (gx*self.cell_size + 30, gy*self.cell_size + 30), 20)
        # Σχεδίαση Πράκτορα
        ax, ay = self.agent_pos
        pygame.draw.circle(self.screen, COLORS['red'], (ax*self.cell_size + 30, ay*self.cell_size + 30), 15)
        
        # Εμφάνιση Σκορ
        font = pygame.font.SysFont(None, 24)
        img = font.render(f'Moves: {self.time}/{MAX_MOVES} Real Score: {self.total_reward:.2f}', True, COLORS['black'])
        self.screen.blit(img, (10, self.height * self.cell_size + 10))
        pygame.display.flip()

class QLearningAgent:
    """
    Υλοποίηση Tabular Q-Learning.
    Διατηρεί έναν πίνακα Q(s, a) που ενημερώνεται μέσω της εξίσωσης Bellman.
    """
    def __init__(self, actions):
        self.q_table = {}
        self.actions = actions
        self.alpha = 0.2    # Learning Rate: Πόσο γρήγορα αποδεχόμαστε νέα γνώση
        self.gamma = 0.9    # Discount Factor: Πόσο σημαντικό είναι το μέλλον
        self.epsilon = 1.0  # Exploration Rate: Πιθανότητα τυχαίας κίνησης

    def get_q(self, state, action):
        return self.q_table.get((state, action), 0.0)

    def choose_action(self, state):
        """Epsilon-Greedy Strategy."""
        if random.random() < self.epsilon:
            return random.choice(self.actions) # Εξερεύνηση (Exploration)
        
        # Εκμετάλλευση (Exploitation): Διάλεξε την ενέργεια με το μέγιστο Q
        q_values = [self.get_q(state, a) for a in self.actions]
        max_q = max(q_values)
        best_actions = [i for i, q in enumerate(q_values) if q == max_q]
        return random.choice(best_actions)

    def learn(self, state, action, reward, next_state):
        """Ενημέρωση Q-Table βάσει Bellman Equation."""
        current_q = self.get_q(state, action)
        max_next_q = max([self.get_q(next_state, a) for a in self.actions])
        
        # Q(s,a) = Q(s,a) + alpha * [Reward + gamma * max(Q(s', a')) - Q(s,a)]
        new_q = current_q + self.alpha * (reward + self.gamma * max_next_q - current_q)
        self.q_table[(state, action)] = new_q

# --- ΚΥΡΙΑ ΕΚΤΕΛΕΣΗ (MAIN) ---

env = GoalEnv()
agent = QLearningAgent(env.action_space)

print(f"Starting training for {EPISODES} episodes...")
print("Training in progress (Graphics disabled for speed)...")
start_time = time.time()

score_history = [] 

for ep in range(EPISODES):
    state = env.reset()
    done = False
    
    # Μείωση του Epsilon (Decay) ώστε ο πράκτορας να σταματήσει να εξερευνά σταδιακά
    agent.epsilon = max(0.01, agent.epsilon * 0.9997)
    
    # Ενεργοποίηση γραφικών μόνο στα τελευταία 10 επεισόδια
    show_graphics = (ep >= EPISODES - 10)

    while not done:
        if show_graphics:
            env.render()
            time.sleep(0.1)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    quit()

        action = agent.choose_action(state)
        
        # ΒΗΜΑ 1: Το περιβάλλον επιστρέφει το TRAINING REWARD (για μάθηση)
        next_state, training_reward, done = env.step(action)
        
        # ΒΗΜΑ 2: Ο Agent μαθαίνει με βάση το Training Reward
        agent.learn(state, action, training_reward, next_state)
        state = next_state

    # ΒΗΜΑ 3: Αποθηκεύουμε το REAL SCORE (που είναι καθαρό) για στατιστικά
    score_history.append(env.total_reward)

    if (ep + 1) % 1000 == 0:
        print(f"Episode {ep+1}/{EPISODES} | Real Score: {env.total_reward:.2f} | Epsilon: {agent.epsilon:.3f}")

# --- ΕΞΑΓΩΓΗ ΔΕΔΟΜΕΝΩΝ (CSV) ---
df = pd.DataFrame({
    'Episode': range(1, EPISODES + 1),
    'Score': score_history
})

csv_filename = "training_results.csv"
df.to_csv(csv_filename, index=False)
print(f"\n✅ Training finished! Results saved to {csv_filename}")
print("Window remains open for 5 seconds...")
time.sleep(5)