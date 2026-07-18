import pygame
import random
import sys , time , matplotlib.pyplot as pt
from agent.agent import Snake_Agent, torch

# Constants
CELL_SIZE = 20
GRID_WIDTH = 30
GRID_HEIGHT = 20
SCREEN_WIDTH = CELL_SIZE * GRID_WIDTH
SCREEN_HEIGHT = CELL_SIZE * GRID_HEIGHT
FPS_BASE = 120

# Colors
BLACK = (0, 0, 0)
WHITE = (200, 200, 200)
GREEN = (0, 200, 0)
RED = (200, 0, 0)
DARK_GREEN = (0, 150, 0)
GRAY = (50, 50, 50)

UP = (0, -1)
DOWN = (0, 1)
LEFT = (-1, 0)
RIGHT = (1, 0)

def produce_move(actions: list) -> tuple:
    MOVES = [UP, DOWN, LEFT, RIGHT]
    for i, move in enumerate(actions):
        if move == 1:
            return MOVES[i]

pt.ion()

def draw_graph(loss, scores, reward, games):
    game_played = [x+1 for x in range(games)]

    pt.clf()

    pt.plot(game_played , loss, color='#2ca02c', marker='o', linewidth=2.5, label='Loss' )
    pt.plot(game_played , scores , color="#432ca0", marker='o', linewidth=2.5, label='Scores' )
    pt.plot(game_played , reward , color="#432ca0", marker='o', linewidth=2.5, label='reward' )
    pt.title("Game Outputs")
    
    pt.legend()
    pt.show()
    pt.pause(.1)
    

"""
 state: [food_up, food_down, food_left, food_right,
         wall_up, wall_down, wall_left, wall_right,
         body_up, body_down, body_left, body_right,
         dir_up, dir_down, dir_left, dir_right]  (16 dims)
"""


class Snake:
    def __init__(self):
        start_x = GRID_WIDTH // 2
        start_y = GRID_HEIGHT // 2
        self.body = [(start_x, start_y)]
        self.direction = RIGHT
        self.next_direction = RIGHT
        self.grow_flag = False 
        self.position = (start_x, start_y) 
        self.reward = 0    

    def set_direction(self, direction):
        if (direction[0] + self.direction[0], direction[1] + self.direction[1]) != (0, 0):
            self.next_direction = direction
            self.reward = 0

    def move(self):
        self.direction = self.next_direction
        head = self.body[0]
        new_head = (head[0] + self.direction[0], head[1] + self.direction[1])
        self.body.insert(0, new_head)
        if not self.grow_flag:
            self.body.pop()
        else:
            self.grow_flag = False

        return self.reward

    def grow(self):
        self.grow_flag = True

    def check_wall_collision(self):
        x, y = self.body[0]
        collided = x < 0 or x >= GRID_WIDTH or y < 0 or y >= GRID_HEIGHT
        self.reward -= 5 if collided else 0
        return collided

    def check_self_collision(self):
        collided = self.body[0] in self.body[1:]
        self.reward -= 5 if collided else 0
        return collided

    def occupies(self, position):
        eaten = position in self.body
        self.reward += 0 if eaten else 0
        return eaten
    
    def update_snake_position(self):
        self.position = self.body[0]
    


class Food:
    def __init__(self, snake):
        self.position = (0, 0)
        self.respawn(snake)

    def respawn(self, snake):
        while True:
            pos = (random.randint(0, GRID_WIDTH - 1), random.randint(0, GRID_HEIGHT - 1))
            if not snake.occupies(pos):
                self.position = pos
                break 

def danger_in_direction(snake: Snake, dx: int, dy: int) -> int:
    head_x, head_y = snake.body[0]
    check = (head_x + dx, head_y + dy)
    if check in snake.body[1:]:
        return 1
    if check[0] < 0 or check[0] >= GRID_WIDTH or check[1] < 0 or check[1] >= GRID_HEIGHT:
        return 1
    return 0

def Snake_state(snake: Snake, fruit: Food, wall: tuple) -> list:
    head_x, head_y = snake.position
    food_x, food_y = fruit.position
    dim_x, dim_y   = wall

    left_wall, right_wall = 0, dim_x - 1
    top_wall, bottom_wall = 0, dim_y - 1

    food_up    = int(food_y < head_y)
    food_down  = int(food_y > head_y)
    food_left  = int(food_x < head_x)
    food_right = int(food_x > head_x)

    wall_up    = int(head_y == top_wall)
    wall_down  = int(head_y == bottom_wall)
    wall_left  = int(head_x == left_wall)
    wall_right = int(head_x == right_wall)

    body_up    = danger_in_direction(snake, 0, -1)
    body_down  = danger_in_direction(snake, 0, 1)
    body_left  = danger_in_direction(snake, -1, 0)
    body_right = danger_in_direction(snake, 1, 0)

    dir_up = int(snake.direction == UP)
    dir_down = int(snake.direction == DOWN)
    dir_left = int(snake.direction == LEFT)
    dir_right = int(snake.direction == RIGHT)

    return [
        dir_up, dir_down, dir_left, dir_right,
        food_up, food_down, food_left, food_right,
        wall_up, wall_down, wall_left, wall_right,
        body_up, body_down, body_left, body_right,
    ]



def draw_grid(screen):
    for x in range(0, SCREEN_WIDTH, CELL_SIZE):
        pygame.draw.line(screen, GRAY, (x, 0), (x, SCREEN_HEIGHT))
    for y in range(0, SCREEN_HEIGHT, CELL_SIZE):
        pygame.draw.line(screen, GRAY, (0, y), (SCREEN_WIDTH, y))


def draw_snake(screen, snake):
    for i, segment in enumerate(snake.body):
        rect = pygame.Rect(segment[0] * CELL_SIZE, segment[1] * CELL_SIZE, CELL_SIZE, CELL_SIZE)
        color = GREEN if i == 0 else DARK_GREEN
        pygame.draw.rect(screen, color, rect)
        pygame.draw.rect(screen, BLACK, rect, 1)


def draw_food(screen, food):
    center = (food.position[0] * CELL_SIZE + CELL_SIZE // 2, food.position[1] * CELL_SIZE + CELL_SIZE // 2)
    pygame.draw.circle(screen, RED, center, CELL_SIZE // 2 - 2)


def draw_score(screen, score):
    font = pygame.font.SysFont("Arial", 24)
    text = font.render(f"Score: {score}", True, WHITE)
    screen.blit(text, (10, 10))


def game_over_screen(screen, score):
    font_large = pygame.font.SysFont("Arial", 48)
    font_small = pygame.font.SysFont("Arial", 24)

    game_over_text = font_large.render("GAME OVER", True, RED)
    score_text = font_small.render(f"Score: {score}", True, WHITE)
    restart_text = font_small.render("Press R to Restart or Q to Quit", True, WHITE)

    screen.blit(game_over_text, (SCREEN_WIDTH // 2 - game_over_text.get_width() // 2, SCREEN_HEIGHT // 2 - 60))
    screen.blit(score_text, (SCREEN_WIDTH // 2 - score_text.get_width() // 2, SCREEN_HEIGHT // 2))
    screen.blit(restart_text, (SCREEN_WIDTH // 2 - restart_text.get_width() // 2, SCREEN_HEIGHT // 2 + 40))
    pygame.display.flip()

    time.sleep(.5)

# read previous loss

def main():
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    pygame.display.set_caption("Snake")
    clock = pygame.time.Clock()

    snake = Snake()
    food = Food(snake)

    scores = []
    loss = []
    _reward = []
    epochs = 0

    current_score = 0
    high_score = 0

    try:
        with open("best_score.txt",'r') as file:
            high_score = int(file.read().strip())
    except Exception as T:
        print("no file found")

    Agent = Snake_Agent(
            output_size=4, input_size=16, hidden_layer= 128,
            gamma=0.89, epsilon= 1.0 , dropout=0.1, batch_size=128,
            lr=0.001
        )
    
    Agent_Memory = Agent.memory
    
    
    Agent.load_model()
    fps = FPS_BASE

    while True:
        snake.update_snake_position()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
        
        state = Snake_state(snake, food, (GRID_WIDTH, GRID_HEIGHT))
        state_tensor = torch.tensor(state, dtype=torch.float32)
        
        action_idx, moves = Agent.predict_next_move(state_tensor)
        snake.set_direction(produce_move(moves))
        snake.move()

        is_dead = snake.check_wall_collision() or snake.check_self_collision()
        ate_food = not is_dead and snake.body[0] == food.position

        # Reward calculation
        reward = 0
        if ate_food:
            reward += 10
        elif is_dead:
            reward -= 10
        else:
            reward -= 0.05  # small step penalty for efficiency

        # Apply game events BEFORE computing next_state
        if ate_food:
            snake.grow()
            current_score += 1
            food.respawn(snake)
            if current_score % 5 == 0:
                fps += 1

        next_state = Snake_state(snake, food, (GRID_WIDTH, GRID_HEIGHT))
        Agent_Memory.add_memory(state, action_idx, next_state, reward, int(is_dead))
        # Agent.train_short_mem((state, action_idx, next_state, reward, int(is_dead)))

        if is_dead:
            if current_score > high_score:
                high_score = current_score
                Agent.save_model()
                with open("best_score.txt", "w") as file:
                    file.write(str(high_score))
            
            game_over_screen(screen, current_score)
            snake = Snake()
            food = Food(snake)
            fps = FPS_BASE

            epochs += 1
            scores.append(current_score)
            loss.append(Agent.train_step())
            _reward.append(reward)

            draw_graph(loss,scores,_reward, epochs)
            
            current_score = 0
            continue
        
        screen.fill(BLACK)
        draw_grid(screen)
        draw_snake(screen, snake)
        draw_food(screen, food)
        draw_score(screen, current_score)
        pygame.display.set_caption(f"Snake — Score: {current_score}")
        pygame.display.flip()
        clock.tick(fps)


if __name__ == "__main__":
    main()
