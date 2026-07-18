from agent.neural_net import Snake_Net
import pathlib , torch, random
from collections import deque
from torch import nn

class Snake_Agent:
    def __init__(self,
                    output_size:int = 3, input_size: int = 8, hidden_layer:int = 32,
                    gamma: float = 0.89, epsilon: float = 0.99, dropout: float = 0.1,
                    batch_size: int = 64 , lr: float = 0.001
                 ):
        self.memory = Snake_memory(100_000)
        self.batch = batch_size
        self.gamma = gamma
        self.output_size = output_size

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else
            "mps" if torch.backends.mps.is_available() else "cpu"
        )

        self.active_memory = Snake_Net(input_size, output_size, hidden_layer, dropout).to(self.device)
        self.long_memory = Snake_Net(input_size, output_size, hidden_layer, dropout).to(self.device)
        self.transfer_long_memory()

        self.model_path = pathlib.Path(__file__).parent / "model"
        self.model_path.mkdir(parents=True ,exist_ok=True)
        self.model_name = "snake_model_v1.pt"

        self.epsilon = epsilon
        self.min_epsilon = 0.01
        self.epsilon_decay = 0.95

        self.loss_fn = nn.SmoothL1Loss()
        self.optimizer = torch.optim.Adam(self.active_memory.parameters(), lr = lr)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=500, gamma=0.5)
        self.train_step_count = 0
        self.target_update_interval = 1000

    def train_step(self, state_tup = None) -> float:
        if state_tup is None:
            if len(self.memory) < self.batch :
                return 0.0
            
            self.train_step_count += 1
            if self.train_step_count % self.target_update_interval == 0:
                print("knowledge transferred")
                self.transfer_long_memory()
            
            samples = self.memory.replay_buffer(self.batch)
            states, actions, next_states, rewards, done = zip(*samples)
            
            states = torch.tensor(states, dtype=torch.float32, device=self.device)
            actions = torch.tensor(actions, dtype=torch.long, device=self.device).unsqueeze(1)
            next_states = torch.tensor(next_states, dtype=torch.float32, device=self.device)
            rewards = torch.tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
            done = torch.tensor(done, dtype=torch.float32, device=self.device).unsqueeze(1)
        else:
            states, actions, next_states, rewards, done = state_tup
            
            states = torch.tensor([states], dtype=torch.float32, device=self.device)
            actions = torch.tensor([actions], dtype=torch.long, device=self.device).unsqueeze(0)
            next_states = torch.tensor([next_states], dtype=torch.float32, device=self.device)
            rewards = torch.tensor([rewards], dtype=torch.float32, device=self.device).unsqueeze(0)
            done = torch.tensor([done], dtype=torch.float32, device=self.device).unsqueeze(0)

        
        # put model in train mode
        self.active_memory.train()
        
        q_values = self.active_memory(states)
        current_q_values = q_values.gather(1, actions)

        with torch.no_grad():
            next_q_values = self.long_memory(next_states)
            next_actions = next_q_values.max(1, keepdim=True)[1]
            target_q_values = next_q_values.gather(1, next_actions)
            target_q = rewards + (self.gamma * target_q_values * (1 - done))

        loss = self.loss_fn(current_q_values, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.active_memory.parameters(), max_norm=1.0)
        self.optimizer.step()

        self.scheduler.step()

        if self.epsilon > self.min_epsilon:
            self.epsilon *= self.epsilon_decay

        return loss.item()
    
    def train_short_mem(self, sample):
        self.train_step(sample)
    
    def save_model(self):
        torch.save(self.active_memory.state_dict(), self.model_path / self.model_name)

    def load_model(self):
        try:
            self.active_memory.load_state_dict(
                torch.load(self.model_path/self.model_name)
            ) 
        except Exception as e:
            print(f"Model load error occurred, {e}")

    def transfer_long_memory(self):
        self.long_memory.load_state_dict(
            self.active_memory.state_dict()
        )
    
    # def train_short_memory():
        

    def predict_next_move(self, state: torch.Tensor, isTraining: bool = True) -> tuple:
        state = state.to(self.device)
        if isTraining and random.random() < self.epsilon:
            actions = [0] * self.output_size
            prediction = random.randint(0, self.output_size - 1)
            actions[prediction] = 1
            return (prediction, actions)

        self.active_memory.eval()
        with torch.no_grad():
            q_values = self.active_memory(state)
            prediction = torch.argmax(q_values).item()

        actions = [0] * self.output_size
        actions[prediction] = 1
        return (prediction, actions)

class Snake_memory:
    def __init__(self, capacity:int = 100_000):
        self.memory = deque(maxlen = capacity)
    
    def add_memory(self,state,action, next_state, reward, done):
        self.memory.append((state,action, next_state, reward , done))

    def replay_buffer(self, batch_size: int = 60) -> list:
        return random.sample(self.memory, batch_size)
    
    def __len__(self):
        return len(self.memory)

        