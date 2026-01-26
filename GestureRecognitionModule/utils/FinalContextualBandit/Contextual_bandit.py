import os

from MSenv import MS_env, retrieve_dataset_pd
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
import torch
from basic_buffer import BasicBuffer
import time
import gym
import sys
from datetime import datetime
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score



class DQN(nn.Module):

    def __init__(self, input_dim, output_dim):
        super(DQN, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

        self.fc = nn.Sequential(
            nn.Linear(self.input_dim, self.input_dim * 2),
            #nn.Dropout(0.2),
            nn.ReLU(),
            nn.Linear(self.input_dim * 2, self.input_dim * 4),
            #nn.Dropout(0.2),
            nn.ReLU(),
            nn.Linear(self.input_dim * 4, self.input_dim * 2),
            #nn.Dropout(0.2),
            #nn.ReLU(),
            nn.Linear(self.input_dim * 2, self.output_dim)
        )

    def forward(self, state):
        qvals = self.fc(state)
        return qvals



class DQNAgent:

    def __init__(self, env, learning_rate=3e-4, gamma=0.99, buffer_size=10000,tau=0.005):
        self.env = env
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.replay_buffer = BasicBuffer(max_size=buffer_size)
        self.tau = tau
        #If CUDA available select it, else CPU mode
        #self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")



        #Model that chose the actions
        self.model = DQN(126, env.action_space.n).to(self.device)
        #Target that evaluate the actions

        self.optimizer = torch.optim.Adam(self.model.parameters())


    def get_action(self, context, eps=0.20, forced_action=None,Prob=False):
        context = torch.FloatTensor(context).float().unsqueeze(0).to(self.device)
        real_action_prob=0

        #GUIDED PROB ACTION
        if forced_action is not None and Prob:
            real_action_prob=0.5

        #GUIDED FULL
        elif forced_action is not None and Prob==False:
            real_action_prob=2

        qvals = self.model.forward(context)
        action = np.argmax(qvals.cpu().detach().numpy())
        random_value = np.random.rand()
        if random_value < eps and real_action_prob != 2:

            return self.env.action_space.sample()
        elif random_value < real_action_prob:
            return forced_action
        return action




    def compute_loss(self, batch):
        contexts, actions, rewards, dones = batch
        contexts = torch.FloatTensor(contexts).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)

        # reshape as column vectors
        actions = actions.view(-1)
        rewards = rewards.view(-1, 1)
        dones = dones.view(-1, 1)

        # Compute current Q values
        curr_Q = self.model(contexts).gather(1, actions.view(-1, 1))

        #IF USING TARGET
        #next_Q = self.target_model(next_states)
        #max_next_Q = torch.max(next_Q, dim=1, keepdim=True)[0]
        #expected_Q = rewards + (1 - dones) * self.gamma * max_next_Q






        expected_Q = rewards
        # Compute the MSE loss
        loss = F.mse_loss(curr_Q, expected_Q.detach())

        return loss

    def update(self, batch_size):
        batch = self.replay_buffer.sample(batch_size)
        loss = self.compute_loss(batch)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()


        #IF USING TARGET
        # target network update
        #for target_param, param in zip(self.target_model.parameters(), self.model.parameters()):
            #target_param.data.copy_(self.tau * param + (1 - self.tau) * target_param)



def plot_rewards_line(epoch_rewards):
    plt.figure(figsize=(10, 6))

    for epoch, rewards in enumerate(epoch_rewards):
        plt.plot(rewards, label=f'Epoca {epoch + 1}', marker='o')

    plt.title('Reward per Epoca')
    plt.xlabel('Epoca')
    plt.ylabel('Reward')
    plt.legend()
    plt.grid(True)
    plt.show()

def save_training_log_csv(df_log: pd.DataFrame, train_dataset_path: str, batchsize: int,addinfo):

    script_name = os.path.splitext(os.path.basename(sys.argv[0]))[0]
    train_dataset_name = os.path.splitext(os.path.basename(train_dataset_path))[0]
    additional_info = addinfo
    csv_filename = f"{additional_info}_{script_name}_batch{batchsize}.csv"
    df_log.to_csv(csv_filename, index=False)

    print(f"CSV salvato: {csv_filename}")


def validate(epoch,elapsed_time,dataset_test,agent):
    labels, features = retrieve_dataset_pd(dataset_test)
    trained_agent= agent
    trained_agent.model.eval()

    predicted_labels = []
    for feature, label in zip(features, labels):
        feature = torch.FloatTensor(feature).float().unsqueeze(0).to(trained_agent.device)
        predicted_qvals = trained_agent.model(feature)

        predicted_action = torch.argmax(predicted_qvals.cpu().detach()).item()

        #print(f"Predicted Action: {predicted_action}")

        predicted_labels.append(predicted_action)

    # Accuracy
    accuracy = accuracy_score(labels, predicted_labels)
    print(f'test Accuracy on epoc {epoch}: {accuracy}')

    log_data.append({
        "epoch": epoch + 1,
        "accuracy": accuracy,
        "time_sec": elapsed_time
    })


#retrieving features and labels
labels,features=retrieve_dataset_pd(
    r"/GestureRecognitionModule/utils/DQN_&_Double_DQN/MarcoSmilesRoccoPagliaruloTest/dataset_training_OLD.csv")
#creating env for MarcoSmiles
env = MS_env(features,labels)
agent= DQNAgent(env)

#set to len feature in oprder to make sure to check all the dataset for each position

episodes = len(features)
max_steps=10
epoch_rewards=[]
episode_rewards =[]
print("================================================")
print(r"""
          _____                   _____          
         /\    \                 /\    \         
        /::\____\               /::\    \        
       /::::|   |              /::::\    \       
      /:::::|   |             /::::::\    \      
     /::::::|   |            /:::/\:::\    \     
    /:::/|::|   |           /:::/__\:::\    \    
   /:::/ |::|   |           \:::\   \:::\    \   
  /:::/  |::|___|______   ___\:::\   \:::\    \  
 /:::/   |::::::::\    \ /\   \:::\   \:::\    \ 
/:::/    |:::::::::\____/::\   \:::\   \:::\____\
\::/    / ~~~~~/:::/    \:::\   \:::\   \::/    /
 \/____/      /:::/    / \:::\   \:::\   \/____/ 
             /:::/    /   \:::\   \:::\    \     
            /:::/    /     \:::\   \:::\____\    
           /:::/    /       \:::\  /:::/    /    
          /:::/    /         \:::\/:::/    /     
         /:::/    /           \::::::/    /      
        /:::/    /             \::::/    /       
        \::/    /               \::/    /        
         \/____/                 \/____/         
          
         /=============================\
        ||[Virtual Reality Integration]||
         \=============================/                                     
""")


print("""================================================
That is the training session Of MarcoSmiles Virtual Reality Integration
You are training a Deep Q Network in order to recognize hand positions
""")

print("Total features in the dataset ", episodes)

notes = np.unique(labels)
training_notes=""
for note in notes:
    training_notes+=str(note) + "|--|"
print("Notes in the dataset (labels)")
print(training_notes[:-4])
print("the training will start in ")
for i in range(5, 0, -1):
        sys.stdout.write(f"\r{i}...")
        sys.stdout.flush()
        time.sleep(1)


log_data=[]
def train(batch,epochs,guided,prob):
    agent = DQNAgent(env)
    dataset_test_path= r"/GestureRecognitionModule/utils/DQN_&_Double_DQN/MarcoSmilesRoccoPagliaruloTest/dataset_test_OLD.csv"

    start_time=time.time()
    elapsed_training_time = 0
    addinfo=""
    for e in range(epochs):
        epoch_train_start = time.time()  # inizio training
        for episode in range(episodes):
            context = env.reset()
            episode_reward = 0


            for step in range(max_steps):
                if(guided):
                    action = agent.get_action(context,forced_action=env.get_correct_action())
                    addinfo="FULL_GUIDED"
                else:
                    action = agent.get_action(context)
                    addinfo = "CLASSIC"
                if (guided) and prob:
                    action = agent.get_action(context, forced_action=env.get_correct_action(),Prob=True)
                    addinfo = "PROB_GUIDED"

                reward, done = env.step(action)

                agent.replay_buffer.push(context, action, reward, done)
                episode_reward += reward


                if len(agent.replay_buffer) > batch:
                    agent.update(batch)

                if done or step == max_steps - 1:
                    episode_rewards.append(episode_reward)
                    #print("Episode " + str(episode) + ": " + str(episode_reward))
                    #print("reward "+ str(episode_reward))
                    break


            #print("DONE")
            #print(f"EPOCHS {e+1}/{epochs}   Episode: {episode + 1}, Total Reward: {episode_reward}")

        epoch_train_end = time.time()

        # Aggiorna il tempo cumulativo effettivo di training
        elapsed_training_time += epoch_train_end - epoch_train_start


        validate(agent=agent,epoch=e,elapsed_time=elapsed_training_time,dataset_test=dataset_test_path)
        #print(episode_rewards)
        epoch_rewards.append(episode_rewards)

    print(log_data)
    df_log = pd.DataFrame(log_data)
    print(df_log)
    save_training_log_csv(df_log,dataset_test_path,batch,addinfo)

    #print(epoch_rewards)
    #plot_rewards_line(epoch_rewards)

    todaydate=datetime.now()
    date_format = "%Y_%m_%d_%H_%M_%S"
    model_name="agent_e"+str(epochs)+"_"+todaydate.strftime(date_format)

    model_name="HGMSD_24_"+str(epochs)+"ep_DQN"
    #Saving model and optimizer
    torch.save(agent.model.state_dict(), model_name+'_model.pth')
    torch.save(agent.optimizer.state_dict(), model_name+'_optimizer.pth')
    # Test dell'agente addestrato
    #state = env.reset()
    #total_reward = 0


    env.close()


batchs=[64,128,256]
for bs in batchs:
    #CLASSIC
    log_data = []
    train(bs,20,False,False)
for bs in batchs:
    #PROB GUIDED
    log_data = []
    train(bs,20,True,True)
for bs in batchs:
    #Full GUided
    log_data = []
    train(bs,20,True,False)

