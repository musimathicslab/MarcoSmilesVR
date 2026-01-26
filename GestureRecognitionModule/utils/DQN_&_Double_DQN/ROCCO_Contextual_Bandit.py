import os

from MSenv import MS_env, retrieve_dataset_pd
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
import torch
from Basic_Buffer_Batch import BasicBuffer
import time
import gym
import sys
from datetime import datetime
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
import threading

# Parametri di training
TRAINING_PARAMS = {
    'batch_sizes': [64, 128, 256],
    'max_epochs': 50,  # Numero massimo epoche (ora è solo un limite superiore)
    'patience': 3,  # Epoche senza miglioramenti prima di fermarsi
    'min_delta': 0.01,  # Miglioramento minimo per considerare un progresso
    'max_steps': 10  # Passi per episodio
}


class DQN(nn.Module):

    def __init__(self, input_dim, output_dim):
        super(DQN, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

        self.fc = nn.Sequential(
            nn.Linear(self.input_dim, self.input_dim * 2),
            nn.Dropout(0.2),
            nn.ReLU(),
            nn.Linear(self.input_dim * 2, self.input_dim * 4),
            nn.Dropout(0.2),
            nn.ReLU(),
            nn.Linear(self.input_dim * 4, self.input_dim * 2),
            nn.Dropout(0.2),
            nn.ReLU(),
            nn.Linear(self.input_dim * 2, self.output_dim)
        )
        '''
        self.fc = nn.Sequential(
            nn.Linear(self.input_dim, 96),
            nn.ReLU(),
            nn.Linear(96, 192),
            nn.ReLU(),
            nn.Linear(192, 96),
            nn.ReLU(),
            nn.Linear(96, self.output_dim)
        )
        '''

    def forward(self, state):
        qvals = self.fc(state)
        return qvals


class DQNAgent:

    def __init__(self, env, learning_rate=1e-4, gamma=0.99, buffer_size=50000, tau=0.005):
        self.env = env
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.replay_buffer = BasicBuffer(max_size=buffer_size)
        self.tau = tau
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Il modello rimane lo stesso, è un classificatore!
        self.model = DQN(126, env.action_space.n).to(self.device)

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        # NUOVO: Usiamo la loss per la classificazione
        self.loss_fn = nn.CrossEntropyLoss()


    def update(self, batch_size):
        """NUOVO: Esegue un passo di addestramento da classificatore."""
        states, labels = self.replay_buffer.sample(batch_size)

        states = torch.from_numpy(np.array(states)).float().to(self.device)
        labels = torch.LongTensor(np.array(labels)).to(self.device)

        # Imposta il modello in modalità training
        self.model.train()

        # Calcola i logits (output del modello)
        logits = self.model(states)

        # Calcola la loss
        loss = self.loss_fn(logits, labels)

        # Backpropagation
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()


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


def save_training_log_csv(df_log: pd.DataFrame, train_dataset_path: str, batchsize: int, addinfo):
    # Ottieni il nome dello script Python corrente, senza estensione
    script_name = os.path.splitext(os.path.basename(sys.argv[0]))[0]

    # Ottieni il nome del dataset di training, senza estensione
    train_dataset_name = os.path.splitext(os.path.basename(train_dataset_path))[0]
    additional_info = addinfo
    # Costruisci il nome finale del CSV
    csv_filename = f"{additional_info}_{script_name}_batch{batchsize}.csv"

    # Salva il DataFrame in CSV
    df_log.to_csv(csv_filename, index=False)

    print(f"CSV salvato: {csv_filename}")


def validate(epoch, elapsed_time, dataset_test, agent):
    log_data = []
    labels, features = retrieve_dataset_pd(dataset_test)
    trained_agent = agent
    trained_agent.model.eval()

    correct = 0
    total = 0
    predicted_labels = []

    with torch.no_grad():
        for feature, label in zip(features, labels):
            # La feature è già un array numpy, non serve un'ulteriore conversione
            feature_tensor = torch.FloatTensor(feature).float().unsqueeze(0).to(trained_agent.device)
            predicted_qvals = trained_agent.model(feature_tensor)
            predicted_action = torch.argmax(predicted_qvals).item()
            predicted_labels.append(predicted_action)
            total += 1
            if predicted_action == label:
                correct += 1

    accuracy = correct / total if total > 0 else 0
    # Modifichiamo la stampa per essere più chiara nel contesto online
    print(f'Validation Accuracy: {accuracy:.4f} ({correct}/{total} correct)')

    log_data.append({
        "step": epoch,  # Rinominiamo epoch in step
        "accuracy": accuracy,
        "time_sec": elapsed_time,
        "correct": correct,
        "total": total
    })

    return accuracy


def incremental_train_loop(agent, epochs, batch_size, stop_event, checkpoint_path):
    """
    NUOVO: Loop di addestramento incrementale.
    Esegue un numero fisso di epoche e si ferma.
    Può essere interrotto esternamente tramite lo stop_event.
    """
    print("\nStarting incremental training...")
    dataset_test_path = r"dataset_test.csv"

    # Carica il checkpoint se esiste
    if checkpoint_path and os.path.exists(checkpoint_path):
        try:
            checkpoint = torch.load(checkpoint_path)
            agent.model.load_state_dict(checkpoint["model"])
            agent.optimizer.load_state_dict(checkpoint["optimizer"])
            print(f"Resumed training from checkpoint: {checkpoint_path}")
        except Exception as e:
            print(f"Could not load checkpoint {checkpoint_path}. Starting from scratch. Error: {e}")

    for epoch in range(epochs):
        if stop_event.is_set():
            print(f"Training stopped externally before epoch {epoch + 1}.")
            break

        num_samples = len(agent.replay_buffer)
        if num_samples < batch_size:
            print(f"Epoch {epoch + 1}/{epochs} skipped: not enough samples in buffer ({num_samples}/{batch_size}).")
            time.sleep(1)
            continue

        steps_per_epoch = num_samples // batch_size
        total_loss = 0.0

        print(f"--- Epoch {epoch + 1}/{epochs} ---")

        for step in range(steps_per_epoch):
            if stop_event.is_set():
                print(f"Training stopped externally during epoch {epoch + 1}.")
                break

            loss = agent.update(batch_size)
            total_loss += loss

        if stop_event.is_set():
            break

        avg_loss = total_loss / steps_per_epoch if steps_per_epoch > 0 else 0
        print(f"Epoch {epoch + 1} Average Loss: {avg_loss:.4f}")

        # Esegui validazione alla fine di ogni epoca
        if os.path.exists(dataset_test_path):
            validate(epoch=epoch + 1, elapsed_time=0, dataset_test=dataset_test_path, agent=agent)
        else:
            print("Test dataset not found. Skipping validation.")
        print("--------------------------")

    # Salva il modello alla fine del training (anche se interrotto)
    torch.save({
        "model": agent.model.state_dict(),
        "optimizer": agent.optimizer.state_dict(),
    }, checkpoint_path)

    if not stop_event.is_set():
        print(f"\nIncremental training finished. Model saved to {checkpoint_path}")
    else:
        print(f"\nTraining interrupted. Model state saved to {checkpoint_path}")


'''
def main():
    # This main function is now primarily for testing or standalone execution
    # The actual training will be triggered by the FastAPI endpoint
    print("Running Contextual_bandit.py in standalone mode.")
    labels, features = retrieve_dataset_pd(r"dataset_train.csv")
    env = MS_env(features, labels)

    # Example of how to call train function
    stop_event = threading.Event()
    train(
        batch=TRAINING_PARAMS["batch_sizes"][0],
        epochs=TRAINING_PARAMS["max_epochs"],
        guided=False,
        prob=False,
        stop_event=stop_event,
        checkpoint_path=None,
        env=env,
        labels=labels,
        features=features
    )


if __name__ == "__main__":
    main()

'''