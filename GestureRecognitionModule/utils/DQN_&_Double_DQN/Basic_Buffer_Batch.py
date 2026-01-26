import random
import numpy as np
from collections import deque

class SumTree:
    write = 0

    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = numpy.zeros( 2*capacity - 1 )
        self.data = numpy.zeros( capacity, dtype=object )

    def _propagate(self, idx, change):
        parent = (idx - 1) // 2

        self.tree[parent] += change

        if parent != 0:
            self._propagate(parent, change)

    def _retrieve(self, idx, s):
        left = 2 * idx + 1
        right = left + 1

        if left >= len(self.tree):
            return idx

        if s <= self.tree[left]:
            return self._retrieve(left, s)
        else:
            return self._retrieve(right, s-self.tree[left])

    def total(self):
        return self.tree[0]

    def add(self, p, data):
        idx = self.write + self.capacity - 1

        self.data[self.write] = data
        self.update(idx, p)

        self.write += 1
        if self.write >= self.capacity:
            self.write = 0

    def update(self, idx, p):
        change = p - self.tree[idx]

        self.tree[idx] = p
        self._propagate(idx, change)

    def get(self, s):
        idx = self._retrieve(0, s)
        dataIdx = idx - self.capacity + 1

        return (idx, self.tree[idx], self.data[dataIdx])



class BasicBuffer:

    def __init__(self, max_size):
        self.max_size = max_size
        self.buffer = deque(maxlen=max_size)

    def push(self, state, label):
        """Aggiunge un'esperienza (stato, etichetta) al buffer."""
        experience = (state, label)
        self.buffer.append(experience)

    def sample(self, batch_size):
        """Campiona un batch di esperienze (stati, etichette)."""
        state_batch = []
        label_batch = []

        # Assicurati di non campionare più di quanto disponibile
        actual_batch_size = min(batch_size, len(self.buffer))
        batch = random.sample(self.buffer, actual_batch_size)

        for experience in batch:
            state, label = experience
            state_batch.append(state)
            label_batch.append(label)

        return (state_batch, label_batch)

    def empty(self):
        """Svuota il buffer."""
        self.buffer.clear()

    def __len__(self):
        return len(self.buffer)