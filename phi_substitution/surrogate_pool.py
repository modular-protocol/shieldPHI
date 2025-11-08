import os
import pandas as pd
import random


class SurrogatePool:
    def __init__(self, pool_files_dir):
        self.pool_files_dir = pool_files_dir
        self.pools = {}

    def load_pool(self, pool_name, filename):
        path = os.path.join(self.pool_files_dir, filename)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Surrogate pool file not found: {path}")

        if filename.endswith('.csv'):
            df = pd.read_csv(path)
            col = df.columns[0]
            self.pools[pool_name] = df[col].dropna().astype(str).tolist()
        else:
            with open(path, 'r', encoding='utf-8') as f:
                self.pools[pool_name] = [line.strip() for line in f if line.strip()]

    def get_random(self, pool_name):
        pool = self.pools.get(pool_name, [])
        if not pool:
            raise ValueError(f"Surrogate pool '{pool_name}' not loaded or empty.")
        return random.choice(pool)

