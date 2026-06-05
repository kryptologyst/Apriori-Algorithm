import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional
from loguru import logger


class AprioriVisualizer:
    @staticmethod
    def plot_itemsets(frequent_itemsets, save_path=None):
        sizes = [len(k) for k in frequent_itemsets]
        supports = list(frequent_itemsets.values())
        plt.figure(figsize=(8, 5))
        plt.bar(range(len(sizes)), supports, color=["steelblue", "crimson", "seagreen", "orange"][:len(sizes)])
        plt.xlabel("Itemset Index"); plt.ylabel("Support")
        plt.title("Frequent Itemsets — Support Values")
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
