import numpy as np
from itertools import combinations
from loguru import logger


class Apriori:
    def __init__(self, min_support: float = 0.3):
        self.min_support = min_support
        self.frequent_itemsets_: dict = {}

    def fit(self, transactions: list) -> "Apriori":
        n = len(transactions)
        items = sorted(set(item for t in transactions for item in t))
        freq1 = {}
        for item in items:
            support = sum(1 for t in transactions if item in t) / n
            if support >= self.min_support:
                freq1[frozenset([item])] = support
        self.frequent_itemsets_ = freq1
        k = 2
        current = freq1
        while current:
            candidates = {}
            itemsets = list(current.keys())
            for i in range(len(itemsets)):
                for j in range(i + 1, len(itemsets)):
                    candidate = itemsets[i] | itemsets[j]
                    if len(candidate) == k:
                        support = sum(1 for t in transactions if candidate.issubset(t)) / n
                        if support >= self.min_support:
                            candidates[candidate] = support
            if candidates:
                self.frequent_itemsets_.update(candidates)
            current = candidates
            k += 1
        logger.info(f"Apriori: {len(self.frequent_itemsets_)} frequent itemsets")
        return self

    def get_sample_transactions(self):
        return [
            ["bread", "milk", "eggs"],
            ["bread", "diapers", "beer"],
            ["milk", "diapers", "beer", "cola"],
            ["bread", "milk", "diapers", "beer"],
            ["bread", "milk", "diapers", "cola"],
        ]
