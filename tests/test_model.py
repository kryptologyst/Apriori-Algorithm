import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model import Apriori


class TestApriori:
    def test_fit(self):
        ap = Apriori(min_support=0.3)
        transactions = ap.get_sample_transactions()
        ap.fit(transactions)
        assert len(ap.frequent_itemsets_) > 0
