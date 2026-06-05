from loguru import logger

def load_data():
    from .model import Apriori
    ap = Apriori()
    transactions = ap.get_sample_transactions()
    logger.info(f"Loaded {len(transactions)} transactions")
    return transactions
