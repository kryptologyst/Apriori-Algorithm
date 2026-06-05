import typer
import sys
from loguru import logger

from .config import settings
from .data import load_data
from .model import Apriori
from .visualizer import AprioriVisualizer

app = typer.Typer(help="Apriori Algorithm CLI")
logger.remove()
logger.add(sys.stderr, level=settings.log_level)


@app.command()
def mine(min_support: float = typer.Option(0.3, help="Minimum support")):
    logger.info(f"Running Apriori (support>={min_support})...")
    transactions = load_data()
    ap = Apriori(min_support=min_support)
    ap.fit(transactions)
    for itemset, support in ap.frequent_itemsets_.items():
        logger.info(f"  {set(itemset)}: {support:.2f}")
    AprioriVisualizer.plot_itemsets(ap.frequent_itemsets_, save_path=settings.plots_dir / "apriori_itemsets.png")
    logger.success("Done!")


if __name__ == "__main__":
    app()
