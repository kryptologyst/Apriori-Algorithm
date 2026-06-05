import streamlit as st
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.data import load_data
from src.model import Apriori

st.set_page_config(page_title="Apriori Algorithm", page_icon="🛒", layout="wide")
st.title("🛒 Apriori Algorithm")
st.markdown("Classic frequent itemset mining algorithm for market basket analysis.")

transactions = load_data()
st.write("Transactions:", transactions)

min_support = st.slider("Min Support", 0.1, 1.0, 0.3, 0.05)
if st.button("Run Apriori", type="primary"):
    ap = Apriori(min_support=min_support)
    ap.fit(transactions)
    st.metric("Frequent Itemsets", len(ap.frequent_itemsets_))
    data = []
    for itemset, support in ap.frequent_itemsets_.items():
        data.append({"itemset": str(set(itemset)), "size": len(itemset), "support": round(support, 3)})
    df = pd.DataFrame(data).sort_values("support", ascending=False)
    st.dataframe(df, use_container_width=True)
