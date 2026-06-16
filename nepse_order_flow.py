import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import io

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="NEPSE Order Flow Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CUSTOM CSS  — dark trading terminal aesthetic
# ─────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Inter:wght@300;400;500;600&display=swap');

  html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #0a0e1a;
    color: #c9d1e3;
  }
  .stApp { background-color: #0a0e1a; }

  /* Header banner */
  .hero-banner {
    background: linear-gradient(135deg, #0d1b2a 0%, #112240 50%, #0a1628 100%);
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 28px 36px;
    margin-bottom: 28px;
    position: relative;
    overflow: hidden;
  }
  .hero-banner::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, #00d4ff, #0077ff, #00d4ff);
  }
  .hero-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.8rem;
    font-weight: 700;
    color: #00d4ff;
    letter-spacing: -0.5px;
    margin: 0 0 4px 0;
  }
  .hero-sub {
    font-size: 0.85rem;
    color: #5a7fa8;
    font-family: 'JetBrains Mono', monospace;
    letter-spacing: 1px;
    text-transform: uppercase;
  }

  /* Metric cards */
  .metric-card {
    background: #0d1b2a;
    border: 1px solid #1e3a5f;
    border-radius: 10px;
    padding: 20px;
    text-align: center;
  }
  .metric-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 2rem;
    font-weight: 700;
    line-height: 1;
    margin-bottom: 6px;
  }
  .metric-label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    color: #5a7fa8;
  }
  .val-blue  { color: #00d4ff; }
  .val-green { color: #00e676; }
  .val-red   { color: #ff5252; }
  .val-gold  { color: #ffd740; }

  /* Section headers */
  .section-header {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: #00d4ff;
    border-bottom: 1px solid #1e3a5f;
    padding-bottom: 8px;
    margin: 28px 0 18px 0;
  }

  /* Upload zone */
  .upload-zone {
    border: 2px dashed #1e3a5f;
    border-radius: 12px;
    padding: 40px;
    text-align: center;
    background: #0d1b2a;
  }

  /* Dataframe overrides */
  .stDataFrame { border-radius: 8px; overflow: hidden; }

  /* Sidebar */
  [data-testid="stSidebar"] {
    background: #070d18 !important;
    border-right: 1px solid #1e3a5f;
  }

  /* Expander */
  .streamlit-expanderHeader {
    background: #0d1b2a !important;
    border: 1px solid #1e3a5f !important;
    border-radius: 8px !important;
    color: #c9d1e3 !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.8rem !important;
  }

  /* Info / warning boxes */
  .stAlert { border-radius: 8px; }

  /* Tab styling */
  .stTabs [data-baseweb="tab-list"] {
    background: #0d1b2a;
    border-radius: 8px;
    padding: 4px;
    gap: 4px;
  }
  .stTabs [data-baseweb="tab"] {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    letter-spacing: 1px;
    color: #5a7fa8;
    border-radius: 6px;
  }
  .stTabs [aria-selected="true"] {
    background: #1e3a5f !important;
    color: #00d4ff !important;
  }

  /* Selectbox */
  .stSelectbox label { color: #5a7fa8; font-size: 0.78rem; }

  /* Slider */
  .stSlider label { color: #5a7fa8; font-size: 0.78rem; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────
PLOTLY_TEMPLATE = dict(
    paper_bgcolor="#0a0e1a",
    plot_bgcolor="#0d1b2a",
    font=dict(family="JetBrains Mono", color="#c9d1e3", size=11),
    xaxis=dict(gridcolor="#1a2a3a", zerolinecolor="#1e3a5f"),
    yaxis=dict(gridcolor="#1a2a3a", zerolinecolor="#1e3a5f"),
    legend=dict(bgcolor="#0d1b2a", bordercolor="#1e3a5f", borderwidth=1),
)

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def load_floorsheet(uploaded_file) -> pd.DataFrame:
    """Load NEPSE floorsheet CSV with flexible column detection."""
    try:
        raw = pd.read_csv(uploaded_file, encoding="utf-8-sig")
    except Exception:
        uploaded_file.seek(0)
        raw = pd.read_csv(uploaded_file, encoding="latin1")

    raw.columns = raw.columns.str.strip().str.lower().str.replace(r'\s+', '_', regex=True)

    # Column alias map
    aliases = {
        'symbol': ['symbol', 'stock_symbol', 'scrip', 'company_symbol', 'stock'],
        'buyer':  ['buyer', 'buyer_broker', 'buyer_broker_no', 'buyer_member', 'buy_broker'],
        'seller': ['seller', 'seller_broker', 'seller_broker_no', 'seller_member', 'sell_broker'],
        'qty':    ['quantity', 'qty', 'traded_quantity', 'shares', 'no_of_shares'],
        'rate':   ['rate', 'price', 'traded_price', 'trade_rate', 'transaction_price'],
        'amount': ['amount', 'traded_amount', 'turnover', 'transaction_amount', 'total_amount'],
        'sn':     ['sn', 'serial_no', 's.n.', 'trade_no', 'transaction_no', 'no.'],
    }

    rename_map = {}
    for target, candidates in aliases.items():
        for c in candidates:
            if c in raw.columns and target not in rename_map.values():
                rename_map[c] = target
                break

    raw = raw.rename(columns=rename_map)

    required = ['symbol', 'buyer', 'seller', 'qty', 'rate']
    missing = [r for r in required if r not in raw.columns]
    if missing:
        raise ValueError(f"Could not find columns: {missing}. Available: {list(raw.columns)}")

    df = raw[['sn' if 'sn' in raw.columns else raw.columns[0], 'symbol', 'buyer', 'seller', 'qty', 'rate'] +
             (['amount'] if 'amount' in raw.columns else [])].copy()
    if 'sn' not in df.columns:
        df.insert(0, 'sn', range(1, len(df)+1))

    df['qty']  = pd.to_numeric(df['qty'],  errors='coerce')
    df['rate'] = pd.to_numeric(df['rate'], errors='coerce')
    if 'amount' not in df.columns:
        df['amount'] = df['qty'] * df['rate']
    else:
        df['amount'] = pd.to_numeric(df['amount'], errors='coerce')

    df = df.dropna(subset=['qty', 'rate'])
    df['buyer']  = df['buyer'].astype(str).str.strip()
    df['seller'] = df['seller'].astype(str).str.strip()
    df['symbol'] = df['symbol'].astype(str).str.strip().str.upper()

    return df.reset_index(drop=True)


def classify_orders(df: pd.DataFrame) -> pd.DataFrame:
    """
    Lee-Ready tick rule + same-broker passive detection.
    Returns df with new columns:
      tick_direction, aggressor, order_type, price_impact
    """
    df = df.copy().sort_values('sn').reset_index(drop=True)

    # Per-symbol price lag
    df['prev_rate'] = df.groupby('symbol')['rate'].shift(1)
    df['tick'] = np.where(
        df['rate'] > df['prev_rate'], 'uptick',
        np.where(df['rate'] < df['prev_rate'], 'downtick', 'zerotick')
    )

    # Forward-fill zerotick using last non-zero tick (Lee-Ready rule)
    df['tick_lr'] = df.groupby('symbol')['tick'].transform(
        lambda s: s.replace('zerotick', np.nan).ffill().fillna('uptick')
    )

    # Aggressor side from tick
    df['aggressor'] = np.where(df['tick_lr'] == 'uptick', 'Buyer Aggressive',
                       np.where(df['tick_lr'] == 'downtick', 'Seller Aggressive', 'Neutral'))

    # Passive detection: same broker both sides OR price unchanged and small size
    same_broker = df['buyer'] == df['seller']
    df['order_type'] = np.where(
        same_broker,
        'Passive (Cross)',
        np.where(df['tick'] == 'zerotick', 'Passive (Limit Fill)', 'Market Aggressor')
    )

    # Price impact per trade (simple: rate change from prev)
    df['price_change'] = (df['rate'] - df['prev_rate']).fillna(0)
    df['price_impact_pct'] = (df['price_change'] / df['prev_rate'].replace(0, np.nan) * 100).fillna(0)

    return df


def compute_summary(df: pd.DataFrame) -> dict:
    total_trades  = len(df)
    total_volume  = df['qty'].sum()
    total_turnover = df['amount'].sum()

    market_mask  = df['order_type'] == 'Market Aggressor'
    passive_mask = df['order_type'].str.startswith('Passive')

    market_trades  = market_mask.sum()
    passive_trades = passive_mask.sum()

    market_volume  = df.loc[market_mask,  'qty'].sum()
    passive_volume = df.loc[passive_mask, 'qty'].sum()

    buy_agg  = (df['aggressor'] == 'Buyer Aggressive').sum()
    sell_agg = (df['aggressor'] == 'Seller Aggressive').sum()

    return dict(
        total_trades=total_trades,
        total_volume=total_volume,
        total_turnover=total_turnover,
        market_trades=market_trades,
        passive_trades=passive_trades,
        market_pct=market_trades / total_trades * 100 if total_trades else 0,
        passive_pct=passive_trades / total_trades * 100 if total_trades else 0,
        market_volume_pct=market_volume / total_volume * 100 if total_volume else 0,
        passive_volume_pct=passive_volume / total_volume * 100 if total_volume else 0,
        buy_agg=buy_agg,
        sell_agg=sell_agg,
        buy_dominance=buy_agg / (buy_agg + sell_agg) * 100 if (buy_agg + sell_agg) else 50,
    )


def order_flow_by_symbol(df: pd.DataFrame) -> pd.DataFrame:
    grp = df.groupby('symbol').agg(
        total_trades=('qty', 'count'),
        total_volume=('qty', 'sum'),
        total_turnover=('amount', 'sum'),
        market_trades=('order_type', lambda x: (x == 'Market Aggressor').sum()),
        passive_trades=('order_type', lambda x: x.str.startswith('Passive').sum()),
        buy_agg=('aggressor', lambda x: (x == 'Buyer Aggressive').sum()),
        sell_agg=('aggressor', lambda x: (x == 'Seller Aggressive').sum()),
        avg_rate=('rate', 'mean'),
        price_impact=('price_impact_pct', lambda x: x.abs().mean()),
    ).reset_index()

    grp['market_pct']  = grp['market_trades']  / grp['total_trades'] * 100
    grp['passive_pct'] = grp['passive_trades'] / grp['total_trades'] * 100
    grp['buy_dom_pct'] = grp['buy_agg'] / (grp['buy_agg'] + grp['sell_agg']).replace(0, 1) * 100

    grp['flow_bias'] = np.where(grp['buy_dom_pct'] > 60, '🟢 BUY DOMINANT',
                        np.where(grp['buy_dom_pct'] < 40, '🔴 SELL DOMINANT', '🟡 BALANCED'))

    grp['aggression_signal'] = np.where(
        (grp['market_pct'] > 60) & (grp['buy_dom_pct'] > 55), '🔥 INSTITUTIONAL BUY',
        np.where((grp['market_pct'] > 60) & (grp['buy_dom_pct'] < 45), '🧊 INSTITUTIONAL SELL',
        np.where(grp['passive_pct'] > 70, '😴 ACCUMULATION/DISTRIBUTION', '⚡ MIXED FLOW'))
    )

    return grp.sort_values('total_turnover', ascending=False)


def broker_aggression(df: pd.DataFrame, symbol: str = None) -> pd.DataFrame:
    sub = df[df['symbol'] == symbol] if symbol else df

    buyer_stats = sub.groupby('buyer').agg(
        buy_trades=('qty', 'count'),
        buy_volume=('qty', 'sum'),
        buy_mkt=('order_type', lambda x: (x == 'Market Aggressor').sum()),
    ).rename_axis('broker').reset_index()
    buyer_stats.columns = ['broker', 'buy_trades', 'buy_volume', 'buy_mkt_trades']

    seller_stats = sub.groupby('seller').agg(
        sell_trades=('qty', 'count'),
        sell_volume=('qty', 'sum'),
        sell_mkt=('order_type', lambda x: (x == 'Market Aggressor').sum()),
    ).rename_axis('broker').reset_index()
    seller_stats.columns = ['broker', 'sell_trades', 'sell_volume', 'sell_mkt_trades']

    merged = buyer_stats.merge(seller_stats, on='broker', how='outer').fillna(0)
    merged['net_volume'] = merged['buy_volume'] - merged['sell_volume']
    merged['total_mkt_trades'] = merged['buy_mkt_trades'] + merged['sell_mkt_trades']
    merged['aggression_ratio'] = (
        merged['total_mkt_trades'] /
        (merged['buy_trades'] + merged['sell_trades']).replace(0, 1) * 100
    )
    merged['role'] = np.where(merged['net_volume'] > 0, '🟢 Net Buyer', '🔴 Net Seller')

    return merged.sort_values('aggression_ratio', ascending=False)


# ─────────────────────────────────────────────
# APP
# ─────────────────────────────────────────────
def main():
    # Hero
    st.markdown("""
    <div class="hero-banner">
      <div class="hero-title">⚡ NEPSE Order Flow Intelligence</div>
      <div class="hero-sub">Market Order · Passive Order · Broker Aggression · Flow Bias</div>
    </div>
    """, unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.markdown("### 🛠 Settings")
        min_turnover = st.slider("Min Stock Turnover (NPR)", 0, 5_000_000, 100_000, 50_000,
                                 format="%d")
        top_n_brokers = st.slider("Top N Brokers to Display", 5, 30, 15)
        show_raw = st.checkbox("Show Raw Classified Data", False)

        st.markdown("---")
        st.markdown("""
        <div style='font-size:0.72rem; color:#5a7fa8; font-family: JetBrains Mono, monospace;'>
        <b style='color:#00d4ff'>CLASSIFICATION METHOD</b><br><br>
        Lee-Ready (1991) Tick Rule:<br>
        • Uptick → Buyer Aggressive<br>
        • Downtick → Seller Aggressive<br>
        • Zerotick → Forward-fill<br><br>
        Passive signals:<br>
        • Same broker both sides<br>
        • Price unchanged (limit fill)<br><br>
        Market Order = Price-moving,<br>
        aggressor-initiated trade
        </div>
        """, unsafe_allow_html=True)

    # ── Upload
    st.markdown('<div class="section-header">FLOORSHEET DATA</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "Drop today's NEPSE floorsheet CSV here",
        type=["csv"],
        help="Standard NEPSE floorsheet CSV with Symbol, Buyer, Seller, Quantity, Rate columns"
    )

    if uploaded is None:
        st.markdown("""
        <div class="upload-zone">
          <div style='font-size:2.5rem'>📂</div>
          <div style='color:#00d4ff; font-family: JetBrains Mono; font-size:0.85rem; margin-top:12px;'>
            Drop your NEPSE Floorsheet CSV
          </div>
          <div style='color:#5a7fa8; font-size:0.75rem; margin-top:8px;'>
            Download from: <b>nepse.com.np</b> → Floorsheet → Export CSV
          </div>
        </div>
        """, unsafe_allow_html=True)

        # Demo data hint
        with st.expander("📋 Expected CSV Format"):
            st.code("""S.N.,Symbol,Buyer Broker No.,Seller Broker No.,Quantity,Rate,Amount
1,NABIL,12,34,500,1250.00,625000
2,SCB,5,19,200,3800.00,760000
3,UPPER,44,12,1000,320.00,320000
...
""", language="csv")
        return

    # ── Load & classify
    try:
        with st.spinner("Loading and classifying trades..."):
            df_raw = load_floorsheet(uploaded)
            df     = classify_orders(df_raw)
    except ValueError as e:
        st.error(f"❌ Column mismatch: {e}")
        st.info("Tip: Make sure your CSV has Symbol, Buyer Broker, Seller Broker, Quantity, Rate columns.")
        return
    except Exception as e:
        st.error(f"❌ Failed to load file: {e}")
        return

    # Filter by min turnover at symbol level
    sym_turnover = df.groupby('symbol')['amount'].sum()
    valid_syms   = sym_turnover[sym_turnover >= min_turnover].index
    df_f = df[df['symbol'].isin(valid_syms)].copy()

    if df_f.empty:
        st.warning("No stocks pass the minimum turnover filter. Lower the slider.")
        return

    summary   = compute_summary(df_f)
    sym_stats = order_flow_by_symbol(df_f)

    # ── SUMMARY METRICS
    st.markdown('<div class="section-header">SESSION SUMMARY</div>', unsafe_allow_html=True)

    c1, c2, c3, c4, c5 = st.columns(5)
    metrics = [
        (c1, f"{summary['total_trades']:,}", "Total Trades", "val-blue"),
        (c2, f"{summary['market_pct']:.1f}%", "Market Orders", "val-gold"),
        (c3, f"{summary['passive_pct']:.1f}%", "Passive Orders", "val-blue"),
        (c4, f"{summary['buy_dominance']:.1f}%", "Buy Dominance", "val-green" if summary['buy_dominance'] > 50 else "val-red"),
        (c5, f"NPR {summary['total_turnover']/1e7:.1f}Cr", "Turnover", "val-blue"),
    ]
    for col, val, label, cls in metrics:
        with col:
            st.markdown(f"""
            <div class="metric-card">
              <div class="metric-value {cls}">{val}</div>
              <div class="metric-label">{label}</div>
            </div>
            """, unsafe_allow_html=True)

    # ── ORDER TYPE BREAKDOWN (big section)
    st.markdown('<div class="section-header">ORDER TYPE BREAKDOWN</div>', unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(["📊 Market vs Passive", "🔥 Flow by Stock", "🏦 Broker Aggression", "📈 Deep Dive"])

    # ── TAB 1: Market vs Passive
    with tab1:
        col_a, col_b = st.columns(2)

        with col_a:
            # Donut: trade count
            labels = ['Market Aggressor', 'Passive (Limit Fill)', 'Passive (Cross)']
            vals   = [
                (df_f['order_type'] == 'Market Aggressor').sum(),
                (df_f['order_type'] == 'Passive (Limit Fill)').sum(),
                (df_f['order_type'] == 'Passive (Cross)').sum(),
            ]
            fig_donut = go.Figure(go.Pie(
                labels=labels, values=vals, hole=0.6,
                marker_colors=['#ffd740', '#00d4ff', '#5a7fa8'],
                textinfo='label+percent',
                textfont=dict(family='JetBrains Mono', size=10),
            ))
            fig_donut.update_layout(**PLOTLY_TEMPLATE,
                                    title=dict(text="Order Type — Trade Count", font=dict(color="#00d4ff", size=13)),
                                    height=340, showlegend=False)
            st.plotly_chart(fig_donut, use_container_width=True)

        with col_b:
            # Donut: volume
            vol_labels = ['Market Aggressor', 'Passive (Limit Fill)', 'Passive (Cross)']
            vol_vals   = [
                df_f.loc[df_f['order_type'] == 'Market Aggressor',    'qty'].sum(),
                df_f.loc[df_f['order_type'] == 'Passive (Limit Fill)', 'qty'].sum(),
                df_f.loc[df_f['order_type'] == 'Passive (Cross)',      'qty'].sum(),
            ]
            fig_vol = go.Figure(go.Pie(
                labels=vol_labels, values=vol_vals, hole=0.6,
                marker_colors=['#ffd740', '#00d4ff', '#5a7fa8'],
                textinfo='label+percent',
                textfont=dict(family='JetBrains Mono', size=10),
            ))
            fig_vol.update_layout(**PLOTLY_TEMPLATE,
                                  title=dict(text="Order Type — Volume (Shares)", font=dict(color="#00d4ff", size=13)),
                                  height=340, showlegend=False)
            st.plotly_chart(fig_vol, use_container_width=True)

        # Aggressor direction bar
        fig_agg = go.Figure()
        fig_agg.add_trace(go.Bar(
            name='Buyer Aggressive', x=['Session'],
            y=[(df_f['aggressor'] == 'Buyer Aggressive').sum()],
            marker_color='#00e676',
        ))
        fig_agg.add_trace(go.Bar(
            name='Seller Aggressive', x=['Session'],
            y=[(df_f['aggressor'] == 'Seller Aggressive').sum()],
            marker_color='#ff5252',
        ))
        fig_agg.update_layout(**PLOTLY_TEMPLATE,
                              barmode='group',
                              title=dict(text="Buyer vs Seller Aggression — Trade Count", font=dict(color="#00d4ff", size=13)),
                              height=300)
        st.plotly_chart(fig_agg, use_container_width=True)

        # Stats table
        st.markdown("#### Market vs Passive Summary")
        summary_table = pd.DataFrame({
            'Category': ['Market Aggressor', 'Passive (Limit Fill)', 'Passive (Cross)', 'TOTAL'],
            'Trades':   [
                (df_f['order_type'] == 'Market Aggressor').sum(),
                (df_f['order_type'] == 'Passive (Limit Fill)').sum(),
                (df_f['order_type'] == 'Passive (Cross)').sum(),
                len(df_f)
            ],
            'Volume':   [
                df_f.loc[df_f['order_type'] == 'Market Aggressor',    'qty'].sum(),
                df_f.loc[df_f['order_type'] == 'Passive (Limit Fill)', 'qty'].sum(),
                df_f.loc[df_f['order_type'] == 'Passive (Cross)',      'qty'].sum(),
                df_f['qty'].sum()
            ],
            'Turnover (NPR)': [
                df_f.loc[df_f['order_type'] == 'Market Aggressor',    'amount'].sum(),
                df_f.loc[df_f['order_type'] == 'Passive (Limit Fill)', 'amount'].sum(),
                df_f.loc[df_f['order_type'] == 'Passive (Cross)',      'amount'].sum(),
                df_f['amount'].sum()
            ],
        })
        summary_table['Trade %'] = (summary_table['Trades'] / len(df_f) * 100).round(1).astype(str) + '%'
        summary_table['Volume %'] = (summary_table['Volume'] / df_f['qty'].sum() * 100).round(1).astype(str) + '%'
        st.dataframe(summary_table, use_container_width=True, hide_index=True)

    # ── TAB 2: Flow by Stock
    with tab2:
        top_by = st.selectbox("Sort stocks by", ["Turnover", "Market Order %", "Buy Dominance %", "Volume"])
        sort_map = {
            "Turnover": "total_turnover",
            "Market Order %": "market_pct",
            "Buy Dominance %": "buy_dom_pct",
            "Volume": "total_volume"
        }
        sym_disp = sym_stats.sort_values(sort_map[top_by], ascending=False).head(30)

        # Horizontal bar: market vs passive %
        fig_sym = go.Figure()
        fig_sym.add_trace(go.Bar(
            name='Market %', x=sym_disp['market_pct'], y=sym_disp['symbol'],
            orientation='h', marker_color='#ffd740',
        ))
        fig_sym.add_trace(go.Bar(
            name='Passive %', x=sym_disp['passive_pct'], y=sym_disp['symbol'],
            orientation='h', marker_color='#1e3a5f',
        ))
        fig_sym.update_layout(**PLOTLY_TEMPLATE,
                              barmode='stack',
                              title=dict(text="Market vs Passive Order % by Stock (Top 30)", font=dict(color="#00d4ff", size=13)),
                              height=max(400, len(sym_disp) * 22),
                              xaxis_title="Percentage of Trades",
                              margin=dict(l=80))
        st.plotly_chart(fig_sym, use_container_width=True)

        # Buy dominance scatter
        fig_bd = go.Figure(go.Scatter(
            x=sym_disp['market_pct'],
            y=sym_disp['buy_dom_pct'],
            mode='markers+text',
            text=sym_disp['symbol'],
            textposition='top center',
            textfont=dict(size=9),
            marker=dict(
                size=np.clip(sym_disp['total_turnover'] / sym_disp['total_turnover'].max() * 40 + 6, 6, 46),
                color=sym_disp['buy_dom_pct'],
                colorscale=[[0, '#ff5252'], [0.5, '#ffd740'], [1, '#00e676']],
                showscale=True,
                colorbar=dict(title="Buy Dom %"),
            )
        ))
        fig_bd.add_hline(y=50, line_dash="dash", line_color="#5a7fa8", annotation_text="Neutral")
        fig_bd.add_vline(x=50, line_dash="dash", line_color="#5a7fa8", annotation_text="50% Mkt")
        fig_bd.update_layout(**PLOTLY_TEMPLATE,
                             title=dict(text="Market Order % vs Buy Dominance (bubble = turnover)", font=dict(color="#00d4ff", size=13)),
                             xaxis_title="Market Order %",
                             yaxis_title="Buy Dominance %",
                             height=480)
        st.plotly_chart(fig_bd, use_container_width=True)

        # Signal table
        st.markdown("#### 📋 Stock-Level Signal Table")
        display_cols = ['symbol', 'total_trades', 'market_pct', 'passive_pct',
                        'buy_dom_pct', 'flow_bias', 'aggression_signal', 'price_impact']
        disp = sym_disp[display_cols].copy()
        disp.columns = ['Symbol', 'Trades', 'Mkt%', 'Passive%', 'BuyDom%', 'Flow Bias', 'Signal', 'Avg Impact%']
        for col in ['Mkt%', 'Passive%', 'BuyDom%', 'Avg Impact%']:
            disp[col] = disp[col].round(1)
        st.dataframe(disp, use_container_width=True, hide_index=True)

    # ── TAB 3: Broker Aggression
    with tab3:
        st.markdown("#### 🏦 Select Stock for Broker-Level Analysis")
        all_syms = ['ALL SESSION'] + sorted(df_f['symbol'].unique().tolist())
        selected_sym = st.selectbox("Stock", all_syms)

        sym_filter = None if selected_sym == 'ALL SESSION' else selected_sym
        broker_df  = broker_aggression(df_f, sym_filter)
        broker_top = broker_df.head(top_n_brokers)

        # Top aggressive brokers bar
        fig_broker = go.Figure()
        fig_broker.add_trace(go.Bar(
            name='Buy Mkt Trades', x=broker_top['broker'],
            y=broker_top['buy_mkt_trades'],
            marker_color='#00e676',
        ))
        fig_broker.add_trace(go.Bar(
            name='Sell Mkt Trades', x=broker_top['broker'],
            y=broker_top['sell_mkt_trades'],
            marker_color='#ff5252',
        ))
        fig_broker.update_layout(**PLOTLY_TEMPLATE,
                                 barmode='group',
                                 title=dict(text=f"Broker Market Order Activity — {selected_sym}", font=dict(color="#00d4ff", size=13)),
                                 xaxis_title="Broker No.", yaxis_title="Market Trades",
                                 height=380)
        st.plotly_chart(fig_broker, use_container_width=True)

        # Net volume bar
        broker_top_sorted = broker_top.sort_values('net_volume', ascending=False)
        colors = ['#00e676' if v > 0 else '#ff5252' for v in broker_top_sorted['net_volume']]
        fig_net = go.Figure(go.Bar(
            x=broker_top_sorted['broker'],
            y=broker_top_sorted['net_volume'],
            marker_color=colors,
        ))
        fig_net.update_layout(**PLOTLY_TEMPLATE,
                              title=dict(text="Net Volume by Broker (Buy - Sell Shares)", font=dict(color="#00d4ff", size=13)),
                              xaxis_title="Broker No.", yaxis_title="Net Shares",
                              height=340)
        st.plotly_chart(fig_net, use_container_width=True)

        # Broker table
        st.markdown("#### 📋 Broker Aggression Table")
        disp_broker = broker_top[['broker', 'buy_trades', 'sell_trades', 'buy_volume',
                                  'sell_volume', 'net_volume', 'aggression_ratio', 'role']].copy()
        disp_broker.columns = ['Broker', 'Buy Trades', 'Sell Trades', 'Buy Vol',
                                'Sell Vol', 'Net Vol', 'Aggression %', 'Role']
        disp_broker['Aggression %'] = disp_broker['Aggression %'].round(1)
        st.dataframe(disp_broker, use_container_width=True, hide_index=True)

    # ── TAB 4: Deep Dive per stock
    with tab4:
        dd_sym = st.selectbox("Select Stock for Trade-Level Analysis",
                              sorted(df_f['symbol'].unique().tolist()))
        df_sym = df_f[df_f['symbol'] == dd_sym].copy()

        col1, col2, col3, col4 = st.columns(4)
        sym_row = sym_stats[sym_stats['symbol'] == dd_sym]
        if not sym_row.empty:
            r = sym_row.iloc[0]
            with col1:
                st.markdown(f"""<div class="metric-card"><div class="metric-value val-gold">{r['market_pct']:.1f}%</div><div class="metric-label">Market Orders</div></div>""", unsafe_allow_html=True)
            with col2:
                st.markdown(f"""<div class="metric-card"><div class="metric-value val-blue">{r['passive_pct']:.1f}%</div><div class="metric-label">Passive Orders</div></div>""", unsafe_allow_html=True)
            with col3:
                cls = 'val-green' if r['buy_dom_pct'] > 50 else 'val-red'
                st.markdown(f"""<div class="metric-card"><div class="metric-value {cls}">{r['buy_dom_pct']:.1f}%</div><div class="metric-label">Buy Dominance</div></div>""", unsafe_allow_html=True)
            with col4:
                st.markdown(f"""<div class="metric-card"><div class="metric-value val-blue">{r['aggression_signal']}</div><div class="metric-label">Signal</div></div>""", unsafe_allow_html=True)

        # Price + order type scatter
        df_sym['trade_no'] = range(len(df_sym))
        color_map = {
            'Market Aggressor':    '#ffd740',
            'Passive (Limit Fill)': '#00d4ff',
            'Passive (Cross)':     '#5a7fa8',
        }
        fig_price = go.Figure()
        for otype, color in color_map.items():
            sub = df_sym[df_sym['order_type'] == otype]
            if not sub.empty:
                fig_price.add_trace(go.Scatter(
                    x=sub['trade_no'], y=sub['rate'],
                    mode='markers',
                    name=otype,
                    marker=dict(color=color, size=6, opacity=0.8),
                ))
        fig_price.update_layout(**PLOTLY_TEMPLATE,
                                title=dict(text=f"{dd_sym} — Trade Price Sequence Colored by Order Type",
                                           font=dict(color="#00d4ff", size=13)),
                                xaxis_title="Trade Sequence", yaxis_title="Price (NPR)",
                                height=400)
        st.plotly_chart(fig_price, use_container_width=True)

        # Volume by order type
        fig_vol2 = go.Figure()
        for otype, color in color_map.items():
            sub = df_sym[df_sym['order_type'] == otype]
            if not sub.empty:
                fig_vol2.add_trace(go.Bar(
                    x=sub['trade_no'], y=sub['qty'],
                    name=otype, marker_color=color, opacity=0.85,
                ))
        fig_vol2.update_layout(**PLOTLY_TEMPLATE,
                               barmode='stack',
                               title=dict(text=f"{dd_sym} — Volume per Trade by Order Type",
                                          font=dict(color="#00d4ff", size=13)),
                               xaxis_title="Trade Sequence", yaxis_title="Shares",
                               height=300)
        st.plotly_chart(fig_vol2, use_container_width=True)

    # ── Raw data
    if show_raw:
        st.markdown('<div class="section-header">RAW CLASSIFIED DATA</div>', unsafe_allow_html=True)
        cols_show = ['sn', 'symbol', 'buyer', 'seller', 'qty', 'rate', 'amount',
                     'tick', 'tick_lr', 'aggressor', 'order_type', 'price_impact_pct']
        cols_show = [c for c in cols_show if c in df_f.columns]
        st.dataframe(df_f[cols_show].head(500), use_container_width=True, hide_index=True)

    # ── Download
    st.markdown('<div class="section-header">EXPORT</div>', unsafe_allow_html=True)
    col_dl1, col_dl2 = st.columns(2)
    with col_dl1:
        csv1 = sym_stats.to_csv(index=False)
        st.download_button("⬇ Download Stock Signal Table (CSV)",
                           data=csv1, file_name="nepse_order_flow_signals.csv", mime="text/csv")
    with col_dl2:
        export_cols = ['sn', 'symbol', 'buyer', 'seller', 'qty', 'rate',
                       'aggressor', 'order_type', 'price_impact_pct']
        export_cols = [c for c in export_cols if c in df_f.columns]
        csv2 = df_f[export_cols].to_csv(index=False)
        st.download_button("⬇ Download Classified Floorsheet (CSV)",
                           data=csv2, file_name="nepse_classified_floorsheet.csv", mime="text/csv")


if __name__ == "__main__":
    main()
