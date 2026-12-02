"""
style.py
Shared look for every page of the dashboard (SGD and ZAR): house colours,
fonts, CSS, number formatting, and the chart helpers (stat row, legend,
end badges, week band). Change the design here once and both pages follow.

STYLE (house style + "Choosing Colors for Data Visualization", M. Stone)
  orange #E97132 = the headline series, blue #0F9ED5 = the comparison,
  grey = context. Green/red weekly moves always carry an arrow.
"""
import math
from datetime import timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ------------------------------------------------------------- house colours
# Works in light AND dark mode without knowing which one is on:
#   - chart text, hover boxes and backgrounds are left to Streamlit's own chart
#     theme, which switches instantly when the viewer switches theme;
#   - everything else uses colours that read well on white and on near-black
#     (mid greys, see-through fills).
ORANGE = "#E97132"         # headline series
BLUE = "#0F9ED5"           # comparison series
GREY = "#8C8C8C"           # third series / context (mid grey: fine on both)
LIGHT_ORANGE = "#F7C39E"   # fills only
LIGHT_GREY = "rgba(140,140,140,0.38)"   # context bars
GRID = "rgba(128,128,128,0.16)"         # gridlines: barely there
BAND = "rgba(233,113,50,0.13)"          # selected-week band
RANGE_FILL = "rgba(140,140,140,0.24)"   # 95% range
SLATE = "#64748B"          # MAS signals channel
UP = "#2DA44E"             # green: readable on white and on dark
DOWN = "#E5534B"           # red: readable on white and on dark
MUTED = "#8A8F98"          # secondary text in the HTML parts

FONT = "'IBM Plex Sans', 'Helvetica Neue', Arial, sans-serif"
SERIF = "'Source Serif 4', Georgia, serif"

PLOT_CONFIG = {"displayModeBar": False, "scrollZoom": False}

# ------------------------------------------------------------------- CSS
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:wght@600;700&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stMarkdown, p, label, button, input { font-family: FONT_SANS; }
.block-container { padding-top: 2.2rem; max-width: 1400px; }
h1, h2, h3 { font-family: FONT_SERIF !important; font-weight: 600 !important; }

/* header */
.kicker { color: C_ORANGE; font-size: 0.74rem; font-weight: 600; letter-spacing: 0.14em; }
.page-title { font-family: FONT_SERIF; font-size: 2.4rem; font-weight: 700; color: C_INK;
              margin: 0.1rem 0 0 0; letter-spacing: -0.01em; }
.headline { font-family: FONT_SERIF; font-size: 1.28rem; line-height: 1.55; color: C_INK;
            border-left: 3px solid C_ORANGE; padding: 0.15rem 0 0.15rem 1.1rem; margin: 1.2rem 0 1.6rem 0; }

/* big numbers at the top of a tab */
.kpi-row { display: flex; flex-wrap: wrap; margin: 0.4rem 0 0.6rem 0;
           border-top: 1px solid C_RULE; border-bottom: 1px solid C_RULE; }
.kpi { flex: 1 1 180px; padding: 1rem 1.2rem 1rem 0; }
.kpi + .kpi { padding-left: 1.2rem; border-left: 1px solid C_RULE; }
.kpi-label { font-size: 0.72rem; font-weight: 600; color: C_GREY; letter-spacing: 0.08em; text-transform: uppercase; }
.kpi-value { font-family: FONT_SERIF; font-size: 2.1rem; font-weight: 700; color: C_INK; line-height: 1.25;
             font-variant-numeric: tabular-nums; }
.kpi-note { font-size: 0.84rem; color: C_SOFT; font-variant-numeric: tabular-nums; }
.kpi-note b { color: C_INK; }
.up { color: C_UP !important; font-weight: 600; }
.down { color: C_DOWN !important; font-weight: 600; }

/* chart anatomy: title, subtitle, stat row, legend, source */
.chart-title { font-family: FONT_SERIF; font-size: 1.2rem; font-weight: 600; color: C_INK; margin: 1.4rem 0 0.15rem 0; }
.subtitle { font-size: 0.85rem; color: C_GREY; margin-bottom: 0.7rem; }
.stat-row { display: flex; flex-wrap: wrap; gap: 0.35rem 1.6rem; margin-bottom: 0.55rem;
            font-variant-numeric: tabular-nums; }
.stat-label { color: C_GREY; font-size: 0.85rem; margin-right: 0.35rem; }
.stat-value { color: C_INK; font-size: 0.98rem; font-weight: 600; }
.legend { display: flex; flex-wrap: wrap; gap: 0.3rem 1.3rem; font-size: 0.8rem; margin-bottom: 0.2rem; }
.legend-item { display: inline-flex; align-items: center; gap: 0.45rem; }
.legend-item b { color: C_INK; font-weight: 600; }
.legend-item .desc { color: C_GREY; }
.sw-line { display: inline-block; width: 18px; height: 3px; border-radius: 2px; }
.sw-dash { display: inline-block; width: 18px; height: 0; border-top: 2px dashed; }
.sw-box { display: inline-block; width: 11px; height: 11px; border-radius: 2px; }
.source { font-size: 0.72rem; color: C_GREY; margin: -0.4rem 0 0.4rem 0; }

/* tabs */
.stTabs [data-baseweb="tab-list"] { gap: 1.8rem; border-bottom: 1px solid C_RULE; }
.stTabs [data-baseweb="tab"] { font-weight: 600; color: C_GREY; padding: 0.6rem 0; }
.stTabs [aria-selected="true"] { color: C_INK; }
.stTabs [data-baseweb="tab-highlight"] { background-color: C_ORANGE; }
hr { border-color: C_RULE !important; }
</style>
"""
REPLACE = [["FONT_SANS", FONT], ["FONT_SERIF", SERIF], ["C_ORANGE", ORANGE], ["C_INK", "inherit"],
           ["C_SOFT", MUTED], ["C_GREY", MUTED], ["C_RULE", "rgba(128,128,128,0.25)"],
           ["C_UP", UP], ["C_DOWN", DOWN]]
for key, value in REPLACE:
    CSS = CSS.replace(key, value)


def apply_css():
    """Call once at the top of each page."""
    st.markdown(CSS, unsafe_allow_html=True)

def value_on_or_before(series, day):
    """Last available value on or before 'day'."""
    before = series[series.index <= pd.Timestamp(day)].dropna()
    if len(before) == 0:
        return None
    return before.iloc[-1]


def pct_change(series, start_day, end_day):
    a = value_on_or_before(series, start_day)
    b = value_on_or_before(series, end_day)
    if a is None or b is None:
        return None
    return (b / a - 1) * 100


def completed_weeks(today, how_many):
    """Monday-Sunday weeks that have fully ended, newest first."""
    last_sunday = today - timedelta(days=today.weekday() + 1)
    weeks = []
    for k in range(how_many):
        sunday = last_sunday - timedelta(days=7 * k)
        monday = sunday - timedelta(days=6)
        weeks.append([monday, sunday])
    return weeks


def week_label(week_end):
    monday = week_end - timedelta(days=6)
    if monday.month == week_end.month:
        return "%d–%d %s" % (monday.day, week_end.day, week_end.strftime("%b"))
    return "%d %s–%d %s" % (monday.day, monday.strftime("%b"), week_end.day, week_end.strftime("%b"))


def is_missing(value):
    if value is None:
        return True
    try:
        return math.isnan(value)
    except TypeError:
        return False


def move_note(change, extra=""):
    """'▲ +0.37% on the week' in green if up, '▼ −3.41%' in red if down.
    The arrow means the colour is never the only signal (colour-blind safe)."""
    if is_missing(change):
        return "no data"
    if change > 0:
        text = "<span class='up'>▲ %s</span> on the week" % signed(change, 2, "%")
    elif change < 0:
        text = "<span class='down'>▼ %s</span> on the week" % signed(change, 2, "%")
    else:
        text = "<b>0.00%</b> on the week"
    if extra != "":
        text = text + " · " + extra
    return text


def level(value, pattern):
    if is_missing(value):
        return "–"
    return pattern.format(value)


def signed(value, digits=0, suffix=""):
    if is_missing(value):
        return "–"
    text = ("%+." + str(digits) + "f") % value
    if float(text) == 0:
        text = ("%." + str(digits) + "f") % 0
    return text.replace("-", "−") + suffix


# ============================================================ HTML pieces
def kpi_row(items):
    """items: [label, big value, small note (may contain <b>)]"""
    html = "<div class='kpi-row'>"
    for label, value, note in items:
        html = html + ("<div class='kpi'><div class='kpi-label'>%s</div>"
                       "<div class='kpi-value'>%s</div><div class='kpi-note'>%s</div></div>"
                       % (label, value, note))
    st.markdown(html + "</div>", unsafe_allow_html=True)


def chart_header(title, subtitle, stats, legend):
    """Title, grey subtitle, stat row (grey label + bold value), legend.
    stats:  [label, value, colour or None]
    legend: [kind ('line', 'dash' or 'box'), colour, bold label, grey description]"""
    html = "<div class='chart-title'>%s</div><div class='subtitle'>%s</div>" % (title, subtitle)
    if len(stats) > 0:
        html = html + "<div class='stat-row'>"
        for label, value, colour in stats:
            style = ""
            if colour is not None:
                style = " style='color:%s'" % colour
            html = html + ("<span><span class='stat-label'>%s</span>"
                           "<span class='stat-value'%s>%s</span></span>" % (label, style, value))
        html = html + "</div>"
    if len(legend) > 0:
        html = html + "<div class='legend'>"
        for kind, colour, label, desc in legend:
            if kind == "line":
                swatch = "<span class='sw-line' style='background:%s'></span>" % colour
            elif kind == "dash":
                swatch = "<span class='sw-dash' style='border-color:%s'></span>" % colour
            else:
                swatch = "<span class='sw-box' style='background:%s'></span>" % colour
            html = html + ("<span class='legend-item'>%s<b>%s</b><span class='desc'>%s</span></span>"
                           % (swatch, label, desc))
        html = html + "</div>"
    st.markdown(html, unsafe_allow_html=True)


def source_line(text):
    st.markdown("<div class='source'>%s</div>" % text, unsafe_allow_html=True)


# ========================================================== chart pieces
def house_layout(fig, height, hover="x unified", right_margin=20):
    """White, grey context, horizontal gridlines only, no boxes, Montserrat."""
    fig.update_layout(
        height=height,
        margin=dict(l=4, r=right_margin, t=14, b=8),
        font=dict(family=FONT, size=12),
        showlegend=False,
        hovermode=hover,
        hoverlabel=dict(font=dict(family=FONT, size=12)),
        bargap=0.35,
    )
    fig.update_xaxes(showgrid=False, showline=False, zeroline=False, ticks="",
                     tickfont=dict(size=11),
                     showspikes=True, spikemode="across", spikesnap="cursor",
                     spikecolor=GREY, spikethickness=1, spikedash="dot")
    fig.update_yaxes(showgrid=True, gridcolor=GRID, gridwidth=1, showline=False,
                     zeroline=False, ticks="", tickfont=dict(size=11))


def zero_line(fig):
    """Solid grey baseline, a little heavier than the gridlines."""
    fig.add_hline(y=0, line_color=GREY, line_width=1.4, layer="below")


def end_badge(fig, x, y, text, colour):
    """Solid dot on the last point plus a badge with the current value."""
    fig.add_trace(go.Scatter(x=[x], y=[y], mode="markers", hoverinfo="skip",
                             marker=dict(size=9, color=colour)))
    fig.add_annotation(x=x, y=y, text="<b>%s</b>" % text, showarrow=False,
                       xanchor="left", xshift=10, bgcolor=colour, bordercolor=colour,
                       borderpad=4, font=dict(family=FONT, color="#FFFFFF", size=12))


def week_band(fig, x0, x1, caption):
    """Light orange band for the selected week, small grey caption on top."""
    fig.add_vrect(x0=x0, x1=x1, fillcolor=BAND, line_width=0, layer="below")
    fig.add_annotation(x=x0, xref="x", y=1.0, yref="paper", text=caption, showarrow=False,
                       xanchor="left", yanchor="bottom", font=dict(size=10, color=GREY))


def pad_bars(fig, values):
    """Leave room either side so the bold labels never hit the axis labels."""
    low = min(values + [0])
    high = max(values + [0])
    span = high - low
    fig.update_xaxes(range=[low - span * 0.22, high + span * 0.22])


def show(fig):
    # newer Streamlit takes width="stretch"; older versions use_container_width
    try:
        st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, config=PLOT_CONFIG)
