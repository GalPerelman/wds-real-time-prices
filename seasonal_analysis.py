"""
Seasonal analysis: one MPC run per month of 2023 with the main-paper methods, each month compared with its
own perfect-information oracle (LP with realized prices and demands).

Per month and method:
    regret_pct : 100 * (cost - oracle cost) / oracle cost
    d_cost_pct : 100 * (cost - PTO cost) / oracle cost      (paired difference vs PTO in the same month)
    premium_pct: 100 * (cost - PTO cost) / PTO cost         (relative premium, Eq. 34 normalized by PTO cost)
    d_vol     : violated volume - PTO violated volume (m3)
    price_cv   : std / mean of the realized tariff over the run period
    price_std  : std of the realized tariff over the run period (EUR/MWh)

The paired quantities remove the month-to-month level of cost and violations, which is common to all methods.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
import pylustrator

from graphs import (
    MPCGraphs, GROUP_STYLES, LEG_FONT_SIZE, derive_group, build_label_colors, to_latex_label, validate_output_dir
)

MONTHS = ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec']
SEASONAL_DIR = 'outputs/paper/02_seasonal_sweep'
METHODS = ['LP', 'RO_omega=0.5', 'RO_omega=1.0', 'RO_omega=2.0',
           'RO_gamma=[2, 4]', 'RO_gamma=[4, 6]', 'RO_gamma=[6, 8]',
           'SP_alpha=[0.85, 0.85]|lambda_cvar=0', 'SP_alpha=[0.9, 0.9]|lambda_cvar=0', 'SP_alpha=[0.95, 0.95]|lambda_cvar=0',
           'SP_alpha=[0.85, 0.85]|lambda_cvar=1', 'SP_alpha=[0.9, 0.9]|lambda_cvar=1', 'SP_alpha=[0.95, 0.95]|lambda_cvar=1',
           'SP_alpha=[0.85, 0.85]|lambda_cvar=2', 'SP_alpha=[0.9, 0.9]|lambda_cvar=2', 'SP_alpha=[0.95, 0.95]|lambda_cvar=2',
           ]


def build_seasonal_table(seasonal_dir, months, methods, year=2023, case='hu'):
    rows = []
    for mon in months:
        run_dir = Path(seasonal_dir) / f'{mon}{year}_{case}'
        summary = pd.read_csv(run_dir / 'summary.csv').set_index('label')
        oracle = pd.read_csv(Path(seasonal_dir) / f'{mon}{year}_{case}_oracle' / 'summary.csv')
        oracle_cost = oracle['actual_cost'].iloc[0]
        traj = pd.read_csv(run_dir / 'trajectories.csv', usecols=['label', 'realized_tariff'])
        tariff = traj.loc[traj['label'] == 'LP', 'realized_tariff']
        pto = summary.loc['LP']
        for label in methods:
            r = summary.loc[label]
            rows.append({
                'month': mon, 'method': label,
                'cost': r['actual_cost'], 'oracle_cost': oracle_cost,
                'regret_pct': 100 * (r['actual_cost'] - oracle_cost) / oracle_cost,
                'd_cost_pct': 100 * (r['actual_cost'] - pto['actual_cost']) / oracle_cost,
                'premium_pct': 100 * (r['actual_cost'] - pto['actual_cost']) / pto['actual_cost'],
                'violated_vol': r['violated_vol'],
                'd_vol': r['violated_vol'] - pto['violated_vol'],
                'n_infeasible': r['n_infeasible'],
                'price_mean': tariff.mean(), 'price_std': tariff.std(), 'price_cv': tariff.std() / tariff.mean(),
            })
    return pd.DataFrame(rows)


def build_seasonal_stats(table, methods):
    """
    Per method over the months: mean, median and worst month of regret (%) and violated volume (m3),
    and the number of months in which the method is both cheaper and more reliable than PTO.
    """
    g = table.groupby('method')
    stats = pd.DataFrame({
        'regret_mean': g['regret_pct'].mean(),
        'regret_median': g['regret_pct'].median(),
        'regret_worst': g['regret_pct'].max(),
        'vol_mean': g['violated_vol'].mean(),
        'vol_median': g['violated_vol'].median(),
        'vol_worst': g['violated_vol'].max(),
        'n_dominates_pto': g.apply(lambda d: ((d['d_cost_pct'] < 0) & (d['d_vol'] < 0)).sum()),
        'n_infeasible': g['n_infeasible'].sum(),
    })
    return stats.loc[methods]


def plot_paired_vs_pto(table, methods=None, annotate=True, output_path=""):
    """
    Paired difference vs PTO, one small marker per month and method, method mean as a large marker.
    x: cost difference (% of the month's oracle cost), y: violated volume difference (m3).
    Lower-left quadrant = cheaper and more reliable than PTO in that month.
    """
    if methods is None:
        methods = MPCGraphs._sort_methods_by_group(list(dict.fromkeys(table['method'])))
    methods = [m for m in methods if m != 'LP']
    colors = build_label_colors({m: derive_group(m) for m in methods})

    fig, ax = plt.subplots(figsize=(6, 5))
    for label in methods:
        d = table[table['method'] == label]
        marker = GROUP_STYLES[derive_group(label)]['marker']
        ax.scatter(d['d_cost_pct'], d['d_vol'], color=colors[label], marker=marker, s=28, alpha=0.8,
                   edgecolor='none', zorder=3)
        ax.scatter(d['d_cost_pct'].mean(), d['d_vol'].mean(), color=colors[label], marker=marker, s=110,
                   edgecolor='k', zorder=4, label=to_latex_label(label))
        if annotate:
            for _, r in d.iterrows():
                ax.annotate(str(MONTHS.index(r['month']) + 1), (r['d_cost_pct'], r['d_vol']), fontsize=6,
                            xytext=(2, 2), textcoords='offset points', color=colors[label])

    ax.axvline(0, color='k', linewidth=0.9, alpha=0.8, zorder=1)
    ax.axhline(0, color='k', linewidth=0.9, alpha=0.8, zorder=1)
    ax.text(0.02, 0.02, 'cheaper and more\nreliable than PTO', transform=ax.transAxes, fontsize=8,
            color='grey', va='bottom', ha='left')
    ax.set_xlabel('Cost difference vs. PTO (% of oracle cost)')
    ax.set_ylabel('Violated volume difference vs. PTO ($m^3$)')
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([0], [0], marker='o', color='grey', linestyle='none', markersize=4, alpha=0.8))
    labels.append('single month')
    ax.legend(handles, labels, fontsize=LEG_FONT_SIZE)
    ax.grid()
    ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.14, right=0.95, top=0.95, bottom=0.11)
    if output_path:
        validate_output_dir(output_path)
        fig.savefig(output_path, dpi=300)
    return fig, ax


def plot_price_of_reliability(table, methods=None, annotate=True, price_metric='price_cv', size_range=(40, 200),
                              size_ticks=(0.25, 0.40, 0.55), label_offset=(0.01, 0.01), output_path=""):
    """
    Price of reliability: paired comparison with PTO in the same month, one marker per month and method.
    x: reduction in violated volume vs. PTO (% of PTO violated volume)
    y: relative premium vs. PTO (% of the month's PTO cost)
    Marker size scales linearly with the month's price volatility (price_metric) between size_range.
    Month labels are plain texts in data coordinates (editable in pylustrator), shifted from each marker by
    label_offset, given as a fraction of the x and y data span.
    """
    if methods is None:
        methods = MPCGraphs._sort_methods_by_group(list(dict.fromkeys(table['method'])))
    methods = [m for m in methods if m != 'LP']
    colors = build_label_colors({m: derive_group(m) for m in methods})
    pto = table[table['method'] == 'LP'].set_index('month')
    v_min, v_max = table[price_metric].min(), table[price_metric].max()

    def size(v):
        return size_range[0] + (size_range[1] - size_range[0]) * (v - v_min) / (v_max - v_min)

    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    labels = []
    for label in methods:
        d = table[table['method'] == label].set_index('month')
        reduction = 100 * (pto['violated_vol'] - d['violated_vol']) / pto['violated_vol']
        marker = GROUP_STYLES[derive_group(label)]['marker']
        ax.scatter(reduction, d['premium_pct'], color=colors[label], marker=marker, s=size(d[price_metric]),
                   alpha=0.8, edgecolor='k', linewidth=0.8, zorder=3)
        if annotate:
            labels += [(mon.capitalize(), reduction[mon], d.loc[mon, 'premium_pct']) for mon in d.index]
    ax.scatter([0], [0], color='k', marker=GROUP_STYLES['PTO']['marker'], s=110, zorder=5)
    if annotate:
        # offset in data units, computed after all points are drawn so the data span is final
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        for text, x, y in labels:
            ax.text(x + label_offset[0] * (x1 - x0), y + label_offset[1] * (y1 - y0), text, fontsize=6.5,
                    color='0.3', zorder=6)

    ax.axhline(0, color='k', linewidth=0.9, alpha=0.8, zorder=1)
    ax.axvline(0, color='k', linewidth=0.9, alpha=0.8, zorder=1)
    ax.set_xlabel('Reduction in violated volume vs. PTO (%)')
    ax.set_ylabel('Premium (% of PTO cost)')

    # method legend: proxy handles, since there is no single marker per method on the axes
    handles = [Line2D([0], [0], marker=GROUP_STYLES['PTO']['marker'], color='k', linestyle='none', markersize=9)]
    handles += [Line2D([0], [0], marker=GROUP_STYLES[derive_group(m)]['marker'], color=colors[m],
                       markeredgecolor='k', markeredgewidth=0.4, linestyle='none', markersize=8, alpha=0.8)
                for m in methods]
    method_legend = ax.legend(handles, ['PTO'] + [to_latex_label(m) for m in methods], fontsize=LEG_FONT_SIZE,
                              loc='upper left')
    ax.add_artist(method_legend)
    # size legend: scatteryoffsets=[0.5] centers markers of different sizes on their label rows
    size_handles = [ax.scatter([], [], s=size(v), color='grey', alpha=0.8, edgecolor='k', linewidth=0.4)
                    for v in size_ticks]
    ax.legend(size_handles, [f'{v:.2f}' for v in size_ticks], title='Price Volatility\n($\mu/\sigma$)', fontsize=8,
              title_fontsize=8.5, loc='upper left', bbox_to_anchor=(0.0, 0.7), labelspacing=1.2,
              scatteryoffsets=[0.5], borderpad=0.8)
    ax.grid()
    ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.1, right=0.97, top=0.97, bottom=0.11)
    if output_path:
        validate_output_dir(output_path)
        fig.savefig(output_path, dpi=300)
    return fig, ax


def plot_regret_vs_volatility(table, methods=None, price_metric='price_cv', output_path=""):
    """
    Two panels against the month's price volatility (price_metric: 'price_cv' or 'price_std'):
    relative regret (%) and violated volume (m3), one marker per month and method.
    """
    if methods is None:
        methods = MPCGraphs._sort_methods_by_group(list(dict.fromkeys(table['method'])))
    colors = build_label_colors({m: derive_group(m) for m in methods})
    xlabels = {'price_cv': r'Price volatility ($\sigma / \mu$)', 'price_std': r'Price std (€/MWh)'}

    fig, (ax_regret, ax_vol) = plt.subplots(1, 2, figsize=(9, 4.2))
    for label in methods:
        d = table[table['method'] == label].sort_values(price_metric)
        marker = GROUP_STYLES[derive_group(label)]['marker']
        for ax, col in [(ax_regret, 'regret_pct'), (ax_vol, 'violated_vol')]:
            ax.plot(d[price_metric], d[col], color=colors[label], marker=marker, markeredgecolor='k',
                    linestyle='none', markersize=6, label=to_latex_label(label))

    ax_regret.set_ylabel('Regret (% of oracle cost)')
    ax_vol.set_ylabel('Violated Volume ($m^3$)')
    for ax in (ax_regret, ax_vol):
        ax.set_xlabel(xlabels[price_metric])
        ax.grid()
        ax.set_axisbelow(True)
    handles, labels = ax_vol.get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=LEG_FONT_SIZE, ncol=len(methods), loc='upper center',
               bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(top=0.86, wspace=0.28, left=0.08, right=0.98, bottom=0.13)
    if output_path:
        validate_output_dir(output_path)
        fig.savefig(output_path, dpi=300)
    return fig, (ax_regret, ax_vol)


def plot_seasonal_strip(table, methods=None, price_metric='price_cv', output_path=""):
    """
    Seasonal strip on a calendar-month x axis, three stacked panels:
    price volatility of the month (price_metric), regret (%) and violated volume (m3), one line per method.
    Months missing from table are left as gaps (lines break at NaN).
    """
    if methods is None:
        methods = MPCGraphs._sort_methods_by_group(list(dict.fromkeys(table['method'])))
    colors = build_label_colors({m: derive_group(m) for m in methods})
    x = range(len(MONTHS))

    fig, (ax_price, ax_regret, ax_vol) = plt.subplots(3, 1, figsize=(7, 7), sharex=True,
                                                      gridspec_kw={'height_ratios': [1, 2, 2]})
    price = table.drop_duplicates('month').set_index('month')[price_metric].reindex(MONTHS)
    ax_price.bar(x, price, color='0.6', width=0.6)
    for label in methods:
        d = table[table['method'] == label].set_index('month').reindex(MONTHS)
        marker = GROUP_STYLES[derive_group(label)]['marker']
        for ax, col in [(ax_regret, 'regret_pct'), (ax_vol, 'violated_vol')]:
            ax.plot(x, d[col], color=colors[label], marker=marker, markeredgecolor='k', markersize=6,
                    linewidth=1.5, label=to_latex_label(label))

    ax_price.set_ylabel('Price\nvolatility')
    ax_regret.set_ylabel('Regret (%)')
    ax_vol.set_ylabel('Violated volume ($m^3$)')
    ax_vol.set_xticks(x)
    ax_vol.set_xticklabels([m.capitalize() for m in MONTHS])
    for ax in (ax_price, ax_regret, ax_vol):
        ax.grid(axis='y')
        ax.set_axisbelow(True)
    handles, labels = ax_regret.get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=LEG_FONT_SIZE, ncol=len(methods), loc='upper center',
               bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(top=0.92, hspace=0.08, left=0.12, right=0.97, bottom=0.06)
    if output_path:
        validate_output_dir(output_path)
        fig.savefig(output_path, dpi=300)
    return fig, (ax_price, ax_regret, ax_vol)


def build_daily_regret(seasonal_dir, months, methods, year=2023, case='hu'):
    """
    Daily regret per method: daily sum of epanet_cost minus the daily sum of the month's oracle epanet_cost (EUR).
    Returns a DataFrame indexed by date (chronological), one column per method, plus a 'month' column.
    Daily values ignore storage carried between days.
    """
    frames = []
    for mon in months:
        traj = pd.read_csv(Path(seasonal_dir) / f'{mon}{year}_{case}' / 'trajectories.csv',
                           usecols=['time', 'label', 'epanet_cost'])
        oracle = pd.read_csv(Path(seasonal_dir) / f'{mon}{year}_{case}_oracle' / 'trajectories.csv',
                             usecols=['time', 'epanet_cost'])
        traj['day'] = pd.to_datetime(traj['time']).dt.date
        oracle['day'] = pd.to_datetime(oracle['time']).dt.date
        daily = traj.pivot_table(index='day', columns='label', values='epanet_cost', aggfunc='sum')[methods]
        regret = daily.sub(oracle.groupby('day')['epanet_cost'].sum(), axis=0)
        regret['month'] = mon
        frames.append(regret)
    return pd.concat(frames).sort_index()


def _cvar(s, q):
    return s[s >= s.quantile(q)].mean()


def plot_daily_hedge_by_month(daily_regret, table, methods=None, q=0.9, price_metric='price_cv',
                              size_range=(25, 220), size_ticks=(0.25, 0.40, 0.55), connectors=True,
                              label_offset=(5, -9), output_path=""):
    """
    Classic hedging plot at the daily level: one marker per method and month.
    x: CVaR_q of daily regret within the month (EUR/day), y: mean daily regret within the month (EUR/day).
    Marker size scales linearly with the month's price volatility (price_metric, from table) between size_range.
    Month labels are placed at the PTO marker (offset in points by label_offset). If connectors, a faint line
    links PTO to each method within the same month.
    """
    if methods is None:
        methods = MPCGraphs._sort_methods_by_group([c for c in daily_regret.columns if c != 'month'])
    colors = build_label_colors({m: derive_group(m) for m in methods})
    g = daily_regret.groupby('month')
    mu = g[methods].mean()
    risk = g[methods].agg(lambda s: _cvar(s, q))
    vol = table.drop_duplicates('month').set_index('month')[price_metric]
    v_min, v_max = vol.min(), vol.max()

    def size(v):
        return size_range[0] + (size_range[1] - size_range[0]) * (v - v_min) / (v_max - v_min)

    fig, ax = plt.subplots(figsize=(7, 5.2))
    for label in methods:
        marker = GROUP_STYLES[derive_group(label)]['marker']
        ax.scatter(risk[label], mu[label], s=size(vol[mu.index]), color=colors[label], marker=marker,
                   edgecolor='k', linewidth=0.5, alpha=0.8, zorder=3)
    for mon in mu.index:
        if connectors:
            for label in methods:
                if label != 'LP':
                    ax.plot([risk.loc[mon, 'LP'], risk.loc[mon, label]], [mu.loc[mon, 'LP'], mu.loc[mon, label]],
                            color=colors[label], linewidth=0.6, alpha=0.35, zorder=2)
        ax.annotate(mon.capitalize(), (risk.loc[mon, 'LP'], mu.loc[mon, 'LP']), xytext=label_offset,
                    textcoords='offset points', fontsize=7, color='0.25', zorder=6)

    ax.set_xlabel(rf'CVaR$_{{{int(q * 100)}\%}}$ of daily regret within month (€/day)')
    ax.set_ylabel('Mean daily regret within month (€/day)')
    # method legend: proxy handles, since there is no single marker per method on the axes
    handles = [Line2D([0], [0], marker=GROUP_STYLES[derive_group(m)]['marker'], color=colors[m],
                      markeredgecolor='k', markeredgewidth=0.4, linestyle='none', markersize=8) for m in methods]
    method_legend = ax.legend(handles, [to_latex_label(m) for m in methods], fontsize=LEG_FONT_SIZE,
                              loc='upper left')
    ax.add_artist(method_legend)
    size_handles = [ax.scatter([], [], s=size(v), color='grey', alpha=0.8, edgecolor='k', linewidth=0.4)
                    for v in size_ticks]
    ax.legend(size_handles, [f'{v:.2f}' for v in size_ticks], title='Price Volatility\n($\\sigma/\\mu$)', fontsize=8,
              title_fontsize=8.5, loc='lower right', labelspacing=1.2, scatteryoffsets=[0.5], borderpad=0.8)
    ax.grid()
    ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.1, right=0.97, top=0.97, bottom=0.11)
    if output_path:
        validate_output_dir(output_path)
        fig.savefig(output_path, dpi=300)
    return fig, ax


def plot_hedge_vs_horizon(daily_regret, methods=None, horizons=(1, 2, 3, 5, 7, 10, 14, 21, 30, 45, 60, 90),
                          q=0.95, output_path=""):
    """
    Hedge value vs accounting horizon. For each horizon k (days), rolling k-day sums of daily regret over the
    chronological period; y = CVaR_q of the k-day sum per day, minus the same quantity for PTO (EUR/day).
    Dotted lines: mean premium vs PTO (EUR/day), the limit of the curve as k grows; the marker at the right
    end is the full-period (annual) value, where the total has a single realization and CVaR equals the mean.
    Negative = the method lowers the tail of the cost total vs PTO (the hedge pays at that horizon).
    """
    if methods is None:
        methods = MPCGraphs._sort_methods_by_group([c for c in daily_regret.columns if c != 'month'])
    methods = [m for m in methods if m != 'LP']
    colors = build_label_colors({m: derive_group(m) for m in methods})
    regret = daily_regret.drop(columns='month')
    tail = pd.DataFrame({k: regret.rolling(k).sum().dropna().apply(lambda s: _cvar(s, q)) / k
                         for k in horizons}).T
    d_tail = tail.sub(tail['LP'], axis=0)
    d_mean = regret.mean() - regret['LP'].mean()
    n_days = len(regret)

    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.axhline(0, color='k', linewidth=0.9, zorder=1)
    for label in methods:
        marker = GROUP_STYLES[derive_group(label)]['marker']
        ax.plot(d_tail.index, d_tail[label], color=colors[label], marker=marker, markersize=6, linewidth=1.8,
                markeredgecolor='k', markeredgewidth=0.8, label=to_latex_label(label), zorder=3)
        ax.plot([horizons[0], n_days], [d_mean[label]] * 2, color=colors[label], linestyle=':', linewidth=1.2,
                zorder=2)
        ax.plot(n_days, d_mean[label], color=colors[label], marker=marker, markersize=7, markeredgecolor='k',
                markeredgewidth=0.6, zorder=4)
    ax.set_xscale('log')
    ax.set_xticks([1, 7, 30, 90, n_days])
    ax.set_xticklabels(['day', 'week', 'month', 'quarter', 'year'])
    ax.set_xlabel('Accounting horizon')
    ax.set_ylabel(rf'$\Delta$ CVaR$_{{{int(q * 100)}\%}}$ of horizon regret vs. PTO (€/day)')
    ax.legend(fontsize=LEG_FONT_SIZE, loc='upper left')
    ax.grid()
    ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.13, right=0.97, top=0.97, bottom=0.12)
    if output_path:
        validate_output_dir(output_path)
        fig.savefig(output_path, dpi=300)
    return fig, ax


def plot_cumulative_vs_pto(daily_regret, methods=None, output_path=""):
    """
    Cumulative daily cost difference vs PTO over the chronological period (EUR), one line per method; PTO is the
    zero line. Lower strip: PTO's daily regret vs the oracle (EUR/day), i.e. PTO's bad days.
    Since all methods share the same oracle, cost - PTO cost equals regret - PTO regret.
    """
    if methods is None:
        methods = MPCGraphs._sort_methods_by_group([c for c in daily_regret.columns if c != 'month'])
    methods = [m for m in methods if m != 'LP']
    colors = build_label_colors({m: derive_group(m) for m in ['LP'] + methods})
    regret = daily_regret.drop(columns='month')
    regret.index = pd.to_datetime(regret.index)
    cum = regret[methods].sub(regret['LP'], axis=0).cumsum()

    fig, (ax, ax_strip) = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True,
                                       gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.08})
    ax.axhline(0, color=colors['LP'], linewidth=2.0, label='PTO', zorder=2)
    for label in methods:
        marker = GROUP_STYLES[derive_group(label)]['marker']
        ax.plot(cum.index, cum[label], color=colors[label], linewidth=1.8, label=to_latex_label(label), zorder=3)
        ax.plot(cum.index[-1], cum[label].iloc[-1], marker=marker, color=colors[label], markeredgecolor='k',
                markeredgewidth=0.5, markersize=7, zorder=4)
    ax.set_ylabel('Cumulative cost vs. PTO (€)')
    ax.legend(fontsize=LEG_FONT_SIZE, loc='upper left')

    ax_strip.bar(regret.index, regret['LP'], width=1.0, color='0.45')
    ax_strip.axhline(0, color='k', linewidth=0.5)
    ax_strip.set_ylabel('PTO daily regret\nvs. oracle (€/day)')
    ax_strip.xaxis.set_major_locator(mdates.MonthLocator())
    ax_strip.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    for a in (ax, ax_strip):
        a.grid()
        a.set_axisbelow(True)
    fig.subplots_adjust(left=0.12, right=0.97, top=0.98, bottom=0.06)
    if output_path:
        validate_output_dir(output_path)
        fig.savefig(output_path, dpi=300)
    return fig, (ax, ax_strip)


def plot_annual_cost_vs_pto(table, daily_regret, methods=None, block_days=7, n_boot=5000, seed=0, output_path=""):
    """
    Annual cost of every method relative to PTO (%). Large marker: full-period value; bar: 95% confidence interval
    from a moving-block bootstrap of the paired daily cost differences; grey dots: the single months, each relative
    to PTO in the same month. Right column: number of months in which the method is cheaper than PTO.
    """
    if methods is None:
        methods = MPCGraphs._sort_methods_by_group(list(table['method'].unique()))
    methods = [m for m in methods if m != 'LP']
    colors = build_label_colors({m: derive_group(m) for m in methods})
    cost = table.pivot(index='month', columns='method', values='cost')
    pto_total = cost['LP'].sum()
    monthly = 100 * (cost[methods].div(cost['LP'], axis=0) - 1)
    annual = 100 * (cost[methods].sum() / pto_total - 1)

    d_cost = daily_regret[methods].sub(daily_regret['LP'], axis=0).to_numpy()
    n_days = len(d_cost)
    starts = np.random.default_rng(seed).integers(0, n_days - block_days + 1, (n_boot, n_days // block_days))
    samples = (starts[:, :, None] + np.arange(block_days)).reshape(n_boot, -1)
    boot = np.array([d_cost[s].mean(axis=0) for s in samples]) * n_days * 100 / pto_total
    ci_low, ci_high = np.percentile(boot, [2.5, 97.5], axis=0)

    fig, ax = plt.subplots(figsize=(7, 6.6))
    ax.axvline(0, color='k', linewidth=1, zorder=1)
    y, y_ticks, prev_group = 0, [], derive_group(methods[0])
    for i, label in enumerate(methods):
        group = derive_group(label)
        y += 1 if group == prev_group else 1.7
        prev_group = group
        y_ticks.append(y)
        ax.scatter(monthly[label], [y] * len(monthly), s=14, color='0.72', zorder=2)
        ax.plot([ci_low[i], ci_high[i]], [y, y], color='k', linewidth=1.6, zorder=3)
        ax.scatter(annual[label], y, s=62, color=colors[label], marker=GROUP_STYLES[group]['marker'], edgecolor='k',
                   zorder=4)
        ax.annotate(f'{(monthly[label] < 0).sum()}/{len(monthly)}', (1.01, y), xycoords=('axes fraction', 'data'),
                    va='center', fontsize=9)
    ax.annotate('Months\nbelow PTO', (1.01, 1), xycoords='axes fraction', va='bottom', fontsize=8)
    ax.set_yticks(y_ticks, [to_latex_label(m) for m in methods], fontsize=9)
    ax.set_ylim(y + 0.8, 0)
    ax.set_xlabel('Actual cost vs. PTO (%)')
    ax.legend(handles=[Line2D([], [], color='0.72', marker='o', markersize=4, linestyle='', label='Single month'),
                       Line2D([], [], color='k', linewidth=1.6, label='95% CI (annual)')],
              fontsize=LEG_FONT_SIZE, loc='lower right')
    ax.grid(axis='x')
    ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.25, right=0.88, top=0.93, bottom=0.08)
    if output_path:
        validate_output_dir(output_path)
        fig.savefig(output_path, dpi=300)
    return fig, ax


def plot_hedge_vs_horizon_by_group(daily_regret, methods=None, horizons=(1, 2, 3, 5, 7, 10, 14, 21, 30, 45, 60, 90),
                                   q=0.95, output_path=""):
    """
    Same quantity as plot_hedge_vs_horizon, for a full parameter sweep: one panel per method family, with the other
    families in grey. The last point of each curve is the full-period value (mean premium vs PTO).
    """
    if methods is None:
        methods = MPCGraphs._sort_methods_by_group([c for c in daily_regret.columns if c != 'month'])
    methods = [m for m in methods if m != 'LP']
    groups = list(dict.fromkeys(derive_group(m) for m in methods))
    colors = build_label_colors({m: derive_group(m) for m in methods})
    regret = daily_regret.drop(columns='month')
    n_days = len(regret)
    tail = pd.DataFrame({k: regret.rolling(k).sum().dropna().apply(lambda s: _cvar(s, q)) / k
                         for k in horizons}).T
    tail.loc[n_days] = regret.mean()
    d_tail = tail.sub(tail['LP'], axis=0)

    n_rows = -(-len(groups) // 2)
    fig, axes = plt.subplots(n_rows, 2, figsize=(9, 3.2 * n_rows), sharex=True, sharey=True, squeeze=False)
    for ax, group in zip(axes.flat, groups):
        ax.axhline(0, color='k', linewidth=1, zorder=2)
        for label in methods:
            if derive_group(label) == group:
                ax.plot(d_tail.index, d_tail[label], color=colors[label], marker=GROUP_STYLES[group]['marker'],
                        markersize=5, markeredgecolor='k', markeredgewidth=0.5, linewidth=1.7,
                        label=to_latex_label(label), zorder=3)
            else:
                ax.plot(d_tail.index, d_tail[label], color='0.88', linewidth=1, zorder=1)
        ax.set_xscale('log')
        ax.set_xticks([1, 7, 30, 90, n_days], ['day', 'week', 'month', 'quarter', 'year'])
        ax.minorticks_off()
        ax.legend(fontsize=7.5, loc='lower right', ncol=2 if len(ax.get_legend_handles_labels()[0]) > 5 else 1)
        ax.grid()
        ax.set_axisbelow(True)
    fig.supxlabel('Accounting horizon', fontsize=11)
    fig.supylabel(rf'$\Delta$ CVaR$_{{{int(q * 100)}\%}}$ of horizon regret vs. PTO (€/day)', fontsize=11)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.98, bottom=0.1, hspace=0.06, wspace=0.04)
    if output_path:
        validate_output_dir(output_path)
        fig.savefig(output_path, dpi=300)
    return fig, axes


def plot_annual_por(table, output_path=""):
    """Price of robustness over the full period: MPCGraphs.plot_por on costs and violated volumes summed over months."""
    annual = table.groupby('method', sort=False)[['cost', 'violated_vol']].sum().reset_index()
    annual = annual.rename(columns={'method': 'label', 'cost': 'actual_cost'})
    fig, ax = MPCGraphs.plot_por(annual)
    fig.set_size_inches(9.2, 5)
    ax.set_xlabel('Annual Actual Cost (€)')
    ax.set_ylabel('Annual Violated Volume ($m^3$)')
    ax.legend(fontsize=8.5, loc='center left', bbox_to_anchor=(1.01, 0.5))
    fig.subplots_adjust(left=0.09, right=0.76, top=0.96, bottom=0.11)
    if output_path:
        validate_output_dir(output_path)
        fig.savefig(output_path, dpi=300)
    return fig, ax


if __name__ == '__main__':
    table = build_seasonal_table(SEASONAL_DIR, MONTHS, METHODS)
    print(build_seasonal_stats(table, METHODS).round(2).to_string())
    plot_paired_vs_pto(table, METHODS)
    plot_price_of_reliability(table, METHODS)
    plot_regret_vs_volatility(table, METHODS)
    plot_seasonal_strip(table, METHODS)
    daily_regret = build_daily_regret(SEASONAL_DIR, MONTHS, METHODS)
    plot_daily_hedge_by_month(daily_regret, table, METHODS)
    plot_hedge_vs_horizon(daily_regret, METHODS)
    plot_cumulative_vs_pto(daily_regret, METHODS)

    # figures over all sweep settings
    sweep_methods = list(pd.read_csv(Path(SEASONAL_DIR) / 'jan2023_hu' / 'summary.csv')['label'])
    sweep_table = build_seasonal_table(SEASONAL_DIR, MONTHS, sweep_methods)
    sweep_daily_regret = build_daily_regret(SEASONAL_DIR, MONTHS, sweep_methods)
    plot_annual_cost_vs_pto(sweep_table, sweep_daily_regret)
    plot_hedge_vs_horizon_by_group(sweep_daily_regret)
    plot_annual_por(sweep_table)


    plt.show()
