#!/usr/bin/env python3
# =============================================================================
# EARTHQUAKE SOURCE LOCATION FROM SEISMIC INTENSITY - PLOTTING
#
# Author: Miroslav HALLO, Kyoto University
# E-mail: hallo.miroslav.2a@kyoto-u.ac.jp
# Tested with: Python 3.14.4 (targeted on 3.9+), Matplotlib 3.11.2,
#              NumPy 2.5.5, GeoPandas 1.2.1
# Description: Location of the earthquake source and moment magnitude from
#              instrumental seismic intensity (historical or modern).
#              Japan: JMA Seismic Intensity Scale (Shindo), instrumental
#                     prediction is following Morikawa and Fujiwara (2013).
#                     Includes automatic Vs30 querying from J-SHIS derived
#                     database for sites without Vs30 measurements.
#              USA: Modified Mercalli Intensity (MMI), instrumental prediction
#                     by Atkinson et al. (2014) for western North America.
#              EU/Switzerland: European Macroseismic (EMS-98), PGV prediction
#                     by Bindi et al. (2011) for Mediterranean/Italy or
#                     by Cauzzi et al. (2015) for Switzerland, and conversion
#                     to instrumental intensity by Faenza and Michelini (2010).
#
# Copyright (C) 2026 Kyoto University
#
# This program is published under the GNU General Public License (GNU GPL).
#
# This program is free software: you can modify it and/or redistribute it
# or any derivative version under the terms of the GNU General Public
# License as published by the Free Software Foundation, either version 3
# of the License, or (at your option) any later version.
#
# This code is distributed in the hope that it will be useful, but WITHOUT
# ANY WARRANTY. We would like to kindly ask you to acknowledge the authors
# and don't remove their names from the code.
#
# You should have received a copy of the GNU General Public License along
# with this program. If not, see <http://www.gnu.org/licenses/>.
#
# =============================================================================

from pathlib import Path
from typing import List

import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


# =============================================================================
# CONSTANTS
# =============================================================================

# Dots per inch for output figures
DPI = 300


# =============================================================================
# FUNCTIONS
# =============================================================================

# Plot cross-sections of the PDF
def plot_slices(pdf_3d: np.ndarray, gx: np.ndarray, gy: np.ndarray,
                gz: np.ndarray, loc_ix: int, loc_iy: int, loc_iz: int,
                output_path: Path) -> None:
    """
    Plots cross-sections of the PDF at the ML/MAP location.

    Args:
        pdf_3d (np.ndarray): Resultant PDF in the 3D model space.
        gx (np.ndarray): Grid coordinates in x direction.
        gy (np.ndarray): Grid coordinates in y direction.
        gz (np.ndarray): Grid coordinates in z direction.
        loc_ix, loc_iy, loc_iz (int): Position (index) of the ML/MAP solution.
        output_path (Path): Full path for the output figure.
    Returns:
        None.
    """
    # Check int constants
    for value in (loc_ix, loc_iy, loc_iz):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError("loc_ix, loc_iy, and loc_iz must be integers!")

    # Transfer to NumPy arrays (to be safe)
    pdf_3d = np.asarray(pdf_3d)
    gx, gy, gz = np.asarray(gx), np.asarray(gy), np.asarray(gz)

    max_p = np.max(pdf_3d)
    xy_slice = pdf_3d[:, :, loc_iz].T  # Mw slice
    xz_slice = pdf_3d[:, loc_iy, :].T  # E-W vertical slice
    yz_slice = pdf_3d[loc_ix, :, :]    # N-S vertical slice

    # Create figure
    plt.rcParams.update({
        'font.size': 14,
        'xtick.labelsize': 14,
        'ytick.labelsize': 14,
        'axes.labelsize': 16,
        'axes.titlesize': 16,
    })
    fig = plt.figure(figsize=(12, 10), facecolor='w')
    fig.canvas.draw()

    # Subplot 1: Mw slice
    ax1 = fig.add_subplot(2, 2, 1)
    im1 = ax1.imshow(xy_slice, extent=[gx[0], gx[-1], gy[0], gy[-1]],
                     origin='lower', cmap='magma_r', vmin=0, vmax=max_p,
                     aspect='equal')
    ax1.plot(0, 0, 'g+', markersize=10, label='Reference')
    ax1.set_xlabel('Easting (km)')
    ax1.set_ylabel('Northing (km)')
    ax1.set_facecolor([0.9, 0.9, 0.9])
    pos1 = ax1.get_position()

    # Subplot 2: Vertical Slice N-S
    ax2 = fig.add_subplot(2, 2, 2, sharey=ax1)
    ax2.imshow(yz_slice, extent=[gz[0], gz[-1], gy[0], gy[-1]],
               origin='lower', cmap='magma_r', vmin=0, vmax=max_p,
               aspect='auto')
    ax2.set_xlabel('$M_w$')
    ax2.set_ylabel('Northing (km)')
    ax2.invert_xaxis()
    ax2.set_facecolor([0.9, 0.9, 0.9])
    pos2 = ax2.get_position()
    ax2.set_position([pos2.x0, pos1.y0, pos2.width, pos1.height])

    # Subplot 3: Vertical Slice E-W
    ax3 = fig.add_subplot(2, 2, 3, sharex=ax1)
    ax3.imshow(xz_slice, extent=[gx[0], gx[-1], gz[0], gz[-1]],
               origin='lower', cmap='magma_r', vmin=0, vmax=max_p,
               aspect='auto')
    ax3.set_xlabel('Easting (km)')
    ax3.set_ylabel('$M_w$')
    ax3.set_facecolor([0.9, 0.9, 0.9])
    pos3 = ax3.get_position()
    ax3.set_position([pos1.x0, pos3.y0, pos1.width, pos3.height])

    # Subplot 4: Legend and Info
    ax4 = fig.add_subplot(2, 2, 4)
    ax4.axis('off')
    info_text = (
        "Posterior PDF\n"
        "Cross-sections at ML/MAP\n\n"
        f"Slice at $M_w$ = {gz[loc_iz]:.2f}\n"
        f"N-S slice at Easting {gx[loc_ix]:.1f} km\n"
        f"E-W slice at Northing {gy[loc_iy]:.1f} km"
    )
    ax4.text(0, 0.5, info_text, transform=ax4.transAxes, fontsize=16,
             verticalalignment='center')

    # Colorbar
    cbar_ax = fig.add_axes([pos2.x0, pos3.y0 + 0.05, pos2.width * 0.8, 0.02])
    cb = fig.colorbar(im1, cax=cbar_ax, orientation='horizontal')
    cb.set_label('Probability Mass')
    cb.formatter = ticker.ScalarFormatter(useMathText=True)
    cb.formatter.set_scientific(True)
    cb.formatter.set_powerlimits((0, 0))
    cb.update_ticks()

    plt.savefig(output_path, dpi=DPI, bbox_inches='tight')
    print(f"[+] SUCCESS: Saved to {output_path}")
    plt.close(fig)


# -----------------------------------------------------------------------------
# Plot posterior marginal PDF
def plot_marginal_pdf(pdf_3d: np.ndarray, gx: np.ndarray, gy: np.ndarray,
                      gz: np.ndarray, loc_ml: List[float], loc_pm: List[float],
                      output_path: Path) -> None:
    """
    Plots marginal 2D PDFs.

    Args:
        pdf_3d (np.ndarray): Resultant PDF in the 3D model space.
        gx (np.ndarray): Grid coordinates in x direction.
        gy (np.ndarray): Grid coordinates in y direction.
        gz (np.ndarray): Grid coordinates in z direction.
        loc_ml (List[float]): [x, y, Mw] of ML/MAP solution.
        loc_pm (List[float]): [x, y, Mw] of PM solution.
        output_path (Path): Full path for the output figure.
    Returns:
        None.
    """
    # Transfer to NumPy arrays (to be safe)
    pdf_3d = np.asarray(pdf_3d)
    gx, gy, gz = np.asarray(gx), np.asarray(gy), np.asarray(gz)

    # Compute marginal PDF
    xy_2d = np.sum(pdf_3d, axis=2).T  # Sum over Mw
    xz_2d = np.sum(pdf_3d, axis=1).T  # Sum over Northing
    yz_2d = np.sum(pdf_3d, axis=0)    # Sum over Easting
    # Normalization of PDF to relative density (0-1)
    xy_2d = xy_2d / np.max(xy_2d)
    xz_2d = xz_2d / np.max(xz_2d)
    yz_2d = yz_2d / np.max(yz_2d)
    # Max marginal PDF
    max_p = 1.0

    # Create figure
    plt.rcParams.update({
        'font.size': 14,
        'xtick.labelsize': 14,
        'ytick.labelsize': 14,
        'axes.labelsize': 16,
        'axes.titlesize': 16,
    })
    fig = plt.figure(figsize=(12, 10), facecolor='w')
    fig.canvas.draw()

    # Subplot 1: Mw
    ax1 = fig.add_subplot(2, 2, 1)
    im1 = ax1.imshow(xy_2d, extent=[gx[0], gx[-1], gy[0], gy[-1]],
                     origin='lower', cmap='magma_r', vmin=0, vmax=max_p,
                     aspect='equal')
    ax1.plot(0, 0, 'g+', markersize=10, label='Reference')
    ax1.plot(loc_ml[0], loc_ml[1], 'x', color='#cc3333', markersize=8,
             markeredgewidth=1.5)
    ax1.plot(loc_pm[0], loc_pm[1], 'o', color='#3333cc', markersize=8,
             markeredgewidth=1.5, markerfacecolor='none')
    ax1.set_xlabel('Easting (km)')
    ax1.set_ylabel('Northing (km)')
    ax1.set_facecolor([0.9, 0.9, 0.9])
    pos1 = ax1.get_position()

    # Subplot 2: Vertical N-S
    ax2 = fig.add_subplot(2, 2, 2, sharey=ax1)
    ax2.imshow(yz_2d, extent=[gz[0], gz[-1], gy[0], gy[-1]],
               origin='lower', cmap='magma_r', vmin=0, vmax=max_p,
               aspect='auto')
    ax2.plot(loc_ml[2], loc_ml[1], 'x', color='#cc3333', markersize=8,
             markeredgewidth=1.5)
    ax2.plot(loc_pm[2], loc_pm[1], 'o', color='#3333cc', markersize=8,
             markeredgewidth=1.5, markerfacecolor='none')
    ax2.set_xlabel('$M_w$')
    ax2.set_ylabel('Northing (km)')
    ax2.invert_xaxis()
    ax2.set_facecolor([0.9, 0.9, 0.9])
    pos2 = ax2.get_position()
    ax2.set_position([pos2.x0, pos1.y0, pos2.width, pos1.height])

    # Subplot 3: Vertical E-W
    ax3 = fig.add_subplot(2, 2, 3, sharex=ax1)
    ax3.imshow(xz_2d, extent=[gx[0], gx[-1], gz[0], gz[-1]],
               origin='lower', cmap='magma_r', vmin=0, vmax=max_p,
               aspect='auto')
    ax3.plot(loc_ml[0], loc_ml[2], 'x', color='#cc3333', markersize=8,
             markeredgewidth=1.5)
    ax3.plot(loc_pm[0], loc_pm[2], 'o', color='#3333cc', markersize=8,
             markeredgewidth=1.5, markerfacecolor='none')
    ax3.set_xlabel('Easting (km)')
    ax3.set_ylabel('$M_w$')
    ax3.set_facecolor([0.9, 0.9, 0.9])
    pos3 = ax3.get_position()
    ax3.set_position([pos1.x0, pos3.y0, pos1.width, pos3.height])

    # Subplot 4: Legend
    ax4 = fig.add_subplot(2, 2, 4)
    ax4.axis('off')
    ax4.set_xlim(0, 1)
    ax4.set_ylim(0, 1)
    ax4.plot(0.1, 0.8, 'x', color='#cc3333', markersize=8,
             markeredgewidth=1.5)
    ax4.text(0.2, 0.8, 'ML/MAP solution', verticalalignment='center',
             fontsize=16)
    ax4.plot(0.1, 0.7, 'o', color='#3333cc', markersize=8,
             markeredgewidth=1.5, markerfacecolor='none')
    ax4.text(0.2, 0.7, 'PM solution', verticalalignment='center', fontsize=16)
    ax4.text(0.1, 0.9, 'Posterior Marginal PDF', verticalalignment='center',
             fontsize=16)

    # Colorbar
    cbar_ax = fig.add_axes([pos2.x0, pos3.y0 + 0.05, pos2.width * 0.8, 0.02])
    cb = fig.colorbar(im1, cax=cbar_ax, orientation='horizontal')
    cb.set_label('Relative Marginal Probability Density')
    cb.formatter = ticker.ScalarFormatter(useMathText=True)
    cb.formatter.set_scientific(True)
    cb.formatter.set_powerlimits((0, 0))
    cb.update_ticks()

    plt.savefig(output_path, dpi=DPI, bbox_inches='tight')
    print(f"[+] SUCCESS: Saved to {output_path}")
    plt.close(fig)


# -----------------------------------------------------------------------------
# Plot data misfits
def plot_misfits(loc_ml: List[float], x_st: np.ndarray, y_st: np.ndarray,
                 i_misfit: np.ndarray, i_colors: np.ndarray, output_path: Path,
                 s_radius: float) -> None:
    """
    Plots the intensity data misfits.

    Args:
        loc_ml (List[float]): [x, y, Mw] - ML/MAP solution [km].
        x_st, y_st (np.ndarray): All station coordinates [km].
        i_misfit (np.ndarray): Array of residuals (observed - synthetic).
        i_colors (np.ndarray): RGB colors for all station.
        output_path (Path): Full path for the output figure.
        s_radius (float): Radius of the source [km].
    Returns:
        None.
    """
    # Check float constant
    if isinstance(s_radius, bool) or not isinstance(s_radius, (int, float)):
        raise ValueError("s_radius must be a number (float or int)!")
    s_radius = float(s_radius)

    # Transfer to NumPy arrays (to be safe)
    x_st, y_st = np.asarray(x_st), np.asarray(y_st)
    i_misfit, i_colors = np.asarray(i_misfit), np.asarray(i_colors)

    # Prepare epicentral distances
    r0_true = np.sqrt((loc_ml[0] - x_st)**2 + (loc_ml[1] - y_st)**2)
    r0 = np.maximum(r0_true - s_radius, 0.0)

    # Create figure
    plt.rcParams.update({
        'font.size': 11,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'axes.labelsize': 13,
        'axes.titlesize': 13,
    })
    fig, ax = plt.subplots(figsize=(8, 5), facecolor='w')
    ax.scatter(r0, i_misfit, c=i_colors, s=50, edgecolors='k',
               linewidths=0.5, zorder=3)
    ax.set_xscale('symlog', linthresh=10.0)
    major_ticks = [0, 10, 100, 1000]
    ax.set_xticks(major_ticks)
    minor_ticks = []
    minor_ticks.extend(range(1, 10))
    minor_ticks.extend([10 * i for i in range(2, 10)])
    minor_ticks.extend([100 * i for i in range(2, 10)])
    ax.set_xticks(minor_ticks, minor=True)
    ax.axhline(0, color='0.6', linestyle='--', linewidth=1, zorder=1)
    ax.axhline(1, color='0.6', linestyle=':', linewidth=0.8, zorder=1)
    ax.axhline(-1, color='0.6', linestyle=':', linewidth=0.8, zorder=1)

    # Titles
    ax.set_title('The ML/MAP solution misfit', fontweight='normal')
    ax.set_ylabel('Instrumental intensity misfits\n(positive: obs > sim)')
    if s_radius > 0.0:
        ax.set_xlabel('Joyner-Boore distance (km)')
    else:
        ax.set_xlabel('Epicentral distance (km)')

    # Box formating
    ax.set_axisbelow(False)
    ax.spines['top'].set_visible(True)
    ax.spines['right'].set_visible(True)
    if np.min(r0) > 10.0:
        x_min = 10.0
    else:
        x_min = -0.5
    if np.max(r0) < 10.0:
        x_max = 10.0
    else:
        x_max = np.max(r0) * 1.2
    ax.set_xlim(left=x_min, right=x_max)
    y_max = np.max(np.abs(i_misfit))
    ax.set_ylim(-y_max * 1.1, y_max * 1.1)

    # Text info
    if s_radius > 0.0:
        source_text = f" Source with radius of {s_radius:3.1f} km"
    else:
        source_text = " Point source"
    ax.text(x_min, y_max * 1.05, source_text, color='#333333',
            va='top', ha='left', fontsize=10, family='monospace')

    plt.savefig(output_path, dpi=DPI, bbox_inches='tight')
    print(f"[+] SUCCESS: Saved to {output_path}")
    plt.close(fig)


# -----------------------------------------------------------------------------
# Plot map with stations
def plot_station_map(data: gpd.GeoDataFrame, loc_ml: List[float],
                     loc_pm: List[float], loc_res_wgs: List[float],
                     loc_pm_wgs: List[float], gx: np.ndarray, gy: np.ndarray,
                     legend_levels: List[tuple], output_path: Path) -> None:
    """
    Plots the map of stations and the location results.

    Args:
        data (gpd.GeoDataFrame): Dataframe containing station coords & colors.
        loc_ml (List[float]): [x, y, Mw] of ML/MAP solution.
        loc_pm (List[float]): [x, y, Mw] of PM solution.
        loc_res_wgs (List[float]): [Lat, Lon, Mw] of ML/MAP solution.
        loc_pm_wgs (List[float]): [Lat, Lon, Mw] of PM solution.
        gx (np.ndarray): Grid coordinates in x direction.
        gy (np.ndarray): Grid coordinates in y direction.
        legend_levels (List[tuple]): List of (label, color) for the legend.
        output_path (Path): Full path for the output figure.
    Returns:
        None.
    """
    # Transfer to NumPy arrays (to be safe)
    gx, gy = np.asarray(gx), np.asarray(gy)

    # Create figure
    plt.rcParams.update({
        'font.size': 11,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'axes.labelsize': 13,
        'axes.titlesize': 13,
    })
    fig, ax = plt.subplots(figsize=(12, 5), facecolor='w')

    # Plot stations
    station_colors = np.array(data['color'].tolist())
    ax.scatter(data['x_km'], data['y_km'], c=station_colors, marker='s',
               linewidths=0.1, edgecolors='k', s=50, zorder=4)
    # ML/MAP solution
    ax.plot(loc_ml[0], loc_ml[1], 'x', color='#cc3333', markersize=10,
            markeredgewidth=1.0, label='ML/MAP sol.', zorder=6)
    # PM solution
    ax.plot(loc_pm[0], loc_pm[1], 'o', color='#3333cc', markersize=10,
            markeredgewidth=1.0, markerfacecolor='none', label='PM solution',
            zorder=6)
    # Search area
    grid_rect_x = [gx[0], gx[-1], gx[-1], gx[0], gx[0]]
    grid_rect_y = [gy[0], gy[0], gy[-1], gy[-1], gy[0]]
    ax.plot(grid_rect_x, grid_rect_y, color='#33cc33', linewidth=1.5,
            label='Search area', zorder=2)

    # Proxy artists
    for label, color in legend_levels:
        if color is None:
            ax.scatter([], [], c='none', marker='s', s=0, label=label)
        else:
            ax.scatter([], [], c=[color], marker='s', linewidths=0.1,
                       edgecolors='k', s=50, label=label)

    # Format
    ax.set_aspect('equal')
    xlims = ax.get_xlim()
    ylims = ax.get_ylim()
    dx = xlims[1] - xlims[0]
    dy = ylims[1] - ylims[0]
    new_xlim = [xlims[0] - 0.02 * dx, xlims[1] + 0.02 * dx]
    new_ylim = [ylims[0] - 0.02 * dy, ylims[1] + 0.02 * dy]
    ax.set_xlim(new_xlim)
    ax.set_ylim(new_ylim)

    # Text info
    ml_text = (f" ML/MAP solution\n"
               f" Lat{loc_res_wgs[0]:9.4f}\n"
               f" Lon{loc_res_wgs[1]:9.4f}\n"
               f" $M_w$  {loc_res_wgs[2]:4.1f}")

    pm_text = (f" PM solution\n"
               f" Lat{loc_pm_wgs[0]:9.4f}\n"
               f" Lon{loc_pm_wgs[1]:9.4f}\n"
               f" $M_w$  {loc_pm_wgs[2]:4.1f}")
    ax.text(new_xlim[0], new_ylim[0], ml_text, color='#cc3333',
            va='bottom', ha='left', fontsize=10, family='monospace')
    ax.text(new_xlim[0], new_ylim[1], pm_text, color='#3333cc',
            va='top', ha='left', fontsize=10, family='monospace')

    # Labels
    ax.set_title('Data points and location solution', fontweight='normal')
    ax.set_xlabel('Easting (km)')
    ax.set_ylabel('Northing (km)')
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(loc='upper left', bbox_to_anchor=(1.05, 1), borderaxespad=0.0,
              frameon=True, edgecolor='k', fontsize=10)

    plt.savefig(output_path, dpi=DPI, bbox_inches='tight')
    print(f"[+] SUCCESS: Saved to {output_path}")
    plt.close(fig)
