"""Digitize hysteresis figures in a folder and calculate their envelopes.

Put this standalone script beside the figures and run:
    python hysteresis_figure_digitizer.py

Choose Plot Digitizer or Easy Plot in the app window, or run a command-line batch:
    python hysteresis_figure_digitizer.py --folder "C:\\path\\to\\figures"

Plot Digitizer scans common raster image formats, saves point/envelope CSVs and
reconstruction plots in an Output subfolder, and skips its own generated
images. Easy Plot reads Excel, CSV, and NPZ data and saves selected graphs
beside the source files. For ordered displacement data in mm, its envelope
keeps one largest point per displacement level, pooling all cycles at that level
(levels within the envelope's displacement level tolerance, default 0.4, count as
the same), and plots both branches as one line. For Excel
data pairs, the first-row cell immediately left of the X column provides
the series legend. A single numeric column is plotted as y values against
x = 1, 2, 3, ..., with the x-axis title set in Easy Plot. Bar graphs use the
text cell left of each value as that bar's label. Axis values in digitized images are calibrated
automatically from tick labels with Tesseract OCR. Images that cannot be
calibrated are reported and skipped. Both GUI modes provide independent
controls for showing the grid, x=0 and y=0 lines, and legend. Axis bounds
and tick intervals can be adjusted or reset to automatic data-based values.
Legends are omitted for single-pair plots. Figure titles are hidden by
default. Easy Plot creates a separate figure for each data pair unless
combining is selected.
Use Styles in either GUI to save named eight-pair color, line, marker,
opacity, and appearance presets. Separate graphs use pair 1; combined
graphs use the styles in order. The last applied preset is shared between
the two tools. Saved presets can be deleted in Styles; the Default preset
cannot be deleted. Styles can be exported to and imported from the Styles
folder next to this script so users can share them. Journal presets are provided for a single figure or two
figures per row and are sized to fit Word pages with 1-inch margins.
Install numpy, matplotlib, pillow, openpyxl, pytesseract, and Tesseract OCR.
If Tesseract is not on PATH, provide its executable with --tesseract-cmd.
"""

from pathlib import Path
import argparse
import base64
import csv
import functools
import importlib.util
import io
import json
import os
import queue
import re
import shutil
import sys
import tempfile
import textwrap
import threading
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator, MultipleLocator
from zipfile import BadZipFile

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# Windows CJK fonts cover Japanese characters (e.g. halfwidth ー) that DejaVu Sans lacks.
plt.rcParams["font.family"] = ["DejaVu Sans", "Yu Gothic", "MS Gothic"]


def otsu_threshold(grayscale):
	histogram = np.bincount(grayscale.ravel(), minlength=256)
	total = grayscale.size
	intensity_sum = np.dot(np.arange(256), histogram)
	background_count = 0
	background_sum = 0
	best_variance = -1
	best_threshold = 0
	for threshold in range(256):
		background_count += histogram[threshold]
		background_sum += threshold * histogram[threshold]
		foreground_count = total - background_count
		if background_count == 0 or foreground_count == 0:
			continue
		background_mean = background_sum / background_count
		foreground_mean = (intensity_sum - background_sum) / foreground_count
		variance = (
			background_count * foreground_count
			* (background_mean - foreground_mean) ** 2
		)
		if variance > best_variance:
			best_variance = variance
			best_threshold = threshold
	return best_threshold


def detect_plot_frame(grayscale):
	height, width = grayscale.shape
	dark = grayscale < 245
	x_start, x_end = int(width * 0.02), int(width * 0.98)
	y_start, y_end = int(height * 0.02), int(height * 0.98)

	def find_line_positions(profiles, minimum_support, minimum_run):
		positions = []
		for position, profile in enumerate(profiles):
			dark_pixels = np.flatnonzero(profile)
			if len(dark_pixels) < minimum_support:
				continue
			runs = np.split(
				dark_pixels, np.flatnonzero(np.diff(dark_pixels) > 1) + 1
			)
			if max(map(len, runs)) >= minimum_run:
				positions.append(position)
		return np.asarray(positions, dtype=int)

	horizontal_region = dark[:, x_start:x_end]
	vertical_region = dark[y_start:y_end, x_start:]
	horizontal = find_line_positions(
		horizontal_region,
		horizontal_region.shape[1] * 0.3,
		horizontal_region.shape[1] * 0.2,
	)
	vertical = find_line_positions(
		vertical_region.T,
		vertical_region.shape[0] * 0.3,
		vertical_region.shape[0] * 0.2,
	) + x_start
	if len(horizontal) < 2 or len(vertical) < 2:
		return None
	top, bottom = int(horizontal[0]), int(horizontal[-1])
	left, right = int(vertical[0]), int(vertical[-1])
	if bottom - top < height * 0.2 or right - left < width * 0.2:
		return None
	return left, right, top, bottom


def detect_axis_lines(grayscale):
	"""Find the x and y axis lines for plots without a closed box.

	Returns (left, right, top, bottom, x_row, y_col) or None.
	"""
	height, width = grayscale.shape
	dark = grayscale <= otsu_threshold(grayscale)
	row_counts = dark.sum(axis=1)
	col_counts = dark.sum(axis=0)
	x_row = int(np.argmax(row_counts))
	y_col = int(np.argmax(col_counts))
	if row_counts[x_row] < width * 0.4 or col_counts[y_col] < height * 0.3:
		return None

	def longest_run(profile, max_gap):
		ones = np.flatnonzero(profile)
		breaks = np.flatnonzero(np.diff(ones) > max_gap)
		starts = np.r_[ones[0], ones[breaks + 1]]
		ends = np.r_[ones[breaks], ones[-1]]
		index = int(np.argmax(ends - starts))
		return int(starts[index]), int(ends[index])

	# Anti-aliasing and tick marks break the line, so measure its extent over a small band.
	x_band = dark[max(0, x_row - 2):x_row + 3].any(axis=0)
	y_band = dark[:, max(0, y_col - 2):y_col + 3].any(axis=1)
	left, right = longest_run(x_band, max(6, round(width * 0.02)))
	top, bottom = longest_run(y_band, max(6, round(height * 0.02)))
	if right - left < width * 0.4 or bottom - top < height * 0.3:
		return None
	return left, right, top, bottom, x_row, y_col


def detect_zero_axis_strokes(grayscale, frame, zero_x, zero_y, threshold):
	left, right, top, bottom = frame
	x_margin = max(3, int((right - left) * 0.03))
	y_margin = max(3, int((bottom - top) * 0.03))
	x_region = slice(left + x_margin, right - x_margin)
	y_region = slice(top + y_margin, bottom - y_margin)
	dark = grayscale <= threshold

	def find_stroke(profile, expected, support_length, coverage, profile_fraction=0.6):
		radius = max(2, int(round(len(profile) * 0.005)))
		start = max(0, int(round(expected)) - radius)
		stop = min(len(profile), int(round(expected)) + radius + 1)
		local = profile[start:stop]
		if not len(local):
			return np.array([], dtype=int)
		peak = int(local.max())
		if peak < support_length * coverage:
			return np.array([], dtype=int)
		return np.flatnonzero(local >= peak * profile_fraction) + start

	vertical_profile = dark[y_region, :].sum(axis=0)
	horizontal_profile = dark[:, x_region].sum(axis=1)
	vertical_columns = find_stroke(
		vertical_profile,
		zero_x,
		y_region.stop - y_region.start,
		coverage=0.55,
		profile_fraction=0.8,
	)
	horizontal_rows = find_stroke(
		horizontal_profile,
		zero_y,
		x_region.stop - x_region.start,
		coverage=0.55,
		profile_fraction=0.8,
	)
	return vertical_columns, horizontal_rows


def remove_axis_strokes(mask, grayscale, vertical_columns, horizontal_rows, threshold):
	min_horizontal_run = max(12, round(mask.shape[1] * 0.2))
	min_vertical_run = max(12, round(mask.shape[0] * 0.2))
	horizontal_gap = max(2, round(mask.shape[1] * 0.01))
	vertical_gap = max(2, round(mask.shape[0] * 0.01))

	for row in np.unique(horizontal_rows):
		if not 0 <= row < mask.shape[0]:
			continue
		columns = np.flatnonzero(grayscale[row] < 245)
		groups = np.split(
			columns, np.flatnonzero(np.diff(columns) > horizontal_gap + 1) + 1
		)
		for group in groups:
			if len(group) and group[-1] - group[0] + 1 >= min_horizontal_run:
				mask[row, group] = False

	for col in np.unique(vertical_columns):
		if not 0 <= col < mask.shape[1]:
			continue
		rows = np.flatnonzero(grayscale[:, col] < 245)
		groups = np.split(
			rows, np.flatnonzero(np.diff(rows) > vertical_gap + 1) + 1
		)
		for group in groups:
			if len(group) and group[-1] - group[0] + 1 >= min_vertical_run:
				mask[group, col] = False


def remove_frame_tick_marks(mask, grayscale, frame, threshold):
	left, right, top, bottom = frame
	dark = grayscale <= threshold
	max_tick_depth = max(4, round(min(right - left, bottom - top) * 0.03))
	frame_dark = grayscale < 245
	frame_width = right - left - 4
	frame_height = bottom - top - 4

	for offset in range(max_tick_depth + 1):
		for row in (top + offset, bottom - offset):
			if (
				0 <= row < mask.shape[0]
				and frame_dark[row, left + 2:right - 2].sum() >= frame_width * 0.3
			):
				mask[row, :] = False
		for col in (left + offset, right - offset):
			if (
				0 <= col < mask.shape[1]
				and frame_dark[top + 2:bottom - 2, col].sum() >= frame_height * 0.3
			):
				mask[:, col] = False

	# Axis tick marks repeat at a regular spacing along the frame. Use that
	# pattern to remove short marks even when antialiasing breaks their contact
	# with the border.
	tick_band = frame_dark[
		max(top + 1, bottom - max_tick_depth):bottom, left + 2:right - 2
	].copy()
	for index, row in enumerate(
		range(max(top + 1, bottom - max_tick_depth), bottom)
	):
		if frame_dark[row, left + 2:right - 2].sum() >= frame_width * 0.3:
			tick_band[index, :] = False
	profile = tick_band.sum(axis=0)
	candidate_columns = np.flatnonzero(profile >= 2) + left + 2
	groups = []
	for col in candidate_columns:
		if groups and col - groups[-1][-1] <= 2:
			groups[-1].append(int(col))
		else:
			groups.append([int(col)])
	centers = np.array(
		[int(round(np.mean(group))) for group in groups if len(group) <= 5]
	)
	min_spacing = max(8, (right - left) * 0.035)
	max_spacing = (right - left) * 0.2
	gaps = np.diff(centers)
	gaps = gaps[(gaps >= min_spacing) & (gaps <= max_spacing)]
	if len(gaps) >= 3:
		spacing = float(np.median(gaps))
		tick_centers = np.array([], dtype=int)
		for anchor in centers:
			aligned = centers[
				np.abs((centers - anchor) / spacing - np.round((centers - anchor) / spacing)) < 0.2
			]
			if len(aligned) > len(tick_centers):
				tick_centers = aligned
		for col in tick_centers:
			mask[
				max(top + 1, bottom - max_tick_depth):bottom,
				max(left + 1, col - 2):min(right, col + 3),
			] = False

	for col in range(left + 1, right):
		for boundary, step in ((top, 1), (bottom, -1)):
			start = boundary + step
			stop = start
			while (
				0 <= stop < dark.shape[0]
				and abs(stop - boundary) <= max_tick_depth
				and dark[stop, col]
			):
				stop += step
			if stop != start:
				end = stop - step
				if abs(end - start) + 1 <= max_tick_depth:
					mask[min(start, end):max(start, end) + 1, col] = False

	for row in range(top + 1, bottom):
		for boundary, step in ((left, 1), (right, -1)):
			start = boundary + step
			stop = start
			while (
				0 <= stop < dark.shape[1]
				and abs(stop - boundary) <= max_tick_depth
				and dark[row, stop]
			):
				stop += step
			if stop != start:
				end = stop - step
				if abs(end - start) + 1 <= max_tick_depth:
					mask[row, min(start, end):max(start, end) + 1] = False


def remove_axis_tick_marks(mask, frame, y_tick_rows):
	left, right, top, bottom = frame
	tick_width = max(4, round(min(right - left, bottom - top) * 0.03))
	for row in y_tick_rows:
		center = int(round(row))
		mask[
			max(top + 1, center - 2):min(bottom, center + 3),
			left + 1:min(right, left + tick_width + 1),
		] = False
		mask[
			max(top + 1, center - 2):min(bottom, center + 3),
			max(left + 1, right - tick_width):right,
		] = False


def remove_small_components(mask, minimum_size=10):
	remaining = set(zip(*np.nonzero(mask)))
	while remaining:
		root = remaining.pop()
		component = [root]
		stack = [root]
		while stack:
			row, col = stack.pop()
			for row_offset in (-1, 0, 1):
				for col_offset in (-1, 0, 1):
					neighbor = (row + row_offset, col + col_offset)
					if (row_offset or col_offset) and neighbor in remaining:
						remaining.remove(neighbor)
						stack.append(neighbor)
						component.append(neighbor)
		if len(component) < minimum_size:
			rows, cols = zip(*component)
			mask[rows, cols] = False


COLOUR_PALETTE = {
	"red": (220, 40, 40),
	"dark_red": (130, 0, 0),
	"orange": (255, 140, 0),
	"yellow": (230, 190, 0),
	"olive": (120, 130, 0),
	"lime": (120, 210, 40),
	"green": (40, 160, 60),
	"dark_green": (0, 90, 30),
	"teal": (0, 128, 128),
	"cyan": (0, 180, 200),
	"blue": (40, 80, 200),
	"navy": (0, 0, 120),
	"purple": (128, 60, 160),
	"magenta": (200, 50, 160),
	"pink": (255, 130, 180),
	"brown": (140, 80, 30),
}
# Pixels with channel spread below this are treated as grey, not coloured.
COLOUR_MIN_CHROMA = 40
# Share of non-white ink that must be chromatic for a figure to count as colour.
COLOUR_FIGURE_MIN_SHARE = 0.05
# Curve colours whose white-subtracted directions differ by less than this (degrees) are merged.
COLOUR_MERGE_ANGLE = 4


def colour_name(rgb):
	return min(
		COLOUR_PALETTE,
		key=lambda name: sum((a - b) ** 2 for a, b in zip(rgb, COLOUR_PALETTE[name])),
	)


def find_coloured_clusters(image, region, minimum_pixels=30):
	# Chroma (max minus min channel) also catches dark and pale shades that
	# HSV saturation thresholds miss.
	rgb = image.astype(np.float64)
	chroma = rgb.max(axis=2) - rgb.min(axis=2)
	coloured = region & (chroma >= COLOUR_MIN_CHROMA)
	labelled = np.full(region.shape, -1)
	if not coloured.any():
		return coloured, []
	pixels = rgb[coloured]
	# Anti-aliasing blends a line colour with white, which keeps the direction of
	# (255 - pixel) fixed. Grouping by that direction keeps the light edges of a
	# line with the line, while similar-looking lines still stay apart.
	directions = 255 - pixels
	directions /= np.linalg.norm(directions, axis=1, keepdims=True)
	keys, counts = np.unique(
		np.round(directions * 100).astype(int), axis=0, return_counts=True
	)
	merge_cosine = np.cos(np.radians(COLOUR_MERGE_ANGLE))
	seeds = []
	for index in np.argsort(-counts):
		if counts[index] < minimum_pixels:
			break
		seed = keys[index] / np.linalg.norm(keys[index])
		if all(seed @ other < merge_cosine for other in seeds):
			seeds.append(seed)
	if not seeds:
		return coloured, []
	labels = (directions @ np.array(seeds).T).argmax(axis=1)
	labelled[coloured] = labels
	chroma_values = chroma[coloured]
	clusters = []
	for index in range(len(seeds)):
		members = labels == index
		if members.sum() < minimum_pixels:
			continue
		# The most saturated members give the line's true colour, not its tints.
		strongest = chroma_values[members] >= np.percentile(chroma_values[members], 75)
		centre = pixels[members][strongest].mean(axis=0)
		clusters.append((centre, labelled == index))
	return labelled >= 0, clusters


def write_wide_csv(path, columns):
	# A text value (such as a colour code) is written once, in the first data row.
	length = max(1 if isinstance(values, str) else len(values) for _, values in columns)
	with path.open("w", newline="", encoding="utf-8") as file:
		writer = csv.writer(file)
		writer.writerow([header for header, _ in columns])
		for row in range(length):
			writer.writerow([
				(values if row == 0 else "") if isinstance(values, str)
				else f"{values[row]:.10g}"
				if row < len(values) and np.isfinite(values[row]) else ""
				for _, values in columns
			])


def write_rows_csv(path, header, rows):
	with path.open("w", newline="", encoding="utf-8") as file:
		writer = csv.writer(file)
		writer.writerow(header)
		writer.writerows(rows)


def colour_hex(rgb):
	return "#{:02x}{:02x}{:02x}".format(*np.clip(np.round(rgb), 0, 255).astype(int))


def series_header(axis_label, series_name):
	# Easy Plot reads the text after ' | ' as the series name.
	return f"{axis_label} | {series_name}"


def build_colour_recreated_figure(
	colour_series, xmin, xmax, ymin, ymax, style_options, show_title, show_grid,
	show_axes, axis_options, show_legend, x_label, y_label, line_graph=False,
):
	colours = [tuple(float(c) for c in rgb / 255) for _, rgb, _, _ in colour_series]
	fig = Figure()
	ax = fig.add_subplot()
	apply_figure_size(fig, style_options)
	for index, ((name, _, x, y), colour) in enumerate(zip(colour_series, colours)):
		if line_graph:
			ax.plot(x, y, label=name, **series_line_style(style_options, index, colour))
		else:
			ax.scatter(x, y, label=name, **series_scatter_style(style_options, index, colour))
	handles = [
		Line2D([], [], marker="o", linestyle="none", color=colour, label=name)
		for (name, *_), colour in zip(colour_series, colours)
	]
	ax.set(
		xlabel=x_label,
		ylabel=y_label,
		title=wrap_figure_title("Digitized coloured curves", fig, style_options) if show_title else "",
		xlim=(min(xmin, xmax), max(xmin, xmax)),
		ylim=(min(ymin, ymax), max(ymin, ymax)),
	)
	apply_axis_font_sizes(ax, style_options)
	set_graph_visibility(ax, show_grid, show_axes)
	apply_axis_options(ax, axis_options)
	set_graph_legend(
		ax, len(colour_series), show_legend, handles=handles,
		**legend_options(style_options),
	)
	fig.tight_layout()
	return fig


def save_colour_outputs(
	output, colour_series, xmin, xmax, ymin, ymax, style_options,
	show_title, show_grid, show_axes, axis_options, show_legend, save_envelope,
	x_label, y_label, line_graph=False,
):
	points_columns = []
	envelope_columns = []
	envelopes = []
	for name, rgb, x, y in colour_series:
		hex_colour = colour_hex(rgb)
		points_columns += [
			(series_header(x_label, name), x),
			(series_header(y_label, name), y),
			(series_header("Colour", name), hex_colour),
		]
		envelope_x, positive, negative = calculate_envelope(x, y)
		envelopes.append((envelope_x, positive, negative))
		envelope_columns += [
			(series_header(x_label, f"{name} positive envelope"), envelope_x),
			(series_header(y_label, f"{name} positive envelope"), positive),
			(series_header("Colour", f"{name} positive envelope"), hex_colour),
			(series_header(x_label, f"{name} negative envelope"), envelope_x),
			(series_header(y_label, f"{name} negative envelope"), negative),
			(series_header("Colour", f"{name} negative envelope"), hex_colour),
		]
	write_wide_csv(output.with_name(output.name + "_colours_points.csv"), points_columns)
	write_wide_csv(output.with_name(output.name + "_colours_envelope.csv"), envelope_columns)
	colours = [tuple(float(c) for c in rgb / 255) for _, rgb, _, _ in colour_series]

	build = functools.partial(
		build_colour_recreated_figure, colour_series=colour_series, xmin=xmin,
		xmax=xmax, ymin=ymin, ymax=ymax, show_title=show_title,
		show_grid=show_grid, show_axes=show_axes, axis_options=axis_options,
		show_legend=show_legend, x_label=x_label, y_label=y_label,
		line_graph=line_graph,
	)
	recreated_path = output.with_name(output.name + "_colours_recreated.png")
	build(style_options=style_options).savefig(recreated_path, dpi=PLOT_EXPORT_DPI)
	preview = {
		"path": recreated_path, "build": functools.partial(build, style_options=style_options),
		"style": style_options, "has_legend": bool(show_legend and len(colour_series) > 1),
	}

	if save_envelope:
		envelope_fig, envelope_ax = plt.subplots()
		apply_figure_size(envelope_fig, style_options)
		for index, (colour, (name, *_), (envelope_x, positive, negative)) in enumerate(zip(
			colours, colour_series, envelopes
		)):
			positive_mask = np.isfinite(positive)
			negative_mask = np.isfinite(negative)
			envelope_ax.plot(
				envelope_x[positive_mask], positive[positive_mask],
				label=name, **series_line_style(style_options, index, colour, 1.5),
			)
			envelope_ax.plot(
				envelope_x[negative_mask], negative[negative_mask],
				label="_nolegend_", **series_line_style(style_options, index, colour, 1.5),
			)
		envelope_ax.set(
			xlabel=x_label,
			ylabel=y_label,
			title=wrap_figure_title("Coloured curves loading envelope", envelope_fig, style_options) if show_title else "",
			xlim=(min(xmin, xmax), max(xmin, xmax)),
			ylim=(min(ymin, ymax), max(ymin, ymax)),
		)
		apply_axis_font_sizes(envelope_ax, style_options)
		set_graph_visibility(envelope_ax, show_grid, show_axes)
		apply_axis_options(envelope_ax, axis_options)
		set_graph_legend(envelope_ax, len(colour_series), show_legend, **legend_options(style_options))
		envelope_fig.tight_layout()
		envelope_fig.savefig(
			output.with_name(output.name + "_colours_envelope.png"), dpi=PLOT_EXPORT_DPI
		)
	print(f"Saved coloured curve data to {output.name}_colours_points.csv.")
	return preview


def find_tesseract_executable():
	configured_tesseract = os.environ.get("TESSERACT_CMD", "").strip().strip('"')
	if configured_tesseract:
		configured_path = Path(configured_tesseract).expanduser()
		if configured_path.is_file():
			tesseract = str(configured_path)
		else:
			tesseract = shutil.which(configured_tesseract)
		if tesseract is None:
			return None, (
				f"TESSERACT_CMD does not point to a runnable executable: "
				f"{configured_tesseract}"
			)
		return tesseract, None
	saved_tesseract = load_saved_tesseract_path()
	if saved_tesseract:
		return saved_tesseract, None
	tesseract = shutil.which("tesseract")
	if tesseract is None:
		candidates = [
			Path.home() / "AppData/Local/Programs/Tesseract-OCR/tesseract.exe",
			Path(sys.prefix) / "Library/bin/tesseract.exe",
			Path("C:/Program Files/Tesseract-OCR/tesseract.exe"),
			Path("C:/Program Files (x86)/Tesseract-OCR/tesseract.exe"),
		]
		tesseract = next((str(candidate) for candidate in candidates if candidate.is_file()), None)
	if tesseract is None:
		return None, "Tesseract OCR is not installed or could not be located."
	return tesseract, None


def missing_digitizer_requirements():
	"""List the OCR parts that automatic axis calibration needs but are not installed."""
	missing = []
	if importlib.util.find_spec("pytesseract") is None:
		missing.append("pytesseract (run: python -m pip install pytesseract)")
	tesseract, _ = find_tesseract_executable()
	if tesseract is None:
		missing.append(
			"Tesseract OCR program (install from https://github.com/UB-Mannheim/tesseract/wiki, "
			"or set the TESSERACT_CMD environment variable to tesseract.exe)"
		)
	return missing


def read_title_text(crop):
	import pytesseract

	if crop.size == 0:
		return None
	scale = 3
	image = Image.fromarray(crop).resize((crop.shape[1] * scale, crop.shape[0] * scale))
	try:
		data = pytesseract.image_to_data(
			image, config="--psm 6", output_type=pytesseract.Output.DICT,
		)
	except (
		pytesseract.TesseractError,
		pytesseract.TesseractNotFoundError,
		FileNotFoundError,
	):
		return None
	words = []
	for text, confidence in zip(data["text"], data["conf"]):
		text = text.strip()
		# Tick labels are numeric, so words containing digits are not titles.
		if (
			not text or float(confidence) < 50 or re.search(r"\d", text)
			or len(re.sub(r"[^A-Za-z]", "", text)) < 2
		):
			continue
		words.append(text)
	title = " ".join(words).strip(" ,;:")
	return title[:80] or None


def detect_axis_titles(grayscale, frame):
	"""Read the x-axis title below the plot and the y-axis title on its left."""
	if frame is None:
		return None, None
	try:
		import pytesseract
	except ModuleNotFoundError:
		return None, None
	tesseract, _ = find_tesseract_executable()
	if tesseract is None:
		return None, None
	pytesseract.pytesseract.tesseract_cmd = tesseract
	left, right, top, bottom = frame
	height = grayscale.shape[0]
	x_crop = grayscale[bottom + 1:height, left:right + 1]
	# The y-axis title reads bottom to top, so rotate it clockwise to read horizontally.
	y_crop = np.asarray(
		Image.fromarray(grayscale[top:bottom + 1, 0:left]).rotate(-90, expand=True)
	)
	return read_title_text(x_crop), read_title_text(y_crop)


def pixel_to_data(calibration, px, py):
	"""Convert image pixel coordinates to axis values using the calibration tuple."""
	xmin_px, xmax_px, ymin_px, ymax_px, xmin, xmax, ymin, ymax = calibration
	x = xmin + (px - xmin_px) * (xmax - xmin) / (xmax_px - xmin_px)
	y = ymin + (ymin_px - py) * (ymax - ymin) / (ymin_px - ymax_px)
	return x, y


def auto_calibration(grayscale):
	try:
		import pytesseract
	except ModuleNotFoundError:
		return None, "The pytesseract package is not installed."

	tesseract, reason = find_tesseract_executable()
	if tesseract is None:
		return None, reason
	pytesseract.pytesseract.tesseract_cmd = tesseract

	frame = detect_plot_frame(grayscale)
	axes = None
	if frame is None:
		axes = detect_axis_lines(grayscale)
		if axes is None:
			return None, "Could not locate the plot frame or axis lines."
		frame = axes[:4]
	left, right, top, bottom = frame
	height, width = grayscale.shape
	pad_x = max(36, int(width * 0.08))
	pad_y = max(12, int(height * 0.05))
	if axes is None:
		regions = [
			("x", (left, bottom, right + 1, height)),
			("y", (max(0, left - pad_x), max(0, top - pad_y), left, min(height, bottom + pad_y))),
		]
	else:
		# Without a box, tick labels sit below the x-axis tick marks and just left of the y-axis ticks.
		x_row, y_col = axes[4], axes[5]
		regions = [
			("x", (max(0, left - pad_x // 2), min(height, x_row + pad_y // 2),
			       min(width, right + pad_x // 2), min(height, x_row + pad_y + 8))),
			("y", (max(0, y_col - pad_x), max(0, top - pad_y),
			       y_col - 8, min(height, bottom + pad_y))),
		]
	ticks = {"x": [], "y": []}
	threshold = otsu_threshold(grayscale)
	try:
		for axis, (x0, y0, x1, y1) in regions:
			if x1 <= x0 or y1 <= y0:
				continue
			scale = 3 if axis == "x" else 4
			crop_array = grayscale[y0:y1, x0:x1].copy()
			# A full-width axis line would otherwise join the labels, so blank it out.
			crop_array[(crop_array <= threshold).mean(axis=1) > 0.8] = 255
			crop = Image.fromarray(crop_array).resize(
				((x1 - x0) * scale, (y1 - y0) * scale)
			)
			data = pytesseract.image_to_data(
				crop,
				config=(
					"--psm 11 "
					"-c tessedit_char_whitelist=0123456789+-.eE"
				),
				output_type=pytesseract.Output.DICT,
			)
			for index, text in enumerate(data["text"]):
				match = re.fullmatch(
					r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?",
					text.strip(),
				)
				confidence = float(data["conf"][index])
				if (
					match is None
					or confidence < 0
					or (axis == "x" and confidence < 20)
				):
					continue
				value = float(match.group())
				center_x = x0 + (
					data["left"][index] + data["width"][index] / 2
				) / scale
				center_y = y0 + (
					data["top"][index] + data["height"][index] / 2
				) / scale
				position = center_x if axis == "x" else center_y
				ticks[axis].append((position, value))
	except (
		pytesseract.TesseractError,
		pytesseract.TesseractNotFoundError,
		FileNotFoundError,
	) as error:
		return None, f"Could not complete automatic OCR calibration: {error}"
	x_ticks, y_ticks = ticks["x"], ticks["y"]
	if len(x_ticks) < 2 or len(y_ticks) < 2:
		return None, "OCR could not read at least two tick labels on each axis."
	x_ticks.sort()
	y_ticks.sort()
	if (
		x_ticks[-1][0] - x_ticks[0][0] < (right - left) * 0.2
		or y_ticks[-1][0] - y_ticks[0][0] < (bottom - top) * 0.2
		or x_ticks[-1][1] == x_ticks[0][1]
		or y_ticks[-1][1] == y_ticks[0][1]
	):
		return None, "OCR tick labels did not provide a valid axis calibration."
	x_positions = np.array([position for position, _ in x_ticks])
	x_values = np.array([value for _, value in x_ticks])
	slopes = [
		(x_values[j] - x_values[i]) / (x_positions[j] - x_positions[i])
		for i in range(len(x_ticks))
		for j in range(i + 1, len(x_ticks))
		if x_positions[j] - x_positions[i] >= (right - left) * 0.08
	]
	if not slopes:
		return None, "OCR x-axis ticks could not establish a reliable scale."
	slope = float(np.median(slopes))
	intercept = float(np.median(x_values - slope * x_positions))
	residuals = x_values - (slope * x_positions + intercept)
	inliers = np.abs(residuals) <= max(1.0, abs(slope) * 2.5)
	if (
		inliers.sum() < 2
		or x_positions[inliers].max() - x_positions[inliers].min() < (right - left) * 0.2
	):
		return None, "OCR x-axis tick labels are inconsistent."
	slope, intercept = np.polyfit(x_positions[inliers], x_values[inliers], 1)
	if slope <= 0:
		return None, "OCR x-axis tick labels do not increase from left to right."
	xmin, xmax = slope * left + intercept, slope * right + intercept
	y_positions = np.array([position for position, _ in y_ticks])
	y_values = np.array([value for _, value in y_ticks])
	y_slopes = [
		(y_values[j] - y_values[i]) / (y_positions[j] - y_positions[i])
		for i in range(len(y_ticks))
		for j in range(i + 1, len(y_ticks))
		if y_positions[j] - y_positions[i] >= (bottom - top) * 0.08
	]
	if not y_slopes:
		return None, "OCR y-axis ticks could not establish a reliable scale."
	y_slope = float(np.median(y_slopes))
	y_intercept = float(np.median(y_values - y_slope * y_positions))
	y_residuals = y_values - (y_slope * y_positions + y_intercept)
	y_inliers = np.abs(y_residuals) <= max(1.0, abs(y_slope) * 2.5)
	if (
		y_inliers.sum() < 2
		or y_positions[y_inliers].max() - y_positions[y_inliers].min()
		< (bottom - top) * 0.2
	):
		return None, "OCR y-axis tick labels are inconsistent."
	y_slope, y_intercept = np.polyfit(
		y_positions[y_inliers], y_values[y_inliers], 1
	)
	if y_slope >= 0:
		return None, "OCR y-axis tick labels do not decrease from top to bottom."
	ymin, ymax = y_slope * bottom + y_intercept, y_slope * top + y_intercept
	return (
		(left, right, bottom, top,
		 xmin, xmax, ymin, ymax,
		 tuple(position for position, _ in y_ticks)),
		None,
	)


def interior_gradient_dips(levels, strengths, dip_ratio=0.5):
	keep = np.ones(levels.shape, dtype=bool)
	expanded_levels = np.concatenate(([0.0], levels))
	expanded_strengths = np.concatenate(([0.0], strengths))
	gradients = np.diff(expanded_strengths) / np.diff(expanded_levels)
	# Ignore a sharp interior gradient dip that rebounds; keep terminal changes.
	for point_index in range(2, len(expanded_levels) - 1):
		previous = gradients[point_index - 2]
		incoming = gradients[point_index - 1]
		outgoing = gradients[point_index]
		if (
			previous > 0 and outgoing > 0
			and incoming < dip_ratio * min(previous, outgoing)
		):
			keep[point_index - 1] = False
	return keep


def calculate_envelope(x, y):
	# Search 5 mm bins, retaining the actual raster displacement of each peak.
	level_step = 5.0
	level_bins = np.floor(np.abs(x) / level_step + 0.5).astype(int)
	maximum_bin = int(np.max(level_bins))
	positive_by_bin = {}
	negative_by_bin = {}
	paired_bins = []
	for level_bin in range(1, maximum_bin + 1):
		positive_points = (level_bins == level_bin) & (x >= 5) & (y >= 0)
		negative_points = (level_bins == level_bin) & (x <= -5) & (y <= 0)
		if np.any(positive_points):
			positive_index = np.flatnonzero(positive_points)[
				np.argmax(y[positive_points])
			]
			positive_by_bin[level_bin] = (x[positive_index], y[positive_index])
		if np.any(negative_points):
			negative_index = np.flatnonzero(negative_points)[
				np.argmin(y[negative_points])
			]
			negative_by_bin[level_bin] = (-x[negative_index], -y[negative_index])
		if np.any(positive_points) and np.any(negative_points):
			paired_bins.append(level_bin)

	paired_bins = np.asarray(paired_bins, dtype=int)
	last_paired_bin = int(paired_bins[-1]) if len(paired_bins) else 0
	positive_candidates = np.asarray(
		[positive_by_bin[level_bin][1] for level_bin in paired_bins]
	)
	negative_candidates = np.asarray(
		[negative_by_bin[level_bin][1] for level_bin in paired_bins]
	)
	positive_peak_x = np.asarray(
		[positive_by_bin[level_bin][0] for level_bin in paired_bins]
	)
	negative_peak_x = np.asarray(
		[negative_by_bin[level_bin][0] for level_bin in paired_bins]
	)
	keep = (
		interior_gradient_dips(positive_peak_x, positive_candidates)
		& interior_gradient_dips(negative_peak_x, negative_candidates)
	)
	paired_bins = paired_bins[keep]
	positive_candidates = positive_candidates[keep]
	negative_candidates = negative_candidates[keep]
	positive_peak_x = positive_peak_x[keep]
	negative_peak_x = negative_peak_x[keep]
	positive_tail_bins = sorted(
		level_bin for level_bin in positive_by_bin
		if level_bin > last_paired_bin and level_bin not in negative_by_bin
	)
	negative_tail_bins = sorted(
		level_bin for level_bin in negative_by_bin
		if level_bin > last_paired_bin and level_bin not in positive_by_bin
	)
	positive_bins = paired_bins.tolist() + positive_tail_bins
	negative_bins = paired_bins.tolist() + negative_tail_bins
	positive_peak_x = np.asarray(
		[positive_by_bin[level_bin][0] for level_bin in positive_bins]
	)
	positive_candidates = np.asarray(
		[positive_by_bin[level_bin][1] for level_bin in positive_bins]
	)
	negative_peak_x = np.asarray(
		[negative_by_bin[level_bin][0] for level_bin in negative_bins]
	)
	negative_candidates = np.asarray(
		[negative_by_bin[level_bin][1] for level_bin in negative_bins]
	)

	positive_x = [0.0]
	positive_values = [0.0]
	negative_x = [0.0]
	negative_values = [0.0]
	for index, (positive_x_peak, positive_peak) in enumerate(
		zip(positive_peak_x, positive_candidates)
	):
		if positive_peak >= positive_values[-1] or index == len(positive_peak_x) - 1:
			positive_x.append(positive_x_peak)
			positive_values.append(positive_peak)
	for index, (negative_x_peak, negative_peak) in enumerate(
		zip(negative_peak_x, negative_candidates)
	):
		if negative_peak >= -negative_values[-1]:
			negative_x.append(-negative_x_peak)
			negative_values.append(-negative_peak)
		elif index == len(negative_peak_x) - 1:
			negative_x.append(-negative_x_peak)
			negative_values.append(-negative_peak)

	positive_levels = np.asarray(positive_x[1:])
	positive_strengths = np.asarray(positive_values[1:])
	negative_levels = -np.asarray(negative_x[1:])
	negative_strengths = -np.asarray(negative_values[1:])
	while True:
		positive_keep = interior_gradient_dips(
			positive_levels, positive_strengths, dip_ratio=0.65
		)
		negative_keep = interior_gradient_dips(
			negative_levels, negative_strengths, dip_ratio=0.65
		)
		if positive_keep.all() and negative_keep.all():
			break
		positive_levels = positive_levels[positive_keep]
		positive_strengths = positive_strengths[positive_keep]
		negative_levels = negative_levels[negative_keep]
		negative_strengths = negative_strengths[negative_keep]
	positive_x = [0.0] + positive_levels.tolist()
	positive_values = [0.0] + positive_strengths.tolist()
	negative_x = [0.0] + (-negative_levels).tolist()
	negative_values = [0.0] + (-negative_strengths).tolist()

	envelope_x = np.unique(np.concatenate((negative_x, positive_x)))
	positive = np.full(envelope_x.shape, np.nan)
	negative = np.full(envelope_x.shape, np.nan)
	positive[np.searchsorted(envelope_x, positive_x)] = positive_values
	negative[np.searchsorted(envelope_x, negative_x)] = negative_values
	return envelope_x, positive, negative


def set_graph_visibility(axis, show_grid=True, show_axes=True):
	axis.grid(show_grid)
	# Read data bounds before the zero axis lines are added, since they extend dataLim.
	data_box = axis.dataLim
	if np.isfinite(data_box.xmin) and data_box.xmin >= 0:
		axis.set_xlim(left=0)
	if np.isfinite(data_box.ymin) and data_box.ymin >= 0:
		axis.set_ylim(bottom=0)
	if show_axes:
		x_limits, y_limits = axis.get_xlim(), axis.get_ylim()
		axis.axhline(0, color="0.35", linewidth=0.8, label="_zero_y_axis")
		axis.axvline(0, color="0.35", linewidth=0.8, label="_zero_x_axis")
		axis.set_xlim(x_limits)
		axis.set_ylim(y_limits)


def set_graph_legend(axis, pair_count, show_legend=True, **kwargs):
	if show_legend and pair_count > 1:
		axis.legend(**kwargs)


FALLBACK_FONT_FAMILIES = ("Yu Gothic", "MS Gothic")


def font_family_names(style_options):
	family = style_options.get("font_family", "DejaVu Sans")
	return [family, *FALLBACK_FONT_FAMILIES]


def available_font_families():
	return tuple(sorted({font.name for font in font_manager.fontManager.ttflist}))


def legend_options(style_options):
	if style_options is None:
		return {}
	return {
		"loc": LEGEND_LOCATIONS[style_options.get("legend_location", "Auto (least overlap)")],
		"prop": {
			"family": font_family_names(style_options),
			"size": style_options.get("legend_size", 9),
		},
	}


def apply_axis_font_sizes(axis, style_options):
	if style_options is None:
		return
	families = font_family_names(style_options)
	axis.xaxis.label.set_size(style_options.get("axis_label_size", 10))
	axis.yaxis.label.set_size(style_options.get("axis_label_size", 10))
	axis.xaxis.label.set_fontfamily(families)
	axis.yaxis.label.set_fontfamily(families)
	axis.tick_params(
		axis="both",
		labelsize=style_options.get("tick_label_size", 10),
		labelfontfamily=families,
	)
	axis.title.set_size(style_options.get("title_size", 12))
	axis.title.set_fontfamily(families)


def apply_figure_size(figure, style_options):
	if style_options is not None:
		figure.set_size_inches(
			style_options.get("figure_width", 6.4),
			style_options.get("figure_height", 4.8),
			forward=True,
		)


def wrap_figure_title(text, figure, style_options):
	title_size = style_options.get("title_size", 12) if style_options else 12
	character_width_inches = title_size * 0.6 / 72
	width_chars = int(figure.get_size_inches()[0] * 0.9 / character_width_inches)
	return textwrap.fill(text, max(12, width_chars))


def preview_dpi(figure, max_size=(860, 580)):
	width_inches, height_inches = figure.get_size_inches()
	return min(max_size[0] / width_inches, max_size[1] / height_inches)


def connect_axis_title_editing(canvas, window, on_change):
	from tkinter import simpledialog

	def on_click(event):
		if event.button != 1:
			return
		for axis in canvas.figure.axes:
			for name, label_artist in (("x", axis.xaxis.label), ("y", axis.yaxis.label)):
				current = label_artist.get_text()
				if not current or not label_artist.get_window_extent().contains(event.x, event.y):
					continue
				new_title = simpledialog.askstring(
					"Edit axis title",
					f"{name.upper()} axis title:",
					initialvalue=current,
					parent=window,
				)
				if new_title is None or not new_title.strip():
					return
				new_title = new_title.strip()
				# The key is the title read from the source, so the edit carries over to later plots.
				original = getattr(axis, "auto_axis_titles", {}).get(name, current)
				save_axis_title(original, new_title)
				if name == "x":
					axis.set_xlabel(new_title)
				else:
					axis.set_ylabel(new_title)
				canvas.draw_idle()
				on_change()
				return

	canvas.mpl_connect("button_press_event", on_click)


def add_interactive_figure(window, figure, output_path):
	import tkinter as tk
	from tkinter import messagebox
	from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

	output_path = Path(output_path)
	figure.set_dpi(preview_dpi(figure))
	selection = set()
	renames = load_legend_renames(output_path.stem)
	multi_var = tk.BooleanVar(master=window, value=False)
	status_var = tk.StringVar(master=window)

	def update_status():
		if selection:
			status_var.set(
				f"Showing {len(selection)} selected line(s). Save again saves them "
				"as a separate _selected file."
			)
		else:
			status_var.set(
				"Click a legend entry to show only that line; double-click to rename it. "
				"Tick Multi-select to choose several. Click an axis title to rename it. "
				"Drag the legend to move it, then Save again."
			)

	def show_all():
		selection.clear()
		apply_series_selection(figure, selection)
		canvas.draw_idle()
		update_status()

	def save_again():
		path = output_path
		if selection:
			path = output_path.with_name(
				f"{output_path.stem}_selected{output_path.suffix}"
			)
		try:
			save_figure_selection(figure, path, selection)
		except (OSError, RuntimeError, ValueError) as error:
			messagebox.showerror(
				"Could not save graph",
				f"Could not save graph to:\n{path}\n\n{error}",
				parent=window,
			)
		else:
			status_var.set(f"Saved to {path}")

	button_row = tk.Frame(window)
	button_row.pack(side="bottom", fill="x", pady=6)
	tk.Button(button_row, text="Save again", command=save_again).pack(side="left", padx=8)
	tk.Checkbutton(button_row, text="Multi-select", variable=multi_var).pack(side="left", padx=8)
	tk.Button(button_row, text="Show all lines", command=show_all).pack(side="left", padx=8)
	tk.Label(button_row, textvariable=status_var).pack(side="left", padx=8)
	update_status()

	canvas = FigureCanvasTkAgg(figure, master=window)
	widget = canvas.get_tk_widget()
	width_px, height_px = canvas.get_width_height()
	widget.configure(width=width_px, height=height_px)
	# Keep the figure size fixed; a resized window would change the saved layout.
	widget.unbind("<Configure>")
	widget.pack(side="top", expand=True)
	connect_legend_selection(canvas, selection, multi_var, update_status, renames, output_path.stem)
	connect_axis_title_editing(canvas, window, update_status)
	canvas.draw()


STYLE_DASH_MIN_RATIO = 1.6
STYLED_CURVE_MIN_SPAN = 0.15
LEGEND_SAMPLE_MIN_LENGTH = 15
LEGEND_SAMPLE_MAX_THICKNESS_ROWS = 7
LEGEND_LABEL_PATTERN = r"[A-Za-z]{1,3}\d{0,3}"
LEGEND_STYLE_CHOICES = ("solid", "dashed", "dotted", "dash-dot", "dash-dot-dot")
# Annotation removal: a legend box spans at least this share of the plot size.
ANNOTATION_BOX_MIN_SHARE = 0.08
# Arrow leaders are straight, at least this long (px), and no thicker than this RMS (px).
ANNOTATION_ARROW_MIN_LENGTH = 25
ANNOTATION_ARROW_MAX_RESIDUAL = 1.0
# Text glyphs and label words: tall enough, narrow, and a few glyphs of ink.
ANNOTATION_TEXT_HEIGHT = (5, 20)
ANNOTATION_TEXT_MAX_WIDTH = 20
ANNOTATION_TEXT_MIN_PIXELS = 6
# Arrowheads are solid blobs that survive a square opening of this radius; curves do not.
ANNOTATION_HEAD_RADIUS = 2
ANNOTATION_HEAD_MAX_SIZE = 14
ANNOTATION_HEAD_MIN_PIXELS = 4


def run_spans(flags):
	spans = []
	start = 0
	for index in range(1, len(flags) + 1):
		if index == len(flags) or flags[index] != flags[start]:
			spans.append((bool(flags[start]), start, index - 1))
			start = index
	return spans


def classify_dash_style(flags, weights, thickness):
	"""Return ('solid' | 'dashed' | 'dotted' | 'dash-dot', median dash length in line widths)."""
	flags = np.array(flags, dtype=bool)
	# Short breaks inside a continuous line are anti-aliasing noise, not dash gaps.
	min_gap = max(3, round(1.5 * thickness))
	for flag, start, end in run_spans(flags)[1:-1]:
		if not flag and end - start + 1 < min_gap:
			flags[start:end + 1] = True
	runs = run_spans(flags)
	if not any(not flag for flag, _, _ in runs):
		return "solid", None
	dash_ratios = []
	dash_count = dot_count = 0
	for flag, start, end in runs:
		if not flag:
			continue
		ratio = weights[start:end + 1].sum() / thickness
		if ratio > STYLE_DASH_MIN_RATIO:
			dash_ratios.append(ratio)
			dash_count += 1
		else:
			dot_count += 1
	if dash_count and dot_count >= 2 * dash_count:
		style = "dash-dot-dot"
	elif dash_count and dot_count:
		style = "dash-dot"
	elif dash_count:
		style = "dashed"
	elif dot_count:
		style = "dotted"
	else:
		return "solid", None
	return style, float(np.median(dash_ratios)) if dash_ratios else None


def trace_ink_tracks(mask, left, right, width):
	"""Follow ink runs column by column, bridging gaps (dashes) up to a limit."""
	runs_by_column = {}
	for column in range(left, right + 1):
		rows = np.flatnonzero(mask[:, column])
		if rows.size == 0:
			continue
		breaks = np.flatnonzero(np.diff(rows) > 1)
		starts = np.r_[rows[0], rows[breaks + 1]]
		ends = np.r_[rows[breaks], rows[-1]]
		runs_by_column[column] = list(zip(starts.tolist(), ends.tolist()))
	gap_limit = max(12, 0.06 * width)
	jump_limit = 5.0
	tracks = []
	active = []
	for column in sorted(runs_by_column):
		runs = runs_by_column[column]
		active = [track for track in active if column - track["last"] <= gap_limit]
		pairs = []
		for track_index, track in enumerate(active):
			predicted = track["y"] + track["slope"] * (column - track["last"])
			for run_index, (top, bottom) in enumerate(runs):
				distance = abs((top + bottom) / 2 - predicted)
				if distance <= jump_limit + (bottom - top) / 2:
					pairs.append((distance, track_index, run_index))
		used_tracks = set()
		used_runs = set()
		for _, track_index, run_index in sorted(pairs):
			if track_index in used_tracks or run_index in used_runs:
				continue
			used_tracks.add(track_index)
			used_runs.add(run_index)
			track = active[track_index]
			top, bottom = runs[run_index]
			centre = (top + bottom) / 2
			gap = column - track["last"]
			if gap <= 3:
				measured_slope = (centre - track["y"]) / gap
				track["slope"] = 0.6 * track["slope"] + 0.4 * measured_slope
			track.update(y=centre, last=column)
			track["samples"].append((column, top, bottom))
		for run_index, (top, bottom) in enumerate(runs):
			if run_index not in used_runs:
				new_track = {
					"y": (top + bottom) / 2, "slope": 0.0, "last": column,
					"samples": [(column, top, bottom)],
				}
				tracks.append(new_track)
				active.append(new_track)
	return tracks


def describe_ink_track(samples):
	columns = np.array([column for column, _, _ in samples])
	centres = np.array([(top + bottom) / 2 for _, top, bottom in samples])
	lengths = np.array([bottom - top + 1 for _, top, bottom in samples], dtype=float)
	all_columns = np.arange(columns[0], columns[-1] + 1)
	slope = np.gradient(np.interp(all_columns, columns, centres)) if all_columns.size > 1 else np.zeros(1)
	weights = np.sqrt(1 + slope ** 2)
	flags = np.zeros(all_columns.size, dtype=bool)
	flags[columns - columns[0]] = True
	# Vertical run length of a slanted line is its perpendicular width times sqrt(1+slope^2).
	thickness = float(np.median(lengths / weights[columns - columns[0]]))
	style, dash_ratio = classify_dash_style(flags, weights, max(thickness, 1.0))
	return {
		"samples": samples, "span": int(all_columns.size), "style": style,
		"thickness": max(thickness, 1.0), "dash_ratio": dash_ratio,
	}


def legend_sample_at(grayscale, row, start, end):
	"""Classify a short horizontal ink run as a legend line sample.

	Thickness and dash positions come from darkness (anti-aliasing included),
	measured around the line's own centre row rather than its first ink row.
	"""
	top = max(0, row - 6)
	bottom = min(grayscale.shape[0] - 1, row + 10)
	window = grayscale[top:bottom + 1, start:end + 1].astype(float)
	core = min(window.min(), 120.0)
	darkness = np.clip((250.0 - window) / (250.0 - core), 0.0, 1.0)
	profile_rows = darkness.sum(axis=1)
	centre = int(round(np.sum(np.arange(profile_rows.size) * profile_rows) / profile_rows.sum()))
	band = slice(max(0, centre - 4), min(darkness.shape[0], centre + 5))
	coverage = darkness[band].sum(axis=0)
	ink = darkness[band].max(axis=0) >= 0.5
	thickness = max(1.0, float(np.median(coverage[ink]))) if ink.any() else 1.0
	style, dash_ratio = classify_dash_style(ink, np.ones(ink.size), thickness)
	return {
		"left": start, "end": end, "row": top + centre, "style": style,
		"thickness": thickness, "dash_ratio": dash_ratio,
	}


def find_legend_candidates(mask):
	"""Short horizontal ink runs that could be legend line samples, one per sample."""
	candidates = []
	for row in np.flatnonzero(mask.any(axis=1)):
		# Letters have ink over many rows in a column; line samples are only a few rows thick.
		band = mask[max(0, row - 9):row + 10]
		thin = band.sum(axis=0) <= LEGEND_SAMPLE_MAX_THICKNESS_ROWS
		# Label glyphs reach well above and below a line sample, so drop those columns.
		glyph = mask[max(0, row - 9):row - 3].any(axis=0) | mask[row + 4:row + 10].any(axis=0)
		columns = np.flatnonzero(mask[row] & thin & ~glyph)
		if columns.size == 0:
			continue
		breaks = np.flatnonzero(np.diff(columns) > 12)
		starts = np.r_[columns[0], columns[breaks + 1]]
		ends = np.r_[columns[breaks], columns[-1]]
		for start, end in zip(starts.tolist(), ends.tolist()):
			if LEGEND_SAMPLE_MIN_LENGTH <= end - start + 1 <= 120:
				# A line sample is several pixel rows thick, so keep its first row only.
				if candidates and candidates[-1][0] >= row - 6 and abs(candidates[-1][1] - start) <= 6:
					continue
				candidates.append((int(row), start, end))
	return candidates


def read_legend_label(grayscale, pytesseract, row, label_start):
	"""OCR the label that starts at label_start on the given legend row."""
	crop = grayscale[max(0, row - 9):row + 10, label_start:label_start + 57]
	if crop.size == 0:
		return None
	padded = np.pad(crop, 6, constant_values=255)
	image = Image.fromarray(padded).resize(
		(padded.shape[1] * 5, padded.shape[0] * 5), Image.LANCZOS
	)
	try:
		text = pytesseract.image_to_string(
			image,
			config=(
				"--psm 7 -c tessedit_char_whitelist="
				"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
			),
		)
	except (
		pytesseract.TesseractError,
		pytesseract.TesseractNotFoundError,
		FileNotFoundError,
	):
		return None
	text = "".join(text.split())
	return text if re.fullmatch(LEGEND_LABEL_PATTERN, text) else None


def legend_row_chain(group):
	"""Longest run of samples spaced evenly like legend rows (about 20-60 px apart)."""
	group = sorted(group)
	best = []
	for start_index in range(len(group)):
		chain = [group[start_index]]
		spacing = None
		for item in group[start_index + 1:]:
			gap = item[0] - chain[-1][0]
			if gap < 20 or gap > 60:
				continue
			if spacing is None:
				spacing = gap
			elif abs(gap - spacing) > 6:
				continue
			chain.append(item)
		if len(chain) > len(best):
			best = chain
	return best


def find_legend_samples(mask, grayscale):
	"""Return [(label, sample)] for the legend, top to bottom.

	Labels that OCR cannot read are returned as "" so they can be typed in.
	"""
	try:
		import pytesseract
	except ModuleNotFoundError:
		return []
	tesseract, _ = find_tesseract_executable()
	if tesseract is None:
		return []
	pytesseract.pytesseract.tesseract_cmd = tesseract
	candidates = find_legend_candidates(mask)
	# Legend samples share one left edge and sit at even row spacing.
	best = max(
		(legend_row_chain([item for item in candidates if abs(item[1] - start) <= 10])
		for _, start, _ in candidates),
		key=len,
		default=[],
	)
	legend = []
	if not best:
		return legend
	# Labels start after the samples, which share a similar right end.
	label_start = int(np.median([end for _, _, end in best])) + 4
	for row, start, end in best:
		label = read_legend_label(grayscale, pytesseract, row, label_start) or ""
		legend.append((label, legend_sample_at(grayscale, row, start, end)))
	return legend


def match_legend_to_tracks(legend, tracks, width):
	pairs = []
	for legend_index, (_, sample) in enumerate(legend):
		for track_index, track in enumerate(tracks):
			if track["style"] != sample["style"]:
				continue
			cost = 2 * abs(np.log(track["thickness"] / sample["thickness"]))
			if track["dash_ratio"] and sample["dash_ratio"]:
				cost += abs(np.log(track["dash_ratio"] / sample["dash_ratio"]))
			# Prefer longer tracks so that fragments of the same curve are not chosen.
			cost += 1 - min(track["span"] / (0.5 * width), 1.0)
			pairs.append((cost, legend_index, track_index))
	assigned = {}
	used_tracks = set()
	for cost, legend_index, track_index in sorted(pairs):
		if cost > 3.0 or legend_index in assigned or track_index in used_tracks:
			continue
		assigned[legend_index] = track_index
		used_tracks.add(track_index)
	if len(assigned) != len(legend):
		return None
	return [(legend[index][0], tracks[assigned[index]]) for index in range(len(legend))]


def identify_styled_curves(
	grayscale, region, tolerance, frame, vertical_strokes, horizontal_strokes,
	y_tick_rows, calibration, left, right, label_prompt=None,
):
	"""Name black curves by matching their dash patterns to legend samples.

	label_prompt(legend) may return [(name, style)] per sample, top to bottom,
	replacing the OCR guesses and the detected styles. Returns [(label, x, y)]
	when every legend label matches one curve, else None.
	"""
	xmin_px, xmax_px, ymin_px, ymax_px, xmin, xmax, ymin, ymax = calibration
	# Dots are tiny, so small-component removal is deliberately skipped here.
	mask = (grayscale <= tolerance) & region
	if frame is not None:
		remove_frame_tick_marks(mask, grayscale, frame, tolerance)
		remove_axis_tick_marks(mask, frame, y_tick_rows)
	remove_axis_strokes(mask, grayscale, vertical_strokes, horizontal_strokes, tolerance)
	legend = find_legend_samples(mask, grayscale)
	if len(legend) < 2 or len({sample["style"] for _, sample in legend}) < 2:
		return None
	if label_prompt is None:
		legend = [(label, sample) for label, sample in legend if label]
	else:
		answers = label_prompt(legend)
		if not answers or len(answers) != len(legend) or not all(name for name, _ in answers):
			return None
		legend = [
			(name, {**sample, "style": style})
			for (name, style), (_, sample) in zip(answers, legend)
		]
	width = right - left + 1
	tracks = [
		describe_ink_track(track["samples"])
		for track in trace_ink_tracks(mask, left, right, width)
	]
	tracks = [track for track in tracks if track["span"] >= STYLED_CURVE_MIN_SPAN * width]
	matches = match_legend_to_tracks(legend, tracks, width)
	if matches is None:
		return None
	series = []
	for name, track in matches:
		columns = []
		rows = []
		for column, top, bottom in track["samples"]:
			run_rows = np.arange(top, bottom + 1)
			rows.append(run_rows)
			columns.append(np.full(run_rows.size, column))
		columns = np.concatenate(columns)
		rows = np.concatenate(rows)
		x = xmin + (columns - xmin_px) * (xmax - xmin) / (xmax_px - xmin_px)
		y = ymin + (ymin_px - rows) * (ymax - ymin) / (ymin_px - ymax_px)
		order = np.lexsort((y, x))
		series.append((name, x[order], y[order]))
	return series


def label_ink_components(mask):
	"""Return (rows, cols) arrays for each 8-connected group of ink pixels."""
	height, width = mask.shape
	visited = np.zeros(mask.shape, dtype=bool)
	components = []
	for row, col in zip(*np.nonzero(mask)):
		if visited[row, col]:
			continue
		visited[row, col] = True
		stack = [(row, col)]
		pixels = []
		while stack:
			r, c = stack.pop()
			pixels.append((r, c))
			for nr in range(max(0, r - 1), min(height, r + 2)):
				for nc in range(max(0, c - 1), min(width, c + 2)):
					if mask[nr, nc] and not visited[nr, nc]:
						visited[nr, nc] = True
						stack.append((nr, nc))
		rows, cols = np.array(pixels).T
		components.append((rows, cols))
	return components


def is_arrow_leader(rows, cols):
	"""True for a thin straight stroke at least ANNOTATION_ARROW_MIN_LENGTH long."""
	if rows.size < 3:
		return False
	points = np.column_stack((rows, cols)).astype(float)
	centred = points - points.mean(axis=0)
	values, vectors = np.linalg.eigh(np.cov(centred.T))
	along = centred @ vectors[:, 1]
	across = centred @ vectors[:, 0]
	length = along.max() - along.min() + 1
	return (
		length >= ANNOTATION_ARROW_MIN_LENGTH
		and np.sqrt(np.mean(across ** 2)) <= ANNOTATION_ARROW_MAX_RESIDUAL
	)


def is_text_like(rows, cols):
	"""True for a small upright glyph group, such as a legend label or arrow label."""
	height = rows.max() - rows.min() + 1
	width = cols.max() - cols.min() + 1
	return (
		ANNOTATION_TEXT_HEIGHT[0] <= height <= ANNOTATION_TEXT_HEIGHT[1]
		and width <= ANNOTATION_TEXT_MAX_WIDTH
		and rows.size >= ANNOTATION_TEXT_MIN_PIXELS
	)


def square_filter(mask, radius, erode):
	"""Erode (AND) or dilate (OR) a boolean mask with a square of the given radius."""
	height, width = mask.shape
	padded = np.pad(mask, radius, constant_values=False)
	result = np.ones(mask.shape, dtype=bool) if erode else np.zeros(mask.shape, dtype=bool)
	for row_offset in range(2 * radius + 1):
		for col_offset in range(2 * radius + 1):
			window = padded[row_offset:row_offset + height, col_offset:col_offset + width]
			result = result & window if erode else result | window
	return result


def remove_arrowheads(mask):
	"""Remove filled arrowhead blobs, including the part touching a curve."""
	opened = square_filter(square_filter(mask, ANNOTATION_HEAD_RADIUS, True),
		ANNOTATION_HEAD_RADIUS, False)
	for rows, cols in label_ink_components(opened):
		if rows.size < ANNOTATION_HEAD_MIN_PIXELS:
			continue
		if (rows.max() - rows.min() + 1 > ANNOTATION_HEAD_MAX_SIZE
				or cols.max() - cols.min() + 1 > ANNOTATION_HEAD_MAX_SIZE):
			continue
		core = np.zeros(mask.shape, dtype=bool)
		core[rows, cols] = True
		mask[square_filter(core, 1, False) & mask] = False


def remove_annotations(mask):
	"""Remove legend boxes with their contents, text labels, and arrows.

	Arrowheads are removed first, then any leader left on its own. A leader that
	still touches a curve is kept.
	"""
	height, width = mask.shape
	components = label_ink_components(mask)
	boxes = []
	for rows, cols in components:
		top, bottom = rows.min(), rows.max()
		left, right = cols.min(), cols.max()
		if (bottom - top + 1 < ANNOTATION_BOX_MIN_SHARE * height
				or right - left + 1 < ANNOTATION_BOX_MIN_SHARE * width):
			continue
		on_edge = (
			(np.abs(rows - top) <= 2) | (np.abs(rows - bottom) <= 2)
			| (np.abs(cols - left) <= 2) | (np.abs(cols - right) <= 2)
		)
		if on_edge.mean() >= 0.8:
			boxes.append((top - 3, bottom + 3, left - 3, right + 3))
	for rows, cols in components:
		inside_box = any(
			top <= rows.min() and rows.max() <= bottom
			and left <= cols.min() and cols.max() <= right
			for top, bottom, left, right in boxes
		)
		if inside_box or is_text_like(rows, cols) or is_arrow_leader(rows, cols):
			mask[rows, cols] = False
	remove_arrowheads(mask)
	for rows, cols in label_ink_components(mask):
		if is_arrow_leader(rows, cols):
			mask[rows, cols] = False


TRACE_RADIUS_PX = 2
TRACE_SNAP_PX = 6
TRACE_ZOOM_STEP = 1.2


def snap_trace_points(points, ink):
	"""Move each clicked point onto the nearest ink pixel within TRACE_SNAP_PX."""
	ink_rows, ink_cols = np.nonzero(ink)
	if ink_rows.size == 0:
		return list(points)
	snapped = []
	for x, y in points:
		distance = (ink_cols - x) ** 2 + (ink_rows - y) ** 2
		nearest = int(np.argmin(distance))
		if distance[nearest] <= TRACE_SNAP_PX ** 2:
			snapped.append((float(ink_cols[nearest]), float(ink_rows[nearest])))
		else:
			snapped.append((x, y))
	return snapped


def manual_trace_masks(grayscale, region, tolerance, manual_traces):
	"""Return (name, mask, path) for each traced series.

	Only ink within TRACE_RADIUS_PX of the traced path is kept, so arrows and
	labels beside the curve are not picked up. The path keeps the click order.
	"""
	from PIL import ImageDraw

	height, width = grayscale.shape
	ink = region & (grayscale <= tolerance)
	masks = []
	for name, points in (manual_traces or {}).items():
		if len(points) < 2:
			continue
		path = snap_trace_points(points, ink)
		band = Image.new("L", (width, height), 0)
		ImageDraw.Draw(band).line(
			[(round(x), round(y)) for x, y in path],
			fill=255, width=2 * TRACE_RADIUS_PX + 1, joint="curve",
		)
		masks.append((name, ink & (np.asarray(band) > 0), path))
	return masks


def open_trace_window(parent, image_path, existing_traces):
	"""Let the user click points along each curve.

	Returns {series name: [(x, y), ...]} in image pixel coordinates.
	"""
	import tkinter as tk
	from tkinter import messagebox, ttk
	from matplotlib.figure import Figure
	from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

	with Image.open(image_path) as source:
		rgba = source.convert("RGBA")
		picture = np.asarray(
			Image.alpha_composite(
				Image.new("RGBA", rgba.size, "white"), rgba
			).convert("RGB")
		)
	height, width = picture.shape[:2]
	grayscale = np.asarray(Image.fromarray(picture).convert("L"))
	calibration, calibration_reason = auto_calibration(grayscale)
	if calibration is not None:
		calibration = calibration[:8]
	x_title, y_title = detect_axis_titles(grayscale, detect_plot_frame(grayscale))
	x_label = x_title or "X"
	y_label = y_title or "Y"
	traces = {name: list(points) for name, points in existing_traces.items()}
	selected = {"name": None}
	markers = []
	readings = []
	pick_state = {"active": False, "pixels": [], "values": None, "markers": []}
	result = {}

	window = tk.Toplevel(parent)
	window.title(f"Trace curves: {image_path.name}")
	# Not transient, so Windows keeps the maximize/minimize buttons and taskbar entry.
	window.resizable(True, True)
	figure = Figure(figsize=(8, 6.5), dpi=100)
	axes = figure.add_subplot(111)
	# The extent matches pixel indices, so click coordinates are image pixels.
	axes.imshow(picture, extent=(0, width, height, 0))
	axes.set_xlim(0, width)
	axes.set_ylim(height, 0)
	axes.set_xticks([])
	axes.set_yticks([])
	figure.tight_layout()
	canvas = FigureCanvasTkAgg(figure, master=window)
	canvas.get_tk_widget().pack(side="left", fill="both", expand=True)

	panel = ttk.Frame(window, padding=12)
	panel.pack(side="right", fill="y")
	ttk.Label(panel, text="Series name").pack(anchor="w")
	name_var = tk.StringVar(master=window)
	name_entry = ttk.Entry(panel, textvariable=name_var, width=26)
	name_entry.pack(fill="x", pady=(2, 6))
	series_list = tk.Listbox(panel, height=12, exportselection=False)
	series_list.pack(fill="both", expand=True, pady=(0, 8))
	status_var = tk.StringVar(
		master=window, value="Add a series, then click points along its curve."
	)
	ttk.Label(
		panel, textvariable=status_var, wraplength=230, justify="left"
	).pack(anchor="w", pady=(0, 8))
	reading_mode = tk.BooleanVar(master=window, value=False)
	ttk.Checkbutton(
		panel, text="Read coordinates (click points)", variable=reading_mode
	).pack(anchor="w", pady=(0, 4))
	reading_var = tk.StringVar(
		master=window, value="No coordinates read yet."
	)
	ttk.Label(
		panel, textvariable=reading_var, wraplength=230, justify="left"
	).pack(anchor="w", pady=(0, 8))
	manual_frame = ttk.LabelFrame(panel, text="Manual axis calibration", padding=6)
	manual_entries = {}
	for key, label in (("xmin", "X min"), ("xmax", "X max"), ("ymin", "Y min"), ("ymax", "Y max")):
		row = ttk.Frame(manual_frame)
		row.pack(fill="x", pady=1)
		ttk.Label(row, text=label, width=6).pack(side="left")
		manual_entries[key] = tk.StringVar(master=window)
		ttk.Entry(row, textvariable=manual_entries[key], width=14).pack(
			side="left", fill="x", expand=True
		)
	manual_var = tk.StringVar(
		master=window,
		value="Type the axis values, then click the matching tick marks on the image.",
	)
	ttk.Label(
		manual_frame, textvariable=manual_var, wraplength=230, justify="left"
	).pack(anchor="w", pady=(4, 0))
	if calibration is None:
		manual_frame.pack(fill="x", pady=(0, 8))

	def redraw():
		# Only the selected series is drawn, so earlier series' points are hidden.
		while markers:
			markers.pop().remove()
		points = traces.get(selected["name"], [])
		if points:
			xs, ys = zip(*points)
			markers.extend(
				axes.plot(xs, ys, "-o", color="red", markersize=4, linewidth=1)
			)
		canvas.draw_idle()

	def select(name):
		selected["name"] = name
		series_list.selection_clear(0, "end")
		series_list.selection_set(series_list.get(0, "end").index(name))
		status_var.set(
			f"{len(traces[name])} point(s) in '{name}'. Click the curve to add points."
		)
		redraw()

	def add_series():
		name = name_var.get().strip()
		if not name:
			messagebox.showwarning(
				"Series name", "Type a series name first.", parent=window
			)
			return
		if name not in traces:
			traces[name] = []
			series_list.insert("end", name)
		name_var.set("")
		select(name)

	def on_list_select(event):
		choice = series_list.curselection()
		if choice and series_list.get(choice[0]) != selected["name"]:
			select(series_list.get(choice[0]))

	def start_manual_pick():
		try:
			values = [float(manual_entries[key].get()) for key in ("xmin", "xmax", "ymin", "ymax")]
		except ValueError:
			messagebox.showwarning(
				"Axis values", "Type numeric X min, X max, Y min and Y max values first.",
				parent=window,
			)
			return
		if values[0] == values[1] or values[2] == values[3]:
			messagebox.showwarning(
				"Axis values", "Min and max must be different on each axis.", parent=window
			)
			return
		for marker in pick_state["markers"]:
			marker.remove()
		pick_state["values"] = values
		pick_state["pixels"] = []
		pick_state["markers"] = []
		pick_state["active"] = True
		manual_var.set("Click the X min tick mark on the image.")
		canvas.draw_idle()

	def handle_manual_pick(event):
		nonlocal calibration
		pixels = pick_state["pixels"]
		pixels.append((float(event.xdata), float(event.ydata)))
		pick_state["markers"].append(
			axes.plot([event.xdata], [event.ydata], "x", color="green", markersize=12, markeredgewidth=2)[0]
		)
		canvas.draw_idle()
		prompts = ["X max", "Y min", "Y max"]
		if len(pixels) < 4:
			manual_var.set(f"Click the {prompts[len(pixels) - 1]} tick mark on the image.")
			return
		xmin_px, xmax_px = pixels[0][0], pixels[1][0]
		ymin_px, ymax_px = pixels[2][1], pixels[3][1]
		if abs(xmax_px - xmin_px) < 1 or abs(ymin_px - ymax_px) < 1:
			manual_var.set("The reference points are too close together. Start again.")
			pick_state["active"] = False
			return
		xmin, xmax, ymin, ymax = pick_state["values"]
		calibration = (xmin_px, xmax_px, ymin_px, ymax_px, xmin, xmax, ymin, ymax)
		pick_state["active"] = False
		manual_var.set("Manual calibration set. You can now read and save points.")
		reading_var.set("No coordinates read yet.")
		status_var.set("Manual axis calibration set. Click points to trace or read them.")

	def read_point(event):
		if calibration is None:
			reading_var.set(
				f"Automatic axis calibration failed: {calibration_reason}\n"
				"Set the axis values under Manual axis calibration first."
			)
			return
		px, py = float(event.xdata), float(event.ydata)
		x, y = pixel_to_data(calibration, px, py)
		readings.append((x, y))
		axes.plot([px], [py], "+", color="blue", markersize=12, markeredgewidth=2)
		reading_var.set(
			f"Point {len(readings)}: {x_label} = {x:.4g}, {y_label} = {y:.4g}"
		)
		canvas.draw_idle()

	def on_click(event):
		if event.inaxes is not axes or event.button != 1:
			return
		if pick_state["active"]:
			handle_manual_pick(event)
			return
		if reading_mode.get():
			read_point(event)
			return
		if selected["name"] is None:
			status_var.set("Add or select a series first.")
			return
		traces[selected["name"]].append((float(event.xdata), float(event.ydata)))
		select(selected["name"])

	def undo_point():
		if selected["name"] is not None and traces[selected["name"]]:
			traces[selected["name"]].pop()
			select(selected["name"])

	def clear_series():
		if selected["name"] is not None:
			traces[selected["name"]].clear()
			select(selected["name"])

	def on_scroll(event):
		if event.inaxes is not axes or event.xdata is None or event.ydata is None:
			return
		# Zoom about the cursor so the point under it stays fixed.
		scale = 1 / TRACE_ZOOM_STEP if event.button == "up" else TRACE_ZOOM_STEP
		x0, y0 = event.xdata, event.ydata
		left, right = axes.get_xlim()
		bottom, top = axes.get_ylim()
		new_x = (x0 - (x0 - left) * scale, x0 + (right - x0) * scale)
		new_y = (y0 - (y0 - bottom) * scale, y0 + (top - y0) * scale)
		# Zooming out stops at the full image.
		if abs(new_x[1] - new_x[0]) >= width:
			new_x = (0, width)
		if abs(new_y[1] - new_y[0]) >= height:
			new_y = (height, 0)
		axes.set_xlim(*new_x)
		axes.set_ylim(*new_y)
		canvas.draw_idle()

	def save_readings():
		"""Write this session's clicked coordinates to a new CSV file in Output."""
		from datetime import datetime

		output_folder = image_path.parent / "Output"
		output_folder.mkdir(parents=True, exist_ok=True)
		stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
		path = output_folder / f"{image_path.stem}_clicked_points_{stamp}.csv"
		write_rows_csv(
			path, ["Point", x_label, y_label],
			[(number, x, y) for number, (x, y) in enumerate(readings, start=1)],
		)
		return path

	def save_series_points():
		"""Write every series' clicked points, converted to data values, to one CSV file."""
		from datetime import datetime

		if calibration is None:
			messagebox.showerror(
				"Cannot save points",
				f"Automatic axis calibration failed: {calibration_reason}\n"
				"Set the axis values under Manual axis calibration first.",
				parent=window,
			)
			return
		rows = []
		series_count = 0
		for name, points in traces.items():
			if not points:
				continue
			series_count += 1
			for number, (px, py) in enumerate(points, start=1):
				x, y = pixel_to_data(calibration, px, py)
				rows.append((name, number, x, y))
		# Read-coordinates points are already data values, so they are not converted.
		if readings:
			series_count += 1
			for number, (x, y) in enumerate(readings, start=1):
				rows.append(("Read coordinates", number, x, y))
		if not rows:
			messagebox.showinfo(
				"No points", "There are no series points to save.", parent=window
			)
			return
		output_folder = image_path.parent / "Output"
		output_folder.mkdir(parents=True, exist_ok=True)
		stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
		path = output_folder / f"{image_path.stem}_series_points_{stamp}.csv"
		try:
			write_rows_csv(
				path, ["Series", "Point", x_label, y_label],
				[tuple(row) for row in rows],
			)
		except OSError as error:
			messagebox.showerror(
				"Could not save series points",
				f"Could not save the series points.\n\n{error}",
				parent=window,
			)
			return
		messagebox.showinfo(
			"Series points saved",
			f"Saved {len(rows)} point(s) from {series_count} series to:\n{path}",
			parent=window,
		)

	def done():
		result.update(
			{name: points for name, points in traces.items() if len(points) >= 2}
		)
		if readings:
			try:
				path = save_readings()
			except OSError as error:
				messagebox.showerror(
					"Could not save clicked points",
					f"Could not save the clicked points.\n\n{error}",
					parent=window,
				)
			else:
				messagebox.showinfo(
					"Clicked points saved", f"Saved {len(readings)} point(s) to:\n{path}",
					parent=window,
				)
		window.destroy()

	for name in traces:
		series_list.insert("end", name)
	ttk.Button(panel, text="Add / select series", command=add_series).pack(
		fill="x", pady=2
	)
	ttk.Button(panel, text="Undo last point", command=undo_point).pack(
		fill="x", pady=2
	)
	ttk.Button(panel, text="Clear this series", command=clear_series).pack(
		fill="x", pady=2
	)
	ttk.Button(panel, text="Save points", command=save_series_points).pack(
		fill="x", pady=2
	)
	ttk.Button(
		panel, text="Done", command=done, style="Accent.TButton"
	).pack(fill="x", pady=(10, 0))
	series_list.bind("<<ListboxSelect>>", on_list_select)
	ttk.Button(
		manual_frame, text="Pick X/Y tick marks", command=start_manual_pick
	).pack(fill="x", pady=(4, 0))
	name_entry.bind("<Return>", lambda event: add_series())
	canvas.mpl_connect("button_press_event", on_click)
	canvas.mpl_connect("scroll_event", on_scroll)
	window.protocol("WM_DELETE_WINDOW", done)
	name_entry.focus_set()
	window.wait_window()
	return result


LINE_BIN_PX = 3.0
LINE_SEQUENCE_PX = 3.0


def thin_by_x_range(x, y, pixel, pick):
	"""Keep one point per x range (about LINE_BIN_PX pixels wide), sorted by x."""
	bins = np.floor((x - x[0]) / (LINE_BIN_PX * pixel[0])).astype(int)
	edges = np.flatnonzero(np.diff(bins)) + 1
	xs = [np.median(group) for group in np.split(x, edges)]
	ys = [pick(group) for group in np.split(y, edges)]
	return np.asarray(xs), np.asarray(ys)


def thin_sequence(x, y, pixel):
	"""Keep clicked points in order, dropping those closer than LINE_SEQUENCE_PX."""
	px_x, px_y = pixel
	keep = [0]
	for index in range(1, len(x)):
		last = keep[-1]
		distance = np.hypot((x[index] - x[last]) / px_x, (y[index] - y[last]) / px_y)
		if distance >= LINE_SEQUENCE_PX:
			keep.append(index)
	if keep[-1] != len(x) - 1:
		keep.append(len(x) - 1)
	return x[keep], y[keep]


def build_line_series(entry, pixel):
	"""Return [(label, colour, x, y)] for one curve, thinned for a smooth line.

	Traced curves follow the clicked sequence when it is known. Other curves keep
	one point per x range.
	"""
	name, rgb = entry["name"], entry["rgb"]
	if len(entry["x"]) < 2:
		return []
	if entry.get("sequence") is not None:
		sequence_x, sequence_y = entry["sequence"]
		return [(name, rgb, *thin_sequence(
			np.asarray(sequence_x, dtype=float), np.asarray(sequence_y, dtype=float), pixel,
		))]
	x = np.asarray(entry["x"], dtype=float)
	y = np.asarray(entry["y"], dtype=float)
	order = np.argsort(x, kind="stable")
	x, y = x[order], y[order]
	return [(name, rgb, *thin_by_x_range(x, y, pixel, np.median))]


def save_line_outputs(
	output, entries, pixel, xmin, xmax, ymin, ymax, style_options,
	show_title, show_grid, show_axes, axis_options, show_legend, x_label, y_label,
	draw=True,
):
	series = []
	for entry in entries:
		series += build_line_series(entry, pixel)
	if not series:
		return None
	columns = []
	for name, _, x, y in series:
		columns += [(series_header(x_label, name), x), (series_header(y_label, name), y)]
	write_wide_csv(output.with_name(output.name + "_line_points.csv"), columns)
	if not draw:
		return None
	build = functools.partial(
		build_colour_recreated_figure, series, xmin, xmax, ymin, ymax,
		show_title=show_title, show_grid=show_grid, show_axes=show_axes,
		axis_options=axis_options, show_legend=show_legend, x_label=x_label,
		y_label=y_label, line_graph=True,
	)
	recreated_path = output.with_name(output.name + "_line.png")
	build(style_options=style_options).savefig(recreated_path, dpi=PLOT_EXPORT_DPI)
	return {
		"path": recreated_path, "build": functools.partial(build, style_options=style_options),
		"style": style_options, "has_legend": bool(show_legend and len(series) > 1),
	}


def process_graph(
	path,
	show_result,
	output_folder,
	save_envelope=True,
	save_overlay=True,
	return_data=False,
	show_grid=True,
	show_axes=True,
	show_title=False,
	style_options=None,
	show_legend=True,
	axis_options=None,
	preview_sink=None,
	line_graph=False,
	legend_prompt=None,
	manual_traces=None,
	multiple_lines=True,
	points_only=False,
):
	if not path.is_file():
		raise ValueError(f"Input image not found: {path}")
	with Image.open(path) as source:
		rgba = source.convert("RGBA")
		image = np.asarray(
			Image.alpha_composite(
				Image.new("RGBA", rgba.size, "white"), rgba
			).convert("RGB")
		)
	grayscale = np.asarray(Image.fromarray(image).convert("L"))
	calibration, reason = auto_calibration(grayscale)
	if calibration is None:
		raise ValueError(f"Automatic axis calibration failed: {reason}")
	print(f"{path.name}: axis tick positions and values read automatically.")
	y_tick_rows = calibration[8]
	calibration = calibration[:8]
	(
		xmin_px, xmax_px, ymin_px, ymax_px,
		xmin, xmax, ymin, ymax,
	) = calibration
	if xmin_px == xmax_px or ymin_px == ymax_px:
		raise ValueError("Axis calibration positions must be distinct.")

	# Otsu's threshold adapts to the image's line and background intensities.
	tolerance = otsu_threshold(grayscale)
	left, right = sorted((xmin_px, xmax_px))
	top, bottom = sorted((ymin_px, ymax_px))
	height, width = grayscale.shape
	yy, xx = np.indices((height, width))
	region = (
		(xx >= left) & (xx <= right)
		& (yy >= top) & (yy <= bottom)
	)
	frame = detect_plot_frame(grayscale)
	x_title, y_title = detect_axis_titles(grayscale, frame)
	x_label = x_title or "X"
	y_label = y_title or "Y"
	print(f"{path.name}: axis titles read as {x_label!r} and {y_label!r}.")
	if frame is not None:
		frame_left, frame_right, frame_top, frame_bottom = frame
		region &= (
			(xx >= frame_left + 1) & (xx <= frame_right - 1)
			& (yy >= frame_top + 1) & (yy <= frame_bottom - 1)
		)

	# Axis strokes come from the box if present, otherwise from the axis lines.
	stroke_frame = frame
	if stroke_frame is None:
		axis_lines = detect_axis_lines(grayscale)
		stroke_frame = axis_lines[:4] if axis_lines is not None else None
	# Remove only the detected zero-axis stroke pixels, not a wide band around
	# each axis where valid near-zero curve pixels may lie.
	if xmin <= 0 <= xmax:
		zero_x_px = xmin_px - xmin * (xmax_px - xmin_px) / (xmax - xmin)
		if stroke_frame is not None:
			vertical_strokes, _ = detect_zero_axis_strokes(
				grayscale, stroke_frame, zero_x_px, 0, tolerance
			)
		else:
			vertical_strokes = np.array([], dtype=int)
	else:
		vertical_strokes = np.array([], dtype=int)
	if ymin <= 0 <= ymax and stroke_frame is not None:
		zero_y_px = ymin_px - ymin * (ymax_px - ymin_px) / (ymax - ymin)
		_, horizontal_strokes = detect_zero_axis_strokes(
			grayscale, stroke_frame, 0, zero_y_px, tolerance
		)
	else:
		horizontal_strokes = np.array([], dtype=int)
	# Traced curves are removed from the automatic search so they are not counted twice.
	traced = manual_trace_masks(grayscale, region, tolerance, manual_traces)
	for _, trace_mask, _ in traced:
		region &= ~trace_mask
	# Coloured pixels are split out so they do not merge into the black curve.
	coloured, colour_clusters = find_coloured_clusters(image, region)
	ink = region & ((grayscale <= 200) | coloured)
	is_colour = bool(colour_clusters) and (
		coloured.sum() >= COLOUR_FIGURE_MIN_SHARE * ink.sum()
	)
	if is_colour:
		# Black pixels that are not coloured stay as their own curve.
		mask_sets = list(colour_clusters)
		mask_sets.append((np.zeros(3), (grayscale <= tolerance) & region & ~coloured))
	else:
		mask_sets = [(None, (grayscale <= tolerance) & region)]
	styled_series = None
	if multiple_lines and not is_colour and not return_data:
		styled_series = identify_styled_curves(
			grayscale, region, tolerance, stroke_frame, vertical_strokes,
			horizontal_strokes, y_tick_rows, calibration, left, right,
			label_prompt=legend_prompt,
		)
	if styled_series:
		mask_sets = []

	def pixels_to_data(cols, rows):
		# Pixel coordinates to data coordinates; image y increases downward.
		x = xmin + (cols - xmin_px) * (xmax - xmin) / (xmax_px - xmin_px)
		y = ymin + (ymin_px - rows) * (ymax - ymin) / (ymin_px - ymax_px)
		return x, y

	def pixels_to_points(mask):
		rows, cols = np.nonzero(mask)
		if len(cols) < 2:
			return None
		# Keep one representative point per pixel column. For a hysteresis loop,
		# retain multiple y values in columns where both branches are present.
		x, y = pixels_to_data(cols, rows)
		order = np.lexsort((y, x))
		return x[order], y[order]

	grayscale_points = None
	colour_series = []
	colour_counts = {}
	for rgb, mask in mask_sets:
		if stroke_frame is not None:
			remove_frame_tick_marks(mask, grayscale, stroke_frame, tolerance)
			remove_axis_tick_marks(mask, stroke_frame, y_tick_rows)
		remove_axis_strokes(
			mask, grayscale, vertical_strokes, horizontal_strokes, tolerance
		)
		remove_annotations(mask)
		remove_small_components(mask)
		points = pixels_to_points(mask)
		if points is None:
			continue
		if rgb is None:
			grayscale_points = points
			continue
		name = "black" if not rgb.any() else colour_name(rgb)
		colour_counts[name] = colour_counts.get(name, 0) + 1
		if colour_counts[name] > 1:
			name = f"{name}_{colour_counts[name]}"
		colour_series.append((name, rgb, *points))
	if styled_series:
		# Black dash patterns are not distinguishable in one figure, so each named
		# curve gets its own palette colour.
		palette = list(COLOUR_PALETTE.values())
		for index, (name, x, y) in enumerate(styled_series):
			colour = np.array(palette[index % len(palette)], dtype=float)
			colour_series.append((name, colour, x, y))
		print(
			"Matched curves to legend labels: "
			+ ", ".join(name for name, _, _ in styled_series) + "."
		)

	trace_sequences = {}
	for name, trace_mask, trace_path in traced:
		trace_array = np.asarray(trace_path, dtype=float)
		trace_sequences[name] = pixels_to_data(trace_array[:, 0], trace_array[:, 1])
		points = pixels_to_points(trace_mask)
		if points is None:
			print(f"No curve pixels found near the traced series {name!r}.")
			continue
		palette = list(COLOUR_PALETTE.values())
		colour = np.array(palette[len(colour_series) % len(palette)], dtype=float)
		colour_series.append((name, colour, *points))

	if return_data:
		if grayscale_points is None:
			raise ValueError(
				f"No curve pixels found using automatic grayscale threshold {tolerance}."
			)
		return grayscale_points
	if grayscale_points is None and not colour_series:
		raise ValueError(
			f"No curve pixels found using automatic grayscale threshold {tolerance}."
		)
	output = output_folder / f"{path.stem}_digitized"
	if colour_series:
		print(
			"Detected coloured curves: "
			+ ", ".join(name for name, *_ in colour_series) + "."
		)
		preview = save_colour_outputs(
			output, colour_series, xmin, xmax, ymin, ymax, style_options,
			show_title, show_grid, show_axes, axis_options, show_legend,
			save_envelope, x_label, y_label, line_graph=line_graph,
		)
		if preview_sink is not None:
			preview_sink.append(preview)
	entries = [
		{"name": name, "rgb": rgb, "x": x, "y": y, "sequence": trace_sequences.get(name)}
		for name, rgb, x, y in colour_series
	]
	if grayscale_points is not None:
		entries.append({
			"name": "curve", "rgb": np.zeros(3), "x": grayscale_points[0],
			"y": grayscale_points[1], "sequence": None,
		})
	line_preview = save_line_outputs(
		output, entries,
		(abs(xmax - xmin) / abs(xmax_px - xmin_px), abs(ymax - ymin) / abs(ymin_px - ymax_px)),
		xmin, xmax, ymin, ymax, style_options, show_title, show_grid, show_axes,
		axis_options, show_legend, x_label, y_label, draw=not points_only,
	)
	if line_preview is not None and preview_sink is not None:
		preview_sink.append(line_preview)
	if grayscale_points is None:
		finish_figures(show_result)
		return
	x, y = grayscale_points
	preview = save_grayscale_outputs(
		output, x, y, xmin, xmax, ymin, ymax, tolerance, save_envelope,
		save_overlay, show_title, show_grid, show_axes, style_options,
		axis_options, show_legend, show_result, x_label, y_label,
		line_graph=line_graph,
	)
	if preview_sink is not None:
		preview_sink.append(preview)


def build_grayscale_recreated_figure(
	x, y, xmin, xmax, ymin, ymax, style_options, show_title, show_grid,
	show_axes, axis_options, x_label, y_label, line_graph=False,
):
	fig = Figure()
	ax = fig.add_subplot()
	apply_figure_size(fig, style_options)
	if line_graph:
		ax.plot(x, y, **series_line_style(style_options, 0))
	else:
		ax.scatter(x, y, **series_scatter_style(style_options, 0))
	ax.set(
		xlabel=x_label,
		ylabel=y_label,
		title=wrap_figure_title("Digitized hysteresis loops (raster reconstruction)", fig, style_options) if show_title else "",
		xlim=(min(xmin, xmax), max(xmin, xmax)),
		ylim=(min(ymin, ymax), max(ymin, ymax)),
	)
	apply_axis_font_sizes(ax, style_options)
	set_graph_visibility(ax, show_grid, show_axes)
	apply_axis_options(ax, axis_options)
	fig.tight_layout()
	return fig


def save_grayscale_outputs(
	output, x, y, xmin, xmax, ymin, ymax, tolerance, save_envelope,
	save_overlay, show_title, show_grid, show_axes, style_options,
	axis_options, show_legend, show_result, x_label, y_label, line_graph=False,
):
	write_wide_csv(
		output.with_name(output.name + "_points.csv"), [(x_label, x), (y_label, y)],
	)
	envelope_x, positive_envelope, negative_envelope = calculate_envelope(x, y)
	write_wide_csv(
		output.with_name(output.name + "_envelope.csv"),
		[
			(series_header(x_label, "positive envelope"), envelope_x),
			(series_header(y_label, "positive envelope"), positive_envelope),
			(series_header(x_label, "negative envelope"), envelope_x),
			(series_header(y_label, "negative envelope"), negative_envelope),
		],
	)

	# A scatter reconstruction avoids imposing a false direction/order on the
	# two overlapping branches of a hysteresis loop.
	recreated_path = output.with_name(output.name + "_recreated.png")
	build = functools.partial(
		build_grayscale_recreated_figure, x=x, y=y, xmin=xmin, xmax=xmax,
		ymin=ymin, ymax=ymax, show_title=show_title, show_grid=show_grid,
		show_axes=show_axes, axis_options=axis_options, x_label=x_label,
		y_label=y_label, line_graph=line_graph,
	)
	build(style_options=style_options).savefig(recreated_path, dpi=PLOT_EXPORT_DPI)
	preview = {
		"path": recreated_path, "build": functools.partial(build, style_options=style_options),
		"style": style_options, "has_legend": False,
	}

	positive_mask = np.isfinite(positive_envelope)
	negative_mask = np.isfinite(negative_envelope)
	envelope_fig = None
	if save_envelope:
		envelope_fig, envelope_ax = plt.subplots()
		apply_figure_size(envelope_fig, style_options)
		envelope_ax.plot(
			envelope_x[positive_mask],
			positive_envelope[positive_mask],
			label="Positive envelope",
			**pair_plot_style(style_options, 0),
		)
		envelope_ax.plot(
			envelope_x[negative_mask],
			negative_envelope[negative_mask],
			label="Negative envelope",
			**pair_plot_style(style_options, 0),
		)
		envelope_ax.set(
			xlabel=x_label,
			ylabel=y_label,
			title=wrap_figure_title("Hysteresis loop loading envelope", envelope_fig, style_options) if show_title else "",
			xlim=(min(xmin, xmax), max(xmin, xmax)),
			ylim=(min(ymin, ymax), max(ymin, ymax)),
		)
		apply_axis_font_sizes(envelope_ax, style_options)
		set_graph_visibility(envelope_ax, show_grid, show_axes)
		apply_axis_options(envelope_ax, axis_options)
		set_graph_legend(envelope_ax, 1, show_legend, **legend_options(style_options))
		envelope_fig.tight_layout()
		envelope_fig.savefig(
			output.with_name(output.name + "_envelope.png"), dpi=PLOT_EXPORT_DPI
		)

	overlay_fig = None
	if save_overlay:
		overlay_fig, overlay_ax = plt.subplots()
		apply_figure_size(overlay_fig, style_options)
		scatter_style = series_scatter_style(style_options, 0)
		if style_options is None:
			scatter_style["color"] = "0.25"
		scatter_style["alpha"] = scatter_style.get("alpha", 1) * 0.25
		overlay_ax.scatter(x, y, label="Hysteretic curve", **scatter_style)
		overlay_ax.plot(
			envelope_x[positive_mask],
			positive_envelope[positive_mask],
			label="Positive envelope",
			**pair_plot_style(style_options, 0),
		)
		overlay_ax.plot(
			envelope_x[negative_mask],
			negative_envelope[negative_mask],
			label="Negative envelope",
			**pair_plot_style(style_options, 0),
		)
		overlay_ax.set(
			xlabel=x_label,
			ylabel=y_label,
			title=wrap_figure_title("Hysteresis curve with loading envelope", overlay_fig, style_options) if show_title else "",
			xlim=(min(xmin, xmax), max(xmin, xmax)),
			ylim=(min(ymin, ymax), max(ymin, ymax)),
		)
		apply_axis_font_sizes(overlay_ax, style_options)
		set_graph_visibility(overlay_ax, show_grid, show_axes)
		apply_axis_options(overlay_ax, axis_options)
		set_graph_legend(overlay_ax, 1, show_legend, **legend_options(style_options))
		overlay_fig.tight_layout()
		overlay_fig.savefig(
			output.with_name(output.name + "_overlay.png"), dpi=PLOT_EXPORT_DPI
		)
	print(f"Saved {len(x)} points; envelope data to {output.name}_envelope.csv.")
	if save_envelope:
		print(f"Saved envelope graph to {output.name}_envelope.png.")
	if save_overlay:
		print(f"Saved overlay graph to {output.name}_overlay.png.")
	print(f"Automatic grayscale threshold: {tolerance}/255.")
	finish_figures(show_result)
	return preview


def finish_figures(show_result):
	if show_result:
		print("The result plots are open; close their windows to finish.")
		plt.show()
	else:
		for number in plt.get_fignums():
			plt.close(number)


SERIES_OWNER_PREFIX = "_owner:"


def series_owner(label):
	# Helper artists such as envelope fills carry their series name after this prefix.
	if label.startswith(SERIES_OWNER_PREFIX):
		return label[len(SERIES_OWNER_PREFIX):]
	if label.startswith("_"):
		return None
	return label


def legend_series_key(text):
	# The key is the original series name; renaming changes only the displayed text.
	if not hasattr(text, "series_key"):
		text.series_key = text.get_text()
	return text.series_key


def apply_legend_renames(figure, renames):
	for axis in figure.axes:
		legend = axis.get_legend()
		if legend is None:
			continue
		for text in legend.get_texts():
			key = legend_series_key(text)
			text.set_text(renames.get(key, key))


def legend_renames_path():
	return checkbox_settings_path().with_name("legend_renames.json")


def load_legend_renames(source):
	# Renames are stored per source file, so the same file keeps its legend names.
	try:
		data = json.loads(legend_renames_path().read_text(encoding="utf-8"))
	except (OSError, ValueError):
		return {}
	saved = data.get(source) if isinstance(data, dict) else None
	if not isinstance(saved, dict):
		return {}
	return {str(key): str(value) for key, value in saved.items()}


def store_legend_renames(source, renames):
	try:
		data = json.loads(legend_renames_path().read_text(encoding="utf-8"))
	except (OSError, ValueError):
		data = {}
	if not isinstance(data, dict):
		data = {}
	if renames:
		data[source] = dict(renames)
	else:
		data.pop(source, None)
	path = legend_renames_path()
	path.parent.mkdir(parents=True, exist_ok=True)
	path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def apply_series_selection(figure, selected, dim_legend=True):
	# An empty selection shows every series.
	for axis in figure.axes:
		for artist in [*axis.lines, *axis.collections]:
			owner = series_owner(artist.get_label())
			if owner is None:
				continue
			artist.set_visible(not selected or owner in selected)
		for container in axis.containers:
			owner = series_owner(container.get_label())
			if owner is None:
				continue
			for patch in container.patches:
				patch.set_visible(not selected or owner in selected)
		legend = axis.get_legend()
		if legend is not None:
			for text in legend.get_texts():
				dimmed = dim_legend and selected and legend_series_key(text) not in selected
				text.set_alpha(0.3 if dimmed else 1.0)


def connect_legend_selection(canvas, selection, multi_var, on_change, renames, source):
	# Clicking a legend entry selects that series; Multi-select toggles it instead.
	# Double-clicking a legend entry renames it and saves the name for this source file.
	from tkinter import simpledialog

	figure = canvas.figure
	legend_names = set()
	for axis in figure.axes:
		legend = axis.get_legend()
		if legend is not None:
			legend.set_draggable(True)
			for text in legend.get_texts():
				text.set_picker(True)
				legend_names.add(legend_series_key(text))
	apply_legend_renames(figure, renames)

	def rename_entry(key):
		# The double-click press starts a legend drag, but the modal dialog swallows the
		# release, so the legend would keep following the mouse. Reset the drag state first.
		for axis in figure.axes:
			legend = axis.get_legend()
			if legend is not None and legend.get_draggable():
				legend.set_draggable(False)
				legend.set_draggable(True)
		current = renames.get(key, key)
		new_name = simpledialog.askstring(
			"Rename legend entry",
			"Legend name:",
			initialvalue=current,
			parent=canvas.get_tk_widget().winfo_toplevel(),
		)
		if new_name is None:
			return
		new_name = new_name.strip()
		if new_name and new_name != key:
			renames[key] = new_name
		else:
			renames.pop(key, None)
		store_legend_renames(source, renames)
		apply_legend_renames(figure, renames)
		canvas.draw_idle()
		on_change()

	def on_pick(event):
		if not isinstance(event.artist, Text):
			return
		name = legend_series_key(event.artist)
		if name not in legend_names:
			return
		if getattr(event.mouseevent, "dblclick", False):
			rename_entry(name)
			return
		if multi_var.get():
			selection.symmetric_difference_update({name})
		else:
			selection.clear()
			selection.add(name)
		apply_series_selection(figure, selection)
		canvas.draw_idle()
		on_change()

	canvas.mpl_connect("pick_event", on_pick)


def save_figure_selection(figure, path, selected):
	# With a selection, the saved legend lists only the selected series, at the same top-left spot.
	apply_series_selection(figure, selected, dim_legend=False)
	replaced_legends = {}
	try:
		if selected:
			renderer = figure.canvas.get_renderer()
			for axis in figure.axes:
				old = axis.get_legend()
				if old is None:
					continue
				artists = {}
				for artist in [*axis.lines, *axis.collections, *axis.containers]:
					owner = series_owner(artist.get_label())
					if owner is not None:
						artists.setdefault(owner, artist)
				entries = [
					(legend_series_key(text), text.get_text())
					for text in old.get_texts()
				]
				entries = [
					(key, label) for key, label in entries
					if key in selected and key in artists
				]
				if not entries:
					continue
				box = old.get_window_extent(renderer).transformed(
					axis.transAxes.inverted()
				)
				replaced_legends[axis] = old
				axis.legend(
					[artists[key] for key, _ in entries],
					[label for _, label in entries],
					loc="upper left",
					bbox_to_anchor=(box.x0, box.y1),
					bbox_transform=axis.transAxes,
					fontsize=old.get_texts()[0].get_fontsize(),
				)
		figure.savefig(path, dpi=PLOT_EXPORT_DPI)
	finally:
		for axis, old in replaced_legends.items():
			axis.legend_ = old
		apply_series_selection(figure, selected)


def show_processed_images(parent, previews):
	import tkinter as tk
	from tkinter import ttk, messagebox
	from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

	window = tk.Toplevel(parent)
	window.title("Processed figures")
	window.lift()
	window.focus_force()
	canvas_frame = ttk.Frame(window)
	canvas_frame.pack(padx=8, pady=(8, 4))
	caption_var = tk.StringVar(master=window)
	ttk.Label(window, textvariable=caption_var).pack()
	status_var = tk.StringVar(master=window)
	ttk.Label(window, textvariable=status_var).pack()
	controls = ttk.Frame(window)
	controls.pack(pady=(4, 8))
	legend_var = tk.StringVar(master=window)
	multi_var = tk.BooleanVar(master=window, value=False)
	state = {"index": 0, "canvas": None, "legend": {}, "selection": {}, "renames": {}}

	def update_status(preview):
		selection = state["selection"].get(state["index"], set())
		if not preview["has_legend"]:
			status_var.set("This figure has no legend.")
		elif selection:
			status_var.set(
				f"Showing {len(selection)} selected line(s). Save again saves them "
				"as a separate _selected file."
			)
		else:
			status_var.set(
				"Click a legend entry to show only that line; double-click to rename it. "
				"Tick Multi-select to choose several. Click an axis title to rename it. "
				"Drag the legend to move it, then Save again."
			)

	def show(step=0):
		state["index"] = (state["index"] + step) % len(previews)
		index = state["index"]
		preview = previews[index]
		style = None if preview["style"] is None else dict(preview["style"])
		if style is not None and index in state["legend"]:
			style["legend_location"] = state["legend"][index]
		legend_var.set((style or {}).get("legend_location", "Auto (least overlap)"))
		legend_box.configure(state="readonly" if preview["has_legend"] else "disabled")
		figure = preview["build"](style_options=style)
		figure.set_dpi(preview_dpi(figure))
		selection = state["selection"].setdefault(index, set())
		apply_series_selection(figure, selection)
		if state["canvas"] is not None:
			state["canvas"].get_tk_widget().destroy()
		canvas = FigureCanvasTkAgg(figure, master=canvas_frame)
		if index not in state["renames"]:
			state["renames"][index] = load_legend_renames(preview["path"].name)
		renames = state["renames"][index]
		connect_legend_selection(
			canvas, selection, multi_var, lambda: update_status(preview), renames,
			preview["path"].name,
		)
		connect_axis_title_editing(canvas, parent, lambda: update_status(preview))
		canvas.draw()
		canvas.get_tk_widget().pack()
		state["canvas"] = canvas
		caption_var.set(f"{preview['path'].name} ({index + 1}/{len(previews)})")
		update_status(preview)

	def change_legend(_event=None):
		state["legend"][state["index"]] = legend_var.get()
		show(0)

	def show_all():
		selection = state["selection"].setdefault(state["index"], set())
		selection.clear()
		apply_series_selection(state["canvas"].figure, selection)
		state["canvas"].draw_idle()
		update_status(previews[state["index"]])

	def save_again():
		index = state["index"]
		selection = state["selection"].get(index, set())
		path = previews[index]["path"]
		if selection:
			path = path.with_name(f"{path.stem}_selected{path.suffix}")
		try:
			save_figure_selection(state["canvas"].figure, path, selection)
		except (OSError, RuntimeError, ValueError) as error:
			messagebox.showerror(
				"Could not save graph",
				f"Could not save graph to:\n{path}\n\n{error}",
				parent=window,
			)
		else:
			status_var.set(f"Saved to {path}")

	ttk.Label(controls, text="Legend position:").pack(side="left", padx=4)
	legend_box = ttk.Combobox(
		controls, textvariable=legend_var, values=tuple(LEGEND_LOCATIONS),
		state="readonly", width=20,
	)
	legend_box.pack(side="left", padx=4)
	legend_box.bind("<<ComboboxSelected>>", change_legend)
	ttk.Button(controls, text="Save again", command=save_again).pack(side="left", padx=4)
	if len(previews) > 1:
		ttk.Button(controls, text="Previous", command=lambda: show(-1)).pack(side="left", padx=4)
		ttk.Button(controls, text="Next", command=lambda: show(1)).pack(side="left", padx=4)
	ttk.Button(controls, text="Close", command=window.destroy).pack(side="left", padx=4)
	selection_controls = ttk.Frame(window)
	selection_controls.pack(pady=(0, 8))
	ttk.Checkbutton(
		selection_controls, text="Multi-select", variable=multi_var
	).pack(side="left", padx=4)
	ttk.Button(
		selection_controls, text="Show all lines", command=show_all
	).pack(side="left", padx=4)
	show()


def is_source_image(path):
	if path.suffix.lower() not in {
		".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"
	}:
		return False
	stem = path.stem.lower()
	return not any(
		stem.endswith(suffix)
		for suffix in (
			"_digitized_envelope",
			"_digitized_overlay",
			"_digitized_recreated",
			"_digitized_colours_envelope",
			"_digitized_colours_recreated",
		)
	)


def find_source_images(folder):
	return sorted(
		(path for path in folder.iterdir() if path.is_file() and is_source_image(path)),
		key=lambda path: path.name.lower(),
	)


def make_plot_series(name, x, y, kind):
	x = np.asarray(x, dtype=float).reshape(-1)
	y = np.asarray(y, dtype=float).reshape(-1)
	if x.shape != y.shape:
		raise ValueError(f"{name}: x and y columns have different lengths.")
	valid = np.isfinite(x) & np.isfinite(y)
	if not valid.any():
		return None
	return name, x[valid], y[valid], kind


def make_index_series(name, y):
	y = np.asarray(y, dtype=float).reshape(-1)
	return make_plot_series(name, np.arange(1, y.size + 1), y, "points")


def split_series_header(text):
	axis_title, separator, series_name = text.strip().rpartition(" | ")
	if not separator:
		return text.strip(), None
	return axis_title.strip(), series_name.strip()


def read_csv_table(path):
	with path.open(newline="", encoding="utf-8-sig") as handle:
		rows = [row for row in csv.reader(handle) if any(cell.strip() for cell in row)]
	if not rows:
		raise ValueError(f"{path.name}: CSV is empty.")
	header = [cell.strip() for cell in rows[0]]
	columns = [[] for _ in header]
	for row in rows[1:]:
		for index, column in enumerate(columns):
			cell = row[index].strip() if index < len(row) else ""
			try:
				column.append(float(cell))
			except ValueError:
				column.append(np.nan)
	return header, [np.asarray(column, dtype=float) for column in columns]


def read_csv_series_colours(path):
	# Digitizer CSVs store each series' measured colour as a 'Colour | <name>' column, hex in the first data row.
	with path.open(newline="", encoding="utf-8-sig") as handle:
		rows = [row for row in csv.reader(handle) if any(cell.strip() for cell in row)]
	if len(rows) < 2:
		return {}
	colours = {}
	for index, text in enumerate(rows[0]):
		axis_title, series_name = split_series_header(text)
		if series_name is None or axis_title.casefold() != "colour":
			continue
		value = rows[1][index].strip() if index < len(rows[1]) else ""
		if re.fullmatch(r"#[0-9a-fA-F]{6}", value):
			colours[series_name] = value
	return colours


def load_plot_series(path):
	suffix = path.suffix.lower()
	if is_source_image(path):
		x, y = process_graph(
			path, show_result=False, output_folder=None, return_data=True
		)
		return [make_plot_series(path.name, x, y, "points")]

	if suffix == ".npz":
		with np.load(path) as data:
			if not {"x", "y"}.issubset(data.files):
				raise ValueError(f"{path.name}: NPZ must contain x and y arrays.")
			series = make_plot_series(path.name, data["x"], data["y"], "points")
		if series is None:
			raise ValueError(f"{path.name}: no finite x,y points were found.")
		return [series]

	if suffix == ".csv":
		header, columns = read_csv_table(path)
		tagged_indices = {}
		for index, text in enumerate(header):
			axis_title, series_name = split_series_header(text)
			if series_name is not None and axis_title.casefold() != "colour":
				tagged_indices.setdefault(series_name, []).append(index)
		if tagged_indices:
			series = []
			for series_name, indices in tagged_indices.items():
				if len(indices) != 2:
					raise ValueError(
						f"{path.name}: series {series_name!r} needs one x and one "
						"y column."
					)
				kind = "line" if "envelope" in series_name.casefold() else "points"
				item = make_plot_series(
					series_name, columns[indices[0]], columns[indices[1]], kind
				)
				if item is not None:
					series.append(item)
			if series:
				return series
			raise ValueError(f"{path.name}: no finite x,y points were found.")
		names = [split_series_header(text)[0].casefold() for text in header]
		if len(header) == 1 and names[0] != "x":
			series = make_index_series(path.name, columns[0])
			if series is None:
				raise ValueError(f"{path.name}: no finite values were found.")
			return [series]
		if "x" not in names:
			if len(header) >= 2:
				series = make_plot_series(path.name, columns[0], columns[1], "points")
				if series is not None:
					return [series]
			raise ValueError(f"{path.name}: CSV must have an x column.")
		if "y" in names:
			series = make_plot_series(
				path.name, columns[names.index("x")], columns[names.index("y")], "points"
			)
			if series is None:
				raise ValueError(f"{path.name}: no finite x,y points were found.")
			return [series]
		envelope_fields = ("positive_envelope", "negative_envelope")
		if all(field in names for field in envelope_fields):
			x = columns[names.index("x")]
			series = [
				make_plot_series(
					f"{path.stem} {field.replace('_', ' ')}",
					x,
					columns[names.index(field)],
					"line",
				)
				for field in envelope_fields
			]
			series = [item for item in series if item is not None]
			if series:
				return series
			raise ValueError(f"{path.name}: no finite envelope values were found.")
		if len(header) >= 2:
			series = make_plot_series(path.name, columns[0], columns[1], "points")
			if series is not None:
				return [series]
		raise ValueError(
			f"{path.name}: CSV must contain x,y or x,positive_envelope,"
			"negative_envelope columns."
		)

	raise ValueError(f"Unsupported plot file type: {path.name}")


def load_excel_workbook(path, read_only=True):
	try:
		from openpyxl import load_workbook
		from openpyxl.utils.exceptions import InvalidFileException
	except ImportError as error:
		raise RuntimeError(
			"Excel plotting requires openpyxl. Install it with "
			"'python -m pip install openpyxl'."
		) from error

	try:
		return load_workbook(
			path, read_only=read_only, data_only=True, keep_links=False
		)
	except (BadZipFile, InvalidFileException) as error:
		raise ValueError(f"Could not read Excel workbook {path.name}: {error}") from error


def get_excel_sheet_names(path):
	if path.suffix.casefold() == ".txt":
		return [path.stem]
	workbook = load_excel_workbook(path)
	try:
		return [sheet.title for sheet in workbook.worksheets]
	finally:
		workbook.close()


def text_cell_value(value):
	if isinstance(value, str) and value.strip():
		return value.strip()
	return None


def excel_number(value):
	if value is None or isinstance(value, bool):
		return None
	if isinstance(value, str):
		value = value.strip().replace(",", "")
		if not value:
			return None
	try:
		number = float(value)
	except (TypeError, ValueError):
		return None
	return number if np.isfinite(number) else None


def infer_axis_labels(sheet_name, workbook_name):
	for candidate in (sheet_name, workbook_name):
		parts = re.split(
			r"\s+(?:vs\.?|versus|against)\s+|_vs_",
			candidate,
			maxsplit=1,
			flags=re.IGNORECASE,
		)
		if len(parts) == 2 and all(part.strip() for part in parts):
			return parts[0].strip(), parts[1].strip()
	return None, None


def load_csv_axis_labels(path, index_x_label="X"):
	with path.open("r", encoding="utf-8-sig", newline="") as csv_file:
		header = next(csv.reader(csv_file), [])
	if len(header) == 1:
		return index_x_label, header[0].strip() or "Y"
	if len(header) < 2:
		return "X", "Y"
	if excel_number(header[0]) is not None or excel_number(header[1]) is not None:
		return infer_axis_labels(path.stem, path.stem) or ("X", "Y")
	if (
		"positive_envelope" in header[1].casefold()
		and len(header) > 2
		and "negative_envelope" in header[2].casefold()
	):
		return header[0].strip(), "Envelope"
	return split_series_header(header[0])[0] or "X", split_series_header(header[1])[0] or "Y"


def load_csv_category_pairs(path):
	with path.open("r", encoding="utf-8-sig", newline="") as csv_file:
		rows = [row for row in csv.reader(csv_file) if row]
	categories = []
	values = []
	for row in rows:
		if len(row) != 2 or excel_number(row[0]) is not None:
			return None
		value = excel_number(row[1])
		if value is None:
			if values:
				return None
			continue
		categories.append(row[0].strip())
		values.append(value)
	return (categories, values) if values else None


def load_easy_plot_file_group(path, index_x_label="X"):
	category_pairs = (
		load_csv_category_pairs(path)
		if path.suffix.casefold() == ".csv" else None
	)
	if category_pairs is not None:
		categories, values = category_pairs
		_, y_label = load_csv_axis_labels(path, index_x_label)
		return {
			"name": path.stem,
			"path": path,
			"sheet": None,
			"x_label": index_x_label,
			"y_label": y_label,
			"series": [make_index_series(y_label, values)],
			"categories": categories,
		}
	x_label, y_label = (
		load_csv_axis_labels(path, index_x_label)
		if path.suffix.casefold() == ".csv"
		else load_npz_axis_labels(path)
	)
	plot_series = load_plot_series(path)
	series = label_easy_plot_series(plot_series, y_label)
	colours = (
		read_csv_series_colours(path) if path.suffix.casefold() == ".csv" else {}
	)
	group = {
		"name": path.stem,
		"path": path,
		"sheet": None,
		"x_label": x_label,
		"y_label": y_label,
		"series": series,
		"colours": easy_plot_label_colours(plot_series, y_label, colours),
		"categories": None,
	}
	if not group["series"]:
		raise ValueError("No plottable data was found.")
	return group


def load_npz_axis_labels(path):
	with np.load(path) as data:
		x_label = str(data["x_label"]) if "x_label" in data.files else "X"
		y_label = str(data["y_label"]) if "y_label" in data.files else "Y"
	return x_label or "X", y_label or "Y"


def read_file_axis_labels(path):
	suffix = path.suffix.casefold()
	if suffix == ".csv":
		return load_csv_axis_labels(path)
	if suffix == ".npz":
		return load_npz_axis_labels(path)
	return "X", "Y"


def envelope_base_name(name):
	lowered = name.casefold()
	for side in ("positive envelope", "negative envelope"):
		if lowered == side:
			return ""
		if lowered.endswith(" " + side):
			return name[: -len(side) - 1]
	return name


def label_easy_plot_series(series, y_label):
	groups = {}
	for name, x, y, kind in series:
		key = (kind, envelope_base_name(name) if kind == "line" else name)
		groups.setdefault(key, []).append((x, y))
	multiple = len(groups) > 1
	labeled_series = []
	for (kind, base), parts in groups.items():
		label = base if multiple and base else y_label
		x = np.concatenate([part[0] for part in parts])
		y = np.concatenate([part[1] for part in parts])
		if kind == "line":
			order = np.lexsort((y, x))
			x, y = x[order], y[order]
			keep = np.ones(x.shape, dtype=bool)
			keep[1:] = (x[1:] != x[:-1]) | (y[1:] != y[:-1])
			x, y = x[keep], y[keep]
		labeled_series.append((label, x, y, kind))
	return labeled_series


def easy_plot_label_colours(series, y_label, colours):
	# Maps each label used by label_easy_plot_series to its measured colour.
	if not colours:
		return {}
	keys = {
		(kind, envelope_base_name(name) if kind == "line" else name)
		for name, _, _, kind in series
	}
	multiple = len(keys) > 1
	label_colours = {}
	for name, _, _, kind in series:
		if name in colours:
			base = envelope_base_name(name) if kind == "line" else name
			label = base if multiple and base else y_label
			label_colours.setdefault(label, colours[name])
	return label_colours


def longest_numeric_run_start(numeric_columns_by_row):
	# The data block is the longest run of rows with at least two numeric cells, so short metadata rows above it are skipped.
	best_start, best_length = None, 0
	run_start = None
	for row_index, columns in enumerate(numeric_columns_by_row + [set()]):
		if len(columns) >= 2:
			if run_start is None:
				run_start = row_index
		elif run_start is not None:
			if row_index - run_start > best_length:
				best_start, best_length = run_start, row_index - run_start
			run_start = None
	return best_start


def looks_like_rising_axis(values):
	values = np.asarray(values, dtype=float)
	if values.size < 3:
		return False
	steps = np.diff(values)
	return np.count_nonzero(steps > 0) >= 0.9 * steps.size


MANUAL_PREVIEW_MAX_ROWS = 20000
MANUAL_PREVIEW_MAX_COLUMNS = 500


def format_preview_value(value):
	if value is None:
		return ""
	if isinstance(value, float) and value.is_integer():
		value = int(value)
	text = str(value)
	return text if len(text) <= 14 else text[:13] + "…"


def describe_excel_range(selection):
	from openpyxl.utils import get_column_letter

	if isinstance(selection, dict):
		return f"X {describe_excel_range(selection['x'])}, Y {describe_excel_range(selection['y'])}"
	if isinstance(selection, list):
		return ", ".join(describe_excel_range(item) for item in selection)
	first_row, last_row, first_column, last_column = selection
	first_letter = get_column_letter(first_column + 1)
	last_letter = get_column_letter(last_column + 1)
	if last_row is None and first_row == 0:
		if first_column == last_column:
			return f"column {first_letter} (whole)"
		return f"columns {first_letter}:{last_letter} (whole)"
	end = "end" if last_row is None else str(last_row + 1)
	return f"{first_letter}{first_row + 1}:{last_letter}{end}"


def text_table_cell(field):
	number = excel_number(field)
	if number is not None:
		return number
	return field or None


def strip_trailing_empty_fields(fields):
	end = len(fields)
	while end and not fields[end - 1]:
		end -= 1
	return fields[:end]


def is_numeric_text_row(fields):
	values = [field for field in fields if field]
	return len(values) >= 2 and all(excel_number(field) is not None for field in values)


def is_units_text_row(fields):
	values = [field for field in fields if field]
	return bool(values) and all(len(field) <= 6 and excel_number(field) is None for field in values)


def locate_text_table(rows):
	# Data is the longest run of numeric rows sharing the most common column count.
	# Axis labels are the text row(s) directly above it; a short units row between labels and data is merged into them.
	numeric = [is_numeric_text_row(row) for row in rows]
	column_counts = {}
	for row, is_numeric in zip(rows, numeric):
		if is_numeric:
			count = len(strip_trailing_empty_fields(row))
			column_counts[count] = column_counts.get(count, 0) + 1
	if not column_counts:
		raise ValueError("no numeric data rows were found.")
	column_count = max(column_counts, key=column_counts.get)

	best = (0, 0)
	run_start = None
	for index in range(len(rows) + 1):
		matches = index < len(rows) and numeric[index] and len(strip_trailing_empty_fields(rows[index])) == column_count
		if matches and run_start is None:
			run_start = index
		elif not matches and run_start is not None:
			if index - run_start > best[1] - best[0]:
				best = (run_start, index)
			run_start = None
	start, end = best

	above = []
	index = start - 1
	while index >= 0 and len(above) < 2 and not numeric[index]:
		fields = strip_trailing_empty_fields(rows[index])
		if fields and len(fields) == column_count:
			above.append(fields)
		index -= 1
	header = [None] * column_count
	if above:
		labels = above[0]
		units = []
		if len(above) == 2 and is_units_text_row(above[0]) and len(above[1]) == column_count:
			units = above[0]
			labels = above[1]
		for column in range(column_count):
			label = labels[column] if column < len(labels) else ""
			unit = units[column] if column < len(units) else ""
			if label and unit:
				header[column] = f"{label} ({unit})"
			else:
				header[column] = label or unit or None
	return [header, *rows[start:end]]


def read_text_table_rows(path, max_row=None, max_col=None):
	# Tab, comma, or semicolon delimited text is detected from the first non-blank line;
	# otherwise columns are separated by runs of whitespace.
	with path.open(encoding="utf-8-sig") as handle:
		lines = handle.read().splitlines()
	delimiter = next(
		(symbol for symbol in ("\t", ",", ";") if any(symbol in line for line in lines if line.strip())),
		None,
	)
	rows = []
	for line in lines:
		fields = line.split(delimiter) if delimiter else line.split()
		rows.append([field.strip() for field in fields] if line.strip() else [])
	if not any(rows):
		raise ValueError(f"{path.name}: text file is empty.")
	table = locate_text_table(rows)
	table = table[:max_row]
	return [
		[text_table_cell(field) for field in row[:max_col]]
		for row in table
	]


def read_excel_sheet_rows(path, sheet_name, max_row=None, max_col=None):
	if path.suffix.casefold() == ".txt":
		return read_text_table_rows(path, max_row, max_col)
	workbook = load_excel_workbook(path)
	try:
		if sheet_name not in workbook.sheetnames:
			raise ValueError(
				f"{path.name}: worksheet {sheet_name!r} no longer exists."
			)
		return [
			list(row)
			for row in workbook[sheet_name].iter_rows(
				max_row=max_row, max_col=max_col, values_only=True
			)
		]
	finally:
		workbook.close()


def select_excel_rows(rows, selection):
	first_row, last_row, first_column, last_column = selection
	end_row = None if last_row is None else last_row + 1
	return [
		row[first_column:last_column + 1]
		for row in rows[first_row:end_row]
	]


def load_excel_plot_group(path, sheet_name, index_x_label="X", selection=None):
	rows = read_excel_sheet_rows(path, sheet_name)
	if selection is None:
		return load_excel_block(path, sheet_name, rows, index_x_label)
	if isinstance(selection, dict):
		# The X rectangle sets the rows; Y rectangles only contribute columns.
		first_row, last_row, x_column, _ = selection["x"]
		end_row = None if last_row is None else last_row + 1
		y_columns = sorted({
			column
			for _, _, first_column, last_column in selection["y"]
			for column in range(first_column, last_column + 1)
		})
		if not y_columns:
			raise ValueError(f"{path.name} / {sheet_name}: no Y columns selected.")
		combined = [
			[
				row[column] if column < len(row) else None
				for column in [x_column, *y_columns]
			]
			for row in rows[first_row:end_row]
		]
		return load_excel_block(
			path, sheet_name, combined, index_x_label, shared_x_layout=True
		)
	# A single rectangle is a tuple; Ctrl-selected areas are a list of rectangles.
	rectangles = [selection] if isinstance(selection, tuple) else list(selection)
	spans = {(first_row, last_row) for first_row, last_row, _, _ in rectangles}
	if len(spans) == 1:
		# Explicitly selected columns with a gap are paired in order, left column as X.
		first_row, last_row = next(iter(spans))
		end_row = None if last_row is None else last_row + 1
		span_rows = rows[first_row:end_row]
		selected_columns = sorted({
			column
			for _, _, first_column, last_column in rectangles
			for column in range(first_column, last_column + 1)
		})
		data_columns = [
			column for column in selected_columns
			if any(
				column < len(row) and excel_number(row[column]) is not None
				for row in span_rows
			)
		]
		has_gap = any(b - a > 1 for a, b in zip(data_columns, data_columns[1:]))
		if len(data_columns) >= 2 and len(data_columns) % 2 == 0 and has_gap:
			header = span_rows[0] if span_rows else []
			layout = []
			for x_column, y_column in zip(data_columns[::2], data_columns[1::2]):
				legend_column = x_column - 1
				if (
					legend_column >= 0
					and legend_column not in data_columns
					and legend_column < len(header)
					and isinstance(header[legend_column], str)
					and header[legend_column].strip()
				):
					layout.append(legend_column)
				layout.extend([x_column, y_column])
			combined = [
				[row[column] if column < len(row) else None for column in layout]
				for row in span_rows
			]
			return load_excel_block(
				path, sheet_name, combined, index_x_label, forced_pairs=True
			)
	groups = [
		load_excel_block(
			path, sheet_name, select_excel_rows(rows, rectangle), index_x_label
		)
		for rectangle in rectangles
	]
	merged = dict(groups[0])
	merged["series"] = [series for group in groups for series in group["series"]]
	return merged


def load_excel_block(path, sheet_name, rows, index_x_label="X", shared_x_layout=False, forced_pairs=False):
	if not rows:
		raise ValueError(f"{path.name} / {sheet_name}: worksheet is empty.")

	numeric_columns_by_row = [
		{
			column_index
			for column_index, value in enumerate(row)
			if excel_number(value) is not None
		}
		for row in rows
	]
	data_start = longest_numeric_run_start(numeric_columns_by_row)
	if data_start is None:
		data_start = next(
			(
				row_index for row_index, columns
				in enumerate(numeric_columns_by_row) if len(columns) >= 2
			),
			None,
		)
	if data_start is None:
		data_start = next(
			(
				row_index for row_index, columns
				in enumerate(numeric_columns_by_row) if columns
			),
			None,
		)
	if data_start is None:
		raise ValueError(
			f"{path.name} / {sheet_name}: could not find rows with numeric "
			"data."
		)

	column_counts = {}
	for columns in numeric_columns_by_row[data_start:]:
		for column_index in columns:
			column_counts[column_index] = column_counts.get(column_index, 0) + 1
	minimum_count = 2 if len(rows) - data_start > 1 else 1
	data_columns = sorted(
		column_index for column_index, count in column_counts.items()
		if count >= minimum_count
	)
	runs = []
	for column_index in data_columns:
		previous = runs[-1][-1] if runs else None
		legend_gap = (
			previous is not None
			and column_index - previous == 2
			and previous + 1 < len(rows[0])
			and isinstance(rows[0][previous + 1], str)
			and rows[0][previous + 1].strip()
		)
		if previous is not None and (column_index == previous + 1 or legend_gap):
			runs[-1].append(column_index)
		else:
			runs.append([column_index])
	if not shared_x_layout and not forced_pairs and len(runs) > 1:
		# X/Y pairs must be adjacent columns, so each run of adjacent columns is loaded on its own.
		groups = [
			load_excel_block(
				path,
				sheet_name,
				[row[max(run[0] - 1, 0):run[-1] + 1] for row in rows],
				index_x_label,
			)
			for run in runs
		]
		merged = dict(groups[0])
		merged["series"] = [series for group in groups for series in group["series"]]
		return merged
	def trim_trailing_padding(block):
		end = len(block)
		while end > 0:
			row = block[end - 1]
			if any(
				column < len(row) and excel_number(row[column]) not in (None, 0)
				for column in data_columns
			):
				break
			end -= 1
		return block[:end]

	data_rows = trim_trailing_padding(rows[data_start:])

	def numeric_column_values(column_index):
		return [
			excel_number(row[column_index])
			for row in data_rows
			if column_index < len(row) and excel_number(row[column_index]) is not None
		]

	pairs_are_x_y = forced_pairs or not shared_x_layout and len(data_columns) % 2 == 0 and all(
		looks_like_rising_axis(numeric_column_values(column))
		for column in data_columns[::2]
	)
	if shared_x_layout:
		shared_x = len(data_columns) >= 2
	else:
		shared_x = (
			len(data_columns) >= 3
			and not pairs_are_x_y
			and looks_like_rising_axis(numeric_column_values(data_columns[0]))
		)
	if not data_columns or (
		not shared_x and len(data_columns) > 1 and len(data_columns) % 2
	):
		raise ValueError(
			f"{path.name} / {sheet_name}: found {len(data_columns)} numeric "
			"data column(s); expected one column of y values, adjacent "
			"X/Y column pairs, or one X column followed by y columns."
		)

	legend_cells = {
		(0, column - 1)
		for column in data_columns[::2]
		if column > 0 and column - 1 not in data_columns
		and rows[0][column - 1] is not None
		and str(rows[0][column - 1]).strip()
	}

	def column_header(column_index, neighbor_direction):
		# A title row above a unit row gives "Title (Unit)".
		stacked = stacked_column_label(column_index)
		if stacked:
			return stacked
		for row_index in range(data_start - 1, -1, -1):
			row = rows[row_index]
			if column_index < len(row) and (row_index, column_index) not in legend_cells:
				value = row[column_index]
				if isinstance(value, str) and value.strip():
					return value.strip()
		neighbor_column = column_index + neighbor_direction
		for row_index in range(data_start - 1, -1, -1):
			row = rows[row_index]
			if (
				0 <= neighbor_column < len(row)
				and neighbor_column not in data_columns
				and (row_index, neighbor_column) not in legend_cells
			):
				value = row[neighbor_column]
				if isinstance(value, str) and value.strip():
					return value.strip()
		for row_index in range(data_start - 1, -1, -1):
			row = rows[row_index]
			nearby_labels = [
				(column, value.strip())
				for column, value in enumerate(row)
				if (
					column not in data_columns
					and (row_index, column) not in legend_cells
					and abs(column - column_index) <= 2
					and isinstance(value, str)
					and value.strip()
				)
			]
			if len(nearby_labels) >= 2:
				nearby_labels.sort(
					key=lambda item: (abs(item[0] - column_index), item[0])
				)
				return nearby_labels[0][1]
		return None

	def stacked_column_label(column_index):
		parts = []
		for row_index in range(data_start - 1, -1, -1):
			row = rows[row_index]
			value = row[column_index] if column_index < len(row) else None
			if not isinstance(value, str) or not value.strip():
				if parts:
					break
				continue
			text = value.strip()
			if text not in parts:
				parts.insert(0, text)
			if len(parts) == 2:
				break
		if len(parts) > 1:
			return f"{parts[0]} ({parts[1]})"
		return parts[0] if parts else None

	fallback_x, fallback_y = infer_axis_labels(sheet_name, path.stem)
	if len(data_columns) == 1:
		y_column = data_columns[0]
		y_rows = [
			(
				text_cell_value(row[y_column - 1])
				if y_column > 0 and y_column - 1 < len(row) else None,
				excel_number(row[y_column]),
			)
			for row in rows[data_start:]
			if y_column < len(row) and excel_number(row[y_column]) is not None
		]
		y_values = [value for _, value in y_rows]
		categories = [label or "" for label, _ in y_rows]
		y_label = column_header(y_column, 1) or fallback_y or "Y"
		series = make_index_series(y_label, y_values)
		if series is None:
			raise ValueError(
				f"{path.name} / {sheet_name}: no numeric y values were found."
			)
		return {
			"name": f"{path.stem} - {sheet_name}",
			"path": path,
			"sheet": sheet_name,
			"x_label": index_x_label,
			"y_label": y_label,
			"series": [series],
			"categories": categories if any(categories) else None,
		}
	if shared_x:
		x_column = data_columns[0]
		shared_series = []
		for y_column in data_columns[1:]:
			x_values = []
			y_values = []
			for row in data_rows:
				x_value = excel_number(row[x_column] if x_column < len(row) else None)
				y_value = excel_number(row[y_column] if y_column < len(row) else None)
				if x_value is not None and y_value is not None:
					x_values.append(x_value)
					y_values.append(y_value)
			series_name = stacked_column_label(y_column) or column_header(y_column, 1) or f"Series {len(shared_series) + 1}"
			if any(series_name == existing[0] for existing in shared_series):
				series_name = f"{series_name} {len(shared_series) + 1}"
			series = make_plot_series(series_name, x_values, y_values, "points")
			if series is not None:
				shared_series.append(series)
		if not shared_series:
			raise ValueError(
				f"{path.name} / {sheet_name}: no complete numeric X/Y pairs "
				"were found."
			)
		y_headers = {
			column_header(column, 1) or "" for column in data_columns[1:]
		}
		return {
			"name": f"{path.stem} - {sheet_name}",
			"path": path,
			"sheet": sheet_name,
			"x_label": stacked_column_label(x_column) or fallback_x or "X",
			"y_label": y_headers.pop() if len(y_headers) == 1 and "" not in y_headers
			else fallback_y or "Y",
			"series": shared_series,
		}
	plot_series = []
	first_x_label = None
	first_y_label = None
	pairs = zip(data_columns[::2], data_columns[1::2])
	for pair_index, (x_column, y_column) in enumerate(pairs, start=1):
		x_header = column_header(x_column, -1)
		y_header = column_header(y_column, 1)
		if pair_index == 1:
			first_x_label = x_header or fallback_x or "X"
			first_y_label = y_header or fallback_y or "Y"
		x_values = []
		y_values = []
		for row in data_rows:
			x_value = excel_number(
				row[x_column] if x_column < len(row) else None
			)
			y_value = excel_number(
				row[y_column] if y_column < len(row) else None
			)
			if x_value is not None and y_value is not None:
				x_values.append(x_value)
				y_values.append(y_value)
		if len(x_values) < 2:
			continue
		legend_cell = (0, x_column - 1)
		series_name = (
			str(rows[0][x_column - 1]).strip()
			if legend_cell in legend_cells
			else sheet_name if len(data_columns) == 2
			else y_header or f"Series {pair_index}"
		)
		series = make_plot_series(
			series_name,
			x_values,
			y_values,
			"points",
		)
		if series is not None:
			plot_series.append(series)

	if not plot_series:
		raise ValueError(
			f"{path.name} / {sheet_name}: no complete numeric X/Y pairs "
			"were found."
		)
	return {
		"name": f"{path.stem} - {sheet_name}",
		"path": path,
		"sheet": sheet_name,
		"x_label": first_x_label or fallback_x or "X",
		"y_label": first_y_label or fallback_y or "Y",
		"series": plot_series,
	}


ENVELOPE_LEVEL_TOLERANCE = 0.4
COMBINED_NAME_MAX_LENGTH = 60
AVERAGE_RAW_OPACITY = 0.3
EASY_PLOT_MAX_LISTED_SOURCES = 5


def add_envelope_candidates(levels, amplitude, x_values, y_values, mask, tolerance):
	# Cycles whose peak displacement lies within the tolerance share one level.
	if not np.any(mask):
		return
	for level in levels:
		if abs(level["amplitude"] - amplitude) <= tolerance:
			level["x"].extend(x_values[mask].tolist())
			level["y"].extend(y_values[mask].tolist())
			return
	levels.append({
		"amplitude": amplitude,
		"x": x_values[mask].tolist(),
		"y": y_values[mask].tolist(),
	})


def split_loop_cycles(x, y):
	"""Clean loop data and split it into cycles at upward zero crossings of x."""
	x = np.asarray(x, dtype=float).reshape(-1)
	y = np.asarray(y, dtype=float).reshape(-1)
	if x.shape != y.shape:
		raise ValueError("Loop x and y data must have matching lengths.")
	valid = np.isfinite(x) & np.isfinite(y)
	x = x[valid]
	y = y[valid]
	if x.size < 2:
		raise ValueError("At least two points are required to calculate an envelope.")

	cycle_starts = (
		[0] if x[0] > 0 or (x[0] == 0 and x[1] > 0) else []
	)
	for index in range(x.size - 1):
		if x[index] <= 0 < x[index + 1]:
			start = index if x[index] == 0 else index + 1
			if not cycle_starts or start > cycle_starts[-1]:
				cycle_starts.append(start)
	cycles = (
		list(zip(cycle_starts, cycle_starts[1:] + [x.size]))
		if len(cycle_starts) >= 2
		else [(0, x.size)]
	)
	if len(cycles) >= 2:
		start, end = cycles[-1]
		if not (np.any(x[start:end] > 0) and np.any(x[start:end] < 0)):
			cycles = cycles[:-1]
	return x, y, cycles


def calculate_easy_envelope(x, y, level_tolerance=ENVELOPE_LEVEL_TOLERANCE):
	"""Join the largest Y at each displacement level, pooled over all cycles at that level."""
	x, y, cycles = split_loop_cycles(x, y)

	positive_levels = []
	negative_levels = []
	for start, end in cycles:
		cycle_y = y[start:end]
		cycle_x = x[start:end]
		add_envelope_candidates(
			positive_levels, float(np.max(cycle_x)), cycle_x, cycle_y,
			(cycle_x > 0) & (cycle_y > 0), level_tolerance,
		)
		add_envelope_candidates(
			negative_levels, float(-np.min(cycle_x)), cycle_x, cycle_y,
			(cycle_x < 0) & (cycle_y < 0), level_tolerance,
		)

	def peak_points(levels, pick):
		levels.sort(key=lambda level: level["amplitude"])
		xs = [0.0]
		ys = [0.0]
		for level in levels:
			level_y = np.asarray(level["y"])
			index = pick(level_y)
			xs.append(level["x"][index])
			ys.append(level["y"][index])
		return np.asarray(xs), np.asarray(ys)

	positive_x, positive_y = peak_points(positive_levels, np.argmax)
	negative_x, negative_y = peak_points(negative_levels, np.argmin)
	return positive_x, positive_y, negative_x, negative_y


def calculate_fourth_cycle_peaks(x, y, level_tolerance=ENVELOPE_LEVEL_TOLERANCE):
	"""Take the point where each new displacement level is first reached, at the previous level's displacement."""
	x, y, cycles = split_loop_cycles(x, y)

	def level_points(sign):
		xs = [0.0]
		ys = [0.0]
		current = 0.0
		for start, end in cycles:
			side_x = sign * x[start:end]
			peak_index = int(np.argmax(side_x))
			if side_x[peak_index] <= current + level_tolerance:
				continue
			if current > 0:
				rising = side_x[:peak_index + 1]
				index = start + int(np.argmin(np.abs(rising - current)))
				xs.append(float(x[index]))
				ys.append(float(y[index]))
			current = float(side_x[peak_index])
		return np.asarray(xs), np.asarray(ys)

	positive_x, positive_y = level_points(1)
	negative_x, negative_y = level_points(-1)
	return positive_x, positive_y, negative_x, negative_y


ENERGY_UNIT_DIVISOR = 1000.0


def calculate_cycle_energy(x, y, cumulative=False):
	"""Return cycle numbers (from 1) and the energy dissipated per cycle in kJ, from force (kN) and displacement (mm).

	With cumulative=True, the values are running totals over the cycles.
	"""
	x, y, cycles = split_loop_cycles(x, y)
	energies = []
	for start, end in cycles:
		loop_x = np.append(x[start:end], x[start])
		loop_y = np.append(y[start:end], y[start])
		# Shoelace formula: enclosed area of the closed loop, in kN x mm (= J).
		area = 0.5 * np.sum(loop_x[:-1] * loop_y[1:] - loop_x[1:] * loop_y[:-1])
		energies.append(abs(area) / ENERGY_UNIT_DIVISOR)
	energies = np.asarray(energies, dtype=float)
	if cumulative:
		energies = np.cumsum(energies)
	return np.arange(1, len(energies) + 1), energies


EASY_PLOT_COLOR_SEQUENCES = {
	"Okabe-Ito (color vision friendly)": (
		"#000000", "#E69F00", "#56B4E9", "#009E73",
		"#F0E442", "#0072B2", "#D55E00", "#CC79A7",
	),
	"Matplotlib Tableau": (
		"#1F77B4", "#FF7F0E", "#2CA02C", "#D62728",
		"#9467BD", "#8C564B", "#E377C2", "#7F7F7F",
	),
	"ColorBrewer Set1": (
		"#E41A1C", "#377EB8", "#4DAF4A", "#984EA3",
		"#FF7F00", "#FFFF33", "#A65628", "#F781BF",
	),
	"ColorBrewer Dark2": (
		"#1B9E77", "#D95F02", "#7570B3", "#E7298A",
		"#66A61E", "#E6AB02", "#A6761D", "#666666",
	),
	"ColorBrewer Paired": (
		"#A6CEE3", "#1F78B4", "#B2DF8A", "#33A02C",
		"#FB9A99", "#E31A1C", "#FDBF6F", "#FF7F00",
	),
}

LINE_STYLE_NAMES = {"Solid": "-", "Dashed": "--", "Dash-dot": "-.", "Dotted": ":"}
MARKER_NAMES = {
	"Point": ".", "Circle": "o", "Square": "s", "Triangle": "^",
	"Diamond": "D", "Plus": "+", "Cross": "x",
}

PLOT_APPEARANCE_DEFAULTS = {
	"axis_label_size": 12,
	"tick_label_size": 10,
	"legend_size": 9,
	"title_size": 12,
	"font_family": "DejaVu Sans",
	"line_width": 1.5,
	"marker_size": 3.0,
	"figure_width": 6.4,
	"figure_height": 4.8,
	"legend_location": "Auto (least overlap)",
}
LEGEND_LOCATIONS = {
	"Auto (least overlap)": "best",
	"Upper left": "upper left",
	"Upper right": "upper right",
	"Lower left": "lower left",
	"Lower right": "lower right",
}
PLOT_EXPORT_DPI = 300
JOURNAL_SINGLE_FIGURE = "Journal - One Figure per Row"
JOURNAL_TWO_FIGURES = "Journal - Two Figures per Row"
RECOMMENDED_PRESET_NAMES = (JOURNAL_SINGLE_FIGURE, JOURNAL_TWO_FIGURES)
DEFAULT_PLOT_STYLE_NAME = JOURNAL_SINGLE_FIGURE
DEFAULT_PALETTE_NAME = "Matplotlib Tableau"
PLOT_STYLE_FILE_FORMAT = "hysteresis-plot-style"


def default_plot_style():
	return {
		"pair_colors": list(EASY_PLOT_COLOR_SEQUENCES[DEFAULT_PALETTE_NAME]),
		"pair_line_styles": ["-"] * 8,
		"pair_markers": ["."] * 8,
		"pair_opacities": [100] * 8,
		**PLOT_APPEARANCE_DEFAULTS,
	}


def recommended_plot_styles():
	single_figure = default_plot_style()
	single_figure.update({
		"axis_label_size": 10,
		"tick_label_size": 9,
		"legend_size": 8,
		"title_size": 11,
		"line_width": 0.5,
		"marker_size": 1,
		"figure_width": 6.2,
		"figure_height": 4.0,
		"font_family": "Times New Roman",
	})
	two_figures = default_plot_style()
	two_figures.update({
		"axis_label_size": 10,
		"tick_label_size": 9,
		"legend_size": 8,
		"title_size": 11,
		"line_width": 0.5,
		"marker_size": 1,
		"figure_width": 3.0,
		"figure_height": 2.6,
		"font_family": "Times New Roman",
	})
	return {
		JOURNAL_SINGLE_FIGURE: single_figure,
		JOURNAL_TWO_FIGURES: two_figures,
	}


def validate_plot_style(style):
	if not isinstance(style, dict):
		raise ValueError("A style preset must be an object.")
	for key, valid in (
		("pair_colors", lambda value: isinstance(value, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", value) is not None),
		("pair_line_styles", lambda value: value in LINE_STYLE_NAMES.values()),
		("pair_markers", lambda value: value in MARKER_NAMES.values()),
	):
		values = style.get(key)
		if not isinstance(values, list) or len(values) != 8 or not all(valid(v) for v in values):
			raise ValueError(f"Style preset must contain eight valid {key}.")
	validated = {
		key: list(style[key])
		for key in ("pair_colors", "pair_line_styles", "pair_markers")
	}
	opacities = style.get("pair_opacities", [100] * 8)
	if (
		not isinstance(opacities, list)
		or len(opacities) != 8
		or not all(
			isinstance(value, int)
			and not isinstance(value, bool)
			and 0 <= value <= 100
			for value in opacities
		)
	):
		raise ValueError("Style preset must contain eight valid pair_opacities.")
	validated["pair_opacities"] = list(opacities)
	if style.get("palette_name") in EASY_PLOT_COLOR_SEQUENCES:
		validated["palette_name"] = style["palette_name"]
	for key, default in PLOT_APPEARANCE_DEFAULTS.items():
		value = style.get(key, default)
		if key == "legend_location":
			if value not in LEGEND_LOCATIONS:
				raise ValueError(f"Style preset must contain a valid {key}.")
			validated[key] = value
			continue
		if key in {"axis_label_size", "tick_label_size", "legend_size", "title_size"}:
			valid = isinstance(value, int) and not isinstance(value, bool) and 6 <= value <= 48
		elif key == "line_width":
			valid = (
				isinstance(value, (int, float))
				and not isinstance(value, bool)
				and 0.1 <= value <= 8
			)
		elif key == "marker_size":
			valid = (
				isinstance(value, (int, float))
				and not isinstance(value, bool)
				and 0.1 <= value <= 12
			)
		elif key == "font_family":
			valid = isinstance(value, str) and 1 <= len(value) <= 80
		else:
			valid = (
				isinstance(value, (int, float))
				and not isinstance(value, bool)
				and 1 <= value <= 12
			)
		if not valid:
			raise ValueError(f"Style preset must contain a valid {key}.")
		validated[key] = value
	return validated


def plot_style_settings_path():
	return folder_settings_path().with_name("plot_styles.json")


def validate_plot_style_settings(settings):
	if not isinstance(settings, dict) or not isinstance(settings.get("presets"), dict):
		raise ValueError("Style settings must contain a presets object.")
	presets = {}
	for name, style in settings["presets"].items():
		if not isinstance(name, str) or not name.strip() or name.strip() != name:
			raise ValueError("Style preset names must be nonempty.")
		presets[name] = validate_plot_style(style)
	selected = settings.get("selected")
	if selected == "Default":
		# Older settings files used a Default preset that no longer exists.
		selected = DEFAULT_PLOT_STYLE_NAME
	if not isinstance(selected, str) or (
		selected not in presets
		and selected not in RECOMMENDED_PRESET_NAMES
	):
		raise ValueError("Selected style preset does not exist.")
	return {"selected": selected, "presets": presets}


def plot_style_choices(settings):
	return (
		*RECOMMENDED_PRESET_NAMES,
		*(name for name in settings["presets"] if name not in RECOMMENDED_PRESET_NAMES),
	)


def load_plot_style_settings():
	path = plot_style_settings_path()
	try:
		content = path.read_text(encoding="utf-8")
	except FileNotFoundError:
		return {"selected": DEFAULT_PLOT_STYLE_NAME, "presets": {}}
	try:
		return validate_plot_style_settings(json.loads(content))
	except ValueError as error:
		raise ValueError(f"Invalid style settings in {path}: {error}") from error


def save_plot_style_settings(settings):
	settings = validate_plot_style_settings(settings)
	path = plot_style_settings_path()
	path.parent.mkdir(parents=True, exist_ok=True)
	temp_path = None
	try:
		with tempfile.NamedTemporaryFile(
			mode="w", encoding="utf-8", dir=path.parent, delete=False
		) as temp:
			temp_path = Path(temp.name)
			json.dump(settings, temp, indent=2)
		os.replace(temp_path, path)
	finally:
		if temp_path is not None and temp_path.exists():
			temp_path.unlink()


def styles_folder():
	return Path(__file__).resolve().parent / "Styles"


def export_plot_style_file(path, name, style):
	payload = {
		"format": PLOT_STYLE_FILE_FORMAT,
		"name": name,
		"style": validate_plot_style(style),
	}
	path = Path(path)
	path.parent.mkdir(parents=True, exist_ok=True)
	path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def import_plot_style_file(path):
	try:
		payload = json.loads(Path(path).read_text(encoding="utf-8"))
	except json.JSONDecodeError as error:
		raise ValueError(f"{path} is not a valid style file: {error}") from error
	if not isinstance(payload, dict) or payload.get("format") != PLOT_STYLE_FILE_FORMAT:
		raise ValueError(f"{path} is not a plot style file.")
	name = payload.get("name")
	if not isinstance(name, str) or not name.strip():
		raise ValueError(f"{path} does not contain a style name.")
	return name.strip(), validate_plot_style(payload.get("style"))


def delete_plot_style(settings, name):
	if name not in settings["presets"]:
		raise ValueError(f"Style preset {name!r} does not exist.")
	presets = dict(settings["presets"])
	del presets[name]
	selected = DEFAULT_PLOT_STYLE_NAME if settings["selected"] == name else settings["selected"]
	updated = {"selected": selected, "presets": presets}
	save_plot_style_settings(updated)
	settings.clear()
	settings.update(updated)


def selected_plot_style(settings):
	session = settings.get("session_style")
	if session and session["name"] == settings["selected"]:
		return validate_plot_style(session["style"])
	style = settings["presets"].get(settings["selected"])
	if style is None:
		style = recommended_plot_styles()[settings["selected"]]
	return validate_plot_style(style)


def pair_plot_style(style, index):
	if style is None:
		return {}
	index %= 8
	return {
		"color": style["pair_colors"][index],
		"linestyle": style["pair_line_styles"][index],
		"linewidth": style.get("line_width", 1.5),
		"alpha": style["pair_opacities"][index] / 100,
	}


def pair_scatter_style(style, index):
	# No marker outline, matching Easy Plot's default marker edge width of 0; otherwise matplotlib's 1pt outline keeps tiny markers visible.
	if style is None:
		return {"linewidths": 0}
	index %= 8
	return {
		"color": style["pair_colors"][index],
		"marker": style["pair_markers"][index],
		"alpha": style["pair_opacities"][index] / 100,
		"linewidths": 0,
	}


def series_line_style(style, index, colour=None, default_width=1):
	kwargs = pair_plot_style(style, index) or {"linewidth": default_width}
	if colour is not None:
		kwargs["color"] = colour
	return kwargs


def series_scatter_style(style, index, colour=None):
	kwargs = pair_scatter_style(style, index)
	kwargs["s"] = style["marker_size"] ** 2 if style else 0.05
	if colour is not None:
		kwargs["color"] = colour
	return kwargs


def load_gui_plot_styles(root):
	from tkinter import messagebox

	try:
		return load_plot_style_settings()
	except (OSError, ValueError) as error:
		messagebox.showwarning(
			"Style presets unavailable",
			f"Could not load style presets:\n{error}\n\n"
			"Default styles will be used. Saving a preset will replace the style file.",
			parent=root,
		)
		return {"selected": DEFAULT_PLOT_STYLE_NAME, "presets": {}}


def edit_plot_style_presets(root, settings):
	import tkinter as tk
	from tkinter import colorchooser, filedialog, messagebox, simpledialog, ttk

	dialog = tk.Toplevel(root)
	dialog.title("Plot styles and appearance")
	dialog.transient(root)
	dialog_height = min(900, dialog.winfo_screenheight() - 120)
	dialog.geometry(f"940x{dialog_height}")
	dialog.minsize(860, min(780, dialog_height))
	frame = ttk.Frame(dialog, padding=14)
	frame.pack(fill="both", expand=True)
	current_name = settings["selected"]
	selected_var = tk.StringVar(value=current_name)
	pair_colors = []
	line_vars = []
	marker_vars = []
	opacity_vars = []
	swatches = []
	appearance_vars = {}

	preset_row = ttk.Frame(frame)
	preset_row.pack(fill="x", pady=(0, 10))
	ttk.Label(preset_row, text="Preset").pack(side="left", padx=(0, 8))
	preset_combo = ttk.Combobox(
		preset_row, textvariable=selected_var, state="readonly", width=36,
		values=plot_style_choices(settings),
	)
	preset_combo.pack(side="left")
	ttk.Label(
		frame,
		text=(
			"Journal presets target Word pages with 1-inch margins: one figure "
			"per row is 6.2 x 4.0 in (labels/ticks/legend/title: 10/9/8/11 pt); "
			"two figures per row are 3.0 x 2.6 in each (10/9/8/11 pt)."
		),
		wraplength=710,
		justify="left",
	).pack(anchor="w", pady=(0, 8))

	palette_row = ttk.Frame(frame)
	palette_row.pack(fill="x", pady=(0, 8))
	ttk.Label(palette_row, text="Start from palette").pack(side="left", padx=(0, 8))
	palette_var = tk.StringVar(value=DEFAULT_PALETTE_NAME)
	palette_combo = ttk.Combobox(
		palette_row, textvariable=palette_var,
		values=tuple(EASY_PLOT_COLOR_SEQUENCES), state="readonly", width=35,
	)
	palette_combo.pack(side="left")

	pair_frame = ttk.LabelFrame(
		frame, text="Pair styles (separate graphs use pair 1)", padding=8
	)
	pair_frame.pack(fill="both", expand=True)
	for column, label in enumerate(
		("Pair", "Color (click to change)", "Line style", "Marker", "Opacity (%)")
	):
		ttk.Label(pair_frame, text=label).grid(row=0, column=column, sticky="w", padx=(0, 10))

	def choose_color(index):
		_, color = colorchooser.askcolor(
			color=pair_colors[index], title=f"Choose pair {index + 1} color", parent=dialog
		)
		if color is not None:
			pair_colors[index] = color
			swatches[index].configure(background=color)

	for index in range(8):
		line_vars.append(tk.StringVar())
		marker_vars.append(tk.StringVar())
		opacity_vars.append(tk.StringVar())
		ttk.Label(pair_frame, text=str(index + 1)).grid(row=index + 1, column=0, sticky="w")
		swatch = tk.Button(
			pair_frame, width=8, command=lambda i=index: choose_color(i)
		)
		swatch.grid(row=index + 1, column=1, sticky="w", pady=1)
		swatches.append(swatch)
		ttk.Combobox(
			pair_frame, textvariable=line_vars[index], values=tuple(LINE_STYLE_NAMES),
			state="readonly", width=12,
		).grid(row=index + 1, column=2, sticky="w")
		ttk.Combobox(
			pair_frame, textvariable=marker_vars[index], values=tuple(MARKER_NAMES),
			state="readonly", width=12,
		).grid(row=index + 1, column=3, sticky="w")
		ttk.Spinbox(
			pair_frame,
			from_=0,
			to=100,
			increment=5,
			width=7,
			textvariable=opacity_vars[index],
		).grid(row=index + 1, column=4, sticky="w")

	appearance_frame = ttk.LabelFrame(frame, text="Appearance", padding=8)
	appearance_frame.pack(fill="x", pady=(8, 0))
	appearance_settings = (
		("axis_label_size", "Axis labels", 6, 48, 1),
		("tick_label_size", "Tick labels", 6, 48, 1),
		("legend_size", "Legend", 6, 48, 1),
		("title_size", "Figure title", 6, 48, 1),
		("line_width", "Line width", 0.1, 8, 0.1),
		("marker_size", "Marker size", 0.1, 12, 0.1),
		("figure_width", "Figure width (in)", 1, 12, 0.1),
		("figure_height", "Figure height (in)", 1, 12, 0.1),
	)
	for index, (key, label, minimum, maximum, increment) in enumerate(appearance_settings):
		row, column = divmod(index, 3)
		column *= 2
		appearance_vars[key] = tk.StringVar()
		ttk.Label(appearance_frame, text=label).grid(
			row=row, column=column, sticky="w", padx=(0, 6), pady=3
		)
		ttk.Spinbox(
			appearance_frame,
			from_=minimum,
			to=maximum,
			increment=increment,
			width=7,
			textvariable=appearance_vars[key],
		).grid(row=row, column=column + 1, sticky="w", padx=(0, 14), pady=3)

	legend_location_var = tk.StringVar()
	ttk.Label(appearance_frame, text="Legend position").grid(
		row=3, column=0, sticky="w", padx=(0, 6), pady=3
	)
	ttk.Combobox(
		appearance_frame, textvariable=legend_location_var,
		values=tuple(LEGEND_LOCATIONS), state="readonly", width=24,
	).grid(row=3, column=1, columnspan=5, sticky="w", pady=3)

	font_family_var = tk.StringVar()
	ttk.Label(appearance_frame, text="Font").grid(
		row=4, column=0, sticky="w", padx=(0, 6), pady=3
	)
	ttk.Combobox(
		appearance_frame, textvariable=font_family_var,
		values=available_font_families(), state="readonly", width=24,
	).grid(row=4, column=1, columnspan=5, sticky="w", pady=3)

	def preset_is_protected(name):
		return name in RECOMMENDED_PRESET_NAMES and name not in settings["presets"]

	def style_for(name):
		session = settings.get("session_style")
		if session and session["name"] == name:
			return session["style"]
		if name in settings["presets"]:
			return settings["presets"][name]
		return recommended_plot_styles()[name]

	def populate(style):
		pair_colors[:] = style["pair_colors"]
		palette_var.set(style.get("palette_name", DEFAULT_PALETTE_NAME))
		for index in range(8):
			swatches[index].configure(background=pair_colors[index])
			line_vars[index].set(next(
				name for name, value in LINE_STYLE_NAMES.items()
				if value == style["pair_line_styles"][index]
			))
			marker_vars[index].set(next(
				name for name, value in MARKER_NAMES.items()
				if value == style["pair_markers"][index]
			))
			opacity_vars[index].set(str(style["pair_opacities"][index]))
		for key, variable in appearance_vars.items():
			variable.set(str(style[key]))
		legend_location_var.set(style["legend_location"])
		font_family_var.set(style["font_family"])

	def current_style():
		result = {
			"pair_colors": list(pair_colors),
			"pair_line_styles": [LINE_STYLE_NAMES[var.get()] for var in line_vars],
			"pair_markers": [MARKER_NAMES[var.get()] for var in marker_vars],
			"pair_opacities": [int(var.get()) for var in opacity_vars],
			"palette_name": palette_var.get(),
		}
		for key, (label, _, _, _) in {
			"axis_label_size": ("Axis labels", 6, 48, 1),
			"tick_label_size": ("Tick labels", 6, 48, 1),
			"legend_size": ("Legend", 6, 48, 1),
			"title_size": ("Figure title", 6, 48, 1),
			"line_width": ("Line width", 0.1, 8, 0.1),
			"marker_size": ("Marker size", 0.1, 12, 0.1),
			"figure_width": ("Figure width", 1, 12, 0.1),
			"figure_height": ("Figure height", 1, 12, 0.1),
		}.items():
			try:
				value = (
					int(appearance_vars[key].get())
					if key.endswith("_size") and key not in {"line_width", "marker_size"}
					else float(appearance_vars[key].get())
				)
			except ValueError as error:
				raise ValueError(f"Enter a valid {label.lower()} value.") from error
			result[key] = value
		result["legend_location"] = legend_location_var.get()
		result["font_family"] = font_family_var.get()
		return validate_plot_style(result)

	def select_preset(event=None):
		nonlocal current_name
		new_name = selected_var.get()
		try:
			style = current_style()
		except ValueError as error:
			messagebox.showerror("Invalid appearance value", str(error), parent=dialog)
			selected_var.set(current_name)
			return
		if style != style_for(current_name) and not messagebox.askyesno(
			"Discard changes?", "Discard unsaved changes to this style?", parent=dialog
		):
			selected_var.set(current_name)
			return
		current_name = new_name
		populate(style_for(current_name))
		delete_button.configure(
			state="disabled" if preset_is_protected(current_name) else "normal"
		)

	def select_palette(event=None):
		pair_colors[:] = EASY_PLOT_COLOR_SEQUENCES[palette_var.get()]
		for swatch, color in zip(swatches, pair_colors):
			swatch.configure(background=color)

	def persist(name, style):
		presets = dict(settings["presets"])
		if name not in RECOMMENDED_PRESET_NAMES or name in presets:
			presets[name] = style
		updated = {"selected": name, "presets": presets}
		try:
			save_plot_style_settings(updated)
		except (OSError, ValueError) as error:
			messagebox.showerror("Could not save styles", str(error), parent=dialog)
			return False
		settings.clear()
		settings.update(updated)
		return True

	def save_as():
		nonlocal current_name
		try:
			style = current_style()
		except ValueError as error:
			messagebox.showerror("Invalid appearance value", str(error), parent=dialog)
			return
		name = simpledialog.askstring("Save style", "Preset name:", parent=dialog)
		if name is None:
			return
		name = name.strip()
		if not name:
			messagebox.showerror(
				"Invalid name", "Enter a preset name.", parent=dialog
			)
			return
		if name.casefold() in {
			recommended.casefold() for recommended in RECOMMENDED_PRESET_NAMES
		}:
			messagebox.showerror(
				"Reserved name",
				"Journal recommendation names are reserved. Choose another name.",
				parent=dialog,
			)
			return
		if name in settings["presets"] and not messagebox.askyesno(
			"Replace preset?", f"Replace the existing preset {name!r}?", parent=dialog
		):
			return
		if persist(name, style):
			current_name = name
			selected_var.set(name)
			preset_combo.configure(values=plot_style_choices(settings))
			delete_button.configure(state="normal")

	def delete_preset():
		nonlocal current_name
		if preset_is_protected(current_name):
			return
		if not messagebox.askyesno(
			"Delete preset?", f"Delete the saved preset {current_name!r}?", parent=dialog
		):
			return
		try:
			delete_plot_style(settings, current_name)
		except (OSError, ValueError) as error:
			messagebox.showerror("Could not delete style", str(error), parent=dialog)
			return
		current_name = settings["selected"]
		selected_var.set(current_name)
		preset_combo.configure(values=plot_style_choices(settings))
		populate(style_for(current_name))
		delete_button.configure(
			state="disabled" if preset_is_protected(current_name) else "normal"
		)

	def apply():
		try:
			style = current_style()
		except ValueError as error:
			messagebox.showerror("Invalid appearance value", str(error), parent=dialog)
			return
		if preset_is_protected(current_name):
			settings["session_style"] = {"name": current_name, "style": style}
			settings["selected"] = current_name
			dialog.destroy()
			return
		if persist(current_name, style):
			dialog.destroy()

	def export_style():
		try:
			style = current_style()
		except ValueError as error:
			messagebox.showerror("Invalid appearance value", str(error), parent=dialog)
			return
		styles_folder().mkdir(parents=True, exist_ok=True)
		path = filedialog.asksaveasfilename(
			parent=dialog,
			title="Export style",
			initialdir=str(styles_folder()),
			initialfile=f"{current_name}.json",
			defaultextension=".json",
			filetypes=(("Plot style files", "*.json"),),
		)
		if not path:
			return
		try:
			export_plot_style_file(path, current_name, style)
		except (OSError, ValueError) as error:
			messagebox.showerror("Could not export style", str(error), parent=dialog)

	def import_style():
		nonlocal current_name
		try:
			style_now = current_style()
		except ValueError as error:
			messagebox.showerror("Invalid appearance value", str(error), parent=dialog)
			return
		if style_now != style_for(current_name) and not messagebox.askyesno(
			"Discard changes?", "Discard unsaved changes to this style?", parent=dialog
		):
			return
		path = filedialog.askopenfilename(
			parent=dialog,
			title="Import style",
			initialdir=str(styles_folder()),
			filetypes=(("Plot style files", "*.json"),),
		)
		if not path:
			return
		try:
			name, style = import_plot_style_file(path)
		except (OSError, ValueError) as error:
			messagebox.showerror("Could not import style", str(error), parent=dialog)
			return
		reserved_names = {preset.casefold() for preset in RECOMMENDED_PRESET_NAMES}
		if name.casefold() in reserved_names:
			name = simpledialog.askstring(
				"Import style",
				"This name is reserved. Enter a new preset name:",
				initialvalue=f"{name} (imported)",
				parent=dialog,
			)
			if name is None:
				return
			name = name.strip()
			if not name or name.casefold() in reserved_names:
				messagebox.showerror(
					"Invalid name", "Choose a name that is not a journal preset name.",
					parent=dialog,
				)
				return
		if name in settings["presets"] and not messagebox.askyesno(
			"Replace preset?", f"Replace the existing preset {name!r}?", parent=dialog
		):
			return
		if persist(name, style):
			current_name = name
			selected_var.set(name)
			preset_combo.configure(values=(
				"Default",
				*RECOMMENDED_PRESET_NAMES,
				*(preset for preset in settings["presets"] if preset not in RECOMMENDED_PRESET_NAMES),
			))
			populate(style)
			delete_button.configure(state="normal")

	preset_combo.bind("<<ComboboxSelected>>", select_preset)
	palette_combo.bind("<<ComboboxSelected>>", select_palette)
	populate(style_for(current_name))
	button_row = ttk.Frame(frame)
	button_row.pack(fill="x", pady=(10, 0))
	ttk.Button(button_row, text="Save as...", command=save_as).pack(side="left", padx=(0, 8))
	delete_button = ttk.Button(
		button_row, text="Delete", command=delete_preset,
		state="disabled" if preset_is_protected(current_name) else "normal",
	)
	delete_button.pack(side="left")
	ttk.Button(button_row, text="Export...", command=export_style).pack(side="left", padx=(8, 0))
	ttk.Button(button_row, text="Import...", command=import_style).pack(side="left", padx=(8, 0))
	ttk.Button(button_row, text="Cancel", command=dialog.destroy).pack(side="right")
	ttk.Button(button_row, text="Apply", command=apply).pack(side="right", padx=(0, 8))
	dialog.grab_set()
	dialog.wait_window(dialog)


AXIS_UNIT_SYMBOLS = {
	"mm", "cm", "m", "km", "in", "ft", "N", "kN", "MN", "Nm", "kNm", "Nmm", "kNmm",
	"kg", "t", "Pa", "kPa", "MPa", "GPa", "s", "ms", "min", "h", "%", "kN/m", "N/mm",
}


def bracket_axis_unit(label):
	match = re.fullmatch(r"(.*?)\s*\[([^\[\]]+)\]", label)
	if match:
		return f"{match.group(1).rstrip()} ({match.group(2).strip()})"
	match = re.fullmatch(r"(.*?)\s*,?\s+(\S+)", label)
	if match and match.group(2) in AXIS_UNIT_SYMBOLS:
		return f"{match.group(1)} ({match.group(2)})"
	return label


def easy_plot_legend_label(name, group, label_counts):
	# Same-named series from different sheets or files get the group name appended, so each legend entry toggles its own line.
	if label_counts.get(name, 0) > 1:
		return f"{name} ({group['name']})"
	return name


def create_easy_plot_figure(
	groups, graph_name, title, style_options=None, axis_options=None,
	detail_settings=None, layers=None, average=False,
):
	figure, axis = plt.subplots()
	plotted = False
	details = normalize_plot_detail_settings(detail_settings or {})
	series_count = sum(len(group["series"]) for group in groups)
	style = {
		"show_title": False,
		"show_grid": True,
		"show_axes": True,
		"show_legend": True,
		"palette_name": DEFAULT_PALETTE_NAME,
		"pair_opacities": [100] * 8,
		"pair_line_styles": ["-"] * 8,
		"pair_markers": ["."] * 8,
		**PLOT_APPEARANCE_DEFAULTS,
	}
	if style_options:
		style.update(style_options)
	apply_figure_size(figure, style)
	font_families = font_family_names(style)

	colors = style.get("pair_colors", EASY_PLOT_COLOR_SEQUENCES[style["palette_name"]])

	def envelope_marker_options(graph_name, style_index, color):
		options = details[graph_name]
		if not options["show_markers"]:
			return {}
		return {
			"marker": easy_plot_marker(style, style_index % 8),
			"markersize": style["marker_size"],
			"markeredgecolor": color,
		}

	def draw_envelope(label, x, y, color, line_style, opacity, style_index, active_name):
		calculate = (
			calculate_fourth_cycle_peaks if active_name == "fourth_cycle"
			else calculate_easy_envelope
		)
		positive_x, upper, negative_x, lower = calculate(
			x, y, details[active_name]["level_tolerance"],
		)
		envelope_x = np.concatenate((negative_x[:0:-1], positive_x))
		envelope_y = np.concatenate((lower[:0:-1], upper))
		axis.plot(
			envelope_x,
			envelope_y,
			color=color,
			linestyle=line_style,
			linewidth=style["line_width"],
			alpha=opacity,
			label=label,
			**envelope_marker_options(active_name, style_index, color),
		)
		envelope_options = details[active_name]
		if envelope_options.get("fill_under"):
			axis.fill_between(
				envelope_x,
				envelope_y,
				0,
				color=color,
				alpha=envelope_options["fill_alpha"] * opacity,
				linewidth=0,
					label=f"{SERIES_OWNER_PREFIX}{label}",
			)

	# Each entry is (label, x, y) for one average line, saved to CSV alongside the graph.
	average_series = []
	figure.average_series = average_series
	label_counts = {}
	for group in groups:
		for name, *_ in group["series"]:
			label_counts[name] = label_counts.get(name, 0) + 1
	bar_slot_width = easy_plot_bar_slot_width(
		groups, details["bar"]["bar_width"], series_count
	)
	def draw_layer(active_name, layer_suffix="", color_offset=0):
		series_index = 0
		plotted = False
		# The average is taken over the curves each graph type draws, so scatter and bar have none.
		average_active = average and active_name in ("line", "envelope", "fourth_cycle")
		average_inputs = []
		for group in groups:
			for name, x, y, kind in group["series"]:
				style_index = series_index % 8
				color = group.get("colours", {}).get(
					name, colors[(color_offset + series_index) % len(colors)]
				)
				label = easy_plot_legend_label(name, group, label_counts)
				if layer_suffix:
					# A single series needs no name in the legend, since the graph type identifies it.
					label = layer_suffix if series_count == 1 else f"{label} ({layer_suffix})"
				line_style = style["pair_line_styles"][style_index]
				opacity = style["pair_opacities"][style_index] / 100
				if average_active:
					opacity *= AVERAGE_RAW_OPACITY
					average_inputs.append((x, y, kind))
				if active_name == "scatter":
					scatter_options = details["scatter"]
					axis.scatter(
						x,
						y,
						s=style["marker_size"] ** 2,
						marker=style["pair_markers"][style_index],
						color=color,
						alpha=0.65 * opacity,
						label=label,
						edgecolors=resolve_edge_color(
							scatter_options["marker_edge_color"], color
						),
						linewidths=scatter_options["marker_edge_width"],
					)
					plotted = True
				elif active_name == "line":
					line_options = details["line"]
					# In a single-series overlay the line layer is drawn 25% transparent.
					line_alpha = opacity * 0.75 if layer_suffix and series_count == 1 else opacity
					axis.plot(
						x,
						y,
						color=color,
						linestyle=line_style,
						linewidth=style["line_width"],
						alpha=line_alpha,
						label=label,
						marker=easy_plot_marker(style, style_index)
						if line_options["show_markers"] else "None",
						markersize=style["marker_size"],
						markeredgecolor=color,
					)
					plotted = True
				elif active_name == "bar":
					bar_options = details["bar"]
					offset = (series_index - (series_count - 1) / 2) * bar_slot_width
					bars = axis.bar(
						np.asarray(x, dtype=float) + offset,
						y,
						width=bar_slot_width,
						color=color,
						alpha=opacity,
						edgecolor=resolve_edge_color(bar_options["edge_color"], color),
						linewidth=bar_options["edge_width"],
						label=label,
					)
					if bar_options["show_value_labels"]:
						axis.bar_label(
							bars,
							fmt=f"%.{bar_options['value_decimals']}f",
							fontsize=style["tick_label_size"],
							fontfamily=font_families,
						)
					plotted = True
				elif active_name == "energy":
					energy_options = details["energy"]
					cycle_numbers, energies = calculate_cycle_energy(
						x, y, energy_options["cumulative"]
					)
					axis.plot(
						cycle_numbers,
						energies,
						color=color,
						linestyle=line_style,
						linewidth=style["line_width"],
						alpha=opacity,
						label=label,
						marker=easy_plot_marker(style, style_index)
						if energy_options["show_markers"] else "None",
						markersize=style["marker_size"],
						markeredgecolor=color,
					)
					plotted = True
				elif active_name in ("envelope", "fourth_cycle"):
					if kind == "line":
						axis.plot(
							x,
							y,
							color=color,
							linestyle=line_style,
							linewidth=style["line_width"],
							alpha=opacity,
							label=label,
							**envelope_marker_options(active_name, series_index, color),
						)
					else:
						draw_envelope(
							label, x, y, color, line_style, opacity, series_index,
							active_name,
						)
					plotted = True
				elif active_name == "overlay":
					if kind == "line":
						axis.plot(
							x,
							y,
							color=color,
							linestyle=line_style,
							linewidth=style["line_width"],
							alpha=opacity,
							label=label,
							**envelope_marker_options(active_name, series_index, color),
						)
					else:
						axis.plot(
							x,
							y,
							color=color,
							linestyle=line_style,
							linewidth=style["line_width"],
							alpha=details["overlay"]["raw_data_opacity"] / 100 * opacity,
							label=f"{SERIES_OWNER_PREFIX}{label}",
						)
						draw_envelope(
							label, x, y, color, line_style, opacity, series_index,
							active_name,
						)
					plotted = True
				series_index += 1
		if average_active and len(average_inputs) >= 2:
			level_tolerance = details[active_name]["level_tolerance"] if active_name != "line" else None
			curves = [
				drawn_curve(active_name, x, y, kind, level_tolerance)
				for x, y, kind in average_inputs
			]
			average_x, average_y = average_of_curves(curves)
			average_color = colors[(color_offset + series_index) % len(colors)]
			average_label = f"Average ({layer_suffix})" if layer_suffix else "Average"
			average_series.append((average_label, average_x, average_y))
			axis.plot(
				average_x,
				average_y,
				color=average_color,
				linestyle="-",
				linewidth=style["line_width"] * 1.5,
				alpha=1.0,
				label=average_label,
				marker="None",
			)
			plotted = True
		return plotted

	if graph_name == "overlay" and layers:
		# Overlay stacks every selected graph type on the same axis, and each plot takes the next palette colour.
		plotted = False
		color_offset = 0
		for layer_name, layer_label in layers:
			plotted = draw_layer(layer_name, layer_label, color_offset) or plotted
			color_offset += series_count
	else:
		plotted = draw_layer(graph_name)

	if not plotted:
		plt.close(figure)
		return None

	x_label = next((group["x_label"] for group in groups if group["x_label"]), "X")
	y_label = next((group["y_label"] for group in groups if group["y_label"]), "Y")
	x_title = bracket_axis_unit(x_label)
	y_title = bracket_axis_unit(y_label)
	if graph_name == "energy":
		x_title = "Cycles"
		y_title = (
			"Cumulative energy dissipation (kJ)"
			if details["energy"]["cumulative"]
			else "Energy dissipation (kJ)"
		)
	axis.set_xlabel(
		x_title[:1].upper() + x_title[1:], fontsize=style["axis_label_size"],
		fontfamily=font_families,
	)
	axis.set_ylabel(
		y_title[:1].upper() + y_title[1:], fontsize=style["axis_label_size"],
		fontfamily=font_families,
	)
	axis.tick_params(
		axis="both", labelsize=style["tick_label_size"], labelfontfamily=font_families
	)
	if style["show_title"]:
		axis.set_title(
			title[:1].upper() + title[1:], fontsize=style["title_size"],
			fontfamily=font_families,
		)
	set_graph_visibility(axis, style["show_grid"], style["show_axes"])
	if graph_name == "energy":
		axis.xaxis.set_major_locator(MaxNLocator(integer=True))
	apply_axis_options(axis, axis_options)
	categories = next(
		(group["categories"] for group in groups if group.get("categories")),
		None,
	)
	if graph_name == "bar" and categories:
		axis.set_xticks(range(1, len(categories) + 1))
		rotation = 45 if max(len(label) for label in categories) > 6 else 0
		axis.set_xticklabels(
			categories,
			rotation=rotation,
			ha="right" if rotation else "center",
		)
	pair_count = sum(len(group["series"]) for group in groups)
	legend_count = pair_count
	if graph_name == "overlay" and layers:
		# Layer names are the legend entries, so the legend is shown even for one series.
		legend_count = max(pair_count, 2)
	set_graph_legend(
		axis, legend_count, style["show_legend"], **legend_options(style)
	)
	figure.tight_layout()
	return figure


def easy_plot_output_path(folder, name, graph_name, combined):
	safe_name = re.sub(r'[<>:"/\\|?*]', "_", name).strip(" .") or "plot"
	combined_part = "combined_" if combined else ""
	return folder / f"{safe_name}_easy_{combined_part}{graph_name}.png"


def easy_plot_envelope_csv_columns(
	groups, level_tolerance=ENVELOPE_LEVEL_TOLERANCE, calculate=calculate_easy_envelope,
):
	# Columns hold the same points that the envelope graph draws for each series.
	x_label = next((group["x_label"] for group in groups if group["x_label"]), "X")
	y_label = next((group["y_label"] for group in groups if group["y_label"]), "Y")
	label_counts = {}
	for group in groups:
		for name, *_ in group["series"]:
			label_counts[name] = label_counts.get(name, 0) + 1
	columns = []
	for group in groups:
		for name, x, y, kind in group["series"]:
			label = easy_plot_legend_label(name, group, label_counts)
			if kind == "line":
				curve_x, curve_y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
			else:
				positive_x, upper, negative_x, lower = calculate(
					x, y, level_tolerance,
				)
				curve_x = np.concatenate((negative_x[:0:-1], positive_x))
				curve_y = np.concatenate((lower[:0:-1], upper))
			columns.append((series_header(x_label, label), curve_x))
			columns.append((series_header(y_label, label), curve_y))
	return columns


def easy_plot_energy_csv_columns(groups, cumulative=False):
	# Each series gets a cycle column and an energy column, matching the energy graph.
	label_counts = {}
	for group in groups:
		for name, *_ in group["series"]:
			label_counts[name] = label_counts.get(name, 0) + 1
	energy_title = (
		"Cumulative energy dissipation (kJ)" if cumulative else "Energy dissipation (kJ)"
	)
	columns = []
	for group in groups:
		for name, x, y, kind in group["series"]:
			label = easy_plot_legend_label(name, group, label_counts)
			cycle_numbers, energies = calculate_cycle_energy(x, y, cumulative)
			columns.append((series_header("Cycle", label), cycle_numbers))
			columns.append((series_header(energy_title, label), energies))
	return columns


def easy_plot_average_csv_columns(groups, average_series):
	# Each average line gets an X column and a Y column, with the same headers as the other Easy Plot CSVs.
	x_label = next((group["x_label"] for group in groups if group["x_label"]), "X")
	y_label = next((group["y_label"] for group in groups if group["y_label"]), "Y")
	columns = []
	for label, x, y in average_series:
		columns.append((series_header(x_label, label), x))
		columns.append((series_header(y_label, label), y))
	return columns


def combined_easy_plot_base_name(groups):
	names = []
	seen = set()
	for group in groups:
		name = group["path"].stem
		if group["sheet"]:
			name = f"{name}_{group['sheet']}"
		name = re.sub(r'[<>:"/\\|?*]', "_", name).strip(" .")
		if name and name.casefold() not in seen:
			names.append(name)
			seen.add(name.casefold())
	if not names:
		return "selected_files"
	joined = "_".join(names)
	if len(joined) <= COMBINED_NAME_MAX_LENGTH:
		return joined
	short_name = names[0][:COMBINED_NAME_MAX_LENGTH].rstrip(" _-")
	return f"{short_name}_and_{len(names) - 1}_more"


def drawn_curve(active_name, x, y, kind, level_tolerance):
	# Mirrors draw_layer: envelope and 4th cycle graphs draw raw curves for "line" series.
	if active_name in ("envelope", "fourth_cycle") and kind != "line":
		calculate = (
			calculate_fourth_cycle_peaks if active_name == "fourth_cycle"
			else calculate_easy_envelope
		)
		positive_x, upper, negative_x, lower = calculate(x, y, level_tolerance)
		return (
			np.concatenate((negative_x[:0:-1], positive_x)),
			np.concatenate((lower[:0:-1], upper)),
		)
	return np.asarray(x, dtype=float), np.asarray(y, dtype=float)


def average_of_curves(curves):
	# Curves keep their recorded order, so loops are not re-sorted. Each curve is
	# linearly interpolated onto the point count of the first curve, then averaged point by point.
	valid_curves = []
	for x, y in curves:
		valid = np.isfinite(x) & np.isfinite(y)
		if not valid.any():
			raise ValueError("A selected curve has no valid points to average.")
		valid_curves.append((x[valid], y[valid]))
	count = valid_curves[0][0].size
	if count < 2:
		raise ValueError("The first selected curve needs at least two points to average.")
	position = np.linspace(0.0, 1.0, count)
	resampled = [
		(
			np.interp(position, np.linspace(0.0, 1.0, x.size), x),
			np.interp(position, np.linspace(0.0, 1.0, y.size), y),
		)
		for x, y in valid_curves
	]
	return (
		np.mean([x for x, _ in resampled], axis=0),
		np.mean([y for _, y in resampled], axis=0),
	)


def easy_plot_output_groups(groups, combine):
	if combine:
		return [(
			groups, groups[0]["path"].parent / "Output",
			combined_easy_plot_base_name(groups),
		)]
	output_groups = []
	for group in groups:
		for series in group["series"]:
			name = group["name"]
			if len(group["series"]) > 1:
				name = f"{name} - {series[0]}"
			output_groups.append((
				[{**group, "series": [series]}],
				group["path"].parent / "Output",
				name,
			))
	return output_groups


def combined_plot_base_name(paths):
	generated_suffixes = (
		"_digitized_points",
		"_digitized_envelope",
		"_digitized_overlay",
		"_digitized_recreated",
		"_digitized_colours_points",
		"_digitized_colours_envelope",
		"_digitized_colours_recreated",
		"_points",
		"_envelope",
		"_overlay",
		"_recreated",
	)
	names = []
	seen = set()
	for path in paths:
		name = path.stem
		for suffix in generated_suffixes:
			if name.casefold().endswith(suffix):
				name = name[:-len(suffix)]
				break
		name = re.sub(r'[<>:"/\\|?*]', "_", name).strip(" .")
		if name and name.casefold() not in seen:
			names.append(name)
			seen.add(name.casefold())
	return "_".join(names) or "selected_files"


def next_combined_plot_path(output_folder, base_name, graph_name):
	return output_folder / f"{base_name}_combined_{graph_name}.png"


def folder_settings_path():
	app_data = Path(os.environ.get("APPDATA") or Path.home())
	return app_data / "HysteresisFigureDigitizer" / "settings.json"


CHECKBOX_SETTINGS_DEFAULTS = {
	"digitizer": {
		"points": True,
		"envelope": True,
		"overlay": True,
		"line_graph": False,
		"multiple_lines": True,
		"show_grid": True,
		"show_axes": True,
		"show_title": False,
		"show_legend": True,
	},
	"easy_plot": {
		"combine": False,
		"average_line": False,
		"scatter": True,
		"line": False,
		"envelope": False,
		"overlay": False,
		"fourth_cycle": False,
		"bar": False,
		"energy": False,
		"show_grid": True,
		"show_axes": True,
		"show_title": False,
		"show_legend": True,
	},
	"app": {
		"dark_mode": False,
	},
}


def checkbox_settings_path():
	return folder_settings_path().with_name("checkbox_settings.json")


def normalize_checkbox_settings(settings):
	if not isinstance(settings, dict):
		raise ValueError("Checkbox settings must be an object.")
	normalized = {}
	for mode, defaults in CHECKBOX_SETTINGS_DEFAULTS.items():
		values = settings.get(mode, {})
		if not isinstance(values, dict):
			raise ValueError(f"Checkbox settings for {mode} must be an object.")
		normalized[mode] = {}
		for key, default in defaults.items():
			value = values.get(key, default)
			if type(value) is not bool:
				raise ValueError(f"Checkbox setting {mode}.{key} must be true or false.")
			normalized[mode][key] = value
	return normalized


def load_checkbox_settings():
	path = checkbox_settings_path()
	try:
		settings = json.loads(path.read_text(encoding="utf-8"))
	except FileNotFoundError:
		return normalize_checkbox_settings({})
	return normalize_checkbox_settings(settings)


def save_checkbox_settings(settings):
	settings = normalize_checkbox_settings(settings)
	path = checkbox_settings_path()
	path.parent.mkdir(parents=True, exist_ok=True)
	temp_path = None
	try:
		with tempfile.NamedTemporaryFile(
			mode="w", encoding="utf-8", dir=path.parent, delete=False
		) as temp:
			temp_path = Path(temp.name)
			json.dump(settings, temp, indent=2)
		os.replace(temp_path, path)
	finally:
		if temp_path is not None and temp_path.exists():
			temp_path.unlink()


def load_gui_checkbox_settings(root):
	from tkinter import messagebox

	try:
		return load_checkbox_settings()
	except (OSError, ValueError) as error:
		messagebox.showwarning(
			"Checkbox preferences unavailable",
			f"Could not load checkbox preferences:\n{error}\n\n"
			"Default checkbox values will be used. Saving a checkbox will "
			"replace the invalid settings file.",
			parent=root,
		)
		return normalize_checkbox_settings({})


AXIS_OPTION_DEFAULTS = {
	"x_min": None,
	"x_max": None,
	"x_step": None,
	"y_min": None,
	"y_max": None,
	"y_step": None,
}


def axis_settings_path():
	return folder_settings_path().with_name("axis_settings.json")


def normalize_axis_options(options):
	if not isinstance(options, dict):
		raise ValueError("Axis options must be an object.")
	normalized = {}
	for key in AXIS_OPTION_DEFAULTS:
		value = options.get(key)
		if value is not None and (
			not isinstance(value, (int, float))
			or isinstance(value, bool)
			or not np.isfinite(value)
		):
			raise ValueError(f"Axis option {key} must be a finite number or blank.")
		normalized[key] = value
	for axis in ("x", "y"):
		minimum = normalized[f"{axis}_min"]
		maximum = normalized[f"{axis}_max"]
		step = normalized[f"{axis}_step"]
		if minimum is not None and maximum is not None and minimum >= maximum:
			raise ValueError(f"{axis.upper()} minimum must be less than its maximum.")
		if step is not None and step <= 0:
			raise ValueError(f"{axis.upper()} tick interval must be greater than zero.")
	return normalized


def normalize_axis_settings(settings):
	if not isinstance(settings, dict):
		raise ValueError("Axis settings must be an object.")
	return {
		mode: normalize_axis_options(settings.get(mode, {}))
		for mode in ("digitizer", "easy_plot")
	}


def load_axis_settings():
	path = axis_settings_path()
	try:
		settings = json.loads(path.read_text(encoding="utf-8"))
	except FileNotFoundError:
		return normalize_axis_settings({})
	return normalize_axis_settings(settings)


def save_axis_settings(settings):
	settings = normalize_axis_settings(settings)
	path = axis_settings_path()
	path.parent.mkdir(parents=True, exist_ok=True)
	temp_path = None
	try:
		with tempfile.NamedTemporaryFile(
			mode="w", encoding="utf-8", dir=path.parent, delete=False
		) as temp:
			temp_path = Path(temp.name)
			json.dump(settings, temp, indent=2)
		os.replace(temp_path, path)
	finally:
		if temp_path is not None and temp_path.exists():
			temp_path.unlink()


def load_gui_axis_settings(root):
	from tkinter import messagebox

	try:
		return load_axis_settings()
	except (OSError, ValueError) as error:
		messagebox.showwarning(
			"Axis preferences unavailable",
			f"Could not load axis preferences:\n{error}\n\n"
			"Automatic axis bounds and intervals will be used. Saving axis "
			"options will replace the invalid settings file.",
			parent=root,
		)
		return normalize_axis_settings({})


def axis_titles_path():
	return checkbox_settings_path().with_name("axis_titles.json")


def load_axis_titles():
	try:
		data = json.loads(axis_titles_path().read_text(encoding="utf-8"))
	except (OSError, ValueError):
		return {}
	if not isinstance(data, dict):
		return {}
	return {str(key): str(value) for key, value in data.items()}


def save_axis_title(original, edited):
	titles = load_axis_titles()
	titles[original] = edited
	path = axis_titles_path()
	path.parent.mkdir(parents=True, exist_ok=True)
	path.write_text(json.dumps(titles, indent=2, ensure_ascii=False), encoding="utf-8")


def apply_axis_titles(axis):
	# Edits are keyed by the title read from the source, so the same source keeps its edited title.
	titles = load_axis_titles()
	axis.auto_axis_titles = {"x": axis.get_xlabel(), "y": axis.get_ylabel()}
	if axis.auto_axis_titles["x"] in titles:
		axis.set_xlabel(titles[axis.auto_axis_titles["x"]])
	if axis.auto_axis_titles["y"] in titles:
		axis.set_ylabel(titles[axis.auto_axis_titles["y"]])


def apply_axis_options(axis, options):
	apply_axis_titles(axis)
	options = normalize_axis_options(options or {})
	for name in ("x", "y"):
		minimum = options[f"{name}_min"]
		maximum = options[f"{name}_max"]
		step = options[f"{name}_step"]
		axis_object = axis.xaxis if name == "x" else axis.yaxis
		if minimum is not None or maximum is not None:
			# A blank bound keeps the automatic limit already set on the axis.
			(axis.set_xlim if name == "x" else axis.set_ylim)(minimum, maximum)
		if step is not None:
			axis_object.set_major_locator(MultipleLocator(step))


def edit_axis_options(root, settings, mode):
	import tkinter as tk
	from tkinter import messagebox, ttk

	dialog = tk.Toplevel(root)
	dialog.title("Adjust axis options")
	dialog.transient(root)
	dialog.resizable(False, False)
	frame = ttk.Frame(dialog, padding=14)
	frame.pack(fill="both", expand=True)
	ttk.Label(
		frame,
		text="Leave a minimum, maximum or interval blank to use the automatic value from the data. You can set only a minimum or only a maximum.",
		wraplength=460,
	).pack(anchor="w", pady=(0, 10))
	variables = {}
	for axis_name, label in (("x", "X axis"), ("y", "Y axis")):
		axis_frame = ttk.LabelFrame(frame, text=label, padding=8)
		axis_frame.pack(fill="x", pady=(0, 8))
		for column, header in enumerate(("Minimum", "Maximum", "Units between ticks")):
			ttk.Label(axis_frame, text=header).grid(
				row=0, column=column, sticky="w", padx=(0, 10)
			)
		for column, suffix in enumerate(("min", "max", "step")):
			key = f"{axis_name}_{suffix}"
			value = settings[mode][key]
			variables[key] = tk.StringVar(
				value="" if value is None else str(value)
			)
			ttk.Entry(
				axis_frame, textvariable=variables[key], width=14
			).grid(row=1, column=column, sticky="w", padx=(0, 10), pady=(3, 0))

	def read_values():
		values = {}
		for key, variable in variables.items():
			text = variable.get().strip()
			try:
				values[key] = None if not text else float(text)
			except ValueError as error:
				raise ValueError(f"{key.replace('_', ' ').upper()} must be a number.") from error
		return normalize_axis_options(values)

	def save_values(values):
		updated = dict(settings)
		updated[mode] = normalize_axis_options(values)
		try:
			save_axis_settings(updated)
		except (OSError, ValueError) as error:
			messagebox.showerror("Could not save axis options", str(error), parent=dialog)
			return False
		settings.clear()
		settings.update(normalize_axis_settings(updated))
		dialog.destroy()
		return True

	def apply():
		try:
			values = read_values()
		except ValueError as error:
			messagebox.showerror("Invalid axis options", str(error), parent=dialog)
			return
		save_values(values)

	def use_auto():
		save_values(AXIS_OPTION_DEFAULTS)

	button_row = ttk.Frame(frame)
	button_row.pack(fill="x", pady=(4, 0))
	ttk.Button(button_row, text="Auto", command=use_auto).pack(side="left")
	ttk.Button(button_row, text="Cancel", command=dialog.destroy).pack(side="right")
	ttk.Button(button_row, text="Apply", command=apply).pack(
		side="right", padx=(0, 8)
	)
	dialog.grab_set()
	dialog.wait_window(dialog)


def easy_plot_marker(style, style_index):
	marker = style["pair_markers"][style_index]
	# A dot is too small to read at the marker sizes used for line plots.
	return "o" if marker == "." else marker


def easy_plot_bar_slot_width(groups, bar_width, series_count):
	xs = [
		np.asarray(x, dtype=float)
		for group in groups
		for _, x, _, _ in group["series"]
	]
	values = np.unique(np.concatenate(xs)) if xs else np.array([])
	values = values[np.isfinite(values)]
	spacings = np.diff(values)
	spacing = float(spacings.min()) if spacings.size else 1.0
	return spacing * bar_width / max(series_count, 1)


def resolve_edge_color(choice, color):
	return {"Black": "black", "White": "white"}.get(choice, color)


EDGE_COLOR_CHOICES = ("Same as series", "Black", "White")
EASY_PLOT_GRAPH_TYPES = (
	("scatter", "Scatter"),
	("line", "Line"),
	("envelope", "Envelope"),
	("overlay", "Overlay"),
	("fourth_cycle", "4th cycle peak"),
	("bar", "Bar"),
	("energy", "Energy dissipation"),
)


def render_easy_plot_icon(kind):
	from matplotlib.backends.backend_agg import FigureCanvasAgg
	from matplotlib.figure import Figure

	figure = Figure(figsize=(1.1, 0.8))
	FigureCanvasAgg(figure)
	axis = figure.add_axes((0.02, 0.02, 0.96, 0.96))
	axis.set_axis_off()
	blue, orange = "#0072B2", "#E69F00"
	x = np.linspace(-1, 1, 60)
	curve = np.tanh(2.5 * x)
	point_x = np.linspace(-0.9, 0.9, 7)
	point_y = np.tanh(2.5 * point_x) + np.array(
		[0.12, -0.1, 0.08, -0.07, 0.1, -0.09, 0.05]
	)
	if kind == "scatter":
		axis.scatter(point_x, point_y, s=14, color=blue)
	elif kind == "line":
		axis.plot(x, curve, color=blue, linewidth=1.8)
	elif kind == "envelope":
		axis.fill_between(x, curve, 0, color=blue, alpha=0.25, linewidth=0)
		axis.plot(x, curve, color=blue, linewidth=1.8)
	elif kind == "overlay":
		axis.scatter(point_x, point_y, s=10, color=blue, alpha=0.35)
		axis.plot(x, curve, color=orange, linewidth=1.8)
	elif kind == "fourth_cycle":
		axis.plot(x, curve, color=blue, linewidth=1.8)
		axis.scatter([-0.5, 0.5], np.tanh(2.5 * np.array([-0.5, 0.5])), s=18, color=orange, zorder=3)
	elif kind == "bar":
		axis.bar(
			[-0.7, -0.25, 0.2, 0.65], [0.4, 0.8, 0.6, 0.95],
			width=0.32, color=blue,
		)
		axis.axhline(0, color="0.5", linewidth=0.8)
	elif kind == "energy":
		axis.plot(
			np.linspace(-0.8, 0.8, 5), [0.2, 0.45, 0.6, 0.75, 0.9],
			color=blue, linewidth=1.2, marker="o", markersize=3,
		)
	if kind != "bar":
		axis.axhline(0, color="0.7", linewidth=0.6)
		axis.axvline(0, color="0.7", linewidth=0.6)
	axis.set_xlim(-1.05, 1.05)
	axis.set_ylim(-1.1, 1.1)
	buffer = io.BytesIO()
	figure.savefig(buffer, format="png", dpi=100)
	return base64.b64encode(buffer.getvalue()).decode("ascii")


def _number_setting(key, label, default, minimum, maximum, integer=False):
	return {
		"key": key, "label": label, "type": "number", "default": default,
		"min": minimum, "max": maximum, "integer": integer,
	}


def _bool_setting(key, label, default):
	return {"key": key, "label": label, "type": "bool", "default": default}


def _choice_setting(key, label, default, choices):
	return {
		"key": key, "label": label, "type": "choice", "default": default,
		"choices": choices,
	}


PLOT_DETAIL_FIELDS = {
	"scatter": [
		_number_setting("marker_edge_width", "Marker edge width", 0.0, 0, 3),
		_choice_setting(
			"marker_edge_color", "Marker edge color", "Same as series",
			EDGE_COLOR_CHOICES,
		),
	],
	"line": [
		_bool_setting("show_markers", "Show markers", False),
	],
	"envelope": [
		_bool_setting("fill_under", "Fill area under envelope", False),
		_number_setting("fill_alpha", "Fill transparency (0-1)", 0.2, 0, 1),
		_number_setting(
			"level_tolerance", "Displacement level tolerance (x units)",
			ENVELOPE_LEVEL_TOLERANCE, 0, 1000,
		),
		_bool_setting("show_markers", "Show markers", False),
	],
	"fourth_cycle": [
		_bool_setting("fill_under", "Fill area under curve", False),
		_number_setting("fill_alpha", "Fill transparency (0-1)", 0.2, 0, 1),
		_number_setting(
			"level_tolerance", "Displacement level tolerance (x units)",
			ENVELOPE_LEVEL_TOLERANCE, 0, 1000,
		),
		_bool_setting("show_markers", "Show markers", False),
	],
	"overlay": [
		_number_setting(
			"raw_data_opacity", "Raw data opacity (%)", 25.0, 0, 100
		),
		_bool_setting("fill_under", "Fill area under envelope", False),
		_number_setting("fill_alpha", "Fill transparency (0-1)", 0.2, 0, 1),
		_number_setting(
			"level_tolerance", "Displacement level tolerance (x units)",
			ENVELOPE_LEVEL_TOLERANCE, 0, 1000,
		),
		_bool_setting("show_markers", "Show markers", False),
	],
	"energy": [
		_bool_setting("show_markers", "Show markers", True),
		_bool_setting(
			"cumulative",
			"Cumulative energy only (plot running total instead of per cycle)",
			False,
		),
	],
	"bar": [
		_number_setting(
			"bar_width", "Bar width (share of x spacing)", 0.8, 0.1, 1.0
		),
		_number_setting("edge_width", "Bar edge width", 0.0, 0, 3),
		_choice_setting(
			"edge_color", "Bar edge color", "Same as series", EDGE_COLOR_CHOICES
		),
		_bool_setting("show_value_labels", "Show value labels", False),
		_number_setting(
			"value_decimals", "Value label decimals", 1, 0, 6, integer=True
		),
	],
}


def plot_detail_settings_path():
	return folder_settings_path().with_name("plot_detail_settings.json")


def validate_plot_detail_value(kind, field, value):
	label = f"{kind}.{field['key']}"
	if field["type"] == "bool":
		if type(value) is not bool:
			raise ValueError(f"Plot setting {label} must be true or false.")
		return value
	if field["type"] == "choice":
		if value not in field["choices"]:
			raise ValueError(
				f"Plot setting {label} must be one of: "
				+ ", ".join(field["choices"]) + "."
			)
		return value
	if (
		isinstance(value, bool)
		or not isinstance(value, (int, float))
		or not np.isfinite(value)
		or not field["min"] <= value <= field["max"]
	):
		raise ValueError(
			f"Plot setting {label} must be a number from "
			f"{field['min']:g} to {field['max']:g}."
		)
	if field["integer"]:
		if float(value) != int(value):
			raise ValueError(f"Plot setting {label} must be a whole number.")
		return int(value)
	return float(value)


def normalize_plot_detail_settings(settings):
	if not isinstance(settings, dict):
		raise ValueError("Plot detail settings must be an object.")
	normalized = {}
	for kind, fields in PLOT_DETAIL_FIELDS.items():
		values = settings.get(kind, {})
		if not isinstance(values, dict):
			raise ValueError(f"Plot settings for {kind} must be an object.")
		normalized[kind] = {
			field["key"]: validate_plot_detail_value(
				kind, field, values.get(field["key"], field["default"])
			)
			for field in fields
		}
	return normalized


def load_plot_detail_settings():
	path = plot_detail_settings_path()
	try:
		settings = json.loads(path.read_text(encoding="utf-8"))
	except FileNotFoundError:
		return normalize_plot_detail_settings({})
	return normalize_plot_detail_settings(settings)


def save_plot_detail_settings(settings):
	settings = normalize_plot_detail_settings(settings)
	path = plot_detail_settings_path()
	path.parent.mkdir(parents=True, exist_ok=True)
	temp_path = None
	try:
		with tempfile.NamedTemporaryFile(
			mode="w", encoding="utf-8", dir=path.parent, delete=False
		) as temp:
			temp_path = Path(temp.name)
			json.dump(settings, temp, indent=2)
		os.replace(temp_path, path)
	finally:
		if temp_path is not None and temp_path.exists():
			temp_path.unlink()
	return settings


def load_gui_plot_detail_settings(root):
	from tkinter import messagebox

	try:
		return load_plot_detail_settings()
	except (OSError, ValueError) as error:
		messagebox.showwarning(
			"Plot preferences unavailable",
			f"Could not load plot preferences:\n{error}\n\n"
			"Default plot settings will be used. Saving plot settings will "
			"replace the invalid settings file.",
			parent=root,
		)
		return normalize_plot_detail_settings({})


def edit_plot_detail_settings(root, settings, kind):
	import tkinter as tk
	from tkinter import messagebox, ttk

	graph_labels = dict(EASY_PLOT_GRAPH_TYPES)
	fields = PLOT_DETAIL_FIELDS[kind]
	dialog = tk.Toplevel(root)
	dialog.title(f"{graph_labels[kind]} settings")
	dialog.transient(root)
	dialog.resizable(False, False)
	frame = ttk.Frame(dialog, padding=14)
	frame.pack(fill="both", expand=True)
	ttk.Label(
		frame,
		text="Changes apply to graphs created after saving.",
		wraplength=420,
	).pack(anchor="w", pady=(0, 10))
	grid = ttk.Frame(frame)
	grid.pack(fill="x")
	variables = {}
	for row, field in enumerate(fields):
		key = field["key"]
		value = settings[kind][key]
		ttk.Label(grid, text=field["label"]).grid(
			row=row, column=0, sticky="w", padx=(0, 12), pady=3
		)
		if field["type"] == "bool":
			variables[key] = tk.BooleanVar(value=value)
			widget = ttk.Checkbutton(grid, variable=variables[key])
		elif field["type"] == "choice":
			variables[key] = tk.StringVar(value=value)
			widget = ttk.Combobox(
				grid, textvariable=variables[key], values=field["choices"],
				state="readonly", width=16,
			)
		else:
			variables[key] = tk.StringVar(value=str(value))
			widget = ttk.Entry(grid, textvariable=variables[key], width=12)
		widget.grid(row=row, column=1, sticky="w", pady=3)

	def read_values():
		values = {}
		for field in fields:
			key = field["key"]
			if field["type"] == "number":
				text = variables[key].get().strip()
				try:
					values[key] = float(text)
				except ValueError as error:
					raise ValueError(f"{field['label']} must be a number.") from error
			else:
				values[key] = variables[key].get()
		return values

	def apply():
		try:
			updated = {**settings, kind: read_values()}
			normalized = save_plot_detail_settings(updated)
		except OSError as error:
			messagebox.showerror("Could not save plot settings", str(error), parent=dialog)
			return
		except ValueError as error:
			messagebox.showerror("Invalid plot settings", str(error), parent=dialog)
			return
		settings.clear()
		settings.update(normalized)
		dialog.destroy()

	def reset():
		for field in fields:
			default = field["default"]
			variable = variables[field["key"]]
			variable.set(str(default) if field["type"] == "number" else default)

	button_row = ttk.Frame(frame)
	button_row.pack(fill="x", pady=(10, 0))
	ttk.Button(button_row, text="Reset", command=reset).pack(side="left")
	ttk.Button(button_row, text="Cancel", command=dialog.destroy).pack(side="right")
	ttk.Button(button_row, text="Save", command=apply).pack(
		side="right", padx=(0, 8)
	)
	dialog.grab_set()
	dialog.wait_window(dialog)


def load_last_folder():
	settings_path = folder_settings_path()
	try:
		settings = json.loads(settings_path.read_text(encoding="utf-8"))
	except FileNotFoundError:
		return None
	if not isinstance(settings, dict) or not isinstance(
		settings.get("last_folder"), str
	):
		raise ValueError(f"Invalid folder settings in {settings_path}")
	return Path(settings["last_folder"]).expanduser()


def save_last_folder(folder):
	settings_path = folder_settings_path()
	settings_path.parent.mkdir(parents=True, exist_ok=True)
	settings_path.write_text(
		json.dumps({"last_folder": str(folder)}),
		encoding="utf-8",
	)


def tesseract_settings_path():
	return folder_settings_path().with_name("tesseract_settings.json")


def load_saved_tesseract_path():
	"""Return the remembered tesseract.exe path, or None if it is missing or invalid."""
	try:
		settings = json.loads(tesseract_settings_path().read_text(encoding="utf-8"))
	except (OSError, ValueError):
		return None
	path = settings.get("tesseract_cmd") if isinstance(settings, dict) else None
	if isinstance(path, str) and Path(path).is_file():
		return path
	return None


def save_tesseract_path(path):
	settings_path = tesseract_settings_path()
	settings_path.parent.mkdir(parents=True, exist_ok=True)
	settings_path.write_text(
		json.dumps({"tesseract_cmd": str(path)}), encoding="utf-8",
	)


def confirm_leave_while_busy(parent, busy, leave_text):
	# A stuck background task must never block closing, so the user can always leave.
	from tkinter import messagebox

	if not busy:
		return True
	return messagebox.askyesno(
		"Task still running",
		f"A task is still running. {leave_text} anyway?\n\nUnfinished work will be discarded.",
		parent=parent,
	)


def run_digitizer_gui():
	import tkinter as tk
	from tkinter import filedialog, messagebox, ttk

	plt.switch_backend("Agg")
	root = tk.Tk()
	root.title("Hysteresis Figure Digitizer")
	root.geometry("800x530")
	root.minsize(780, 510)
	apply_professional_theme(root)
	if find_tesseract_executable()[0] is None and importlib.util.find_spec("pytesseract") is not None:
		if messagebox.askyesno(
			"Tesseract OCR not found",
			"Automatic axis calibration needs tesseract.exe.\n\n"
			"Locate it now? The location will be remembered for next time.",
			parent=root,
		):
			chosen = filedialog.askopenfilename(
				parent=root, title="Locate tesseract.exe",
				filetypes=[("Tesseract program", "tesseract.exe"), ("Programs", "*.exe")],
			)
			if chosen:
				try:
					save_tesseract_path(chosen)
				except OSError as error:
					messagebox.showerror(
						"Could not save Tesseract location", f"{error}", parent=root,
					)
	missing_requirements = missing_digitizer_requirements()
	if missing_requirements:
		messagebox.showwarning(
			"Digitizer setup incomplete",
			"Automatic axis calibration needs:\n\n- "
			+ "\n- ".join(missing_requirements)
			+ "\n\nYou can still open figures, but Process figure will fail until these are installed.",
			parent=root,
		)
	plot_styles = load_gui_plot_styles(root)

	default_folder = Path(__file__).resolve().parent
	settings_error = None
	try:
		last_folder = load_last_folder()
	except (OSError, ValueError) as error:
		last_folder = None
		settings_error = error
	initial_folder = (
		last_folder
		if last_folder is not None and last_folder.is_dir()
		else default_folder
	)
	initial_status = "Choose a folder containing hysteresis figures."
	if last_folder is not None and not last_folder.is_dir():
		initial_status = f"Last used folder was not found: {last_folder}"
	folder_var = tk.StringVar(value=str(initial_folder))
	status_var = tk.StringVar(value=initial_status)
	checkbox_settings = load_gui_checkbox_settings(root)
	axis_settings = load_gui_axis_settings(root)
	events = queue.Queue()
	state = {
		"running": False,
		"plotting": False,
		"selected_file": None,
		"graph_windows": {},
		"manual_traces": {},
		"return_to_launcher": False,
	}
	if settings_error is not None:
		messagebox.showwarning(
			"Folder preference unavailable",
			f"Could not read the saved folder preference:\n{settings_error}",
			parent=root,
		)

	container = ttk.Frame(root, padding=16)
	container.pack(fill="both", expand=True)
	ttk.Label(
		container,
		text="Digitize hysteresis figures and calculate envelopes",
		font=("", 13, "bold"),
	).pack(anchor="w", pady=(0, 12))

	folder_row = ttk.Frame(container)
	folder_row.pack(fill="x", pady=(0, 12))
	folder_entry = ttk.Entry(folder_row, textvariable=folder_var, state="readonly")
	folder_entry.pack(side="left", fill="x", expand=True, padx=(0, 8))
	choose_button = ttk.Button(folder_row, text="Choose folder")
	choose_button.pack(side="right")
	browse_files_button = ttk.Button(folder_row, text="Browse files")
	browse_files_button.pack(side="right", padx=(0, 8))

	graph_options = ttk.Frame(container)
	graph_options.pack(fill="x", pady=(0, 8))
	points_var = tk.BooleanVar(value=checkbox_settings["digitizer"]["points"])
	ttk.Checkbutton(
		graph_options, text="Data points graph", variable=points_var
	).pack(side="left", padx=(0, 12))
	envelope_var = tk.BooleanVar(value=checkbox_settings["digitizer"]["envelope"])
	ttk.Checkbutton(
		graph_options, text="Envelope graph", variable=envelope_var
	).pack(side="left", padx=(0, 12))
	overlay_var = tk.BooleanVar(value=checkbox_settings["digitizer"]["overlay"])
	ttk.Checkbutton(
		graph_options, text="Overlay graph", variable=overlay_var
	).pack(side="left", padx=(0, 12))
	line_graph_var = tk.BooleanVar(value=checkbox_settings["digitizer"]["line_graph"])
	ttk.Checkbutton(
		graph_options, text="Line graph (each curve as a line)", variable=line_graph_var
	).pack(side="left", padx=(0, 16))
	multiple_lines_var = tk.BooleanVar(value=checkbox_settings["digitizer"]["multiple_lines"])
	ttk.Checkbutton(
		graph_options,
		text="Multiple lines (ask for legend labels)",
		variable=multiple_lines_var,
	).pack(side="left")

	display_options = ttk.Frame(container)
	display_options.pack(fill="x", pady=(0, 8))
	show_grid_var = tk.BooleanVar(value=checkbox_settings["digitizer"]["show_grid"])
	show_axes_var = tk.BooleanVar(value=checkbox_settings["digitizer"]["show_axes"])
	show_title_var = tk.BooleanVar(value=checkbox_settings["digitizer"]["show_title"])
	show_legend_var = tk.BooleanVar(value=checkbox_settings["digitizer"]["show_legend"])
	checkbox_vars = {
		"points": points_var,
		"envelope": envelope_var,
		"overlay": overlay_var,
		"line_graph": line_graph_var,
		"multiple_lines": multiple_lines_var,
		"show_axes": show_axes_var,
		"show_title": show_title_var,
		"show_legend": show_legend_var,
	}

	def save_checkbox_preferences(*_):
		checkbox_settings["digitizer"] = {
			key: variable.get() for key, variable in checkbox_vars.items()
		}
		try:
			save_checkbox_settings(checkbox_settings)
		except (OSError, ValueError) as error:
			messagebox.showerror(
				"Could not save checkbox preferences", str(error), parent=root
			)

	for variable in checkbox_vars.values():
		variable.trace_add("write", save_checkbox_preferences)

	ttk.Checkbutton(
		display_options, text="Show grid", variable=show_grid_var
	).pack(side="left", padx=(0, 12))
	ttk.Checkbutton(
		display_options, text="Show axes (x=0, y=0)", variable=show_axes_var
	).pack(side="left", padx=(0, 12))
	ttk.Checkbutton(
		display_options, text="Show figure title", variable=show_title_var
	).pack(side="left")
	ttk.Checkbutton(
		display_options, text="Show legend", variable=show_legend_var
	).pack(side="left", padx=(12, 0))
	ttk.Button(
		display_options, text="Styles...",
		command=lambda: edit_plot_style_presets(root, plot_styles),
	).pack(side="right")
	ttk.Button(
		display_options, text="Adjust axes...",
		command=lambda: edit_axis_options(root, axis_settings, "digitizer"),
	).pack(side="right", padx=(0, 8))

	progress = ttk.Progressbar(container, mode="determinate", maximum=1)
	progress.pack(fill="x", pady=(0, 6))
	status_label = ttk.Label(container, textvariable=status_var)
	status_label.pack(anchor="w", pady=(0, 10))

	log_frame = ttk.Frame(container)
	log_frame.pack(fill="both", expand=True)
	log = tk.Text(log_frame, height=12, wrap="word", state="disabled")
	scrollbar = ttk.Scrollbar(log_frame, orient="vertical", command=log.yview)
	log.configure(yscrollcommand=scrollbar.set)
	log.pack(side="left", fill="both", expand=True)
	scrollbar.pack(side="right", fill="y")

	def append_log(message):
		log.configure(state="normal")
		log.insert("end", message + "\n")
		log.see("end")
		log.configure(state="disabled")

	def remember_folder(folder):
		try:
			save_last_folder(folder)
		except OSError as error:
			messagebox.showwarning(
				"Could not remember folder",
				f"The selected folder could not be saved for next time:\n{error}",
				parent=root,
			)

	def choose_folder():
		initial = Path(folder_var.get()).expanduser()
		if not initial.is_dir():
			initial = Path.cwd()
		selected = filedialog.askdirectory(
			parent=root,
			title="Choose folder containing hysteresis figures",
			initialdir=str(initial),
			mustexist=True,
		)
		if selected:
			state["selected_file"] = None
			folder_var.set(selected)
			remember_folder(Path(selected))
			status_var.set("Ready to process figures in the selected folder.")

	def browse_files():
		initial = Path(folder_var.get()).expanduser()
		if not initial.is_dir():
			initial = Path.cwd()
		selected = filedialog.askopenfilename(
			parent=root,
			title="Choose a file in the folder to process",
			initialdir=str(initial),
			filetypes=(("All files", "*.*"),),
		)
		if selected:
			selected_file = Path(selected)
			if not is_source_image(selected_file):
				state["selected_file"] = None
				messagebox.showerror(
					"Unsupported file",
					"Choose a supported raster image file.",
					parent=root,
				)
				return
			state["selected_file"] = selected_file
			selected_folder = selected_file.parent
			folder_var.set(str(selected_folder))
			remember_folder(selected_folder)
			status_var.set(
				f"Ready to process {selected_file.name}."
			)

	def show_legend_dialog(file_name, legend):
		"""Ask for legend text and line style; returns [(label, style)] top to bottom, or None to skip."""
		result = {"answers": None}
		dialog = tk.Toplevel(root)
		dialog.title(f"Legend labels - {file_name}")
		dialog.transient(root)
		ttk.Label(
			dialog,
			text=(
				f"Type the legend text for each line in {file_name}, top to bottom,\n"
				"and check the line style. Use the text exactly as it appears in the legend."
			),
			justify="left",
		).pack(anchor="w", padx=12, pady=(12, 8))
		entries = []
		styles = []
		for index, (guess, sample) in enumerate(legend, start=1):
			row = ttk.Frame(dialog)
			row.pack(fill="x", padx=12, pady=3)
			ttk.Label(row, text=f"Line {index}:", width=8).pack(side="left")
			entry = ttk.Entry(row, width=18)
			entry.insert(0, guess)
			entry.pack(side="left", padx=(8, 0))
			style = tk.StringVar(value=sample["style"])
			ttk.Combobox(
				row, textvariable=style, values=LEGEND_STYLE_CHOICES,
				state="readonly", width=12,
			).pack(side="left", padx=(8, 0))
			entries.append(entry)
			styles.append(style)
		button_row = ttk.Frame(dialog)
		button_row.pack(fill="x", padx=12, pady=(10, 12))

		def use_labels():
			result["answers"] = [
				(entry.get().strip(), style.get()) for entry, style in zip(entries, styles)
			]
			dialog.destroy()

		ttk.Button(button_row, text="Skip", command=dialog.destroy).pack(side="right")
		ttk.Button(
			button_row, text="Use these labels", command=use_labels,
			style="Accent.TButton",
		).pack(side="right", padx=(0, 8))
		dialog.protocol("WM_DELETE_WINDOW", dialog.destroy)
		dialog.wait_visibility()
		dialog.lift()
		dialog.focus_force()
		dialog.grab_set()
		entries[0].focus_set()
		dialog.wait_window()
		return result["answers"]

	def trace_curves():
		selected_file = state["selected_file"]
		if selected_file is None or not selected_file.is_file():
			messagebox.showinfo(
				"Trace curves",
				"Choose one image with Browse files first.",
				parent=root,
			)
			return
		key = selected_file.resolve()
		state["manual_traces"][key] = open_trace_window(
			root, selected_file, state["manual_traces"].get(key, {})
		)
		if state["manual_traces"][key]:
			status_var.set(
				f"Traced {len(state['manual_traces'][key])} series for {selected_file.name}."
			)

	def start_processing():
		if state["running"] or state["plotting"]:
			return
		folder = Path(folder_var.get()).expanduser().resolve()
		if not folder.is_dir():
			messagebox.showerror("Invalid folder", f"Folder not found:\n{folder}")
			return
		selected_file = state["selected_file"]
		if selected_file is not None:
			if not selected_file.is_file():
				messagebox.showerror(
					"Invalid file",
					f"Selected image not found:\n{selected_file}",
				)
				return
			paths = [selected_file]
		else:
			paths = find_source_images(folder)
		if not paths:
			status_var.set("No supported source images found in that folder.")
			return

		line_graph = line_graph_var.get()
		multiple_lines = multiple_lines_var.get()
		show_grid = show_grid_var.get()
		show_axes = show_axes_var.get()
		show_title = show_title_var.get()
		show_legend = show_legend_var.get()
		style_options = selected_plot_style(plot_styles)
		axis_options = dict(axis_settings["digitizer"])
		output_folder = folder / "Output"
		try:
			output_folder.mkdir(parents=True, exist_ok=True)
		except OSError as error:
			messagebox.showerror(
				"Output folder error",
				f"Could not create output folder:\n{output_folder}\n\n{error}",
			)
			return

		progress.configure(maximum=len(paths), value=0)
		log.configure(state="normal")
		log.delete("1.0", "end")
		log.configure(state="disabled")
		if selected_file is not None:
			append_log(f"Processing selected image: {selected_file.name}")
		else:
			append_log(f"Found {len(paths)} image(s) in {folder}")
		append_log(f"Saving processed outputs to {output_folder}")
		state["running"] = True
		choose_button.configure(state="disabled")
		browse_files_button.configure(state="disabled")
		process_button.configure(state="disabled")
		plot_button.configure(state="disabled")

		def legend_prompt_for(file_name):
			def ask(legend):
				reply = {}
				answered = threading.Event()
				events.put(("legend_request", file_name, legend, reply, answered))
				answered.wait()
				return reply.get("answers")
			return ask

		def worker():
			failures = 0
			previews = []
			for index, path in enumerate(paths, start=1):
				events.put(("started", index, len(paths), path.name))
				file_previews = []
				try:
					process_graph(
						path,
						show_result=False,
						output_folder=output_folder,
						save_envelope=False,
						save_overlay=False,
						show_grid=show_grid,
						show_axes=show_axes,
						show_title=show_title,
						style_options=style_options,
						show_legend=show_legend,
						axis_options=axis_options,
						preview_sink=file_previews,
						line_graph=line_graph,
						legend_prompt=legend_prompt_for(path.name),
						manual_traces=state["manual_traces"].get(path.resolve()),
						multiple_lines=multiple_lines,
						points_only=True,
					)
				except (OSError, RuntimeError, ValueError) as error:
					failures += 1
					events.put(("failed", index, len(paths), path.name, str(error)))
				else:
					previews += file_previews
					events.put(("processed", index, len(paths), path.name))
			events.put(("finished", len(paths), len(paths) - failures, failures, previews))

		threading.Thread(target=worker, daemon=True).start()

	def update_close_all_graphs_button():
		close_all_graphs_button.configure(
			state="normal" if state["graph_windows"] else "disabled"
		)

	def close_all_graphs():
		for close_graph in list(state["graph_windows"].values()):
			close_graph()

	def show_figure(figure, title, output_path=None):
		window = tk.Toplevel(root)
		window.title(title)
		window.geometry("900x650")
		if output_path is not None:
			try:
				figure.savefig(output_path, dpi=PLOT_EXPORT_DPI)
			except OSError as error:
				messagebox.showerror(
					"Could not save combined graph",
					f"Could not save graph to:\n{output_path}\n\n{error}",
					parent=root,
				)
			else:
				append_log(f"Saved combined graph to {output_path}")
		add_interactive_figure(window, figure, output_path)

		def close_plot():
			state["graph_windows"].pop(window, None)
			plt.close(figure)
			window.destroy()
			update_close_all_graphs_button()

		state["graph_windows"][window] = close_plot
		update_close_all_graphs_button()
		window.protocol("WM_DELETE_WINDOW", close_plot)

	def show_combined_plot(
		files_data,
		output_folder,
		combined_name,
		save_points,
		save_envelope,
		save_overlay,
		show_grid,
		show_axes,
		show_title,
		style_options,
		show_legend,
		axis_options,
	):
		all_series = [
			(file_name, name, x, y, kind)
			for file_name, series, _, _, _ in files_data
			for name, x, y, kind in series
		]
		# Measured colours from digitizer CSVs, aligned with all_series (None keeps the palette colour).
		series_colours = [
			colours.get(name)
			for _, series, _, _, colours in files_data
			for name, *_ in series
		]

		def with_series_colour(style, index):
			colour = series_colours[index]
			return {**style, "color": colour} if colour else style

		x_label = " / ".join(dict.fromkeys(item[2] for item in files_data))
		y_label = " / ".join(dict.fromkeys(item[3] for item in files_data))

		def draw_envelopes(axis):
			for index, (file_name, name, x, y, kind) in enumerate(all_series):
				line_style = with_series_colour(pair_plot_style(style_options, index), index)
				if kind == "points":
					envelope_x, positive, negative = calculate_envelope(x, y)
					positive_mask = np.isfinite(positive)
					negative_mask = np.isfinite(negative)
					axis.plot(
						envelope_x[positive_mask],
						positive[positive_mask],
						label=f"{file_name} positive envelope",
						**line_style,
					)
					axis.plot(
						envelope_x[negative_mask],
						negative[negative_mask],
						label=f"{file_name} negative envelope",
						**line_style,
					)
				else:
					axis.plot(x, y, label=name, **line_style)

		def set_axes(axis, title):
			axis.set(
				xlabel=x_label,
				ylabel=y_label,
				title=title if show_title else "",
			)
			apply_axis_font_sizes(axis, style_options)
			set_graph_visibility(axis, show_grid, show_axes)
			apply_axis_options(axis, axis_options)
			apply_figure_size(axis.figure, style_options)
			set_graph_legend(axis, len(all_series), show_legend, **legend_options(style_options))

		combined_point_size = style_options["marker_size"] ** 2 if style_options else 0.2

		if save_points:
			if any(kind == "points" for _, _, _, _, kind in all_series):
				point_figure, point_axis = plt.subplots()
				for index, (_, name, x, y, kind) in enumerate(all_series):
					if kind == "points":
						scatter_style = with_series_colour(pair_scatter_style(style_options, index), index)
						scatter_style["alpha"] = scatter_style.get("alpha", 1) * 0.65
						point_axis.scatter(
							x, y, s=combined_point_size, label=name, **scatter_style,
						)
				set_axes(point_axis, "Combined data points")
				point_figure.tight_layout()
				point_path = next_combined_plot_path(
					output_folder, combined_name, "points"
				)
				show_figure(
					point_figure, "Combined data points", point_path
				)
			else:
				messagebox.showwarning(
					"No data points",
					"The selected files contain no raw point data for a "
					"data points graph.",
					parent=root,
				)

		if save_envelope:
			envelope_figure, envelope_axis = plt.subplots()
			draw_envelopes(envelope_axis)
			set_axes(envelope_axis, "Combined hysteresis envelopes")
			envelope_figure.tight_layout()
			envelope_path = next_combined_plot_path(
				output_folder, combined_name, "envelope"
			)
			show_figure(
				envelope_figure, "Combined envelope graph", envelope_path
			)

		if save_overlay:
			overlay_figure, overlay_axis = plt.subplots()
			for index, (_, name, x, y, kind) in enumerate(all_series):
				if kind == "points":
					scatter_style = with_series_colour(pair_scatter_style(style_options, index), index)
					scatter_style["alpha"] = scatter_style.get("alpha", 1) * 0.25
					overlay_axis.scatter(
						x, y, s=combined_point_size, label=name, **scatter_style,
					)
			draw_envelopes(overlay_axis)
			set_axes(overlay_axis, "Combined curves and envelopes")
			overlay_figure.tight_layout()
			overlay_path = next_combined_plot_path(
				output_folder, combined_name, "overlay"
			)
			show_figure(
				overlay_figure, "Combined overlay graph", overlay_path
			)

	def plot_selected_files():
		if state["running"] or state["plotting"]:
			return
		initial = Path(folder_var.get()).expanduser()
		if not initial.is_dir():
			initial = Path.cwd()
		selected = filedialog.askopenfilenames(
			parent=root,
			title="Select plots or data files to combine",
			initialdir=str(initial),
			filetypes=(
				(
					"Plots and data",
					"*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.csv *.npz",
				),
				("All files", "*.*"),
			),
		)
		paths = [Path(path) for path in selected]
		if not paths:
			return

		combined_name = combined_plot_base_name(paths)
		save_envelope = envelope_var.get()
		save_overlay = overlay_var.get()
		save_points = points_var.get()
		show_grid = show_grid_var.get()
		show_axes = show_axes_var.get()
		show_title = show_title_var.get()
		show_legend = show_legend_var.get()
		style_options = selected_plot_style(plot_styles)
		axis_options = dict(axis_settings["digitizer"])
		if not any((save_points, save_envelope, save_overlay)):
			messagebox.showwarning(
				"No graphs selected",
				"Select at least one graph type before plotting.",
				parent=root,
			)
			return
		output_folder = paths[0].parent / "Output"
		if save_points or save_envelope or save_overlay:
			try:
				output_folder.mkdir(parents=True, exist_ok=True)
			except OSError as error:
				messagebox.showerror(
					"Output folder error",
					f"Could not create output folder:\n{output_folder}\n\n{error}",
					parent=root,
				)
				return

		state["plotting"] = True
		choose_button.configure(state="disabled")
		browse_files_button.configure(state="disabled")
		process_button.configure(state="disabled")
		plot_button.configure(state="disabled")
		progress.configure(maximum=len(paths), value=0)
		append_log(f"Creating combined graph(s) from {len(paths)} file(s).")

		def worker():
			files_data = []
			failures = 0
			for index, path in enumerate(paths, start=1):
				try:
					files_data.append((
						path.stem, load_plot_series(path), *read_file_axis_labels(path),
						read_csv_series_colours(path) if path.suffix.casefold() == ".csv" else {},
					))
				except (OSError, RuntimeError, ValueError) as error:
					failures += 1
					events.put(("plot_file_failed", path.name, str(error)))
				events.put(("plot_progress", index, len(paths), path.name))
			events.put((
				"plot_finished",
				len(paths),
				files_data,
				failures,
				output_folder,
				combined_name,
				save_points,
				save_envelope,
				save_overlay,
				show_grid,
				show_axes,
				show_title,
				style_options,
				show_legend,
				axis_options,
			))

		threading.Thread(target=worker, daemon=True).start()

	def poll_events():
		while True:
			try:
				event = events.get_nowait()
			except queue.Empty:
				break

			if event[0] == "started":
				_, index, total, name = event
				status_var.set(f"Processing {index}/{total}: {name}")
			elif event[0] == "processed":
				_, index, total, name = event
				progress.configure(value=index)
				append_log(f"Processed {name}")
				status_var.set(f"Processed {index}/{total} figures.")
			elif event[0] == "failed":
				_, index, total, name, error = event
				progress.configure(value=index)
				append_log(f"Failed {name}: {error}")
				status_var.set(f"Processed {index}/{total} figures; one failed.")
			elif event[0] == "legend_request":
				_, file_name, legend, reply, answered = event
				status_var.set(f"Waiting for legend labels for {file_name} in the dialog.")
				try:
					reply["answers"] = show_legend_dialog(file_name, legend)
				finally:
					answered.set()
			elif event[0] == "plot_file_failed":
				_, name, error = event
				append_log(f"Could not plot {name}: {error}")
			elif event[0] == "plot_progress":
				_, index, total, name = event
				progress.configure(value=index)
				status_var.set(f"Reading {index}/{total}: {name}")
			elif event[0] == "plot_finished":
				(
					_,
					total,
					files_data,
					failures,
					output_folder,
					combined_name,
					save_points,
					save_envelope,
					save_overlay,
					show_grid,
					show_axes,
					show_title,
					style_options,
					show_legend,
					axis_options,
				) = event
				state["plotting"] = False
				choose_button.configure(state="normal")
				browse_files_button.configure(state="normal")
				process_button.configure(state="normal")
				plot_button.configure(state="normal")
				if files_data:
					show_combined_plot(
						files_data,
						output_folder,
						combined_name,
						save_points,
						save_envelope,
						save_overlay,
						show_grid,
						show_axes,
						show_title,
						style_options,
						show_legend,
						axis_options,
					)
					status_var.set(
						f"Plotted {total - failures}/{total} selected file(s); "
						f"{failures} failed."
					)
				else:
					status_var.set("No selected files could be plotted.")
					messagebox.showerror(
						"Nothing to plot",
						"No selected files contained supported plot data.",
						parent=root,
					)
			else:
				_, total, successful, failures, previews = event
				state["running"] = False
				choose_button.configure(state="normal")
				browse_files_button.configure(state="normal")
				process_button.configure(state="normal")
				plot_button.configure(state="normal")
				status_var.set(
					f"Finished: {successful}/{total} figure(s) processed; "
					f"{failures} failed."
				)
				append_log(status_var.get())
				if previews:
					show_processed_images(root, previews)
		root.after(100, poll_events)

	def close_window():
		if not confirm_leave_while_busy(root, state["running"] or state["plotting"], "Close"):
			return
		remember_folder(Path(folder_var.get()))
		close_all_graphs()
		root.destroy()

	def go_home():
		if not confirm_leave_while_busy(root, state["running"] or state["plotting"], "Go home"):
			return
		remember_folder(Path(folder_var.get()))
		close_all_graphs()
		state["return_to_launcher"] = True
		root.destroy()

	choose_button.configure(command=choose_folder)
	browse_files_button.configure(command=browse_files)
	trace_button = ttk.Button(folder_row, text="Trace curves", command=trace_curves)
	trace_button.pack(side="right", padx=(0, 8))
	process_button = ttk.Button(
		folder_row,
		text="Process figures",
		command=start_processing,
		style="Accent.TButton",
	)
	process_button.pack(side="right", padx=(0, 8))
	plot_actions = ttk.Frame(container).pack(before=log_frame, side="bottom", fill="x", pady=(0, 6))
	plot_button = ttk.Button(
		plot_actions, text="Plot selected files", command=plot_selected_files,
		style="Accent.TButton",
	)
	plot_button.pack(side="left")
	close_all_graphs_button = ttk.Button(
		plot_actions, text="Close all graphs", command=close_all_graphs,
		state="disabled",
	)
	close_all_graphs_button.pack(side="left", padx=(8, 0))
	ttk.Button(plot_actions, text="Home", command=go_home).pack(side="right")
	ttk.Button(
		plot_actions, text="Help",
		command=lambda: show_help_window(root, "digitizer"),
	).pack(side="right", padx=(0, 8))
	root.protocol("WM_DELETE_WINDOW", close_window)
	root.after(100, poll_events)
	root.mainloop()
	return "home" if state["return_to_launcher"] else 0


def _help_box(axis, x, y, width, height, text, color="#DCEBF7", fontsize=9):
	from matplotlib.patches import FancyBboxPatch

	axis.add_patch(
		FancyBboxPatch(
			(x, y), width, height,
			boxstyle="round,pad=0.02,rounding_size=0.15",
			facecolor=color, edgecolor="0.35", linewidth=1,
		)
	)
	axis.text(
		x + width / 2, y + height / 2, text,
		ha="center", va="center", fontsize=fontsize,
	)


def _help_arrow(axis, start, end):
	axis.annotate(
		"", xy=end, xytext=start,
		arrowprops={"arrowstyle": "-|>", "color": "0.25", "linewidth": 1.4},
	)


def _help_grid(axis, left, top, rows, colors, cell_width, cell_height=0.8):
	from matplotlib.patches import Rectangle

	for row_index, row in enumerate(rows):
		for column_index, value in enumerate(row):
			x = left + column_index * cell_width
			y = top - (row_index + 1) * cell_height
			axis.add_patch(
				Rectangle(
					(x, y), cell_width, cell_height,
					facecolor=colors.get((row_index, column_index), "white"),
					edgecolor="0.5", linewidth=0.8,
				)
			)
			axis.text(
				x + cell_width / 2, y + cell_height / 2, value,
				ha="center", va="center", fontsize=7,
			)
			if row_index == 0:
				axis.text(
					x + cell_width / 2, top + 0.2, chr(ord("A") + column_index),
					ha="center", va="bottom", fontsize=7, color="0.3",
				)


def _help_draw_overview(figure):
	axis = figure.add_axes((0, 0, 1, 1))
	axis.set_xlim(0, 10)
	axis.set_ylim(0, 5)
	axis.set_axis_off()
	_help_box(axis, 0.2, 1.7, 2.4, 1.6, "Launcher\n(choose a tool)", color="#EFEFEF", fontsize=10)
	_help_box(axis, 3.6, 3.5, 2.9, 0.9, "Plot Digitizer\nfigure images -> data")
	_help_box(axis, 3.6, 2.1, 2.9, 0.9, "Easy Plot\nExcel / CSV / NPZ -> graphs")
	_help_box(axis, 3.6, 0.7, 2.9, 0.9, "Equation Regression\ndata -> fitted equations")
	_help_box(axis, 7.4, 1.7, 2.4, 1.6, "Figures, CSV and\nreport files saved\nin an Output folder", color="#E6F4EA")
	_help_arrow(axis, (2.6, 2.8), (3.5, 3.95))
	_help_arrow(axis, (2.6, 2.5), (3.5, 2.55))
	_help_arrow(axis, (2.6, 2.2), (3.5, 1.15))
	_help_arrow(axis, (6.5, 3.95), (7.3, 3.0))
	_help_arrow(axis, (6.5, 2.55), (7.3, 2.5))
	_help_arrow(axis, (6.5, 1.15), (7.3, 2.0))
	axis.text(
		5, 0.2, "Home (bottom right) returns to the launcher from any tool.",
		ha="center", fontsize=9, color="0.3",
	)


def _help_draw_digitizer(figure):
	t = np.linspace(0, 4 * np.pi, 400)
	x_values = []
	y_values = []
	for amplitude in (2.0, 4.0, 6.0):
		x_values.append(amplitude * np.sin(t))
		y_values.append(0.8 * amplitude * np.sin(t + 0.6))
	x = np.concatenate(x_values)
	y = np.concatenate(y_values)
	positive_x, positive_y, negative_x, negative_y = calculate_easy_envelope(x, y)
	envelope_x = np.concatenate([negative_x, positive_x])
	envelope_y = np.concatenate([negative_y, positive_y])
	order = np.argsort(envelope_x)

	axis = figure.add_axes((0.08, 0.15, 0.40, 0.72))
	axis.plot(x, y, color="0.7", linewidth=0.8, label="Hysteresis loop")
	axis.plot(
		envelope_x[order], envelope_y[order],
		color="#D55E00", linewidth=1.6, label="Envelope",
	)
	axis.scatter(positive_x, positive_y, color="#D55E00", s=24, zorder=3)
	axis.scatter(negative_x, negative_y, color="#D55E00", s=24, zorder=3)
	axis.set_xlabel("Deflection (mm)")
	axis.set_ylabel("Force (kN)")
	axis.set_title("Envelope from largest peak per displacement level", fontsize=10)
	axis.legend(fontsize=8, loc="upper left")

	flow = figure.add_axes((0.55, 0.02, 0.43, 0.94))
	flow.set_xlim(0, 10)
	flow.set_ylim(0, 10)
	flow.set_axis_off()
	flow.text(5, 9.4, "Plot Digitizer steps", ha="center", fontsize=10, weight="bold")
	steps = (
		"1. Figure image (PNG, JPG, TIF, BMP)",
		"2. Calibrate axes from tick labels (OCR)",
		"3. Digitised points saved as points CSV",
		"4. Envelope CSV and reconstruction plot",
	)
	for index, step in enumerate(steps):
		box_bottom = 7.6 - index * 2.1
		color = "#E6F4EA" if index == len(steps) - 1 else "#DCEBF7"
		_help_box(flow, 0.8, box_bottom, 8.4, 1.2, step, color=color, fontsize=8)
		if index < len(steps) - 1:
			_help_arrow(flow, (5, box_bottom - 0.02), (5, box_bottom - 0.88))


def _help_draw_data(figure):
	axis = figure.add_axes((0, 0, 1, 1))
	axis.set_xlim(0, 30)
	axis.set_ylim(0, 10)
	axis.set_axis_off()
	yellow, blue, green = "#FFE699", "#DCEBF7", "#E6F4EA"

	pair_rows = [
		["Test A", "Disp (mm)", "Force (kN)", "Test B", "Disp (mm)", "Force (kN)"],
		["", "0.0", "0.0", "", "0.0", "0.0"],
		["", "1.2", "0.9", "", "1.0", "0.7"],
		["", "2.5", "1.9", "", "2.2", "1.6"],
	]
	pair_colors = {(0, 0): yellow, (0, 3): yellow}
	for row in range(4):
		for column in (1, 4):
			pair_colors[(row, column)] = blue
		for column in (2, 5):
			pair_colors[(row, column)] = green
	axis.text(0.5, 9.2, "(a) Two-column pair", fontsize=9, weight="bold")
	_help_grid(axis, 0.5, 8.4, pair_rows, pair_colors, cell_width=2.2)
	axis.text(
		0.5, 4.6,
		"Yellow legend cell is one column left of the X column (blue).\n"
		"Y is the next column (green). Data starts in row 2.",
		fontsize=7, va="top",
	)

	single_rows = [["Force (kN)"], ["1.9"], ["2.4"], ["3.1"], ["2.0"]]
	single_colors = {(row, 0): green for row in range(5)}
	axis.text(14.9, 9.2, "(b) Single column", fontsize=9, weight="bold")
	_help_grid(axis, 14.9, 8.4, single_rows, single_colors, cell_width=3.0)
	axis.text(
		14.9, 4.6,
		"Plotted as y against x = 1, 2, 3, ...\n"
		"Type the X-axis title in Easy Plot.",
		fontsize=7, va="top",
	)

	bar_rows = [["Label", "Force (kN)"], ["Peak 1", "3.2"], ["Peak 2", "2.7"], ["Peak 3", "2.1"]]
	bar_colors = {}
	for row in range(4):
		bar_colors[(row, 0)] = yellow
		bar_colors[(row, 1)] = green
	axis.text(19.5, 9.2, "(c) Bar graph", fontsize=9, weight="bold")
	_help_grid(axis, 19.5, 8.4, bar_rows, bar_colors, cell_width=2.9)
	axis.text(
		19.5, 4.6,
		"The text cell left of each value\n"
		"is that bar's label.",
		fontsize=7, va="top",
	)


def _help_draw_graph_types(figure):
	blue, orange = "#0072B2", "#E69F00"
	x = np.linspace(-1, 1, 60)
	curve = np.tanh(2.5 * x)
	point_x = np.linspace(-0.9, 0.9, 7)
	point_y = np.tanh(2.5 * point_x) + np.array(
		[0.12, -0.1, 0.08, -0.07, 0.1, -0.09, 0.05]
	)
	titles = ("Scatter", "Line", "Envelope", "Overlay", "Bar")
	for index, title in enumerate(titles):
		axis = figure.add_axes((0.03 + index * 0.196, 0.14, 0.165, 0.7))
		if title == "Scatter":
			axis.scatter(point_x, point_y, s=14, color=blue)
		elif title == "Line":
			axis.plot(x, curve, color=blue, linewidth=1.8)
		elif title == "Envelope":
			axis.fill_between(x, curve, 0, color=blue, alpha=0.25, linewidth=0)
			axis.plot(x, curve, color=blue, linewidth=1.8)
		elif title == "Overlay":
			axis.scatter(point_x, point_y, s=10, color=blue, alpha=0.35)
			axis.plot(x, curve, color=orange, linewidth=1.8)
		else:
			bar_x = [-0.7, -0.25, 0.2, 0.65]
			bar_y = [0.4, 0.8, 0.6, 0.95]
			axis.bar(bar_x, bar_y, width=0.32, color=blue)
			for bar_position, bar_height in zip(bar_x, bar_y):
				axis.text(
					bar_position, bar_height + 0.04, f"{bar_height:.1f}",
					ha="center", fontsize=6,
				)
			axis.set_xlim(-1.05, 1.05)
			axis.set_ylim(0, 1.2)
		if title != "Bar":
			axis.axhline(0, color="0.7", linewidth=0.6)
			axis.axvline(0, color="0.7", linewidth=0.6)
			axis.set_xlim(-1.05, 1.05)
			axis.set_ylim(-1.1, 1.1)
		axis.set_title(title, fontsize=9)
		axis.set_xlabel("x", fontsize=7)
		axis.set_ylabel("y", fontsize=7)
		axis.tick_params(labelsize=6)


def _help_draw_styles(figure):
	from matplotlib.patches import Rectangle

	page = figure.add_axes((0.02, 0.03, 0.42, 0.94))
	page.set_xlim(0, 8.5)
	page.set_ylim(11, 0)
	page.set_aspect("equal")
	page.set_axis_off()
	page.add_patch(Rectangle((0, 0), 8.5, 11, facecolor="white", edgecolor="0.2", linewidth=1.2))
	page.add_patch(Rectangle((1, 1), 6.5, 9, facecolor="none", edgecolor="0.6", linestyle="--", linewidth=0.8))
	page.add_patch(Rectangle((1, 1.6), 6.2, 4.0, facecolor="#DCEBF7", edgecolor="0.3"))
	page.text(4.1, 3.6, "One figure per row\n6.2 x 4.0 in", ha="center", va="center", fontsize=8)
	page.add_patch(Rectangle((1, 6.4), 3.0, 2.6, facecolor="#E6F4EA", edgecolor="0.3"))
	page.add_patch(Rectangle((4.5, 6.4), 3.0, 2.6, facecolor="#E6F4EA", edgecolor="0.3"))
	page.text(2.5, 7.7, "Two per row\n3.0 x 2.6 in", ha="center", va="center", fontsize=8)
	page.text(6.0, 7.7, "Two per row\n3.0 x 2.6 in", ha="center", va="center", fontsize=8)
	page.text(4.25, 0.6, "Word page with 1 in margins (6.5 in text width)", ha="center", fontsize=7)

	summary = figure.add_axes((0.5, 0.03, 0.48, 0.94))
	summary.set_axis_off()
	summary.text(
		0, 1,
		"Recommended sizes (both journal presets)\n\n"
		"Axis labels: 10 pt\n"
		"Tick labels: 9 pt\n"
		"Legend: 8 pt\n"
		"Title: 11 pt\n"
		"Line width: 0.5\n"
		"Marker size: 0.3\n\n"
		"One figure per row: 6.2 x 4.0 in\n"
		"Two figures per row: 3.0 x 2.6 in\n\n"
		"Both use the same font sizes, so figures\n"
		"placed side by side match the single-row figures.\n"
		"Insert the saved PNG into Word at its actual size.",
		va="top", fontsize=10,
	)


def _help_draw_legend(figure):
	x = np.linspace(0, 10, 50)
	options = (
		("Auto (least overlap)", "best"),
		("Upper left", "upper left"),
		("Upper right", "upper right"),
		("Lower left", "lower left"),
		("Lower right", "lower right"),
	)
	for index, (title, location) in enumerate(options):
		axis = figure.add_axes((0.07 + index * 0.19, 0.14, 0.15, 0.7))
		axis.plot(x, 0.4 * x + 1 + 0.6 * np.sin(x), label="Series 1")
		axis.plot(x, 0.25 * x + 0.5 + 0.3 * np.cos(x), label="Series 2")
		axis.set_title(title, fontsize=9)
		axis.legend(loc=location, fontsize=7)
		axis.set_xlabel("x", fontsize=7)
		axis.set_ylabel("y", fontsize=7)
		axis.tick_params(labelsize=6)


def _help_draw_regression(figure):
	x = np.linspace(0.5, 8, 30)
	y = 2.0 * x ** 0.8 + 0.15 * np.sin(3.7 * x)
	blue, orange, green = "#0072B2", "#D55E00", "#E6F4EA"

	axis = figure.add_axes((0.07, 0.14, 0.42, 0.72))
	axis.scatter(x, y, s=14, color=blue, label="Data")
	axis.plot(x, 2.0 * x ** 0.8, color=orange, linewidth=1.6, label="Best fit: power")
	axis.set_xlabel("x", fontsize=8)
	axis.set_ylabel("y", fontsize=8)
	axis.tick_params(labelsize=7)
	axis.legend(fontsize=7, loc="upper left")

	table = figure.add_axes((0.55, 0.14, 0.43, 0.72))
	table.set_xlim(0, 10)
	table.set_ylim(0, 10)
	table.set_axis_off()
	table.text(5, 9.4, "Ranked results (example)", ha="center", fontsize=10, weight="bold")
	rows = [
		["Rank", "Equation", "AIC"],
		["1", "Power", "-41.2"],
		["2", "Exponential", "-35.0"],
		["3", "Linear", "-12.8"],
	]
	_help_grid(table, 0.5, 8.4, rows, {(1, column): green for column in range(3)}, cell_width=3.0)
	table.text(
		0.5, 4.6,
		"Lower AIC is better, so the power model ranks first.\n"
		"AIC balances fit against the number of parameters.",
		fontsize=7, va="top",
	)


HELP_TOPICS = (
	(
		"overview", "Overview", _help_draw_overview,
		"Plot Digitizer reads hysteresis curves from figure images and calculates their "
		"envelopes. Easy Plot draws graphs from your Excel, CSV, NPZ, or TXT data. Equation "
		"Regression fits equations to x-y data and ranks them by AIC. Choose one tool in the "
		"launcher window.\n"
		"Dark mode (launcher, bottom left) switches the window theme and is remembered. "
		"Home (bottom right) returns to the launcher. Help (next to Home) opens this guide at "
		"the topic for the tool you are using. Figures and files are saved automatically in an "
		"Output folder beside your data or images.",
	),
	(
		"digitizer", "Plot Digitizer", _help_draw_digitizer,
		"1. Choose folder (or Browse files) to pick the folder of figure images. Browse files "
		"can select one image to process only that file.\n"
		"2. Tick the graphs to create: Data points, Envelope, Overlay, Line graph. Tick Multiple "
		"lines to be asked for a legend label and line style (solid, dashed, dotted, dash-dot, "
		"dash-dot-dot) for each line in the figure's legend. Show grid, axes (x=0, y=0), figure "
		"title, and legend control the plot appearance.\n"
		"3. Click Process figures. Axis values are read from the tick labels with Tesseract OCR "
		"(install it first). Figures that cannot be calibrated are reported and skipped. "
		"Arrows and text annotations are removed before tracing, so they do not "
		"become data. A Processed figures window then shows each result: Previous and Next move "
		"between figures, and Legend position moves the legend. Click a legend entry to select "
		"that line (Multi-select adds or removes lines; Show all lines clears the selection). "
		"Double-click a legend entry to rename it; the name is remembered for that file. "
		"Save again writes the changes to the same files.\n"
		"4. Trace curves (select one image with Browse files first) opens a window to click points "
		"along each curve yourself. Type a series name, tick Read coordinates, click points, then "
		"Save points. Undo last point and Clear this series fix mistakes. If the tick labels "
		"cannot be read, use Manual axis calibration: type the X and Y min and max values, then "
		"click the matching tick marks (Pick X/Y tick marks).\n"
		"5. Click Plot selected files to combine saved images, CSV, or NPZ files on one figure.\n"
		"Envelope: for each displacement level, all cycles at that level are pooled and only the "
		"largest point is kept. Positive and negative peaks are joined as one line.\n"
		"Coloured lines: each differently coloured curve is saved separately in the "
		"..._digitized_colours_points.csv file as one x and one y column per colour, with the axis "
		"titles read from the figure in the header (for example \"Displacement | lime\" and "
		"\"Force | lime\"). Easy Plot reads these files directly and plots each colour as its own "
		"series, named by the colour. The colour envelope and reconstruction PNG files are saved too. "
		"Black or grey curves stay in the standard output files.",
	),
	(
		"data", "Easy Plot data", _help_draw_data,
		"1. Click Select files and choose .xlsx, .xlsm, .csv, .npz, or .txt files. For Excel and TXT, a sheet "
		"list opens (a TXT file is one sheet named after the file): hold Ctrl and left-click to select multiple sheets (or Ctrl-click a selected "
		"sheet to remove it). A plain left-click selects only one sheet. All sheets are selected at first. "
		"Select data manually lets you drag over cells to mark the block to plot on a sheet, "
		"instead of automatic detection. "
		"TXT files may be tab, comma, or semicolon delimited; otherwise columns are split on spaces.\n"
		"2. Two-column pair: the X column and Y column are next to each other (for example B and C). "
		"Put the series legend one cell left of the X column in row 1 (for example A1).\n"
		"3. Single column: plotted as y against x = 1, 2, 3, ... Type the X-axis title in the "
		"X-axis title box before plotting.\n"
		"4. Bar graph: one value column. The text cell immediately left of each value is its label. "
		"A CSV bar file has exactly two columns: label, then value (a text header row is skipped).\n"
		"5. Click Plot and save. Figures are saved in an Output folder beside the selected files.",
	),
	(
		"graphs", "Graph types", _help_draw_graph_types,
		"Click a graph icon to open its settings. Tick the checkbox under it to create that graph.\n"
		"Scatter: data points. Settings: marker edge width and colour.\n"
		"Line: connects the points in order. Settings: show markers, marker size.\n"
		"Envelope: positive and negative peaks per displacement level as one line. Settings: fill area under "
		"the envelope, fill transparency (0-1), displacement level tolerance (default 0.4; cycles whose "
		"peak displacements differ by no more than this are treated as one level).\n"
		"Overlay: raw data as faded points with the envelope on top. Settings: raw data opacity (%), "
		"fill area, fill transparency.\n"
		"4th cycle peak: at each new displacement level, the point where x first reaches the previous "
		"level's displacement (nearest sample), with its y value. Points are joined like the envelope. "
		"Settings: same as Envelope.\n"
		"Bar: one bar per value, labelled from the cell on its left. Settings: bar width, edge width "
		"and colour, value labels and decimals.\n"
		"Energy dissipation: the area enclosed by each hysteresis loop cycle (force in kN, displacement in mm), "
		"converted to kJ by dividing the kN x mm result by 1000. Plotted as one point per cycle, with cycles "
		"on the x axis. Settings: show markers, and cumulative energy only. When cumulative is selected, "
		"only the running total over the cycles is plotted (and saved to CSV). "
		"Energy graphs are not included in Overlay.\n"
		"Combine selected files and sheets puts them on one figure. Average line adds, for each Line, Envelope "
		"and 4th cycle peak plot (and each overlay layer), one solid series that is the point-by-point mean of the "
		"curves that graph draws (envelope or 4th cycle points for those graphs), in their recorded order. Curves "
		"of different length are linearly interpolated onto the first curve's point count. The raw curves are "
		"drawn transparent. Scatter and bar plots get no average line. Each average line is also saved to a CSV "
		"file named with the time it was created, next to the graph. "
		"Adjust axes sets bounds and tick "
		"intervals; leave blank for automatic values.",
	),
	(
		"regression", "Equation Regression", _help_draw_regression,
		"1. Data: click Select files and choose .xlsx, .xlsm, .csv, or .npz files, or paste x,y pairs "
		"into the box: one pair per row, separated by comma, space or tab. Header lines are skipped. "
		"For Excel, click Select cell ranges to choose the block for each sheet; other sheets use "
		"automatic detection.\n"
		"2. Equation types: tick the base models (linear, polynomial, power, exponential, "
		"logarithmic, saturating). Polynomial degree (1-4) applies to the polynomial model. "
		"Auto-search extra equation forms also tries 10 more families: exponential saturating, "
		"exponential with offset, power with offset, logistic, Gaussian, sinusoid, reciprocal, "
		"square root, and two forms through the origin. All are ranked together.\n"
		"3. Custom formula in x (optional): type a formula such as a*exp(-b*x)+c. Operators are "
		"+ - * / ^. Functions: sin, cos, tan, exp, log (or ln), log10, sqrt, abs, tanh, arctan. "
		"Constants: pi, e. Any other name is a fitted parameter.\n"
		"4. Typed equation: type a fixed equation with numbers only (for example 2.5*exp(-0.3*x)+1) "
		"and click Plot typed equation. Leave x from and x to blank to use the data range. It is "
		"drawn over each dataset in a new figure.\n"
		"5. Fit scope: Each data pair separately, or All data combined. Choose the outputs: "
		"Figure (.png), CSV (.csv), and Text report (.txt).\n"
		"6. Click Run regression. Results are listed best first within each dataset, with R2 and AIC. "
		"Lower AIC is better (AIC = n*ln(RSS/n) + 2k). Notes after a run explain anything that was "
		"excluded.",
	),
	(
		"styles", "Styles and figure size", _help_draw_styles,
		"Styles opens presets. Each preset stores colours, line styles, markers, and opacity for up "
		"to eight data pairs, plus appearance: figure width and height, font sizes, line width, marker "
		"size, and legend position. Save as creates a preset, Delete removes one, and Default cannot "
		"be deleted. Apply on Default or a recommended preset uses your changes for this session only; "
		"Save as keeps them. Line width can be set from 0.1 to 8.\n"
		"Export saves a preset as a file in the Styles folder beside the script. Share that file, and "
		"others can use Import to load it.\n"
		"Journal presets fit a Word page with 1-inch margins. Use one for a figure per row or the other "
		"for two figures per row. Both use the same font sizes so side-by-side figures match.",
	),
	(
		"legend", "Legend and preview", _help_draw_legend,
		"Legend location (Styles > Appearance): Auto (least overlap) places the legend where it covers "
		"the fewest lines. You can also choose Upper left, Upper right, Lower left, or Lower right. "
		"Uncheck Show legend in the main window to hide it.\n"
		"Preview: after a graph is created, a preview window opens. Drag the legend with the mouse. "
		"Figures are saved automatically when created; after dragging, click Save again to overwrite "
		"the same file at 300 dpi.",
	),
)


def show_help_window(parent, topic="overview"):
	import tkinter as tk
	from tkinter import ttk
	from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
	from matplotlib.figure import Figure

	window = tk.Toplevel(parent)
	window.title("Help")
	window.geometry("1000x800")
	notebook = ttk.Notebook(window)
	notebook.pack(fill="both", expand=True, padx=10, pady=(10, 0))
	canvases = []
	for key, title, draw, text in HELP_TOPICS:
		tab = ttk.Frame(notebook, padding=10)
		notebook.add(tab, text=title)
		ttk.Label(tab, text=text, justify="left", wraplength=940).pack(anchor="w", pady=(0, 8))
		figure = Figure(figsize=(9.2, 4.2), dpi=100)
		draw(figure)
		canvas = FigureCanvasTkAgg(figure, master=tab)
		canvas.draw()
		canvas.get_tk_widget().pack(fill="both", expand=True)
		canvases.append(canvas)
		if key == topic:
			notebook.select(tab)
	ttk.Button(window, text="Close", command=window.destroy).pack(side="right", padx=10, pady=10)
	window.help_canvases = canvases
	window.transient(parent)
	return window


APP_THEMES = {
	"light": {
		"background": "#f4f5f7", "surface": "#ffffff", "foreground": "#1f2937",
		"muted": "#6b7280", "border": "#d0d5dd", "accent": "#2563eb",
		"accent_hover": "#1d4ed8", "accent_pressed": "#1e40af",
		"accent_disabled": "#93c5fd", "accent_foreground": "#ffffff",
		"accent_disabled_foreground": "#eff6ff", "button_pressed": "#e5e7eb",
		"button_hover": "#f9fafb", "disabled_foreground": "#9ca3af",
		"select": "#2563eb", "readonly_field": None,
	},
	"dark": {
		"background": "#1e1f22", "surface": "#2b2d31", "foreground": "#e5e7eb",
		"muted": "#9ca3af", "border": "#44474f", "accent": "#3b82f6",
		"accent_hover": "#2563eb", "accent_pressed": "#1d4ed8",
		"accent_disabled": "#1e3a5f", "accent_foreground": "#ffffff",
		"accent_disabled_foreground": "#9ca3af", "button_pressed": "#3a3d44",
		"button_hover": "#35383f", "disabled_foreground": "#6b7280",
		"select": "#3b82f6", "readonly_field": "#25272b",
	},
}


def dark_mode_enabled():
	try:
		return bool(load_checkbox_settings()["app"]["dark_mode"])
	except (OSError, ValueError):
		return False


def save_dark_mode(enabled):
	settings = load_checkbox_settings()
	settings["app"]["dark_mode"] = bool(enabled)
	save_checkbox_settings(settings)


def apply_professional_theme(root, dark=None):
	import tkinter.font as tkfont
	from tkinter import ttk

	if dark is None:
		dark = dark_mode_enabled()
	palette = APP_THEMES["dark" if dark else "light"]
	background = palette["background"]
	surface = palette["surface"]
	foreground = palette["foreground"]
	muted = palette["muted"]
	border = palette["border"]
	accent = palette["accent"]
	accent_hover = palette["accent_hover"]
	accent_pressed = palette["accent_pressed"]
	accent_disabled = palette["accent_disabled"]
	accent_foreground = palette["accent_foreground"]
	select = palette["select"]
	button_pressed = palette["button_pressed"]
	button_hover = palette["button_hover"]
	disabled_foreground = palette["disabled_foreground"]
	font_family = "Segoe UI"

	for name, size, weight in (
		("TkDefaultFont", 10, "normal"),
		("TkTextFont", 10, "normal"),
		("TkMenuFont", 10, "normal"),
		("TkHeadingFont", 10, "bold"),
		("TkCaptionFont", 10, "bold"),
		("TkSmallCaptionFont", 9, "normal"),
		("TkTooltipFont", 9, "normal"),
	):
		tkfont.nametofont(name).configure(family=font_family, size=size, weight=weight)

	style = ttk.Style(root)
	style.theme_use("clam")
	root.configure(background=background)
	style.configure(".", background=background, foreground=foreground)
	style.configure("TFrame", background=background)
	style.configure("TLabel", background=background, foreground=foreground)
	style.configure(
		"TLabelframe", background=background, bordercolor=border,
		lightcolor=border, darkcolor=border,
	)
	style.configure(
		"TLabelframe.Label", background=background, foreground=muted,
		font=(font_family, 10, "bold"),
	)
	style.configure(
		"TCheckbutton", background=background, foreground=foreground,
		indicatorbackground=surface, indicatorforeground=foreground,
	)
	style.map(
		"TCheckbutton",
		background=[("active", background)],
		indicatorbackground=[("selected", select), ("disabled", background)],
	)
	style.configure(
		"TRadiobutton", background=background, foreground=foreground,
		indicatorbackground=surface, indicatorforeground=foreground,
	)
	style.map(
		"TRadiobutton",
		background=[("active", background)],
		indicatorbackground=[("selected", select), ("disabled", background)],
	)
	style.configure(
		"TButton", background=surface, foreground=foreground,
		bordercolor=border, lightcolor=surface, darkcolor=surface,
		focusthickness=0, padding=(12, 5),
	)
	style.map(
		"TButton",
		background=[("disabled", background), ("pressed", button_pressed), ("active", button_hover)],
		foreground=[("disabled", disabled_foreground)],
	)
	style.configure(
		"Accent.TButton", background=accent, foreground=accent_foreground,
		bordercolor=accent, lightcolor=accent, darkcolor=accent,
		font=(font_family, 10, "bold"), padding=(14, 6),
	)
	style.map(
		"Accent.TButton",
		background=[
			("disabled", accent_disabled), ("pressed", accent_pressed),
			("active", accent_hover),
		],
		foreground=[("disabled", palette["accent_disabled_foreground"])],
	)
	for field in ("TEntry", "TSpinbox", "TCombobox"):
		style.configure(
			field, fieldbackground=surface, foreground=foreground,
			insertcolor=foreground, bordercolor=border, lightcolor=border,
			darkcolor=border, arrowcolor=foreground, padding=4,
		)
	readonly_field = palette["readonly_field"] or surface
	style.map(
		"TCombobox",
		fieldbackground=[("readonly", readonly_field), ("disabled", background)],
		foreground=[("disabled", disabled_foreground)],
		selectbackground=[("readonly", surface)],
		selectforeground=[("readonly", foreground)],
	)
	style.map(
		"TEntry",
		fieldbackground=[("disabled", background), ("readonly", readonly_field)],
		foreground=[("disabled", disabled_foreground)],
	)
	style.configure(
		"Treeview", background=surface, fieldbackground=surface,
		foreground=foreground, bordercolor=border,
	)
	style.map(
		"Treeview",
		background=[("selected", select)],
		foreground=[("selected", accent_foreground)],
	)
	style.configure(
		"Treeview.Heading", background=background, foreground=foreground,
		bordercolor=border, relief="flat",
	)
	style.map("Treeview.Heading", background=[("active", button_hover)])
	style.configure(
		"TScrollbar", background=surface, troughcolor=background,
		bordercolor=border, arrowcolor=foreground,
	)
	style.map("TScrollbar", background=[("active", button_hover)])
	style.configure("TNotebook", background=background, bordercolor=border)
	style.configure("TNotebook.Tab", background=background, foreground=foreground, padding=(14, 6))
	style.map(
		"TNotebook.Tab",
		background=[("selected", surface)],
		foreground=[("selected", accent)],
	)

	root.option_add("*Listbox.background", surface)
	root.option_add("*Listbox.foreground", foreground)
	root.option_add("*Listbox.selectBackground", select)
	root.option_add("*Listbox.selectForeground", accent_foreground)
	root.option_add("*Text.background", surface)
	root.option_add("*Text.foreground", foreground)
	root.option_add("*Text.insertBackground", foreground)
	root.option_add("*Text.selectBackground", select)
	root.option_add("*Text.selectForeground", accent_foreground)
	root.option_add("*Label.background", background)
	root.option_add("*Label.foreground", foreground)
	root.option_add("*Button.background", surface)
	root.option_add("*Button.foreground", foreground)
	root.option_add("*Button.activeBackground", button_hover)
	root.option_add("*Button.activeForeground", foreground)
	root.option_add("*Canvas.background", background)
	root.option_add("*Toplevel.background", background)
	root.option_add("*Menu.background", surface)
	root.option_add("*Menu.foreground", foreground)
	root.option_add("*Menu.activeBackground", select)
	root.option_add("*Menu.activeForeground", accent_foreground)
	root.option_add("*Dialog.background", background)
	root.option_add("*TCombobox*Listbox.background", surface)
	root.option_add("*TCombobox*Listbox.foreground", foreground)
	root.option_add("*TCombobox*Listbox.selectBackground", select)
	root.option_add("*TCombobox*Listbox.selectForeground", accent_foreground)


REGRESSION_BASE_MODELS = (
	("linear", "Linear: y = a + b*x"),
	("polynomial", "Polynomial (degree set below)"),
	("power", "Power: y = a*x^b"),
	("exponential", "Exponential: y = a*exp(b*x)"),
	("logarithmic", "Logarithmic: y = a + b*ln(x)"),
	("saturating", "Saturating: y = a*x/(b+x)"),
)
REGRESSION_AUTO_KEYS = (
	"exp_saturating", "exp_offset", "power_offset", "logistic", "gaussian",
	"sinusoid", "reciprocal", "sqrt", "linear_origin", "quadratic_origin",
)
REGRESSION_FUNCTIONS = {
	"sin": np.sin, "cos": np.cos, "tan": np.tan, "exp": np.exp,
	"log": np.log, "ln": np.log, "log10": np.log10, "sqrt": np.sqrt,
	"abs": np.abs, "tanh": np.tanh, "arctan": np.arctan, "pow": np.power,
}
REGRESSION_CONSTANTS = {"pi": float(np.pi), "e": float(np.e)}
CUSTOM_FIT_STARTS = (1.0, 0.1, 10.0, -1.0, 0.01, 100.0)
REGRESSION_EXCEL_SUFFIXES = {".xlsx", ".xlsm"}


def _all_points(x):
	return np.ones(x.shape, dtype=bool)


def _positive_points(x):
	return x > 0


def _regression_span(x):
	spread = float(np.max(x) - np.min(x)) if x.size else 0.0
	return spread if spread > 0 else 1.0


def _regression_scale(x):
	largest = float(np.max(np.abs(x))) if x.size else 0.0
	return largest if largest > 0 else 1.0


def _exp_safe(z):
	return np.exp(np.clip(z, -700, 700))


def _regression_spec(key, label, columns, terms, domain=_all_points,
		thetas=None, theta_names=()):
	return {
		"kind": "separable", "key": key, "label": label,
		"columns": columns, "terms": terms, "domain": domain,
		"thetas": thetas, "theta_names": tuple(theta_names),
	}


def _power_thetas(x):
	return [(float(value),) for value in np.linspace(-3, 3, 61)]


def _exponential_thetas(x):
	rates = np.geomspace(0.05, 20.0, 30) / _regression_span(x)
	return [(float(rate),) for rate in np.concatenate([-rates, rates])]


def _positive_exponential_thetas(x):
	rates = np.geomspace(0.05, 20.0, 30) / _regression_span(x)
	return [(float(rate),) for rate in rates]


def _saturating_thetas(x):
	half_points = np.geomspace(0.05, 20.0, 30) * _regression_scale(x)
	return [(float(value),) for value in half_points]


def _sinusoid_thetas(x):
	span = _regression_span(x)
	cycles = np.linspace(0.5, 10.0, 80)
	return [(float(2 * np.pi * cycle / span),) for cycle in cycles]


def _logistic_thetas(x):
	span = _regression_span(x)
	rates = np.geomspace(0.5, 50.0, 16) / span
	centres = np.linspace(float(np.min(x)), float(np.max(x)), 7)
	return [
		(float(sign * rate), float(centre))
		for sign in (1.0, -1.0) for rate in rates for centre in centres
	]


def _gaussian_thetas(x):
	span = _regression_span(x)
	centres = np.linspace(float(np.min(x)), float(np.max(x)), 9)
	widths = span * np.array([0.03, 0.06, 0.1, 0.2, 0.4, 0.8])
	return [(float(centre), float(width)) for centre in centres for width in widths]


def _regression_builtin_specs(degree):
	def ones(x):
		return np.ones_like(x, dtype=float)

	specs = [
		_regression_spec(
			"linear", "Linear: y = a + b*x",
			lambda x, t: [ones(x), x], lambda t: ["1", "x"],
		),
		_regression_spec(
			"polynomial", f"Polynomial degree {degree}",
			lambda x, t: [x ** power for power in range(degree + 1)],
			lambda t: ["1"] + [
				"x" if power == 1 else f"x^{power}"
				for power in range(1, degree + 1)
			],
		),
		_regression_spec(
			"power", "Power: y = a*x^b",
			lambda x, t: [np.power(x, t[0])],
			lambda t: [f"x^{t[0]:.4g}"],
			domain=_positive_points, thetas=_power_thetas, theta_names=("b",),
		),
		_regression_spec(
			"exponential", "Exponential: y = a*exp(b*x)",
			lambda x, t: [_exp_safe(t[0] * x)],
			lambda t: [f"exp({t[0]:.4g}*x)"],
			thetas=_exponential_thetas, theta_names=("b",),
		),
		_regression_spec(
			"logarithmic", "Logarithmic: y = a + b*ln(x)",
			lambda x, t: [ones(x), np.log(x)], lambda t: ["1", "ln(x)"],
			domain=_positive_points,
		),
		_regression_spec(
			"saturating", "Saturating: y = a*x/(b+x)",
			lambda x, t: [x / (t[0] + x)],
			lambda t: [f"x/({t[0]:.4g}+x)"],
			thetas=_saturating_thetas, theta_names=("b",),
		),
		_regression_spec(
			"exp_saturating", "Exponential saturation: y = a*(1-exp(-b*x))",
			lambda x, t: [1 - _exp_safe(-t[0] * x)],
			lambda t: [f"(1-exp(-{t[0]:.4g}*x))"],
			thetas=_positive_exponential_thetas, theta_names=("b",),
		),
		_regression_spec(
			"exp_offset", "Exponential with offset: y = a + b*exp(c*x)",
			lambda x, t: [ones(x), _exp_safe(t[0] * x)],
			lambda t: ["1", f"exp({t[0]:.4g}*x)"],
			thetas=_exponential_thetas, theta_names=("c",),
		),
		_regression_spec(
			"power_offset", "Power with offset: y = a + b*x^c",
			lambda x, t: [ones(x), np.power(x, t[0])],
			lambda t: ["1", f"x^{t[0]:.4g}"],
			domain=_positive_points, thetas=_power_thetas, theta_names=("c",),
		),
		_regression_spec(
			"logistic", "Logistic: y = a/(1+exp(-k*(x-x0)))",
			lambda x, t: [1 / (1 + _exp_safe(-t[0] * (x - t[1])))],
			lambda t: [f"1/(1+exp(-{t[0]:.4g}*(x-{t[1]:.4g})))"],
			thetas=_logistic_thetas, theta_names=("k", "x0"),
		),
		_regression_spec(
			"gaussian", "Gaussian: y = a*exp(-(x-mu)^2/(2*s^2))",
			lambda x, t: [np.exp(-((x - t[0]) ** 2) / (2 * t[1] ** 2))],
			lambda t: [f"exp(-(x-{t[0]:.4g})^2/(2*{t[1]:.4g}^2))"],
			thetas=_gaussian_thetas, theta_names=("mu", "s"),
		),
		_regression_spec(
			"sinusoid", "Sinusoid: y = a*sin(w*x) + b*cos(w*x) + c",
			lambda x, t: [np.sin(t[0] * x), np.cos(t[0] * x), ones(x)],
			lambda t: [f"sin({t[0]:.4g}*x)", f"cos({t[0]:.4g}*x)", "1"],
			thetas=_sinusoid_thetas, theta_names=("w",),
		),
		_regression_spec(
			"reciprocal", "Reciprocal: y = a + b/x",
			lambda x, t: [ones(x), 1 / x], lambda t: ["1", "1/x"],
			domain=lambda x: x != 0,
		),
		_regression_spec(
			"sqrt", "Square root: y = a + b*sqrt(x)",
			lambda x, t: [ones(x), np.sqrt(x)], lambda t: ["1", "sqrt(x)"],
			domain=lambda x: x >= 0,
		),
		_regression_spec(
			"linear_origin", "Linear through origin: y = a*x",
			lambda x, t: [x], lambda t: ["x"],
		),
		_regression_spec(
			"quadratic_origin", "Quadratic through origin: y = a*x + b*x^2",
			lambda x, t: [x, x ** 2], lambda t: ["x", "x^2"],
		),
	]
	return {spec["key"]: spec for spec in specs}


def parse_custom_formula(text):
	import ast

	expression = text.strip().replace("^", "**")
	if not expression:
		raise ValueError("Enter a formula in x, for example a*exp(-b*x)+c.")
	try:
		tree = ast.parse(expression, mode="eval")
	except SyntaxError as error:
		raise ValueError(f"Formula syntax error: {error.msg}.") from error
	allowed = (
		ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Load,
		ast.Constant, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod,
		ast.USub, ast.UAdd,
	)
	called = set()
	names = set()
	for node in ast.walk(tree):
		if not isinstance(node, allowed):
			raise ValueError(
				f"Unsupported item in formula: {type(node).__name__}."
			)
		if isinstance(node, ast.Constant) and (
			isinstance(node.value, bool) or not isinstance(node.value, (int, float))
		):
			raise ValueError("Only numbers are allowed as constants in a formula.")
		if isinstance(node, ast.Call):
			if not (
				isinstance(node.func, ast.Name)
				and node.func.id in REGRESSION_FUNCTIONS
			):
				allowed_names = ", ".join(sorted(REGRESSION_FUNCTIONS))
				raise ValueError(f"Only these functions are allowed: {allowed_names}.")
			called.add(node.func.id)
		if isinstance(node, ast.Name):
			names.add(node.id)
	for name in sorted(names - called):
		if name in REGRESSION_FUNCTIONS:
			raise ValueError(f"'{name}' is a function; write it as {name}(...).")
	params = sorted(
		name for name in names
		if name not in REGRESSION_CONSTANTS
		and name not in REGRESSION_FUNCTIONS and name != "x"
	)
	spec = {
		"kind": "custom", "key": "custom",
		"label": f"Custom: y = {expression}",
		"expression": expression, "params": params,
		"code": compile(tree, "<formula>", "eval"),
		"domain": _all_points, "theta_names": (),
	}
	spec["domain"] = functools.partial(_custom_domain, spec)
	return spec


def _custom_domain(spec, x):
	# Points where the formula is not real (e.g. x<0 with a fractional power) for
	# any of the fitting starts cannot be fitted, so they are left out.
	x = np.asarray(x, dtype=float)
	mask = np.ones(x.shape, dtype=bool)
	count = len(spec["params"])
	with np.errstate(all="ignore"):
		for scale in CUSTOM_FIT_STARTS:
			mask &= np.isfinite(_custom_predict(spec, np.full(count, scale), x))
	return mask


def _separable_predict(spec, values, xs):
	theta_count = len(spec["theta_names"])
	xs = np.asarray(xs, dtype=float)
	theta = tuple(float(value) for value in values[:theta_count])
	matrix = np.column_stack(spec["columns"](xs, theta))
	return matrix @ np.asarray(values[theta_count:], dtype=float)


def _custom_predict(spec, values, xs):
	xs = np.asarray(xs, dtype=float)
	env = {**REGRESSION_FUNCTIONS, **REGRESSION_CONSTANTS, "x": xs}
	env.update(zip(spec["params"], (float(value) for value in values)))
	result = eval(spec["code"], {"__builtins__": {}}, env)
	return np.broadcast_to(np.asarray(result, dtype=float), xs.shape).astype(float)


def _rss(yhat, y):
	residual = yhat - y
	return float(residual @ residual) if np.all(np.isfinite(residual)) else np.inf


def _stable_least_squares(matrix, y):
	# Column scaling keeps high-degree polynomial columns well conditioned.
	norms = np.linalg.norm(matrix, axis=0)
	norms = np.where(norms > 0, norms, 1.0)
	return np.linalg.lstsq(matrix / norms, y, rcond=None)[0] / norms


def _numeric_jacobian(evaluate, p):
	base = evaluate(p)
	columns = []
	for index in range(p.size):
		step_size = 1e-6 * max(1.0, abs(p[index]))
		shifted = p.copy()
		shifted[index] += step_size
		columns.append((evaluate(shifted) - base) / step_size)
	jacobian = np.column_stack(columns)
	return jacobian if np.all(np.isfinite(jacobian)) else None


def _levenberg_marquardt(evaluate, y, start, max_iter=200):
	def residual(values):
		difference = evaluate(values) - y
		return difference if np.all(np.isfinite(difference)) else None

	p = np.asarray(start, dtype=float)
	if p.size == 0:
		return p
	current = residual(p)
	if current is None:
		return None
	cost = float(current @ current)
	damping = 1e-3
	for _ in range(max_iter):
		jacobian = _numeric_jacobian(evaluate, p)
		if jacobian is None:
			break
		gradient = jacobian.T @ current
		hessian = jacobian.T @ jacobian
		scale = np.maximum(np.diag(hessian), 1e-12)
		step = None
		for _ in range(30):
			try:
				trial_step = np.linalg.solve(
					hessian + damping * np.diag(scale), -gradient
				)
			except np.linalg.LinAlgError:
				damping *= 10
				continue
			trial = residual(p + trial_step)
			if trial is not None and float(trial @ trial) < cost:
				step = trial_step
				p = p + trial_step
				current = trial
				cost = float(trial @ trial)
				damping = max(damping / 10, 1e-12)
				break
			damping *= 10
		if step is None or np.max(np.abs(step)) <= 1e-12 * (1 + np.max(np.abs(p))):
			break
	return p


def _separable_fit(spec, x, y):
	theta_count = len(spec["theta_names"])
	predict = functools.partial(_separable_predict, spec)
	thetas = spec["thetas"](x) if spec["thetas"] else [()]
	scored = []
	for theta in thetas:
		matrix = np.column_stack(spec["columns"](x, theta))
		if not np.all(np.isfinite(matrix)):
			continue
		coefficients = _stable_least_squares(matrix, y)
		values = np.concatenate([np.asarray(theta, dtype=float), coefficients])
		scored.append((_rss(predict(values, x), y), values))
	scored = [item for item in scored if np.isfinite(item[0])]
	if not scored:
		return None
	scored.sort(key=lambda item: item[0])
	best = None
	for _, values in (scored[:4] if theta_count else scored[:1]):
		if theta_count:
			refined = _levenberg_marquardt(lambda v: predict(v, x), y, values)
			if refined is not None:
				values = refined
		refined_rss = _rss(predict(values, x), y)
		if best is None or refined_rss < best[0]:
			best = (refined_rss, values)
	return None if best is None else best[1]


def _custom_fit(spec, x, y):
	params = spec["params"]
	if not params:
		return np.zeros(0)
	predict = functools.partial(_custom_predict, spec)
	best = None
	for scale in CUSTOM_FIT_STARTS:
		values = _levenberg_marquardt(
			lambda v: predict(v, x), y, np.full(len(params), scale)
		)
		if values is None:
			continue
		rss = _rss(predict(values, x), y)
		if best is None or rss < best[0]:
			best = (rss, values)
	return None if best is None else best[1]


def _regression_parameter_names(spec, count):
	if spec["kind"] == "custom":
		return list(spec["params"])
	theta_names = list(spec["theta_names"])
	free_letters = [letter for letter in "abcdefghijklmnopqrstuvwxyz" if letter not in theta_names]
	linear_count = count - len(theta_names)
	if linear_count <= len(free_letters):
		return theta_names + free_letters[:linear_count]
	return theta_names + [f"c{index + 1}" for index in range(linear_count)]


def _regression_equation(spec, values):
	if spec["kind"] == "custom":
		assignments = ", ".join(
			f"{name}={float(value):.5g}"
			for name, value in zip(spec["params"], values)
		)
		text = f"y = {spec['expression']}"
		return f"{text}  [{assignments}]" if assignments else text
	theta_count = len(spec["theta_names"])
	theta = tuple(float(value) for value in values[:theta_count])
	parts = []
	for coefficient, term in zip(values[theta_count:], spec["terms"](theta)):
		parts.append(
			f"{coefficient:.5g}" if term == "1" else f"{coefficient:.5g}*{term}"
		)
	return "y = " + " + ".join(parts).replace("+ -", "- ")


def _parameter_errors(predict, x, y, values, rss):
	n, k = y.size, values.size
	if k == 0 or n <= k:
		return np.full(k, np.nan)
	jacobian = _numeric_jacobian(lambda v: predict(v, x), values)
	if jacobian is None:
		return np.full(k, np.nan)
	covariance = (rss / (n - k)) * np.linalg.pinv(jacobian.T @ jacobian)
	return np.sqrt(np.abs(np.diag(covariance)))


def fit_regression_model(spec, x, y):
	with np.errstate(all="ignore"):
		if spec["kind"] == "custom":
			values = _custom_fit(spec, x, y)
			predict = functools.partial(_custom_predict, spec)
		else:
			values = _separable_fit(spec, x, y)
			predict = functools.partial(_separable_predict, spec)
		if values is None:
			return None
		values = np.asarray(values, dtype=float)
		n, k = int(y.size), int(values.size)
		if n <= k:
			return None
		residual = predict(values, x) - y
		if not np.all(np.isfinite(residual)):
			return None
		rss = float(residual @ residual)
		sst = float(np.sum((y - np.mean(y)) ** 2))
		r2 = 1 - rss / sst if sst > 0 else np.nan
		dof = n - k - 1
		adj_r2 = 1 - (1 - r2) * (n - 1) / dof if dof > 0 else np.nan
		aic = n * np.log(max(rss, 1e-300) / n) + 2 * k
		aicc = aic + 2 * k * (k + 1) / dof if dof > 0 else np.nan
		return {
			"key": spec["key"], "label": spec["label"],
			"values": values,
			"names": _regression_parameter_names(spec, k),
			"errors": _parameter_errors(predict, x, y, values, rss),
			"equation": _regression_equation(spec, values),
			"predict": predict,
			"n": n, "k": k, "rss": rss,
			"r2": float(r2), "adj_r2": float(adj_r2),
			"rmse": float(np.sqrt(rss / n)),
			"aic": float(aic), "aicc": float(aicc),
		}


def combine_regression_datasets(datasets):
	return {
		"name": "All data combined",
		"x": np.concatenate([item["x"] for item in datasets]),
		"y": np.concatenate([item["y"] for item in datasets]),
		"x_label": datasets[0].get("x_label", "X"),
		"y_label": datasets[0].get("y_label", "Y"),
		"path": datasets[0].get("path"),
	}


def run_equation_regression(datasets, options):
	specs_by_key = _regression_builtin_specs(options["degree"])
	specs = [specs_by_key[key] for key in options["base_keys"]]
	if options["auto"]:
		specs += [specs_by_key[key] for key in REGRESSION_AUTO_KEYS]
	if options["custom_text"].strip():
		specs.append(parse_custom_formula(options["custom_text"]))
	if not specs:
		raise ValueError("Select at least one equation type or enter a custom formula.")
	if options["scope"] == "combined":
		datasets = [combine_regression_datasets(datasets)]

	notes = []
	results = []
	for dataset in datasets:
		x = np.asarray(dataset["x"], dtype=float)
		y = np.asarray(dataset["y"], dtype=float)
		finite = np.isfinite(x) & np.isfinite(y)
		valid = finite.copy()
		for spec in specs:
			valid &= spec["domain"](x)
		dropped = int(np.count_nonzero(finite & ~valid))
		if dropped:
			notes.append(
				f"{dataset['name']}: {dropped} point(s) with x outside the domain of "
				"a selected equation (for example x <= 0 for power or log) were left "
				"out of every equation so the AIC values stay comparable."
			)
		x, y = x[valid], y[valid]
		if y.size < 3:
			notes.append(f"{dataset['name']}: fewer than 3 valid points; skipped.")
			continue
		fits = []
		for spec in specs:
			fit = fit_regression_model(spec, x, y)
			if fit is None:
				notes.append(f"{dataset['name']}: {spec['label']} could not be fitted.")
			else:
				fits.append(fit)
		if not fits:
			continue
		fits.sort(key=lambda fit: fit["aic"] if np.isfinite(fit["aic"]) else np.inf)
		for rank, fit in enumerate(fits, start=1):
			fit["rank"] = rank
		best = fits[0]
		curve_x = np.linspace(float(x.min()), float(x.max()), 300)
		with np.errstate(all="ignore"):
			curve_y = best["predict"](best["values"], curve_x)
		results.append({
			"name": dataset["name"], "x": x, "y": y,
			"x_label": dataset.get("x_label", "X"),
			"y_label": dataset.get("y_label", "Y"),
			"n": int(y.size), "dropped": dropped, "fits": fits,
			"curve_x": curve_x, "curve_y": curve_y,
		})
	if not results:
		raise ValueError("No dataset could be fitted.\n" + "\n".join(notes))
	return results, notes


def parse_pasted_xy(text):
	rows = []
	for line in text.splitlines():
		parts = [part for part in re.split(r"[,;\t ]+", line.strip()) if part]
		if len(parts) < 2:
			continue
		try:
			rows.append((float(parts[0]), float(parts[1])))
		except ValueError:
			continue
	return rows


def collect_regression_datasets(paths, pasted_text, ranges=None):
	datasets = []
	notes = []
	ranges = ranges or {}

	def add_group(group, prefix, path):
		for series_name, x, y, _ in group["series"]:
			datasets.append({
				"name": f"{prefix} | {series_name}",
				"x": np.asarray(x, dtype=float),
				"y": np.asarray(y, dtype=float),
				"x_label": group.get("x_label", "X"),
				"y_label": group.get("y_label", "Y"),
				"path": path,
			})

	for path in paths:
		path = Path(path)
		try:
			if path.suffix.casefold() in REGRESSION_EXCEL_SUFFIXES:
				for sheet in get_excel_sheet_names(path):
					try:
						group = load_excel_plot_group(
							path, sheet, "X", selection=ranges.get((path, sheet)),
						)
					except Exception as error:
						notes.append(f"{path.name} / {sheet}: {error}")
						continue
					add_group(group, f"{path.stem} / {sheet}", path)
			else:
				add_group(load_easy_plot_file_group(path, "X"), path.stem, path)
		except Exception as error:
			notes.append(f"{path.name}: {error}")

	if pasted_text.strip():
		rows = parse_pasted_xy(pasted_text)
		if rows:
			datasets.append({
				"name": "Pasted data",
				"x": np.array([row[0] for row in rows], dtype=float),
				"y": np.array([row[1] for row in rows], dtype=float),
				"x_label": "X", "y_label": "Y", "path": None,
			})
		else:
			notes.append("Pasted text had no numeric x,y rows.")
	return datasets, notes


def regression_output_folder(datasets):
	first_path = next((item["path"] for item in datasets if item.get("path")), None)
	folder = Path(first_path).parent if first_path else Path(__file__).resolve().parent
	output_folder = folder / "Output"
	output_folder.mkdir(parents=True, exist_ok=True)
	return output_folder


def _format_stat(value):
	return f"{value:.6g}" if np.isfinite(value) else "n/a"


def format_regression_parameters(fit):
	parts = []
	for name, value, error in zip(fit["names"], fit["values"], fit["errors"]):
		text = f"{name}={value:.6g}"
		if np.isfinite(error):
			text += f" +/- {error:.3g}"
		parts.append(text)
	return "; ".join(parts) if parts else "none"


def _csv_value(value):
	return f"{float(value):.10g}" if np.isfinite(value) else ""


def write_regression_csv(base, results):
	summary_path = base.with_name(base.name + "_summary.csv")
	rows = []
	for item in results:
		for fit in item["fits"]:
			rows.append([
				item["name"], fit["rank"], fit["label"], fit["equation"],
				format_regression_parameters(fit), fit["n"], fit["k"],
				_csv_value(fit["r2"]), _csv_value(fit["adj_r2"]),
				_csv_value(fit["rmse"]), _csv_value(fit["aic"]),
				_csv_value(fit["aicc"]),
			])
	write_rows_csv(
		summary_path,
		[
			"Dataset", "Rank", "Model", "Equation", "Parameters", "Points",
			"Parameter count", "R2", "Adjusted R2", "RMSE", "AIC", "AICc",
		],
		rows,
	)
	data_path = base.with_name(base.name + "_data.csv")
	write_wide_csv(data_path, [
		column for item in results for column in (
			(f"{item['name']} | {item['x_label']}", np.asarray(item["x"], dtype=float)),
			(f"{item['name']} | {item['y_label']}", np.asarray(item["y"], dtype=float)),
		)
	])
	curve_path = base.with_name(base.name + "_best_fit_curves.csv")
	write_wide_csv(curve_path, [
		column for item in results for column in (
			(f"{item['name']} best fit | {item['x_label']}",
			 np.asarray(item["curve_x"], dtype=float)),
			(f"{item['name']} best fit | {item['y_label']}",
			 np.asarray(item["curve_y"], dtype=float)),
		)
	])
	return [summary_path, data_path, curve_path]


def build_regression_report(results, notes):
	from datetime import datetime

	lines = [
		"Equation regression report",
		f"Created: {datetime.now():%Y-%m-%d %H:%M:%S}",
		"Ranking: lower AIC is better (AIC = n*ln(RSS/n) + 2k).",
		"",
	]
	for item in results:
		lines.append(f"Dataset: {item['name']}")
		lines.append(
			f"  Points used: {item['n']}; points left out by domain: {item['dropped']}"
		)
		for fit in item["fits"]:
			lines.append(f"  {fit['rank']}. {fit['label']}")
			lines.append(f"     {fit['equation']}")
			lines.append(f"     Parameters: {format_regression_parameters(fit)}")
			lines.append(
				f"     R2={_format_stat(fit['r2'])}  Adj R2={_format_stat(fit['adj_r2'])}"
				f"  RMSE={_format_stat(fit['rmse'])}  AIC={_format_stat(fit['aic'])}"
				f"  AICc={_format_stat(fit['aicc'])}"
			)
		lines.append("")
	if notes:
		lines.append("Notes:")
		lines.extend(f"  - {note}" for note in notes)
	return "\n".join(lines) + "\n"


def build_regression_figure(results):
	count = len(results)
	columns = 1 if count == 1 else 2
	rows = -(-count // columns)
	figure = Figure(figsize=(7.5 * columns, 4.8 * rows), dpi=100)
	for index, item in enumerate(results, start=1):
		axis = figure.add_subplot(rows, columns, index)
		axis.scatter(item["x"], item["y"], s=16, color="#1f4e79", label="Data", zorder=3)
		best = item["fits"][0]
		axis.plot(
			item["curve_x"], item["curve_y"], color="#c00000", linewidth=1.6,
			label=f"Best: {best['label']}",
		)
		summary = (
			textwrap.fill(best["equation"], width=70)
			+ f"\nR2 = {_format_stat(best['r2'])}, AIC = {_format_stat(best['aic'])}"
		)
		axis.text(
			0.02, 0.98, summary, transform=axis.transAxes, va="top", fontsize=7,
			bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
		)
		axis.set_title(item["name"], fontsize=10)
		axis.set_xlabel(item["x_label"])
		axis.set_ylabel(item["y_label"])
		axis.grid(True, alpha=0.3)
		axis.legend(fontsize=7, loc="lower right")
	figure.tight_layout()
	return figure


def parse_typed_equation(text):
	expression = text.strip()
	left, separator, right = expression.partition("=")
	if separator and left.strip().lower() == "y":
		expression = right
	spec = parse_custom_formula(expression)
	if spec["params"]:
		raise ValueError(
			"A typed equation can only use numbers, x and constants. Replace these "
			f"names with values: {', '.join(spec['params'])}."
		)
	return spec


def build_typed_equation_figure(datasets, spec, x_range):
	count = len(datasets)
	columns = 1 if count == 1 else 2
	rows = -(-count // columns)
	figure = Figure(figsize=(7.5 * columns, 4.8 * rows), dpi=100)
	x_low, x_high = x_range
	for index, item in enumerate(datasets, start=1):
		x = np.asarray(item["x"], dtype=float)
		y = np.asarray(item["y"], dtype=float)
		low = x_low if x_low is not None else float(np.nanmin(x))
		high = x_high if x_high is not None else float(np.nanmax(x))
		curve_x = np.linspace(low, high, 400)
		with np.errstate(all="ignore"):
			curve_y = _custom_predict(spec, (), curve_x)
			data_fit = _custom_predict(spec, (), x)
		valid = np.isfinite(data_fit) & np.isfinite(y)
		summary = textwrap.fill(f"y = {spec['expression']}", width=70)
		if np.any(valid):
			residual = data_fit[valid] - y[valid]
			ss_total = float(np.sum((y[valid] - np.mean(y[valid])) ** 2))
			r2 = 1 - float(residual @ residual) / ss_total if ss_total > 0 else float("nan")
			rmse = float(np.sqrt(np.mean(residual ** 2)))
			summary += (
				f"\nR2 = {_format_stat(r2)}, RMSE = {_format_stat(rmse)}"
				f" over {int(np.count_nonzero(valid))} points"
			)
		axis = figure.add_subplot(rows, columns, index)
		axis.scatter(x, y, s=16, color="#1f4e79", label="Data", zorder=3)
		axis.plot(
			curve_x, curve_y, color="#c00000", linewidth=1.6,
			label=f"Typed: y = {spec['expression']}",
		)
		axis.text(
			0.02, 0.98, summary, transform=axis.transAxes, va="top", fontsize=7,
			bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
		)
		axis.set_title(item["name"], fontsize=10)
		axis.set_xlabel(item["x_label"])
		axis.set_ylabel(item["y_label"])
		axis.grid(True, alpha=0.3)
		axis.legend(fontsize=7, loc="lower right")
	figure.tight_layout()
	return figure


def default_regression_settings():
	return {
		"base_keys": [key for key, _ in REGRESSION_BASE_MODELS],
		"degree": 2,
		"auto": False,
		"custom_text": "",
		"typed_text": "",
		"scope": "each",
		"save_figure": True,
		"save_csv": True,
		"save_text": True,
		"files": [],
	}


def regression_settings_path():
	return folder_settings_path().with_name("regression_settings.json")


def load_regression_settings():
	settings = default_regression_settings()
	try:
		saved = json.loads(regression_settings_path().read_text(encoding="utf-8"))
	except (OSError, ValueError):
		return settings
	if not isinstance(saved, dict):
		return settings
	valid_keys = {key for key, _ in REGRESSION_BASE_MODELS}
	if isinstance(saved.get("base_keys"), list):
		settings["base_keys"] = [key for key in saved["base_keys"] if key in valid_keys]
	if type(saved.get("degree")) is int and 1 <= saved["degree"] <= 4:
		settings["degree"] = saved["degree"]
	for key in ("auto", "save_figure", "save_csv", "save_text"):
		if type(saved.get(key)) is bool:
			settings[key] = saved[key]
	if isinstance(saved.get("custom_text"), str):
		settings["custom_text"] = saved["custom_text"]
	if isinstance(saved.get("typed_text"), str):
		settings["typed_text"] = saved["typed_text"]
	if saved.get("scope") in ("each", "combined"):
		settings["scope"] = saved["scope"]
	if isinstance(saved.get("files"), list):
		settings["files"] = [
			item for item in saved["files"]
			if isinstance(item, str) and Path(item).is_file()
		]
	return settings


def save_regression_settings(settings):
	path = regression_settings_path()
	path.parent.mkdir(parents=True, exist_ok=True)
	path.write_text(json.dumps(settings, indent=2), encoding="utf-8")


def run_equation_regression_gui():
	import tkinter as tk
	from datetime import datetime
	from tkinter import filedialog, messagebox, ttk

	root = tk.Tk()
	root.title("Equation Regression")
	root.geometry("980x780")
	root.minsize(940, 740)
	apply_professional_theme(root)
	saved = load_regression_settings()
	state = {"files": saved["files"], "return_to_launcher": False, "ranges": {}}

	container = ttk.Frame(root, padding=16)
	container.pack(fill="both", expand=True)
	ttk.Label(
		container,
		text="Fit equations to data and rank them by AIC",
		font=("", 14, "bold"),
	).pack(anchor="w", pady=(0, 8))

	source = ttk.LabelFrame(container, text="1. Data", padding=10)
	source.pack(fill="x", pady=(0, 8))
	file_row = ttk.Frame(source)
	file_row.pack(fill="x")
	file_list = tk.Listbox(file_row, height=4, selectmode="extended")
	file_list.pack(side="left", fill="x", expand=True)
	file_buttons = ttk.Frame(file_row)
	file_buttons.pack(side="right", padx=(10, 0))
	ttk.Label(
		source,
		text=(
			"Excel (.xlsx/.xlsm), CSV and NPZ files are read. Or paste numbers "
			"below: one x,y pair per row, separated by comma, space or tab. "
			"Header lines are skipped."
		),
		wraplength=900,
		justify="left",
	).pack(anchor="w", pady=(8, 4))
	paste_box = tk.Text(source, height=5, wrap="none")
	paste_box.pack(fill="x")
	range_var = tk.StringVar(master=root, value="No cell ranges set: automatic detection.")
	ttk.Label(source, textvariable=range_var).pack(anchor="w", pady=(6, 0))

	def refresh_file_list():
		file_list.delete(0, "end")
		for path in state["files"]:
			file_list.insert("end", path)

	def add_files():
		try:
			initial = load_last_folder()
		except (OSError, ValueError):
			initial = None
		if initial is None or not initial.is_dir():
			initial = Path.cwd()
		selected = filedialog.askopenfilenames(
			parent=root,
			title="Select data files",
			initialdir=str(initial),
			filetypes=(
				("Data files", "*.xlsx *.xlsm *.csv *.npz"),
				("All files", "*.*"),
			),
		)
		if not selected:
			return
		for path in selected:
			if path not in state["files"]:
				state["files"].append(path)
		refresh_file_list()
		try:
			save_last_folder(Path(selected[0]).parent)
		except OSError:
			pass

	def remove_selected():
		for index in reversed(file_list.curselection()):
			del state["files"][index]
		refresh_file_list()

	def clear_files():
		state["files"].clear()
		refresh_file_list()

	def refresh_range_label():
		count = len(state["ranges"])
		range_var.set(
			f"{count} sheet range(s) set; other sheets use automatic detection."
			if count else "No cell ranges set: automatic detection."
		)

	def select_ranges():
		selected_indexes = file_list.curselection()
		if selected_indexes:
			paths = [Path(state["files"][index]) for index in selected_indexes]
		else:
			paths = [Path(path) for path in state["files"]]
		paths = [path for path in paths if path.suffix.casefold() in REGRESSION_EXCEL_SUFFIXES]
		if not paths:
			messagebox.showinfo(
				"No Excel files",
				"Select Excel (.xlsx/.xlsm) files in the list to choose cell ranges from.",
				parent=root,
			)
			return
		for path in paths:
			try:
				sheets = get_excel_sheet_names(path)
			except Exception as error:
				messagebox.showerror("Could not read workbook", f"{path.name}: {error}", parent=root)
				continue
			for sheet in sheets:
				key = (path, sheet)
				chosen = pick_sheet_range(root, path, sheet, state["ranges"].get(key))
				if chosen is None:
					state["ranges"].pop(key, None)
				else:
					state["ranges"][key] = chosen
		refresh_range_label()

	def clear_ranges():
		state["ranges"].clear()
		refresh_range_label()

	models = ttk.LabelFrame(container, text="2. Equation types", padding=10)
	models.pack(fill="x", pady=(0, 8))
	base_grid = ttk.Frame(models)
	base_grid.pack(fill="x")
	base_vars = {}
	for index, (key, label) in enumerate(REGRESSION_BASE_MODELS):
		base_vars[key] = tk.BooleanVar(master=root, value=key in saved["base_keys"])
		ttk.Checkbutton(base_grid, text=label, variable=base_vars[key]).grid(
			row=index // 2, column=index % 2, sticky="w", padx=(0, 30), pady=2,
		)
	degree_row = ttk.Frame(models)
	degree_row.pack(fill="x", pady=(6, 0))
	ttk.Label(degree_row, text="Polynomial degree (1-4):").pack(side="left")
	degree_var = tk.StringVar(master=root, value=str(saved["degree"]))
	ttk.Spinbox(
		degree_row, from_=1, to=4, width=4, textvariable=degree_var, state="readonly",
	).pack(side="left", padx=(8, 0))
	auto_var = tk.BooleanVar(master=root, value=saved["auto"])
	ttk.Checkbutton(
		models,
		text="Auto-search extra equation forms (10 more families, ranked together)",
		variable=auto_var,
	).pack(anchor="w", pady=(6, 0))
	custom_row = ttk.Frame(models)
	custom_row.pack(fill="x", pady=(6, 0))
	ttk.Label(custom_row, text="Custom formula in x (optional):").pack(side="left")
	custom_var = tk.StringVar(master=root, value=saved["custom_text"])
	ttk.Entry(custom_row, textvariable=custom_var).pack(
		side="left", fill="x", expand=True, padx=(8, 0)
	)
	ttk.Label(
		models,
		text=(
			"Operators + - * / ^; functions sin, cos, tan, exp, log (or ln), log10, "
			"sqrt, abs, tanh, arctan; constants pi, e. Any other name is a fitted "
			"parameter, e.g. a*exp(-b*x)+c."
		),
		wraplength=900,
		justify="left",
	).pack(anchor="w", pady=(4, 0))

	typed_row = ttk.Frame(models)
	typed_row.pack(fill="x", pady=(8, 0))
	ttk.Label(typed_row, text="Typed equation y = :").pack(side="left")
	typed_var = tk.StringVar(master=root, value=saved["typed_text"])
	ttk.Entry(typed_row, textvariable=typed_var).pack(
		side="left", fill="x", expand=True, padx=(8, 8)
	)
	ttk.Label(typed_row, text="x from").pack(side="left")
	x_from_var = tk.StringVar(master=root)
	ttk.Entry(typed_row, textvariable=x_from_var, width=8).pack(side="left", padx=(4, 8))
	ttk.Label(typed_row, text="x to").pack(side="left")
	x_to_var = tk.StringVar(master=root)
	ttk.Entry(typed_row, textvariable=x_to_var, width=8).pack(side="left", padx=(4, 8))
	ttk.Button(typed_row, text="Plot typed equation", command=lambda: plot_typed_equation()).pack(side="left")
	ttk.Label(
		models,
		text=(
			"Typed equation uses numbers only (e.g. 2.5*exp(-0.3*x)+1). Leave x from / x to "
			"blank to use the data range. It is drawn over each dataset in a new figure."
		),
		wraplength=900,
		justify="left",
	).pack(anchor="w", pady=(4, 0))

	options_frame = ttk.LabelFrame(container, text="3. Fit scope and outputs", padding=10)
	options_frame.pack(fill="x", pady=(0, 8))
	scope_var = tk.StringVar(master=root, value=saved["scope"])
	ttk.Radiobutton(
		options_frame, text="Each data pair separately", variable=scope_var, value="each",
	).pack(side="left", padx=(0, 24))
	ttk.Radiobutton(
		options_frame, text="All data combined", variable=scope_var, value="combined",
	).pack(side="left", padx=(0, 40))
	fig_var = tk.BooleanVar(master=root, value=saved["save_figure"])
	csv_var = tk.BooleanVar(master=root, value=saved["save_csv"])
	text_var = tk.BooleanVar(master=root, value=saved["save_text"])
	ttk.Checkbutton(options_frame, text="Figure (.png)", variable=fig_var).pack(side="left", padx=(0, 16))
	ttk.Checkbutton(options_frame, text="CSV (.csv)", variable=csv_var).pack(side="left", padx=(0, 16))
	ttk.Checkbutton(options_frame, text="Text report (.txt)", variable=text_var).pack(side="left")

	status_var = tk.StringVar(master=root, value="Add data, choose equation types, then run.")

	def run_fit():
		save_current_settings()
		try:
			degree = int(degree_var.get())
		except ValueError:
			degree = 0
		if not 1 <= degree <= 4:
			messagebox.showerror("Invalid degree", "Polynomial degree must be 1 to 4.", parent=root)
			return
		pasted = paste_box.get("1.0", "end")
		datasets, notes = collect_regression_datasets(
			[Path(path) for path in state["files"]], pasted, state["ranges"],
		)
		if not datasets:
			messagebox.showwarning(
				"No data", "Add data files or paste x,y numbers first.\n\n" + "\n".join(notes),
				parent=root,
			)
			return
		options = {
			"base_keys": [key for key, _ in REGRESSION_BASE_MODELS if base_vars[key].get()],
			"degree": degree,
			"auto": bool(auto_var.get()),
			"custom_text": custom_var.get(),
			"scope": scope_var.get(),
		}
		try:
			results, fit_notes = run_equation_regression(datasets, options)
		except ValueError as error:
			messagebox.showerror("Could not run regression", str(error), parent=root)
			return
		notes = notes + fit_notes

		folder = regression_output_folder(datasets)
		stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
		base = folder / f"Equation_regression_{stamp}"
		figure_path = base.with_suffix(".png")
		figure = build_regression_figure(results)
		saved_names = []
		try:
			if fig_var.get():
				figure.savefig(figure_path, dpi=PLOT_EXPORT_DPI)
				saved_names.append(figure_path.name)
			if csv_var.get():
				for csv_path in write_regression_csv(base, results):
					saved_names.append(csv_path.name)
			if text_var.get():
				base.with_suffix(".txt").write_text(
					build_regression_report(results, notes), encoding="utf-8"
				)
				saved_names.append(base.with_suffix(".txt").name)
		except OSError as error:
			messagebox.showerror("Could not save output", str(error), parent=root)

		tree.delete(*tree.get_children())
		for item in results:
			for fit in item["fits"]:
				tree.insert("", "end", values=(
					item["name"], fit["rank"], fit["label"], fit["equation"],
					_format_stat(fit["r2"]), _format_stat(fit["aic"]),
				))
		status_var.set(
			f"Fitted {len(results)} dataset(s). Saved {', '.join(saved_names) or 'nothing'} "
			f"in {folder}"
		)

		window = tk.Toplevel(root)
		window.title("Equation regression figure")
		window.geometry("1000x700")
		add_interactive_figure(window, figure, figure_path)
		if notes:
			messagebox.showwarning("Notes", "\n\n".join(notes), parent=root)

	def plot_typed_equation():
		try:
			spec = parse_typed_equation(typed_var.get())
		except ValueError as error:
			messagebox.showerror("Typed equation", str(error), parent=root)
			return
		x_range = []
		for label, var in (("x from", x_from_var), ("x to", x_to_var)):
			text = var.get().strip()
			try:
				x_range.append(float(text) if text else None)
			except ValueError:
				messagebox.showerror("Typed equation", f"{label} must be a number or blank.", parent=root)
				return
		if None not in x_range and x_range[0] >= x_range[1]:
			messagebox.showerror("Typed equation", "x from must be smaller than x to.", parent=root)
			return
		datasets, notes = collect_regression_datasets(
			[Path(path) for path in state["files"]], paste_box.get("1.0", "end"), state["ranges"],
		)
		if not datasets:
			messagebox.showwarning(
				"No data", "Add data files or paste x,y numbers first.\n\n" + "\n".join(notes),
				parent=root,
			)
			return
		figure = build_typed_equation_figure(datasets, spec, tuple(x_range))
		figure_path = regression_output_folder(datasets) / (
			f"Typed_equation_{datetime.now():%Y%m%d_%H%M%S}.png"
		)
		window = tk.Toplevel(root)
		window.title("Typed equation overlay")
		window.geometry("1000x700")
		add_interactive_figure(window, figure, figure_path)
		if notes:
			messagebox.showwarning("Notes", "\n\n".join(notes), parent=root)

	def current_regression_settings():
		try:
			degree = int(degree_var.get())
		except ValueError:
			degree = saved["degree"]
		return {
			"base_keys": [key for key, _ in REGRESSION_BASE_MODELS if base_vars[key].get()],
			"degree": degree if 1 <= degree <= 4 else saved["degree"],
			"auto": bool(auto_var.get()),
			"custom_text": custom_var.get(),
			"typed_text": typed_var.get(),
			"scope": scope_var.get(),
			"save_figure": bool(fig_var.get()),
			"save_csv": bool(csv_var.get()),
			"save_text": bool(text_var.get()),
			"files": list(state["files"]),
		}

	def save_current_settings():
		try:
			save_regression_settings(current_regression_settings())
		except (OSError, ValueError):
			pass

	def go_home():
		save_current_settings()
		state["return_to_launcher"] = True
		root.destroy()

	def close_window():
		save_current_settings()
		root.destroy()

	root.protocol("WM_DELETE_WINDOW", close_window)

	file_buttons_list = [
		("Add files", add_files),
		("Remove selected", remove_selected),
		("Clear", clear_files),
		("Select cell ranges...", select_ranges),
		("Clear ranges", clear_ranges),
	]
	for label, command in file_buttons_list:
		ttk.Button(file_buttons, text=label, command=command).pack(fill="x", pady=(0, 4))

	action = ttk.Frame(container)
	action.pack(fill="x", pady=(0, 8))
	ttk.Button(action, text="Run regression", command=run_fit).pack(side="left", ipady=4)
	ttk.Label(action, textvariable=status_var).pack(side="left", padx=12)
	ttk.Button(action, text="Home", command=go_home).pack(side="right")
	ttk.Button(
		action, text="Help",
		command=lambda: show_help_window(root, "regression"),
	).pack(side="right", padx=(0, 8))

	results_frame = ttk.LabelFrame(
		container, text="Results (best first within each dataset)", padding=8
	)
	results_frame.pack(fill="both", expand=True)
	columns = ("dataset", "rank", "model", "equation", "r2", "aic")
	tree = ttk.Treeview(results_frame, columns=columns, show="headings", height=12)
	widths = {"dataset": 220, "rank": 50, "model": 260, "equation": 380, "r2": 80, "aic": 90}
	for column in columns:
		tree.heading(column, text={"r2": "R2", "aic": "AIC"}.get(column, column.title()))
		tree.column(column, width=widths[column], stretch=column == "equation")
	scrollbar = ttk.Scrollbar(results_frame, orient="vertical", command=tree.yview)
	tree.configure(yscrollcommand=scrollbar.set)
	tree.pack(side="left", fill="both", expand=True)
	scrollbar.pack(side="right", fill="y")

	root.mainloop()
	return "home" if state["return_to_launcher"] else 0


def run_launcher():
	import tkinter as tk
	from tkinter import ttk

	root = tk.Tk()
	root.title("Plotting Tools")
	root.geometry("430x360")
	root.resizable(False, False)
	apply_professional_theme(root)
	selected_mode = {"value": None}

	container = ttk.Frame(root, padding=24)
	container.pack(fill="both", expand=True)
	ttk.Label(
		container,
		text="Choose a plotting tool",
		font=("", 15, "bold"),
	).pack(pady=(4, 18))
	buttons = ttk.Frame(container)
	buttons.pack(fill="x")

	def launch(mode):
		selected_mode["value"] = mode
		root.destroy()

	ttk.Button(
		buttons,
		text="Plot Digitizer",
		command=lambda: launch("digitizer"),
	).pack(fill="x", pady=(0, 10), ipady=7)
	ttk.Button(
		buttons,
		text="Easy Plot",
		command=lambda: launch("easy_plot"),
	).pack(fill="x", pady=(0, 10), ipady=7)
	ttk.Button(
		buttons,
		text="Equation Regression",
		command=lambda: launch("equation_regression"),
	).pack(fill="x", ipady=7)
	footer = ttk.Frame(container)
	footer.pack(fill="x", side="bottom", pady=(12, 0))
	dark_var = tk.BooleanVar(value=dark_mode_enabled())

	def toggle_dark_mode():
		save_dark_mode(dark_var.get())
		apply_professional_theme(root, dark=dark_var.get())

	ttk.Checkbutton(
		footer,
		text="Dark mode",
		variable=dark_var,
		command=toggle_dark_mode,
	).pack(side="left")
	ttk.Button(
		footer,
		text="Help",
		command=lambda: show_help_window(root, "overview"),
	).pack(side="right")
	root.mainloop()
	return selected_mode["value"]


def pick_sheet_range(parent, path, sheet_name, initial=None):
	import tkinter as tk
	from tkinter import messagebox, ttk
	from openpyxl.utils import get_column_letter

	try:
		rows = read_excel_sheet_rows(
			path, sheet_name, MANUAL_PREVIEW_MAX_ROWS, MANUAL_PREVIEW_MAX_COLUMNS
		)
	except (BadZipFile, OSError, RuntimeError, ValueError) as error:
		messagebox.showerror("Could not read worksheet", str(error), parent=parent)
		return initial

	row_count = len(rows)
	column_count = max((len(row) for row in rows), default=0)
	if column_count == 0:
		messagebox.showwarning(
			"Empty worksheet", "This worksheet has no data to select.", parent=parent
		)
		return initial

	cell_width, cell_height = 96, 22
	header_width, header_height = 52, 22
	result = {"done": False, "value": None}
	previous = initial
	initial_x = None
	if isinstance(initial, dict):
		initial_x, initial = initial["x"], initial["y"]
	start = None if initial is None else ([initial] if isinstance(initial, tuple) else list(initial)) or None
	selection = {"value": start, "x": initial_x}
	# "y" is the default, so paired data needs no mode buttons.
	mode = {"role": "y"}
	drag = {"anchor": None, "column_anchor": None, "cell_anchor": None, "base": []}

	dialog = tk.Toplevel(parent)
	dialog.title(f"Select data - {path.name} / {sheet_name}")
	dialog.transient(parent)
	dialog.geometry("900x620")
	frame = ttk.Frame(dialog, padding=8)
	frame.pack(fill="both", expand=True)
	ttk.Label(
		frame,
		text="Drag over cells to select a block, or click one cell and Shift+click another to "
		"select everything between them. Click or drag across column letters to "
		"select whole columns. Hold Ctrl to keep earlier selections and add more; "
		"Ctrl+click a selected area to remove it. "
		"Include the header row above the data so series get names. "
		f"Preview shows up to {MANUAL_PREVIEW_MAX_ROWS} rows.",
		wraplength=860,
	).pack(anchor="w", pady=(0, 6))
	view = ttk.Frame(frame)
	view.pack(fill="both", expand=True)
	canvas = tk.Canvas(view, background="white", highlightthickness=0)
	v_scroll = ttk.Scrollbar(view, orient="vertical")
	h_scroll = ttk.Scrollbar(view, orient="horizontal", command=canvas.xview)
	canvas.configure(
		yscrollcommand=lambda *args: (v_scroll.set(*args), redraw()),
		xscrollcommand=lambda *args: (h_scroll.set(*args), redraw()),
	)
	v_scroll.configure(command=canvas.yview)
	canvas.grid(row=0, column=0, sticky="nsew")
	v_scroll.grid(row=0, column=1, sticky="ns")
	h_scroll.grid(row=1, column=0, sticky="ew")
	view.rowconfigure(0, weight=1)
	view.columnconfigure(0, weight=1)
	canvas.configure(scrollregion=(
		0, 0,
		header_width + column_count * cell_width,
		header_height + row_count * cell_height,
	))
	status_var = tk.StringVar()

	def update_status():
		parts = []
		if selection["x"] is not None:
			parts.append(f"X: {describe_excel_range(selection['x'])}")
		if selection["value"] is not None:
			parts.append(f"Y: {describe_excel_range(selection['value'])}")
		mode_text = "X values" if mode["role"] == "x" else "Y values"
		status_var.set(
			f"Mode: {mode_text}. "
			+ (", ".join(parts) if parts else "No range selected: automatic detection will be used.")
		)

	def in_area(area, row_index, column_index):
		first_row, last_row, first_column, last_column = area
		return (
			first_column <= column_index <= last_column
			and first_row <= row_index
			and (last_row is None or row_index <= last_row)
		)

	def is_selected(row_index, column_index):
		return any(
			in_area(area, row_index, column_index)
			for area in selection["value"] or []
		)

	def is_x_selected(row_index, column_index):
		return selection["x"] is not None and in_area(selection["x"], row_index, column_index)

	def redraw():
		canvas.delete("all")
		x0 = canvas.canvasx(0)
		y0 = canvas.canvasy(0)
		first_column = max(0, int((x0 - header_width) // cell_width))
		last_column = min(
			column_count - 1,
			int((x0 + canvas.winfo_width() - header_width) // cell_width),
		)
		first_row = max(0, int((y0 - header_height) // cell_height))
		last_row = min(
			row_count - 1,
			int((y0 + canvas.winfo_height() - header_height) // cell_height),
		)
		for row_index in range(first_row, last_row + 1):
			y = header_height + row_index * cell_height
			row = rows[row_index]
			for column_index in range(first_column, last_column + 1):
				x = header_width + column_index * cell_width
				value = row[column_index] if column_index < len(row) else None
				if is_x_selected(row_index, column_index):
					fill = "#FFE699"
				elif is_selected(row_index, column_index):
					fill = "#CCE5FF"
				else:
					fill = "white"
				canvas.create_rectangle(
					x, y, x + cell_width, y + cell_height,
					fill=fill,
					outline="#D0D0D0",
				)
				canvas.create_text(
					x + 4, y + cell_height / 2,
					text=format_preview_value(value), anchor="w",
				)
		for column_index in range(first_column, last_column + 1):
			x = header_width + column_index * cell_width
			canvas.create_rectangle(
				x, y0, x + cell_width, y0 + header_height,
				fill="#EDEDED", outline="#B0B0B0",
			)
			canvas.create_text(
				x + cell_width / 2, y0 + header_height / 2,
				text=get_column_letter(column_index + 1),
			)
		for row_index in range(first_row, last_row + 1):
			y = header_height + row_index * cell_height
			canvas.create_rectangle(
				x0, y, x0 + header_width, y + cell_height,
				fill="#EDEDED", outline="#B0B0B0",
			)
			canvas.create_text(
				x0 + header_width - 4, y + cell_height / 2,
				text=str(row_index + 1), anchor="e",
			)
		canvas.create_rectangle(
			x0, y0, x0 + header_width, y0 + header_height,
			fill="#DDDDDD", outline="#B0B0B0",
		)

	def cell_at(event):
		x = canvas.canvasx(event.x)
		y = canvas.canvasy(event.y)
		column_index = int((x - header_width) // cell_width)
		row_index = int((y - header_height) // cell_height)
		return (
			min(max(row_index, 0), row_count - 1),
			min(max(column_index, 0), column_count - 1),
		)

	def find_area(row_index, column_index, whole_column=False):
		areas = selection["value"] or []
		for index in range(len(areas) - 1, -1, -1):
			first_row, last_row, first_column, last_column = areas[index]
			if whole_column and last_row is not None:
				continue
			if (
				first_column <= column_index <= last_column
				and first_row <= row_index
				and (last_row is None or row_index <= last_row)
			):
				return index
		return None

	def deselect_area(index):
		areas = list(selection["value"])
		del areas[index]
		selection["value"] = areas or None
		drag["anchor"] = None
		drag["column_anchor"] = None
		update_status()
		redraw()

	def set_gesture(rectangle):
		if mode["role"] == "x":
			selection["x"] = rectangle
		else:
			selection["value"] = [*drag["base"], rectangle]
		update_status()
		redraw()

	def on_press(event):
		if event.x < header_width:
			return
		# Tk state bits: 0x0001 Shift, 0x0004 Control. Ctrl only applies to Y selections.
		ctrl_held = bool(event.state & 0x0004) and mode["role"] == "y"
		shift_held = bool(event.state & 0x0001)
		if ctrl_held and selection["value"]:
			if event.y < header_height:
				_, column_index = cell_at(event)
				index = find_area(0, column_index, whole_column=True)
			else:
				row_index, column_index = cell_at(event)
				index = find_area(row_index, column_index)
			if index is not None:
				deselect_area(index)
				return
		drag["base"] = list(selection["value"] or []) if ctrl_held else []
		if event.y < header_height:
			_, column_index = cell_at(event)
			drag["anchor"] = None
			drag["column_anchor"] = column_index
			set_gesture((0, None, column_index, column_index))
		elif event.x >= header_width:
			anchor = cell_at(event)
			drag["column_anchor"] = None
			if shift_held and drag["cell_anchor"] is not None:
				base_row, base_column = drag["cell_anchor"]
				drag["anchor"] = None
				set_gesture((
					min(base_row, anchor[0]), max(base_row, anchor[0]),
					min(base_column, anchor[1]), max(base_column, anchor[1]),
				))
			else:
				drag["anchor"] = anchor
				drag["cell_anchor"] = anchor
				set_gesture((anchor[0], anchor[0], anchor[1], anchor[1]))

	def on_drag(event):
		if drag.get("column_anchor") is not None:
			_, column_index = cell_at(event)
			anchor_column = drag["column_anchor"]
			set_gesture((
				0, None,
				min(anchor_column, column_index), max(anchor_column, column_index),
			))
			return
		if drag["anchor"] is None:
			return
		row_index, column_index = cell_at(event)
		anchor_row, anchor_column = drag["anchor"]
		set_gesture((
			min(anchor_row, row_index), max(anchor_row, row_index),
			min(anchor_column, column_index), max(anchor_column, column_index),
		))

	def on_release(_event):
		drag["anchor"] = None
		drag["column_anchor"] = None
		drag["base"] = []

	def on_mousewheel(event):
		canvas.yview_scroll(int(-event.delta / 120), "units")

	canvas.bind("<Configure>", lambda _event: redraw())
	canvas.bind("<ButtonPress-1>", on_press)
	canvas.bind("<B1-Motion>", on_drag)
	canvas.bind("<ButtonRelease-1>", on_release)
	canvas.bind("<MouseWheel>", on_mousewheel)

	def use_range():
		x_area = selection["x"]
		y_areas = selection["value"]
		if x_area is not None and not y_areas:
			messagebox.showwarning(
				"Select Y values",
				"Select the Y columns as well as the X column.",
				parent=dialog,
			)
			return
		result["done"] = True
		result["value"] = y_areas if x_area is None else {"x": x_area, "y": y_areas}
		dialog.destroy()

	def clear_range():
		selection["value"] = None
		selection["x"] = None
		update_status()
		redraw()

	def set_role(role):
		mode["role"] = role
		update_status()

	mode_row = ttk.Frame(frame)
	mode_row.pack(fill="x", pady=(8, 0))
	ttk.Button(mode_row, text="Select X values", command=lambda: set_role("x")).pack(side="left")
	ttk.Button(mode_row, text="Select Y values", command=lambda: set_role("y")).pack(
		side="left", padx=(8, 0)
	)
	ttk.Label(
		mode_row,
		text="For one X column and several Y columns, select X then Y. "
		"Paired X/Y data needs no buttons.",
	).pack(side="left", padx=(8, 0))
	button_row = ttk.Frame(frame)
	button_row.pack(fill="x", pady=(8, 0))
	ttk.Label(button_row, textvariable=status_var).pack(side="left")
	ttk.Button(button_row, text="Cancel", command=dialog.destroy).pack(side="right")
	ttk.Button(button_row, text="Use this range", command=use_range).pack(
		side="right", padx=(0, 8)
	)
	ttk.Button(button_row, text="Clear (auto-detect)", command=clear_range).pack(
		side="right", padx=(0, 8)
	)
	update_status()
	dialog.protocol("WM_DELETE_WINDOW", dialog.destroy)
	dialog.grab_set()
	parent.wait_window(dialog)
	# Cancel keeps the sheet's previous range; "Use this range" replaces it.
	return result["value"] if result["done"] else previous


def run_easy_plot_gui():
	import tkinter as tk
	from datetime import datetime
	from tkinter import filedialog, messagebox, ttk

	plt.switch_backend("Agg")
	root = tk.Tk()
	root.title("Easy Plot")
	root.geometry("900x720")
	root.minsize(860, 660)
	apply_professional_theme(root)
	plot_styles = load_gui_plot_styles(root)
	axis_settings = load_gui_axis_settings(root)
	plot_detail_settings = load_gui_plot_detail_settings(root)

	container = ttk.Frame(root, padding=18)
	container.pack(fill="both", expand=True)
	ttk.Label(
		container,
		text="Plot data from Excel, CSV, NPZ, or TXT files",
		font=("", 14, "bold"),
	).pack(anchor="w", pady=(0, 10))
	ttk.Label(
		container,
		text=(
			"Excel sheets are scanned for adjacent numeric X/Y column pairs, or a "
			"single y column plotted against 1, 2, 3, ... "
			"Plot each pair separately or combine the selected sources."
		),
		wraplength=640,
	).pack(anchor="w", pady=(0, 12))
	footer_row = ttk.Frame(container)
	footer_row.pack(fill="x", side="bottom", pady=(12, 0))
	ttk.Label(
		footer_row,
		text="Figures are saved in an Output folder beside the selected file(s).",
		wraplength=640,
	).pack(side="left", anchor="w")
	home_button = ttk.Button(footer_row, text="Home")
	home_button.pack(side="right")
	ttk.Button(
		footer_row, text="Help",
		command=lambda: show_help_window(root, "data"),
	).pack(side="right", padx=(0, 8))

	state = {
		"sources": [],
		"busy": False,
		"graph_windows": {},
		"return_to_launcher": False,
	}
	events = queue.Queue()
	files_var = tk.StringVar(value="No files selected.")
	status_var = tk.StringVar(value="Select one or more files to begin.")
	checkbox_settings = load_gui_checkbox_settings(root)
	easy_plot_settings = checkbox_settings["easy_plot"]
	combine_var = tk.BooleanVar(value=easy_plot_settings["combine"])
	average_line_var = tk.BooleanVar(value=easy_plot_settings["average_line"])
	show_grid_var = tk.BooleanVar(value=easy_plot_settings["show_grid"])
	show_axes_var = tk.BooleanVar(value=easy_plot_settings["show_axes"])
	show_title_var = tk.BooleanVar(value=easy_plot_settings["show_title"])
	show_legend_var = tk.BooleanVar(value=easy_plot_settings["show_legend"])
	graph_vars = {
		key: tk.BooleanVar(value=easy_plot_settings[key])
		for key, _ in EASY_PLOT_GRAPH_TYPES
	}
	checkbox_vars = {
		"combine": combine_var,
		"average_line": average_line_var,
		**graph_vars,
		"show_grid": show_grid_var,
		"show_axes": show_axes_var,
		"show_title": show_title_var,
		"show_legend": show_legend_var,
	}

	def save_checkbox_preferences(*_):
		checkbox_settings["easy_plot"] = {
			key: variable.get() for key, variable in checkbox_vars.items()
		}
		try:
			save_checkbox_settings(checkbox_settings)
		except (OSError, ValueError) as error:
			messagebox.showerror(
				"Could not save checkbox preferences", str(error), parent=root
			)

	for variable in checkbox_vars.values():
		variable.trace_add("write", save_checkbox_preferences)

	file_row = ttk.Frame(container)
	file_row.pack(fill="x", pady=(0, 8))
	ttk.Label(
		file_row,
		textvariable=files_var,
		wraplength=500,
		justify="left",
	).pack(side="left", fill="x", expand=True, padx=(0, 10))
	browse_button = ttk.Button(file_row, text="Select files")
	browse_button.pack(side="right")

	graph_frame = ttk.LabelFrame(container, text="Graphs to create", padding=10)
	graph_frame.pack(fill="x", pady=(0, 8))
	# Tk drops an image once its Python object is garbage collected.
	plot_icons = {
		key: tk.PhotoImage(data=render_easy_plot_icon(key))
		for key, _ in EASY_PLOT_GRAPH_TYPES
	}
	for column, (key, label) in enumerate(EASY_PLOT_GRAPH_TYPES):
		ttk.Button(
			graph_frame,
			image=plot_icons[key],
			command=lambda kind=key: edit_plot_detail_settings(
				root, plot_detail_settings, kind
			),
		).grid(row=0, column=column, sticky="w", padx=(0, 10), pady=(0, 4))
		ttk.Checkbutton(
			graph_frame, text=label, variable=graph_vars[key]
		).grid(row=1, column=column, sticky="w", padx=(0, 10))

	ttk.Checkbutton(
		container,
		text="Combine selected files and sheets on the same figure",
		variable=combine_var,
	).pack(anchor="w", pady=(0, 8))
	ttk.Checkbutton(
		container,
		text="Average line (adds an average series; raw data drawn transparent)",
		variable=average_line_var,
	).pack(anchor="w", pady=(0, 8))
	index_x_row = ttk.Frame(container)
	index_x_row.pack(fill="x", pady=(0, 8))
	ttk.Label(
		index_x_row, text="X-axis title for single-column data:"
	).pack(side="left", padx=(0, 8))
	index_x_var = tk.StringVar(value="Index")
	ttk.Entry(index_x_row, textvariable=index_x_var, width=30).pack(side="left")
	display_options = ttk.Frame(container)
	display_options.pack(fill="x", pady=(0, 8))
	ttk.Checkbutton(
		display_options, text="Show grid", variable=show_grid_var
	).pack(side="left", padx=(0, 12))
	ttk.Checkbutton(
		display_options, text="Show axes (x=0, y=0)", variable=show_axes_var
	).pack(side="left", padx=(0, 12))
	ttk.Checkbutton(
		display_options, text="Show figure title", variable=show_title_var
	).pack(side="left")
	ttk.Checkbutton(
		display_options, text="Show legend", variable=show_legend_var
	).pack(side="left", padx=(12, 0))
	status_label = ttk.Label(
		container, textvariable=status_var, wraplength=640
	)
	status_label.pack(anchor="w", pady=(0, 10))
	action_row = ttk.Frame(container)
	action_row.pack(fill="x")
	ttk.Button(
		action_row, text="Styles...",
		command=lambda: edit_plot_style_presets(root, plot_styles),
	).pack(side="left")
	ttk.Button(
		action_row, text="Adjust axes...",
		command=lambda: edit_axis_options(root, axis_settings, "easy_plot"),
	).pack(side="left", padx=(8, 0))
	close_all_graphs_button = ttk.Button(
		action_row, text="Close all graphs", state="disabled",
	)
	close_all_graphs_button.pack(side="right", padx=(0, 8))
	plot_button = ttk.Button(action_row, text="Plot and save", style="Accent.TButton")
	plot_button.pack(side="right")
	def update_close_all_graphs_button():
		close_all_graphs_button.configure(
			state="normal" if state["graph_windows"] else "disabled"
		)

	def close_all_graphs():
		for close_graph in list(state["graph_windows"].values()):
			close_graph()

	close_all_graphs_button.configure(command=close_all_graphs)


	def choose_sheets(workbooks):
		def sheet_label(path, sheet_name):
			label = f"{path.name}  —  {sheet_name}"
			if (path, sheet_name) in ranges:
				label += f"  [{describe_excel_range(ranges[(path, sheet_name)])}]"
			return label

		ranges = {}
		dialog = tk.Toplevel(root)
		dialog.title("Choose Excel sheets")
		dialog.transient(root)
		dialog.geometry("720x390")
		dialog.minsize(480, 280)
		frame = ttk.Frame(dialog, padding=12)
		frame.pack(fill="both", expand=True)
		ttk.Label(
			frame,
			text="Select the worksheets to include. All are selected at first. "
			"Hold Ctrl and left-click to select multiple sheets; a plain click selects only one. "
			"Select data manually opens each highlighted sheet in turn.",
			wraplength=580,
		).pack(anchor="w", pady=(0, 8))
		list_frame = ttk.Frame(frame)
		list_frame.pack(fill="both", expand=True)
		listbox = tk.Listbox(
			list_frame, selectmode="extended", exportselection=False
		)
		scrollbar = ttk.Scrollbar(
			list_frame, orient="vertical", command=listbox.yview
		)
		listbox.configure(yscrollcommand=scrollbar.set)
		listbox.pack(side="left", fill="both", expand=True)
		scrollbar.pack(side="right", fill="y")
		sheet_items = []
		for path, sheet_names in workbooks:
			for sheet_name in sheet_names:
				sheet_items.append((path, sheet_name))
				listbox.insert("end", sheet_label(path, sheet_name))
		if sheet_items:
			listbox.selection_set(0, "end")

		result = {"value": None}

		def refresh_labels(selected_indices):
			listbox.delete(0, "end")
			for path, sheet_name in sheet_items:
				listbox.insert("end", sheet_label(path, sheet_name))
			for index in selected_indices:
				listbox.selection_set(index)

		def manual_select():
			indices = list(listbox.curselection())
			if not indices:
				messagebox.showinfo(
					"Choose worksheets",
					"Select one or more worksheets, then choose Select data manually.",
					parent=dialog,
				)
				return
			for index in indices:
				path, sheet_name = sheet_items[index]
				chosen = pick_sheet_range(dialog, path, sheet_name, ranges.get((path, sheet_name)))
				if chosen is None:
					ranges.pop((path, sheet_name), None)
				else:
					ranges[(path, sheet_name)] = chosen
			refresh_labels(indices)

		def copy_range(value):
			if isinstance(value, dict):
				return {"x": value["x"], "y": list(value["y"])}
			return list(value)

		def apply_first_range():
			indices = list(listbox.curselection())
			if len(indices) < 2:
				messagebox.showinfo(
					"Select worksheets",
					"Highlight the first worksheet that has a range and the other worksheets "
					"to copy it to, then click Use first range for selected.",
					parent=dialog,
				)
				return
			source = next((index for index in indices if sheet_items[index] in ranges), None)
			if source is None:
				messagebox.showinfo(
					"No range set",
					"Select data manually for a highlighted worksheet first.",
					parent=dialog,
				)
				return
			value = ranges[sheet_items[source]]
			for index in indices:
				if index != source:
					ranges[sheet_items[index]] = copy_range(value)
			refresh_labels(indices)

		def accept_selection():
			indices = listbox.curselection()
			if not indices:
				messagebox.showwarning(
					"No sheets selected",
					"Select at least one worksheet.",
					parent=dialog,
				)
				return
			chosen_items = [sheet_items[index] for index in indices]
			result["value"] = (
				chosen_items,
				{key: value for key, value in ranges.items() if key in chosen_items},
			)
			dialog.destroy()

		button_row = ttk.Frame(frame)
		button_row.pack(fill="x", pady=(10, 0))
		ttk.Button(
			button_row,
			text="Select all",
			command=lambda: listbox.selection_set(0, "end"),
		).pack(side="left")
		ttk.Button(
			button_row,
			text="Select data manually...",
			command=manual_select,
		).pack(side="left", padx=(8, 0))
		ttk.Button(
			button_row,
			text="Use first range for selected",
			command=apply_first_range,
		).pack(side="left", padx=(8, 0))
		ttk.Button(
			button_row, text="Cancel", command=dialog.destroy
		).pack(side="right")
		ttk.Button(
			button_row, text="Use selected sheets", command=accept_selection
		).pack(side="right", padx=(0, 8))
		dialog.protocol("WM_DELETE_WINDOW", dialog.destroy)
		dialog.grab_set()
		root.wait_window(dialog)
		return result["value"]

	def select_files():
		selected = filedialog.askopenfilenames(
			parent=root,
			title="Select Excel, CSV, NPZ, or TXT files",
			filetypes=(
				("Supported data files", "*.xlsx *.xlsm *.csv *.npz *.txt"),
				("All files", "*.*"),
			),
		)
		paths = [Path(filename) for filename in selected]
		if not paths:
			return

		workbooks = []
		for path in paths:
			if path.suffix.casefold() in {".xlsx", ".xlsm", ".txt"}:
				try:
					sheet_names = get_excel_sheet_names(path)
				except (OSError, RuntimeError, ValueError) as error:
					messagebox.showerror(
						"Could not read workbook",
						f"{path}\n\n{error}",
						parent=root,
					)
					return
				workbooks.append((path, sheet_names))
		selected_sheets = []
		sheet_ranges = {}
		if workbooks:
			chosen = choose_sheets(workbooks)
			if chosen is None:
				return
			selected_sheets, sheet_ranges = chosen
		state["sheet_ranges"] = sheet_ranges

		sources = [
			(path, None)
			for path in paths
			if path.suffix.casefold() in {".csv", ".npz"}
		]
		sources.extend(selected_sheets)
		if not sources:
			messagebox.showwarning(
				"No files selected",
				"Select at least one supported file or worksheet.",
				parent=root,
			)
			return

		state["sources"] = sources
		source_labels = [
			(
				f"{path.name} ({sheet_name})"
				+ (
					f" [{describe_excel_range(sheet_ranges[(path, sheet_name)])}]"
					if (path, sheet_name) in sheet_ranges else ""
				)
			) if sheet_name else path.name
			for path, sheet_name in sources
		]
		shown_labels = source_labels[:EASY_PLOT_MAX_LISTED_SOURCES]
		hidden_count = len(source_labels) - len(shown_labels)
		summary = f"{len(sources)} file/sheet source(s): " + "; ".join(shown_labels)
		if hidden_count:
			summary += f"; and {hidden_count} more"
		files_var.set(summary)
		status_var.set("Ready to plot.")

	def show_figure(figure, title, output_path):
		try:
			figure.savefig(output_path, dpi=PLOT_EXPORT_DPI)
		except (OSError, RuntimeError, ValueError) as error:
			plt.close(figure)
			messagebox.showerror(
				"Could not save graph",
				f"Could not save graph to:\n{output_path}\n\n{error}",
				parent=root,
			)
			return False

		window = tk.Toplevel(root)
		window.title(title)
		window.geometry("900x650")
		add_interactive_figure(window, figure, output_path)

		def close_plot():
			state["graph_windows"].pop(window, None)
			plt.close(figure)
			window.destroy()
			update_close_all_graphs_button()

		state["graph_windows"][window] = close_plot
		update_close_all_graphs_button()
		window.protocol("WM_DELETE_WINDOW", close_plot)
		return True

	def create_graphs(
		groups, graph_choices, combine, style_options, overlay_layers=None,
		average=False,
	):
		if overlay_layers is None:
			overlay_layers = [
				choice for choice in graph_choices
				if choice[0] not in ("overlay", "energy")
			]
		if not combine and any(graph_name == "overlay" for graph_name, _ in graph_choices):
			# Overlay puts every selected series on one figure, so it always uses combined output.
			create_graphs(
				groups,
				[choice for choice in graph_choices if choice[0] == "overlay"],
				True, style_options, overlay_layers,
				average=average,
			)
			graph_choices = [choice for choice in graph_choices if choice[0] != "overlay"]
		output_groups = easy_plot_output_groups(groups, combine)
		for plot_groups, output_folder, base_name in output_groups:
			try:
				output_folder.mkdir(parents=True, exist_ok=True)
			except OSError as error:
				messagebox.showerror(
					"Output folder error",
					f"Could not create output folder:\n"
					f"{output_folder}\n\n{error}",
					parent=root,
				)
				continue
			for graph_name, graph_label in graph_choices:
				title_prefix = "Combined" if combine else base_name
				title = f"{title_prefix} {graph_label}"
				try:
					figure = create_easy_plot_figure(
						plot_groups,
						graph_name,
						title,
						style_options,
						axis_settings["easy_plot"],
						plot_detail_settings,
						layers=overlay_layers if graph_name == "overlay" else None,
						average=average,
					)
				except (OSError, RuntimeError, ValueError) as error:
					messagebox.showerror(
						"Could not create graph",
						f"Could not create {graph_label.lower()} graph:\n{error}",
						parent=root,
					)
					continue
				if figure is None:
					continue
				output_path = easy_plot_output_path(
					output_folder, base_name, graph_name, combine
				)
				if show_figure(figure, title, output_path):
					status_var.set(f"Saved {output_path}")
					if graph_name in ("envelope", "fourth_cycle"):
						csv_path = output_path.with_suffix(".csv")
						try:
							write_wide_csv(
								csv_path,
								easy_plot_envelope_csv_columns(
									plot_groups,
									plot_detail_settings[graph_name]["level_tolerance"],
									calculate_fourth_cycle_peaks
									if graph_name == "fourth_cycle"
									else calculate_easy_envelope,
								),
							)
						except (OSError, ValueError) as error:
							messagebox.showerror(
								"Could not save envelope data",
								f"Could not save envelope data to:\n{csv_path}\n\n{error}",
								parent=root,
							)
						else:
							status_var.set(f"Saved {output_path} and {csv_path}")
					elif graph_name == "energy":
						csv_path = output_path.with_suffix(".csv")
						try:
							write_wide_csv(
								csv_path,
								easy_plot_energy_csv_columns(
									plot_groups,
									plot_detail_settings["energy"]["cumulative"],
								),
							)
						except (OSError, ValueError) as error:
							messagebox.showerror(
								"Could not save energy data",
								f"Could not save energy data to:\n{csv_path}\n\n{error}",
								parent=root,
							)
						else:
							status_var.set(f"Saved {output_path} and {csv_path}")
					average_series = getattr(figure, "average_series", [])
					if average_series:
						# The timestamp keeps repeated saves of the same graph from overwriting each other.
						stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
						average_csv_path = output_path.parent / f"average_{graph_name}_{stamp}.csv"
						try:
							write_wide_csv(
								average_csv_path,
								easy_plot_average_csv_columns(plot_groups, average_series),
							)
						except (OSError, ValueError) as error:
							messagebox.showerror(
								"Could not save average data",
								f"Could not save average data to:\n{average_csv_path}\n\n{error}",
								parent=root,
							)
						else:
							status_var.set(f"Saved {output_path} and {average_csv_path}")

	def poll_events():
		try:
			while True:
				event = events.get_nowait()
				if event[0] == "finished":
					_, groups, errors = event
					state["busy"] = False
					browse_button.configure(state="normal")
					plot_button.configure(state="normal")
					for label, error in errors:
						status_var.set(f"Could not read {label}: {error}")
					if groups:
						if errors:
							messagebox.showwarning(
								"Some sources could not be read",
								"\n".join(
									f"{label}: {error}"
									for label, error in errors
								),
								parent=root,
							)
						create_graphs(
							groups, state["graph_choices"], state["combine"],
							state["plot_style_options"],
							average=state["average_line"],
						)
						status_var.set(
							f"Finished processing {len(groups)} source(s)."
						)
					elif errors:
						messagebox.showerror(
							"No plottable data",
							"\n".join(
								f"{label}: {error}" for label, error in errors
							),
							parent=root,
						)
				else:
					continue
		except queue.Empty:
			pass
		root.after(100, poll_events)

	def start_plotting():
		if state["busy"]:
			return
		if not state["sources"]:
			messagebox.showwarning(
				"No files selected",
				"Select at least one file before plotting.",
				parent=root,
			)
			return
		graph_choices = [
			(name, label)
			for name, label in EASY_PLOT_GRAPH_TYPES
			if graph_vars[name].get()
		]
		if not graph_choices:
			messagebox.showwarning(
				"No graphs selected",
				"Select at least one graph type before plotting.",
				parent=root,
			)
			return

		state["busy"] = True
		state["graph_choices"] = graph_choices
		state["combine"] = combine_var.get()
		state["average_line"] = average_line_var.get()
		style_options = selected_plot_style(plot_styles) or default_plot_style()
		style_options.update({
			"show_grid": show_grid_var.get(),
			"show_axes": show_axes_var.get(),
			"show_title": show_title_var.get(),
			"show_legend": show_legend_var.get(),
		})
		state["plot_style_options"] = style_options
		browse_button.configure(state="disabled")
		plot_button.configure(state="disabled")
		status_var.set("Reading selected data...")
		sources = list(state["sources"])
		sheet_ranges = dict(state.get("sheet_ranges", {}))
		index_x_label = index_x_var.get().strip() or "X"

		def worker():
			groups = []
			errors = []
			for path, sheet_name in sources:
				try:
					if sheet_name is not None:
						group = load_excel_plot_group(
							path,
							sheet_name,
							index_x_label,
							sheet_ranges.get((path, sheet_name)),
						)
					else:
						group = load_easy_plot_file_group(path, index_x_label)
					groups.append(group)
				except (BadZipFile, OSError, RuntimeError, ValueError) as error:
					errors.append((path.name, str(error)))
			events.put(("finished", groups, errors))

		threading.Thread(target=worker, daemon=True).start()

	def close_window():
		if not confirm_leave_while_busy(root, state["busy"], "Close"):
			return
		close_all_graphs()
		root.destroy()

	def go_home():
		if not confirm_leave_while_busy(root, state["busy"], "Go home"):
			return
		close_all_graphs()
		state["return_to_launcher"] = True
		root.destroy()

	browse_button.configure(command=select_files)
	plot_button.configure(command=start_plotting)
	home_button.configure(command=go_home)
	root.protocol("WM_DELETE_WINDOW", close_window)
	root.after(100, poll_events)
	root.mainloop()
	return "home" if state["return_to_launcher"] else 0


def main():
	parser = argparse.ArgumentParser(
		description="Digitize hysteresis figure images and calculate envelopes."
	)
	parser.add_argument(
		"--cli",
		action="store_true",
		help="Run a command-line batch instead of opening the folder-picker app.",
	)
	parser.add_argument(
		"--folder",
		type=Path,
		help="Folder containing figures (defaults to this script's folder in CLI mode).",
	)
	parser.add_argument(
		"--output-folder",
		type=Path,
		help=(
			"Folder for outputs (defaults to an Output subfolder "
			"of the input folder)."
		),
	)
	parser.add_argument(
		"--tesseract-cmd",
		help="Path to Tesseract OCR if it is not available on PATH.",
	)
	parser.add_argument(
		"--show",
		action="store_true",
		help="Open the result plots after processing one image.",
	)
	args = parser.parse_args()

	if not (
		args.cli
		or args.folder
		or args.output_folder
		or args.tesseract_cmd
		or args.show
	):
		while True:
			mode = run_launcher()
			if mode == "digitizer":
				result = run_digitizer_gui()
			elif mode == "easy_plot":
				result = run_easy_plot_gui()
			elif mode == "equation_regression":
				result = run_equation_regression_gui()
			else:
				return 0
			if result != "home":
				return result

	folder = (args.folder or Path(__file__).resolve().parent).expanduser().resolve()
	if not folder.is_dir():
		parser.error(f"Image folder does not exist: {folder}")
	output_folder = (
		args.output_folder.expanduser().resolve()
		if args.output_folder else folder / "Output"
	)
	if args.tesseract_cmd:
		os.environ["TESSERACT_CMD"] = args.tesseract_cmd

	paths = find_source_images(folder)
	if not paths:
		print(f"No source images found in {folder}")
		return 0

	output_folder.mkdir(parents=True, exist_ok=True)
	failures = 0
	for path in paths:
		print(f"\n--- Processing {path.name} ---")
		try:
			process_graph(
				path,
				show_result=args.show and len(paths) == 1,
				output_folder=output_folder,
			)
		except (OSError, RuntimeError, ValueError) as error:
			failures += 1
			print(f"Could not process {path.name}: {error}", file=sys.stderr)

	processed = len(paths) - failures
	print(f"\nFinished: {processed}/{len(paths)} figure(s) processed.")
	return 1 if failures else 0


if __name__ == "__main__":
	raise SystemExit(main())
