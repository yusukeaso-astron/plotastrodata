# Runtime type policy

When reviewing or changing modules, return Python `float`, `int`, and `bool`
for computed scalar results and expose numeric scalar constants as Python
scalars. Normalize computed values when returning public results or storing public
attributes. Keep annotations and docstrings consistent with the actual types.

Keep NumPy array outputs and their dtypes unchanged, including zero-dimensional
arrays. Do not add conversions throughout intermediate numerical calculations
or recursively convert user-provided values in generic container/pass-through
helpers. Preserve integer constants as integers. Preserve extended-precision
NumPy floating scalars (such as `np.longdouble`) as an explicit exception to
Python scalar normalization. Include this exception in return annotations
and docstrings.

Internal calculations and private callbacks need no scalar normalization.
Treat serialization separately: narrow unsupported extended-precision
values only in an export payload, preserving the in-memory results and arrays.


# Plotting angle policy

Angles are measured in degrees from the original data +y axis toward +x.
Regions, beams, lines, arrows, and polarization segments must remain aligned
with the data. `swapxy` exchanges direction components, equivalent to
`90° - angle`. `xflip` and `yflip` affect only the display and require no
angle correction. Apply any additional rotation in the original coordinates
before `swapxy`.

Relative numeric overlay positions, including `beampos`, refer to the
displayed axes and are not exchanged by `swapxy`.

Keep method docstrings consistent with this policy.

# Swapped data policy

`AstroFrame(swapxy=True).read(d)` transposes the data
and exchanges the processed x/y coordinates. Transform the stored beam angle
to `90 - bpa` as well, keeping both beam lengths unchanged, including for PV
data. Construct an effective PV beam using the actual velocity spacing before
transforming its angle. Preserve original sky-beam metadata in `beam_org`.

AstroData does not track or undo swaps. Its analysis and FITS-writing methods
continue to use their usual axis assumptions on the current data. In PV mode,
v/dv follow the processed y axis, even when that axis now contains positions.
Report once per swapped read that subsequent operations use the current axis
order, and document this behavior.

Plotting must not apply a second swap to an already transformed beam.
add_beam always takes angles in the processed data frame, including explicitly
supplied beams. Other user-supplied overlay angles retain the original-data
convention above.

# README policy

Do not add sections or subsections to README.md unless the user explicitly
requests a new section. Update existing sections and put detailed examples
and usage notes in the appropriate documentation pages.

# Manual documentation policy

The local `main.tex` is the editable source for the PDF manual. Keep it
consistent with relevant documentation updates even though it is Git-ignored.
The user regenerates the PDF from `main.tex`. Leave the PDF file unchanged
unless the user explicitly requests a PDF update.

Do not mention `main.tex`, its Git-ignore status, or the local PDF regeneration
workflow in public documentation, including the README, Read the Docs sources,
and API docstrings. Public documentation should refer to the PDF manual itself.
