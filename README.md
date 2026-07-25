# README #

The Illustris[TNG] Simulation: Public Data Release

Example code (Python).

See the [IllustrisTNG Website Data Access Page](http://www.tng-project.org/data/) for details.

## Scientific semantics

The loaders return native simulation values. They do not convert comoving
coordinates, masses, velocities, the Hubble parameter, scale factors, or
periodic distances. Consult the
[data specifications](https://www.tng-project.org/data/docs/specifications/)
for each field before combining quantities.

Named snapshot particle types distinguish the two populations stored in
PartType4: `stars` selects `GFM_StellarFormationTime > 0`, while `wind`
selects values `<= 0`. Pass numeric particle type `4` to load the raw combined
stars+winds dataset.

`sublink.numMergers()` uses the Rodriguez-Gomez et al. (2015) secondary-peak
mass-ratio definition by default. Select
`massRatioDefinition='independent_peaks'` only to reproduce historical
illustris_python counts. This helper does not apply all sample filters used by
the supplementary TNG Merger History catalog.

# Install

Updates are rare, so a `pip` install should work well:

```
pip install illustris_python
```

or the latest development version:

```
git clone git@github.com:illustristng/illustris_python.git
cd illustris_python
pip install .
```
