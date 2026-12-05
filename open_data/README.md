# Open data used by kits A and B

Every file here was published by a third party under an open licence. Files
were downloaded unchanged on 2026-10-22. Only the local file names of the
Meridian files were prefixed with `meridian_`.

| Local file | Source | Licence | Content |
|---|---|---|---|
| `meridian_national_all_channels.csv` | Google Meridian, `meridian/data/simulated_data/csv/national_all_channels.csv` | Apache 2.0 | Simulated national advertiser: 156 weeks, 5 channels (impressions and spend), 3 controls, conversions and revenue per conversion |
| `meridian_geo_all_channels.csv` | Google Meridian, `meridian/data/simulated_data/csv/geo_all_channels.csv` | Apache 2.0 | Same simulator, 40 geos with population |
| `mmm_example.csv` | PyMC-Marketing, `data/mmm_example.csv` | Apache 2.0 | Simulated weekly sales, 2 channels, 2 events (the data set of the PyMC-Marketing MMM example) |
| `mmm_multidimensional_example.csv` | PyMC-Marketing, `data/mmm_multidimensional_example.csv` | Apache 2.0 | Simulated sales for 2 geos |
| `mmm_multidimensional_example_true_parameters.nc` | PyMC-Marketing, `data/` | Apache 2.0 | The true parameters of the previous file |

Repositories: <https://github.com/google/meridian> and
<https://github.com/pymc-labs/pymc-marketing>.

The kits mostly simulate their own data with PyMC-Marketing's MMM, following the
recipe of its documentation notebook *MMM data generator*
(`docs/source/notebooks/mmm/mmm_data_generator.ipynb`). The files above serve as
data sets that the students did not generate: kit A fits the Meridian national
file (Part 5 bis), kit B points to the Meridian geo file (Exercise 12), and the
two PyMC-Marketing files are spare cases with known truth (the multidimensional
one) or without it.

Kit B also uses **freMTPL2freq** and **freMTPL2sev** (French motor third-party
liability policies and claim amounts), distributed by the R package CASdatasets
and on OpenML (`data_id=41214` and `41215`, CC0). They are not stored here: the
notebook downloads them, so it needs an internet connection on first run.
