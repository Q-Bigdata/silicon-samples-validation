"""Rebuild the analysis-ready human data from the public sources (consolidated from the original preparation steps).
Inputs (download first, see README):
  raw/GSS_stata/gss7224_r3a.dta   GSS cumulative file 1972-2024, Release 3a (NORC; https://gss.norc.org)
  raw/ML1_Datasets.zip            Many Labs 1 datasets (OSF wx7ck; contains Data/CleanedDataset.sav)
  raw/mediation_src/mediation/data/framing.RData   R package mediation 4.5.1 (CRAN source tarball)
Outputs: data/gss_2010_2018.csv.gz, data/ml1_us.csv.gz, data/framing.csv
Personas and job files are then built by instruments/build_jobs.py (seed 20261018)."""
import os, zipfile, pandas as pd, pyreadstat, rdata
os.makedirs('data', exist_ok=True)
# framing experiment (Brader, Valentino & Suhay 2008), as distributed with R package mediation
fr = rdata.read_rda('raw/mediation_src/mediation/data/framing.RData')['framing']
fr.to_csv('raw/framing.csv', index=False); fr.to_csv('data/framing.csv', index=False)
# GSS
stems = ['spac', 'envir', 'heal', 'city', 'crime', 'drug', 'educ', 'race', 'arms', 'aid', 'fare']
ycols = {'spac': 'natspacy', 'envir': 'natenviy', 'heal': 'nathealy', 'city': 'natcityy', 'crime': 'natcrimy', 'drug': 'natdrugy',
         'educ': 'nateducy', 'race': 'natracey', 'arms': 'natarmsy', 'aid': 'nataidy', 'fare': 'natfarey'}
xcols = ['nat' + s for s in stems] + list(ycols.values())
base = ['year', 'id', 'form', 'formwt', 'ballot', 'age', 'sex', 'race', 'hispanic', 'educ', 'degree', 'partyid', 'polviews', 'region',
        'income', 'relig', 'attend', 'born', 'marital', 'wtssps', 'wtssall', 'abdefect', 'abnomore', 'abhlth', 'abpoor', 'abrape',
        'absingle', 'abany', 'fefam', 'fepresch', 'fechld', 'fepol']
df, _ = pyreadstat.read_dta('raw/GSS_stata/gss7224_r3a.dta', usecols=base + xcols, encoding='latin1', apply_value_formats=False)
df = df[(df.year >= 2000) & (df.year <= 2018)]
df.to_csv('raw/gss_subset_2000_2018.csv.gz', index=False)          # input of build_jobs.py
g = df[(df.year >= 2010) & (df.form.isin([1, 2]))]
g.to_csv('data/gss_2010_2018.csv.gz', index=False)
# Many Labs 1, US samples
sav = zipfile.ZipFile('raw/ML1_Datasets.zip').extract('Data/CleanedDataset.sav', 'raw')
ml, _ = pyreadstat.read_sav(sav, apply_value_formats=False)
mcols = ['session_id', 'referrer', 'sample', 'us_or_international', 'lab_or_online', 'age', 'sex', 'race', 'ethnicity', 'politicalid',
         'nativelang', 'major', 'citizenship', 'sunkgroup', 'sunkDV', 'sunkcosta', 'sunkcostb', 'gainlossgroup', 'gainlossDV',
         'diseaseframinga', 'diseaseframingb', 'anch1group', 'anch2group', 'anch3group', 'anch4group', 'anchoring1', 'anchoring2',
         'anchoring3', 'anchoring4', 'gambfalgroup', 'gambfalDV', 'scalesgroup', 'scales', 'scalesa', 'scalesb', 'reciprocitygroup',
         'reciprocityus', 'reciprocityusa', 'reciprocityusb', 'allowedforbiddenGroup', 'allowedforbidden', 'allowedforbiddena',
         'allowedforbiddenb', 'quoteGroup', 'quote', 'quotea', 'quoteb', 'ContactGroup', 'Imagineddv', 'imaginedexplicit1',
         'imaginedexplicit2', 'imaginedexplicit3', 'imaginedexplicit4', 'MoneyGroup', 'flagGroup'] + \
        [f'sysjust{i}' for i in range(1, 9)] + [f'flagdv{i}' for i in range(1, 9)]
ml[ml.us_or_international == 0][mcols].to_csv('data/ml1_us.csv.gz', index=False)
print('done')
