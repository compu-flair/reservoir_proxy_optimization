# License and attribution: Norne model data

The reservoir model data in this folder (everything under `data/`, and the deck template
`everest/NORNE_PRED.DATA.tmpl`) is derived from the Norne full-field model.

- **Source:** "Norne full field model for SPE ATW 2013", distributed in the OPM `opm-data`
  repository: <https://github.com/OPM/opm-data> (folder `norne/`).
- **Copyright:** © 2015 Statoil (now Equinor).
- **Database license:** Open Database License (ODbL) v1.0,
  <http://opendatacommons.org/licenses/odbl/1.0/>.
- **Contents license:** individual contents of the database are licensed under the Database
  Contents License (DbCL) v1.0, <http://opendatacommons.org/licenses/dbcl/1.0/>.

The data files in this folder are a derived database. As the ODbL requires, they are
shared under the same license, ODbL v1.0.

## Changes made to the published model

1. **`data/NORNE_HIST.DATA`** is `NORNE_ATW2013.DATA` with one change: it includes
   `INCLUDE/HIST_NOEND.SCH` instead of `INCLUDE/BC0407_HIST01122006.SCH`.
2. **`data/INCLUDE/HIST_NOEND.SCH`** is new. It is `BC0407_HIST01122006.SCH` with
   Unix line endings, with the final `END` keyword removed, and with `RPTRST 'BASIC=2' /` added
   so that the history run writes a restart file for the prediction to start from.
3. **`everest/NORNE_PRED.DATA.tmpl`** is new. It is built from `NORNE_HIST.DATA`. It restarts
   from the end of the history run instead of initializing by equilibration. It adds a
   10-year prediction schedule: 20 wells shut, and producer bottom-hole pressures and
   injector rates set by placeholders for the optimizer. It also turns off restart output
   during the prediction.

All other files under `data/INCLUDE/` are unchanged from the published model.
