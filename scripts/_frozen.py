"""The token inventories are frozen: released models are trained on them.

Since the dictionaries in sources/base_dicts/ were pruned for licensing (sources/REMOVED.md),
re-running the inventory build would no longer reproduce the committed tables,
and a model checks the fingerprint (9438371ed6dd) before it loads. The scripts
that write token tables call `refuse_unless_unfrozen()` first.

Set STD_G2P_REBUILD_INVENTORY=1 only for a deliberate new inventory, which means
retraining every model.
"""
import os
import sys

FROZEN_FINGERPRINT = '9438371ed6dd'


def refuse_unless_unfrozen(script):
    if os.environ.get('STD_G2P_REBUILD_INVENTORY') == '1':
        return
    sys.exit(
        '%s writes the frozen token inventory (fingerprint %s). Released models depend on it, '
        'and the dictionaries it was built from have since been pruned, so a rebuild would not '
        'reproduce it. Set STD_G2P_REBUILD_INVENTORY=1 only for a deliberate new inventory.'
        % (os.path.basename(script), FROZEN_FINGERPRINT))
