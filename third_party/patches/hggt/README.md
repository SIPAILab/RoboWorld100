# HGGT checkpoint validation

The six-camera kit used 19 runtime Python files from [HGGT commit 84533e6](https://github.com/lym29/HGGT/tree/84533e65e47a794c5d2dd18518d99360a58d4e63). Comparing those files against the commit showed private import-prefix rewrites, trailing blank lines, and one functional change in `hggt/utils/hf_load.py`. The kit checks that all expected aggregator, camera-head and MANO-head parameters load. The accompanying patch records that change against the original module names.

Place the upstream checkout in `$ROBOWORLD100_THIRD_PARTY_ROOT/hggt` or put its checkout root on `PYTHONPATH`. The release loader applies equivalent checks directly and works with the unmodified checkout. Set `ROBOWORLD100_ASSETS_ROOT` to the parent of the external `weights` directory. See the release third-party notices for model and source terms.
