"""Offline check of the IC guard's training-hash rule on real checkpoint metadata (no job):
stormy-plateau anemoi.json as-is, and with the training side's keys (msg 405)
config.dataloader.vci.{harmonise_z, harmonise_sha256} injected. Usage: python check_train_hash_meta.py ANEMOI_JSON"""
import copy, json, sys
from evalml.ic_label import check_harmonise_hash, find_train_harmonise_sha, find_trained_with_harmonise

real = json.load(open(sys.argv[1]))
H = "1b40bfe70e67aecc73fd662ab66260510f063e4861dcb3a79055cab53a589908"
print("unmodified:", find_trained_with_harmonise(real), find_train_harmonise_sha(real))
for z, sha, inf, label in ((True, H, H, "harmonised, hash matches"), (True, H, "f" * 64, "harmonised, hash differs"),
                           (True, "unset", H, "harmonised, hash unset"), (False, "unset", H, "not harmonised")):
    m = copy.deepcopy(real)
    m["config"]["dataloader"].setdefault("vci", {}).update(harmonise_z=z, harmonise_sha256=sha)
    try:
        r = check_harmonise_hash("kenda-zharm", inf, find_train_harmonise_sha(m), None, False, None,
                                 find_trained_with_harmonise(m), None)
        print(f"{label}: PASS -> {r['harmonise_hash_check']}")
    except ValueError as e:
        print(f"{label}: FAIL -> {e}")
