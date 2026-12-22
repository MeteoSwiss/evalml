"""Overlay chunks vs the CURRENT ops/vci_harmonise.py (both entry points) applied to raw KENDA."""
import json, sys, numpy as np, zarr
sys.path.insert(0, "/scratch/mch/cosuna/varda-crps-improve/ops"); import vci_harmonise as H
K = zarr.open('/store_new/mch/msopr/ml/datasets/mch-ich1-1km-2024-2025-1h-pl13-ifsnames-v1.0.zarr', mode='r')
O = zarr.open('/scratch/mch/cosuna/varda-crps-improve/eval/data/kenda-ich1-zharm-task5.zarr', mode='r')
kv = list(K.attrs['variables']); kd = K['dates'][:].astype('datetime64[s]')
times = json.load(open('/scratch/mch/cosuna/varda-crps-improve/eval/data/kenda-ich1-zharm-task5.zarr/HARMONISED.json'))['times']
mf = ma = 0.0
for t in times:
    i = int(np.where(kd == np.datetime64(t))[0][0]); x = K['data'][i]; o = O['data'][i]
    nf = H.harmonise_z_fields({v: x[k, 0] for k, v in enumerate(kv)})
    mf = max(mf, max(float(np.abs(nf[v] - o[k, 0]).max()) for k, v in enumerate(kv)))
    na = H.harmonise_z_array(x, kv, var_axis=0)
    ma = max(ma, float(np.abs(na - o).max()))
print(f'{len(times)} times: max|overlay - harmonise_z_fields| = {mf}, max|overlay - harmonise_z_array| = {ma}')
