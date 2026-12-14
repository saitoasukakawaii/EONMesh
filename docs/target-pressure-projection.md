# MESH-58F2B: pressure-only target endpoint candidate

Depends on MESH-58F1 and MESH-58F2A. The target endpoint and previous
layer are the original archived reference projection; the third layer
is reconstructed from the authentic accepted source history using the
verified/rebuilt reference cross-mass operator. Compute variable-step
BDF2 rates from these three layers, not from source derivatives or
invented older states.

On the target current fluid geometry, solve the fixed-tau pressure
equations with the target velocity, velocity rate and ALE mesh velocity
frozen. Preserve the volume-weighted pressure mean, check flux
compatibility and recompute every uncondensed pressure row. Return a
separate candidate with only the current fluid pressure slot changed.
The archived inputs and every other state slot remain unchanged.
A diagnostic pressure sidecar is not a native restart.

Local isolation against the original SHA-256 verified ZIP
16716964797, with independent raw HDF5 ownership reconstruction and
dense oldest-layer reference projection, yielded 216 current fluid
cells and 68 pressure rows. The endpoint wrapper and three new unit
tests passed (Python 3.13.5 / NumPy 2.3.5 / SciPy 1.17.0).

| Metric | Observed |
| --- | ---: |
| Initial maximum pressure row | 1.3890624479971495e-5 |
| Final maximum pressure row | 2.640574391088446e-16 |
| Independent dense full row | 2.628106066104863e-16 |
| Independent dense pressure difference | 1.7416623698807143e-15 |
| Maximum correction | 7.584614639750444e-5 |
| Volume-mean correction error | 1.7503409607395242e-19 |
| Maximum pressure change at trace | 3.022784887923846e-5 |
| Reference target current momentum relative error | 7.179578777557379e-10 |

The deliberately incompatible velocity-flux negative control was
rejected. The independent dense oracle assembles gradient Gram and
affine forcing separately and solves the weighted gauge KKT system.
The new CI reuses the integrated third-layer history audit and
compares the actual production endpoint candidate to this oracle.
It writes digest-bound history, cross-mass and pressure sidecars.

    python -m tests.verify_target_pressure_archive accepted.zip evidence/target-pressure

The pressure-only solve does not preserve a prescribed pressure trace,
correct velocity/momentum, differentiate stabilization, enforce the
full momentum/solid/ALE equations or qualify a physical continuation.
Pressure changes at trace nodes are explicitly reported; no claim is
made about reduced solver boundary conditions. The observed momentum
difference is diagnostic, not a momentum-correction acceptance test.
No physical case was rerun locally.
