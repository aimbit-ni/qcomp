"""qcomp: automated solver compiler for step-reduced MD5/MD4 preimages in the Q-parametrization.

Compiles declarative register-binding designs (MD5/MD4 compression function, raw 64-byte block,
standard IV, pre-feed-forward working state) into self-contained verifying C preimage solvers.
Every recovered block is verified in a fresh subprocess against the bundled independent reference
implementations in ``qcomp/reference/``.
"""
__all__ = ["design", "ir", "spec"]
