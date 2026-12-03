"""Strata runtime management for LocalDeploy.

Strata (https://github.com/Niko1221/Strata) is a local inference engine that runs
large MoE models by splitting them across GPU, system RAM and SSD. It exposes an
OpenAI/Anthropic-compatible server on loopback. This package is the *control
plane* for it: locating the CLI, planning/downloading/deploying/stopping, memory
estimation, monitoring, speed benchmarking and Kilo Code registration.

Nothing here is specific to one model. A LocalDeploy profile with
``"backend": "strata"`` carries a ``strata`` block (family, model, context, KV
format, ...) that maps one-to-one onto ``strata launch`` flags, so any model
Strata supports works the same way.
"""
