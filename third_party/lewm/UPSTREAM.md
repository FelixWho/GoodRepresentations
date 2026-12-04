# LeWorldModel

Source: [lucas-maes/le-wm at 8edfeb3](https://github.com/lucas-maes/le-wm/tree/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac).
This directory contains the Python sources, Hydra configurations and upstream MIT license.
The project README and demonstration GIF are available at the source link.

Local changes allow a configurable training regularizer and seed initialization
and training. A one-frame predictor processes each adjacent transition in a
clip independently. Planning uses the predictor's configured history length.
Evaluation reads episode lengths from the HDF5 index, converts optional seeds
to Python integers and uses the solver device for the model. Saved results
include the resolved settings and the sampled episode/start/goal triples.
Evaluation preserves the upstream seeded goal panel when sampling a subset.
If the requested count equals the number of eligible starts, it uses all of them.
See the [experiment instructions](../../experiments/lewm/README.md).
