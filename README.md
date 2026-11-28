# png-squeeze-01 — lossless PNG recompressor

`main.ts` reads each screenshot at `/input/<id>/image.png` (1280x720 RGBA, stored PNG)
and writes the same image at `/output/<id>/image.png`, losslessly, in as few bytes as it can.

Pipeline per image: decode to RGBA, analyse (opaque / grey / colour count), build the
candidate forms (palette by count, by luminance and by greedy nearest-neighbour order;
grey; grey+alpha; RGB; RGBA; single-transparent-key tRNS forms), filter each form several
ways (fixed filters, per-row minimum-sum, per-row fewest-pairs), screen every candidate
with zlib level 6, then encode the winner. Small, highly compressible streams are encoded
with real zopfli (google/zopfli 1.0.3, Apache License 2.0, compiled to WebAssembly and
embedded in main.ts as base64; loaded with Node built-ins only); the rest use a built-in
zopfli-style DEFLATE: a hash-chain match cache, an optimal-parsing dynamic program iterated
against the parse's own symbol statistics, block splitting, and length-limited Huffman
codes (package-merge). The final stream is whichever is smallest among the applicable
encoder's output and the zlib level-6 screen stream.

Pure Node 22 built-ins, one file, deterministic: budgets are fixed by input size, never
by the clock.
