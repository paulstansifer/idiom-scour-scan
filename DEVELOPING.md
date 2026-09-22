

# Contents
corpus/      - various input data (a few megabytes)
reports/     - records of experiments and searches; some huge files
  README.md  - instructions on how to read the model experiment results
runner/      - Dockerfile and related stuff intended for running on rented machines
utils/       - currently just a tool for converting models to .gguf
src/
  main.rs    - entry point
  cost_cal.rs - cost estimation and practice searches
  corpus.rs  - minor tools for dealing with fixed data
  llm.rs     - llama.cpp interface; context management
  pool.rs    - letter pool management (and some word-level rule enforcement, too)
  remaining_letters_neural_net.rs  - small neural net for scoring letter pools for plausibility
  search.rs  - seach implementation
