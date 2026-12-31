# The oldest Rust version tenuis supports, plus strace and Valgrind for the check-*.sh scripts.
FROM rust:1.88-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends strace valgrind && rm -rf /var/lib/apt/lists/*
