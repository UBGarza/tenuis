# How thread safety was tested

tenuis lets several threads run one loaded model (`Session`) at the same time. This page records why that needed checking, how it was checked, what came out, and [how to do it again](#doing-it-again-for-another-release) for another release.

**Tested:** 2026-12-29, with ONNX Runtime 1.32.0, Rust 1.88 and Valgrind 3.19, on Linux in Docker.

## Conclusion

**Threads can share a session on the CPU, the only device tenuis supports.** That rests on good evidence, not proof.

| What was checked | Result |
|---|---|
| tenuis's own code | Clean |
| Four threads sharing a session, one ONNX Runtime thread per run | Clean with all three models |
| Loading, running and dropping a session in different threads | Clean |
| Sharing a session with several ONNX Runtime threads per run, the normal setting | **Unclear:** the tool can't follow ONNX Runtime's thread pool |

## Why it matters

**The benefit:** threads can work at once with a single copy of the model in memory. Otherwise each thread needs its own copy, or they take turns. That helps a server most, and an app with one user much less.

**The risk:** the Rust compiler lets people share a session because tenuis says it's safe. If that were wrong, their programs could crash or give wrong answers without warning. The promise is also easier to add later than to take back, since removing it breaks programs that rely on it.

**What others say:**

- **For:** ONNX Runtime's source calls `Run` thread-safe, and takes a lock for the hardware backends that say they need one.
- **Against:** not everyone considers it safe. Crashes and memory corruption have been reported, mostly with GPUs and rarely on the CPU. An open ONNX Runtime issue reports wrong results from a shared session on a GPU ([34770](https://github.com/microsoft/onnxruntime/issues/34770)).

A short search found no detailed report of a failure on the CPU.

## The approach

`concurrent_runs_match` in `tests/parity.rs` already showed that eight threads sharing a session get correct answers. But correct answers don't show that threads never touch the same memory unsafely, because such a mistake can stay hidden for a long time.

[Helgrind](https://valgrind.org/docs/manual/hg-manual.html), part of Valgrind, looks for exactly that. It also reports harmless code when it doesn't recognize how threads coordinate, so a single run is hard to judge. Three things made the results usable:

1. **A baseline.** The same work ran with a separate session for each thread, which everyone agrees is allowed. Only what appears when a session is *shared* needs explaining.
2. **A deliberate bug.** A throwaway copy of tenuis got a counter that threads change without coordinating. A check that misses it proves nothing.
3. **Tests that Helgrind can follow.** It doesn't understand Rust's locks, channels, barriers or thread scopes. It does understand `join`.

## What happened, step by step

1. **First run.** The shared and separate runs gave the same number of distinct reports: 37 each. The deliberate bug added exactly two, both on its own line.
2. **Hidden reports.** Valgrind ignores some reports by default, and it ignored far more in the shared run: 8,149 against 1,672. With that rule turned off, they turned out to be the inner workings of locks. Those seen only with sharing were ONNX Runtime taking its locks, which is what it should do.
3. **The remaining ONNX Runtime reports** all came from closing a session after the threads had finished. The cause was the test, which waited in a way Helgrind couldn't see. After it changed to `join`, they disappeared.
4. **Clean result.** With one ONNX Runtime thread per run, there were no reports in tenuis or ONNX Runtime. The deliberate bug was still caught.
5. **Several ONNX Runtime threads per run.** This gave hundreds of reports with *and* without sharing: 744 places without and 940 with, of which 225 appeared only with sharing. The places changed from run to run, and four of the six longest runs hit their time limit. So nobody can say from this whether any of them is real.

### Why the promise was kept despite the unclear part

- The clean runs use the same shared session. What they leave out is ONNX Runtime's own work queue.
- ONNX Runtime's source says concurrent runs are supported.
- `concurrent_runs_match` uses the normal thread setting, and gets correct answers on Windows, Linux and macOS.

## Doing it again for another release

Do this for a new ONNX Runtime version, or after changing code that calls ONNX Runtime. You need Docker, and Git Bash on Windows.

1. **For a new ONNX Runtime version,** update the version and checksums in `scripts/test.sh`, the library path in `scripts/test-linux-docker.sh`, and the version that `tests/runtime.rs` and `tests/runtime_paths.rs` expect.
2. **Run the normal Linux tests,** which also download the runtime:

   ```
   ./scripts/test-linux-docker.sh
   ```

3. **Run the thread check.** It takes about three minutes, and fails if a report involves tenuis or ONNX Runtime:

   ```
   ./scripts/test-linux-docker.sh --threads
   ```

   Each of the four tests should say `0 reports in tenuis or ONNX Runtime`.
4. **Check that it can still find a bug.** In a copy of the repository, add this at the start of `Session::run` in `src/session.rs`, then run the check there:

   ```rust
   static mut RUNS: u64 = 0;
   unsafe { RUNS = std::hint::black_box(RUNS) + 1 };
   ```

   The three `share_` tests must each report two problems on that line. Then delete the copy.
5. **Look again at the outside evidence:** the issue linked above, and any newer reports.
6. **Update this page** with the versions and results.

**If the check reports something new:**

- See where in the program it happens. A report after the threads have finished usually means the test waits in a way Helgrind can't follow.
- Change the test to give each thread its own session. If the same report appears, sharing isn't the cause.
- If it appears only with sharing, treat it as real until it's explained.

## What this doesn't cover

- **ONNX Runtime's thread pool,** as described above. A build of ONNX Runtime with ThreadSanitizer, a checker built in by the compiler, might settle it. That hasn't been tried.
- **Windows and macOS.** Helgrind ran only on Linux. The other systems have the correct-answers test.
- **Every model.** Three were used: a tiny one with every data type, MiniLM and MobileNetV2.

## Files

| File | What it does |
|---|---|
| `tests/threads.rs` | The four tests |
| `scripts/linux/check-threads.sh` | Runs them under Helgrind and picks out the reports that matter |
| `tests/parity.rs`, `concurrent_runs_match` | Eight threads, normal settings, correct answers |

The baseline runs and the runs with several ONNX Runtime threads were one-time experiments and aren't in the repository. To repeat them, change `intra_op_threads(1)` in `tests/threads.rs`, or give each thread its own session.
